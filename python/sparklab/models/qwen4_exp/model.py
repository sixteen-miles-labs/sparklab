from __future__ import annotations

import json
import os
from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from sparklab.core import get_global_ctx
from sparklab.layers import BaseOP, OPList, ParallelLMHead, VocabParallelEmbedding
from sparklab.models.blocks import BaseLLMModel
from sparklab.models.qwen3_5_moe.gdn import Qwen3_5GatedDeltaNet
from sparklab.models.qwen3_5_moe.moe import Qwen3_5MoE
from sparklab.utils import nvtx_annotate

from .attention import Qwen4ExpAttention
from .hyper import Qwen4GatedResidual
from .ple import Qwen4PLE
from .mtp import Qwen4ExpMultiTokenPredictor

if TYPE_CHECKING:
    from sparklab.models.config import ModelConfig


class Qwen4ExpDecoderLayer(BaseOP):
    def __init__(self, config: ModelConfig, layer_id: int):
        args = config.qwen4_exp_args
        self._layer_id = layer_id
        self._linear = config.is_linear_layer(layer_id)
        if self._linear:
            group = config.linear_attention_group()
            self.linear_attn = Qwen3_5GatedDeltaNet(
                hidden_size=config.hidden_size,
                num_k_heads=group.num_key_heads,
                num_v_heads=group.num_value_heads,
                head_k_dim=group.key_head_dim,
                head_v_dim=group.value_head_dim,
                conv_kernel_size=group.conv_kernel_dim,
                rms_norm_eps=config.rms_norm_eps,
                layer_id=layer_id,
                attn_quant=config.attn_quant,
                output_gate_activation=args.output_gate_activation,
            )
        else:
            self.self_attn = Qwen4ExpAttention(config, layer_id)
        self.mlp = Qwen3_5MoE(config, layer_id)
        self.ple = (
            Qwen4PLE(config, layer_id, args.ple_layer_ids.index(layer_id))
            if layer_id in args.ple_layer_ids else None
        )
        self.attn_hyper_connection = Qwen4GatedResidual(
            config.hidden_size, args.hc_count, args.hc_lowrank, config.rms_norm_eps,
            quant=config.attn_quant,
        )
        self.mlp_hyper_connection = Qwen4GatedResidual(
            config.hidden_size, args.hc_count, args.hc_lowrank, config.rms_norm_eps,
            quant=config.attn_quant,
        )

    @nvtx_annotate("Layer_{}", layer_id_field="_layer_id")
    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        if self.ple is not None:
            hidden = hidden + self.ple.forward(hidden)
        branch, residual, inject = self.attn_hyper_connection.forward(hidden)
        branch = (
            self.linear_attn.forward(branch) if self._linear
            else self.self_attn.forward(branch)
        )
        hidden = self.attn_hyper_connection.inject(branch, residual, inject)
        branch, residual, inject = self.mlp_hyper_connection.forward(hidden)
        branch = self.mlp.forward(branch)
        return self.mlp_hyper_connection.inject(branch, residual, inject)


class Qwen4ExpModel(BaseOP):
    def __init__(self, config: ModelConfig):
        args = config.qwen4_exp_args
        self.embed_tokens = VocabParallelEmbedding(config.vocab_size, config.hidden_size)
        self.layers = OPList([
            Qwen4ExpDecoderLayer(config, layer_id) for layer_id in range(config.num_layers)
        ])
        self.hyper_connection_mixer = Qwen4GatedResidual(
            config.hidden_size, args.hc_count, args.hc_lowrank,
            config.rms_norm_eps, use_combine=False, quant=config.attn_quant,
        )
        self._hc_count = args.hc_count

    def forward(
        self, input_ids: torch.Tensor, *, return_multi: bool = False
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        hidden = self.embed_tokens.forward(input_ids)
        embeds = getattr(get_global_ctx().batch, "mm_embeds", None)
        if embeds is not None:
            mask = input_ids == self._image_token_id
            if int(mask.sum()) != embeds.shape[0]:
                raise ValueError("Image embeddings and placeholders differ")
            hidden = hidden.masked_scatter(mask.unsqueeze(-1), embeds.to(hidden.dtype))
        hidden = hidden.repeat(1, self._hc_count)
        for layer in self.layers.op_list:
            hidden = layer.forward(hidden)
        sample = self.hyper_connection_mixer.forward(hidden)
        return (sample, hidden) if return_multi else sample


class Qwen4ExpForCausalLM(BaseLLMModel):
    def __init__(self, config: ModelConfig):
        self.model = Qwen4ExpModel(config)
        self.lm_head = ParallelLMHead(
            config.vocab_size, config.hidden_size,
            tie_word_embeddings=config.tie_word_embeddings,
            tied_embedding=(self.model.embed_tokens if config.tie_word_embeddings else None),
        )
        # Private so BaseOP's strict target state dict remains unchanged. The
        # standalone sidecar is loaded explicitly after the target + expert cache.
        # The standalone MTP sidecar has its own native expert representation and
        # BF16 dense tensors. Keep that independent from target-only runtime
        # requantization until the sidecar ships corresponding scale metadata.
        mtp_config = replace(
            config,
            attn_quant="none",
            dense_quant="none",
            shared_expert_quant="none",
        )
        self._mtp = (
            Qwen4ExpMultiTokenPredictor(mtp_config)
            if int(getattr(config, "speculative_tokens", 0) or 0) else None
        )
        self._mtp_steps = int(getattr(config, "speculative_tokens", 0) or 0)
        self._mtp_path: str | None = None
        self._mtp_target_hidden: torch.Tensor | None = None
        self._draft_vocab = None
        self._draft_fp8_head = None
        self._draft_required_ids: list[int] = []
        super().__init__()

    def prepare_for_weight_load(self, model_path: str, *, dummy: bool = False) -> None:
        for layer in self.model.layers.op_list:
            if layer.ple is not None:
                layer.ple.bind(model_path, dummy=dummy)
        if self._mtp is not None and not dummy:
            from .weight import find_mtp_sidecar

            self._mtp_path = find_mtp_sidecar(model_path)
            if int(os.getenv("SPARKLAB_QWEN4_DRAFT_VOCAB_SIZE", "0")):
                with open(os.path.join(model_path, "tokenizer_config.json"), encoding="utf-8") as handle:
                    tokenizer_config = json.load(handle)
                self._draft_required_ids = [int(token) for token in tokenizer_config.get("added_tokens_decoder", {})]
            if self._mtp_path is None:
                index = os.path.join(model_path, "model.safetensors.index.json")
                if os.path.isfile(index):
                    self._mtp_path = index
            if self._mtp_path is None:
                raise FileNotFoundError(
                    "Qwen4 MTP requires indexed draft tensors or a sidecar beside the "
                    "checkpoint (or SPARKLAB_QWEN4_MTP_PATH)"
                )

    def prepare_for_runtime(self) -> None:
        if self._mtp is not None:
            draft_head = os.getenv("SPARKLAB_QWEN4_DRAFT_HEAD", "bf16")
            if draft_head not in {"bf16", "fp8"}:
                raise ValueError("SPARKLAB_QWEN4_DRAFT_HEAD must be bf16 or fp8")
            if self._mtp_path is None:
                raise RuntimeError("Qwen4 MTP sidecar path was not prepared")
            self._mtp.load_sidecar(self._mtp_path, self.model.embed_tokens.weight.device)
            budget = int(os.getenv("SPARKLAB_QWEN4_DRAFT_VOCAB_SIZE", "0"))
            if budget:
                from .draft_vocab import DraftVocabulary, draft_token_ids

                head = self.lm_head.tied_embedding or self.lm_head
                if head.tp_size != 1:
                    raise ValueError("reduced Qwen4 draft vocabulary requires TP=1")
                ids = draft_token_ids(head.weight.shape[0], budget, self._draft_required_ids)
                self._draft_vocab = DraftVocabulary(head.weight, self.lm_head.bias, ids)
            if draft_head == "fp8":
                from .weight import _quant_fp8_per_row

                head = self.lm_head.tied_embedding or self.lm_head
                if head.tp_size != 1 or budget or head.weight.dtype != torch.bfloat16:
                    raise ValueError("FP8 Qwen4 draft head requires TP=1, BF16 source, and full vocabulary")
                # Separate proposal-only copy: never replace the target head or
                # tied embeddings. Chunking bounds temporary FP32 quantization memory.
                weight = torch.empty_like(head.weight, dtype=torch.float8_e4m3fn)
                scale = torch.empty(head.weight.shape[0], dtype=torch.float32, device=head.weight.device)
                for start in range(0, head.weight.shape[0], 4096):
                    part, part_scale = _quant_fp8_per_row(head.weight[start:start + 4096])
                    weight[start:start + 4096] = part
                    scale[start:start + 4096] = part_scale
                self._draft_fp8_head = (weight, scale)

    def _select_draft_token(self, hidden: torch.Tensor) -> torch.Tensor:
        from sparklab.layers.linear import _linear_forward

        if self._draft_vocab is not None:
            return self._draft_vocab.select(hidden)
        if self._draft_fp8_head is not None:
            from sparklab.kernels.triton.fp8_pertensor_linear import fp8_pertensor_linear

            weight, scale = self._draft_fp8_head
            return fp8_pertensor_linear(hidden, weight, scale, self.lm_head.bias).argmax(-1)
        head = self.lm_head.tied_embedding or self.lm_head
        return _linear_forward(hidden, head.weight, self.lm_head.bias).argmax(-1)

    def begin_external_inputs(self, batch) -> None:
        # Opt in until a checkpoint with multiple/later PLE layers provides enough
        # transformer work to hide the thread handoff. The current Qwen3.8 artifact
        # has one early PLE layer and its controlled GB10 result was neutral.
        if os.getenv("SPARKLAB_QWEN4_ASYNC_PLE", "0") != "1":
            return
        for layer in self.model.layers.op_list:
            if layer.ple is not None:
                layer.ple.begin_external_input(batch)

    def prepare_cuda_graph_inputs(self, batch) -> None:
        for layer in self.model.layers.op_list:
            if layer.ple is not None:
                layer.ple.prepare_cuda_graph_inputs(batch)

    def forward(self) -> torch.Tensor:
        if self._mtp is None:
            hidden = self.model.forward(get_global_ctx().batch.input_ids)
            return self.lm_head.forward(hidden)
        hidden, multi = self.model.forward(
            get_global_ctx().batch.input_ids, return_multi=True
        )
        self._mtp_target_hidden = multi
        return self.lm_head.forward(hidden)

    def propose_mtp_prefix(self, batch, correction: torch.Tensor, accepted_inputs: int):
        """Draft after rejection using only verified target features and tokens."""
        from copy import copy

        if not 1 <= accepted_inputs <= batch.input_ids.numel():
            raise ValueError("accepted MTP prefix is outside the verification block")
        if self._mtp_target_hidden is None:
            return None
        req = copy(batch.reqs[0])
        req.device_len = req.cached_len + accepted_inputs
        prefix = copy(batch)
        prefix.reqs = [req]
        prefix.padded_reqs = prefix.reqs
        prefix.input_ids = batch.input_ids[:accepted_inputs]
        prefix.positions = batch.positions[:accepted_inputs]
        prefix.out_loc = batch.out_loc[:accepted_inputs]
        backend = get_global_ctx().attn_backend
        prepare_prefix = getattr(backend, "prepare_prefix_metadata", None)
        if prepare_prefix is None:
            backend.prepare_metadata(prefix)
        else:
            prepare_prefix(batch, prefix)
        original_hidden = self._mtp_target_hidden
        try:
            self._mtp_target_hidden = original_hidden[:accepted_inputs]
            return self.propose_mtp(prefix, correction)
        finally:
            self._mtp_target_hidden = original_hidden

    def propose_mtp(self, batch, next_token: torch.Tensor) -> torch.Tensor | None:
        """Greedily propose up to the configured MTP width for one request.

        Step zero reuses the target batch shape exactly: token ids are shifted
        left by one and the sampled target token fills the last row, matching
        vLLM's Qwen4 MTP alignment. Later one-token steps advance only the draft
        layer's independent QSA cache.
        """
        if self._mtp is None or self._mtp_target_hidden is None or batch.size != 1:
            return None
        from sparklab.core import Batch, Req

        ctx = get_global_ctx()
        req = batch.reqs[0]
        if not req.sampling_params.is_greedy:
            return None
        query = batch.input_ids
        shifted = torch.cat((query[1:], next_token.reshape(1)))
        original_input = batch.input_ids
        batch.input_ids = shifted
        try:
            with ctx.forward_batch(batch):
                sample_hidden, feedback = self._mtp.forward(
                    self.model.embed_tokens.forward(shifted), self._mtp_target_hidden
                )
        finally:
            batch.input_ids = original_input

        last = batch.attn_metadata.get_last_indices(1).to(torch.long)
        sample_hidden = sample_hidden.index_select(0, last)
        feedback = feedback.index_select(0, last)
        draft = self._select_draft_token(sample_hidden)
        drafts = [draft.squeeze(0).to(torch.int32)]

        # The scheduler reserves the configured lookahead before this forward,
        # including with page_size=1, so every configured draft step has a
        # physical KV row.
        steps = min(
            self._mtp_steps, max(1, req.max_device_len - req.device_len)
        )
        for step in range(1, steps):
            position = req.device_len + step - 1
            draft_req = Req(
                input_ids=torch.zeros(position + 1, dtype=req.input_ids.dtype),
                table_idx=req.table_idx,
                cached_len=position,
                output_len=1,
                uid=req.uid,
                sampling_params=req.sampling_params,
                cache_handle=req.cache_handle,
            )
            draft_req.linear_slot_idx = req.linear_slot_idx
            draft_batch = Batch(reqs=[draft_req], phase="decode")
            draft_batch.padded_reqs = draft_batch.reqs
            draft_batch.input_ids = draft.reshape(1)
            draft_batch.positions = torch.tensor(
                [position], dtype=torch.int32, device=draft.device
            )
            draft_batch.out_loc = ctx.page_table[
                draft_req.table_idx, position : position + 1
            ]
            ctx.attn_backend.prepare_metadata(draft_batch)
            with ctx.forward_batch(draft_batch):
                sample_hidden, feedback = self._mtp.forward(
                    self.model.embed_tokens.forward(draft_batch.input_ids), feedback
                )
            draft = self._select_draft_token(sample_hidden)
            drafts.append(draft.squeeze(0).to(torch.int32))
        return torch.stack(drafts)


__all__ = ["Qwen4ExpForCausalLM"]
