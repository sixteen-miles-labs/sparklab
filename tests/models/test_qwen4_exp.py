from __future__ import annotations

import json
import struct
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from sparklab.attention import AttnType
from sparklab.attention.qsa import QSAAttnBackend, QSACaptureData, QSAMetadata
from sparklab.models.qwen4_exp.config import parse_config
from sparklab.models.qwen4_exp.hyper import GroupedPlusOneRMSNorm, Qwen4GatedResidual
from sparklab.models.qwen4_exp.ple import DiskNGramEmbedding, Qwen4PLE, RawNGramStore
from sparklab.models.qwen4_exp.weight import (
    copy_external_artifacts,
    requantize_raw_ngram_artifact,
    transform_runtime_weights,
)
from sparklab.models.qwen4_exp.weight import _iter_experts_layer_order
from sparklab.models.qwen4_exp.weight import iter_weights


def _config(layers: int = 8):
    kinds = ["linear_attention" if (i + 1) % 4 else "full_attention" for i in range(layers)]
    text = SimpleNamespace(
        num_hidden_layers=layers,
        layer_types=kinds,
        hidden_size=64,
        vocab_size=256,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=32,
        max_position_embeddings=4096,
        rope_parameters={"rope_type": "default", "rope_theta": 10000.0,
                         "partial_rotary_factor": 0.5},
        hidden_act="silu",
        rms_norm_eps=1e-6,
        tie_word_embeddings=False,
        num_experts=8,
        num_experts_per_tok=2,
        moe_intermediate_size=16,
        shared_expert_intermediate_size=16,
        norm_topk_prob=True,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        hc_count=4,
        hc_lowrank=8,
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=32,
        indexer_budget=16,
        indexer_compress_ratio=4,
        ple_layer_ids=[2],
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=8,
        ngram_vocab_size_base=100,
        make_ngram_vocab_size_divisible_by=8,
        split_ngram_parts=2,
        seed=1234,
        eos_token_id=7,
        output_gate_type="sigmoid",
    )
    return SimpleNamespace(
        model_type="qwen4_exp",
        architectures=["Qwen4ExpForConditionalGeneration"],
        text_config=text,
        image_token_id=200,
    )


def test_config_declares_qsa_separately_from_minimax_bsa():
    cfg = parse_config(_config())
    assert cfg.attn_type_for_layer(3) is AttnType.QSA
    assert cfg.attn_type_for_layer(7) is AttnType.QSA
    assert cfg.is_linear_layer(0)
    assert cfg.qwen4_exp_args.ple_layer_ids == (1,)
    specs = cfg.kv_cache_group_specs()
    assert len(specs) == 1 and specs[0].layer_ids == (3, 7)
    assert cfg.linear_state_snapshots is True


def test_mtp_config_injects_one_qsa_slot_and_enables_fixed_width_graph():
    from sparklab.runtime.engine.engine import _adjust_speculative_config

    model_config = parse_config(_config())
    config = SimpleNamespace(
        model_config=model_config,
        speculative_tokens=3,
        max_running_req=8,
        cache_type="naive",
        cuda_graph_bs=[1, 2, 4],
        cuda_graph_max_bs=4,
    )

    def override(name, value):
        setattr(config, name, value)

    _adjust_speculative_config(config, override)
    # Reconciliation is idempotent if a caller validates the same config twice.
    _adjust_speculative_config(config, override)

    mtp_layer = model_config.num_layers
    assert model_config.qwen4_exp_args.qsa_layer_ids.count(mtp_layer) == 1
    qsa = model_config.kv_cache_group_specs()[0]
    assert qsa.layer_ids[-1] == mtp_layer
    assert qsa.num_index_layers == len(qsa.layer_ids)
    assert model_config.speculative_tokens == 3
    assert config.max_running_req == 1
    assert config.cache_type == "radix"
    assert model_config.mtp_cuda_graph is True
    assert config.cuda_graph_bs == [] and config.cuda_graph_max_bs == 0


def test_mtp_config_respects_explicit_graph_disable():
    from sparklab.runtime.engine.engine import _adjust_speculative_config

    model_config = parse_config(_config())
    config = SimpleNamespace(
        model_config=model_config,
        speculative_tokens=2,
        draft_sample_method="greedy",
        max_running_req=1,
        cache_type="radix",
        cuda_graph_bs=[],
        cuda_graph_max_bs=0,
    )

    _adjust_speculative_config(config, lambda name, value: setattr(config, name, value))

    assert model_config.mtp_cuda_graph is False
    assert config.cuda_graph_bs == [] and config.cuda_graph_max_bs == 0


@pytest.mark.parametrize(
    ("truth", "drafts", "expected"),
    [
        ([4, 5], [9], 0),
        ([4, 5, 6], [4, 9], 1),
        ([4, 5, 6, 7], [4, 5, 6], 3),
    ],
)
def test_mtp_acceptance_stops_at_first_mismatch(truth, drafts, expected):
    from sparklab.runtime.engine.engine import _longest_accepted_prefix

    assert _longest_accepted_prefix(torch.tensor(truth), torch.tensor(drafts)) == expected


@pytest.mark.parametrize(
    ("uses_prefill_kernels", "is_verify", "expected"),
    [
        (True, False, "prefill"),
        (True, True, "decode"),
        (False, False, "decode"),
    ],
)
@pytest.mark.parametrize("expert_format", ["nvfp4", "fp8"])
def test_qwen4_mtp_verification_uses_small_batch_decode_moe(
    monkeypatch, uses_prefill_kernels, is_verify, expected, expert_format
):
    from sparklab.models.qwen4_exp.mtp import _ResidentNvfp4MTPMoE

    calls = []
    hidden = torch.randn(3, 8)
    topk_weights = torch.ones(3, 2)
    topk_ids = torch.zeros(3, 2, dtype=torch.int32)
    block = _ResidentNvfp4MTPMoE.__new__(_ResidentNvfp4MTPMoE)
    block._expert_banks = tuple(object() for _ in range(6 if expert_format == "nvfp4" else 4))
    block.num_experts = 8
    block.top_k = 2
    block.gate = SimpleNamespace(forward=lambda value: torch.zeros(value.size(0), 8))
    block.shared_expert = SimpleNamespace(forward=lambda value: torch.zeros_like(value))
    block.shared_expert_gate = SimpleNamespace(
        forward=lambda value: torch.zeros(value.size(0), 1)
    )
    monkeypatch.setattr(
        "sparklab.models.qwen4_exp.mtp.get_global_ctx",
        lambda: SimpleNamespace(
            batch=SimpleNamespace(
                uses_prefill_kernels=uses_prefill_kernels,
                is_verify=is_verify,
            )
        ),
    )
    monkeypatch.setattr(
        "sparklab.models.qwen4_exp.mtp.fused_topk",
        lambda **_kwargs: (topk_weights, topk_ids),
    )
    monkeypatch.setattr(
        "sparklab.moe.fused_nvfp4.fused_experts_nvfp4",
        lambda *args, **_kwargs: calls.append("prefill") or torch.ones_like(args[0]),
    )
    monkeypatch.setattr(
        "sparklab.moe.fused_nvfp4.fused_experts_decode_nvfp4_marlin",
        lambda *args, **_kwargs: calls.append("decode") or torch.ones_like(args[0]),
    )
    monkeypatch.setattr(
        "sparklab.moe.fused_fp8_block.fused_experts_fp8_block",
        lambda *args, **_kwargs: calls.append("prefill") or torch.ones_like(args[0]),
    )
    monkeypatch.setattr(
        "sparklab.moe.fused_fp8_block.fused_experts_decode_fp8_block",
        lambda *args, **_kwargs: calls.append("decode") or torch.ones_like(args[0]),
    )

    torch.testing.assert_close(block.forward(hidden), torch.ones_like(hidden))
    assert calls == [expected]


def test_zero_temperature_is_greedy_despite_model_top_p_default():
    from sparklab.core import SamplingParams

    assert SamplingParams(temperature=0.0, top_p=0.95).is_greedy


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_qwen_shared_expert_overlap_launches_before_routed_staging():
    from sparklab.models.qwen3_5_moe.moe import Qwen3_5MoE

    order = []
    cache = SimpleNamespace(
        shared_expert_overlap=True,
        disk_source=object(),
        shared_expert_stream=None,
        shared_expert_overlap_calls=0,
    )

    class Gate:
        @staticmethod
        def forward(hidden):
            return torch.zeros(
                hidden.size(0), 8, device=hidden.device, dtype=hidden.dtype
            )

    class Experts:
        offload_cache = cache

        @staticmethod
        def forward(*, hidden_states, router_logits):
            order.append("routed")
            output = torch.ones_like(hidden_states)
            hidden_states.zero_()
            return output

    class Shared:
        @staticmethod
        def forward(hidden):
            order.append("shared")
            return hidden * 2

    block = object.__new__(Qwen3_5MoE)
    block.gate = Gate()
    block.experts = Experts()
    block.shared_expert = Shared()
    block.shared_expert_gate = Gate()
    hidden = torch.randn(3, 8, dtype=torch.bfloat16, device="cuda")
    original = hidden.clone()

    out = block.forward(hidden)
    torch.cuda.synchronize()

    expected = torch.ones_like(original) + original
    torch.testing.assert_close(out, expected)
    assert order == ["shared", "routed"]
    assert cache.shared_expert_overlap_calls == 1


def test_config_accepts_conversion_owned_nvfp4_experts():
    source = _config()
    source.text_config.sparklab_expert_quant = "nvfp4"
    assert parse_config(source).expert_quant == "nvfp4"


def test_config_validates_nvidia_mixed_precision_main_experts():
    source = _config()
    layers = {
        f"model.language_model.layers.{i}.mlp.experts": {
            "quant_algo": "NVFP4", "group_size": 16,
        }
        for i in range(source.text_config.num_hidden_layers)
    }
    layers["mtp.layers.0.mlp.experts"] = {"quant_algo": "FP8"}
    source.quantization_config = {
        "quant_method": "modelopt", "quant_algo": "MIXED_PRECISION",
        "quantized_layers": layers,
    }
    config = parse_config(source)
    assert config.expert_quant == "nvfp4"
    assert config.shared_expert_quant == "none"
    del layers["model.language_model.layers.0.mlp.experts"]
    with pytest.raises(ValueError, match="mixed-precision expert group"):
        parse_config(source)


def test_mtp_loads_native_fp8_experts_without_requantization(tmp_path):
    import safetensors
    from sparklab.models.qwen4_exp.mtp import _ResidentNvfp4MTPMoE

    block = object.__new__(_ResidentNvfp4MTPMoE)
    block.num_experts, block.hidden_size, block.intermediate_size = 2, 128, 128
    weights = {}
    for expert in range(2):
        for i, role in enumerate(("gate_proj", "up_proj", "down_proj")):
            prefix = f"mtp.layers.0.mlp.experts.{expert}.{role}"
            weights[prefix + ".weight"] = torch.full(
                (128, 128), expert + i + 1, dtype=torch.float8_e4m3fn
            )
            weights[prefix + ".weight_scale_inv"] = torch.full(
                (1, 1), 0.125 * (i + 1), dtype=torch.bfloat16
            )
    path = tmp_path / "draft.safetensors"
    save_file(weights, path)
    with safetensors.safe_open(path, framework="pt") as handle:
        block.load_experts(handle, torch.device("cpu"))
    gate_up, gate_scale, down, down_scale = block._expert_banks
    assert gate_up.shape == (2, 256, 128)
    assert gate_scale.shape == (2, 2, 1)
    for expert in range(2):
        for i, role in enumerate(("gate_proj", "up_proj", "down_proj")):
            prefix = f"mtp.layers.0.mlp.experts.{expert}.{role}"
            got = gate_up[expert, i * 128:(i + 1) * 128] if i < 2 else down[expert]
            scale = gate_scale[expert, i:i + 1] if i < 2 else down_scale[expert]
            torch.testing.assert_close(got.float(), weights[prefix + ".weight"].float(), rtol=0, atol=0)
            torch.testing.assert_close(scale, weights[prefix + ".weight_scale_inv"], rtol=0, atol=0)


def test_config_detects_official_routed_only_block_fp8():
    source = _config()
    source.quantization_config = {
        "quant_method": "fp8",
        "activation_scheme": "dynamic",
        "weight_block_size": [128, 128],
    }
    config = parse_config(source)
    assert config.expert_quant == "fp8_block"
    assert config.weight_block_size == (128, 128)
    assert config.fp8_block_scale_dtype == "bfloat16"
    assert config.shared_expert_quant == "none"


def test_config_detects_inferact_modelopt_nvfp4_experts():
    source = _config()
    source.quantization_config = {
        "quant_method": "modelopt",
        "quant_algo": "NVFP4",
        "group_size": 16,
        "with_input_scale": True,
    }
    config = parse_config(source)
    assert config.expert_quant == "nvfp4"
    assert config.weight_block_size is None
    assert config.shared_expert_quant == "none"


def test_runtime_fp8_transform_splits_gdn_and_quantizes_resident_projections():
    config = parse_config(_config())
    object.__setattr__(config, "attn_quant", "fp8_pertensor")
    object.__setattr__(config, "dense_quant", "fp8_pertensor")
    object.__setattr__(config, "shared_expert_quant", "fp8_pertensor")
    linear = config.linear_attention_group()
    key_dim = linear.num_key_heads * linear.key_head_dim
    value_dim = linear.num_value_heads * linear.value_head_dim
    qkvz_rows = 2 * key_dim + 2 * value_dim
    total_rows = qkvz_rows + 2 * linear.num_value_heads
    gdn = torch.linspace(-2, 2, total_rows * config.hidden_size).reshape(
        total_rows, config.hidden_size
    ).to(torch.bfloat16)
    shared = torch.randn(32, config.hidden_size, dtype=torch.bfloat16)

    transformed = dict(transform_runtime_weights(iter([
        ("model.layers.0.linear_attn.in_proj.weight", gdn),
        ("model.layers.0.mlp.shared_expert.gate_up_proj.weight", shared),
        ("model.layers.0.mlp.gate.weight", torch.randn(8, 64)),
    ]), config))

    q = transformed["model.layers.0.linear_attn.in_proj_qkvz.weight"]
    s = transformed["model.layers.0.linear_attn.in_proj_qkvz.weight_scale"]
    assert q.dtype == torch.float8_e4m3fn and s.dtype == torch.float32
    assert transformed["model.layers.0.linear_attn.in_proj_ba.weight"].shape[0] == 8
    torch.testing.assert_close(
        q.float() * s[:, None], gdn[:qkvz_rows].float(), rtol=0.07, atol=0.02
    )
    assert transformed[
        "model.layers.0.mlp.shared_expert.gate_up_proj.weight"
    ].dtype == torch.float8_e4m3fn
    assert "model.layers.0.mlp.shared_expert.gate_up_proj.weight_scale" in transformed
    # Routers remain BF16/FP32; they are small and numerically sensitive.
    assert transformed["model.layers.0.mlp.gate.weight"].dtype == torch.float32


def test_qwen4_fp8_config_builds_physical_fp8_projection_modules(monkeypatch):
    from sparklab.kernels.triton.fp8_pertensor_linear import Fp8PerTensorLinear
    from sparklab.layers import LinearColParallelMerged
    from sparklab.models.qwen4_exp.attention import Qwen4ExpAttention
    from sparklab.models.qwen4_exp.hyper import Qwen4GatedResidual

    monkeypatch.setattr(
        "sparklab.models.qwen4_exp.attention.get_tp_info",
        lambda: SimpleNamespace(size=1),
    )
    monkeypatch.setattr(
        "sparklab.layers.linear.get_tp_info", lambda: SimpleNamespace(size=1)
    )
    monkeypatch.setattr(
        "sparklab.models.qwen4_exp.attention.get_rope",
        lambda **_kwargs: object(),
    )
    config = parse_config(_config())
    object.__setattr__(config, "attn_quant", "fp8_pertensor")
    attention = Qwen4ExpAttention(config, 3)
    hyper = Qwen4GatedResidual(64, 4, 8, 1e-6, quant="fp8_pertensor")
    assert isinstance(attention.o_proj, Fp8PerTensorLinear)
    assert attention.o_proj.weight.dtype == torch.float8_e4m3fn
    assert isinstance(hyper.input_mix_weight_down, Fp8PerTensorLinear)

    # Official block-FP8 metadata applies only to routed experts; without the
    # explicit resident switch the publisher's dense attention remains BF16.
    source = _config()
    source.quantization_config = {
        "quant_method": "fp8", "weight_block_size": [128, 128]
    }
    official = Qwen4ExpAttention(parse_config(source), 3)
    assert isinstance(official.qkv_proj, LinearColParallelMerged)


def test_fp8_ple_projection_keeps_external_activation_buffer_bf16():
    ple = object.__new__(Qwen4PLE)
    ple.key_proj = SimpleNamespace(
        weight=torch.empty(4, 4, dtype=torch.float8_e4m3fn)
    )
    ple._capture_embed = None
    ple._capture_host = None
    output = ple._copy_to_stable_device(torch.randn(3, 4, dtype=torch.bfloat16))
    assert output.dtype == torch.bfloat16


def test_expert_wrapper_receives_conversion_streaming_controls(monkeypatch):
    import sparklab.models.qwen3_5_moe.weight as shared_weight
    from sparklab.moe.expert_banks import ExpertBanks, _build_expert_banks

    captured = {}
    expected = ExpertBanks("fp8_block", {})

    def fake_setup(*args, **kwargs):
        captured.update(kwargs)
        return expected

    monkeypatch.setattr(shared_weight, "setup_offload_expert_banks", fake_setup)
    sink = object()
    config = SimpleNamespace(
        architectures=["Qwen4ExpForConditionalGeneration"],
        expert_quant="fp8_block",
    )

    result = _build_expert_banks(
        "unused",
        config,
        torch.device("cpu"),
        torch.bfloat16,
        False,
        False,
        3,
        4096,
        decode_target="cpu",
        layer_sink=sink,
    )

    assert result is expected
    assert captured == {
        "device": torch.device("cpu"),
        "dtype": torch.bfloat16,
        "dummy": False,
        "parallel": False,
        "workers": 3,
        "chunk": 4096,
        "decode_target": "cpu",
        "layer_sink": sink,
    }


def test_hyper_connection_matches_reference_equations():
    torch.manual_seed(4)
    op = Qwen4GatedResidual(8, 4, 5, 1e-6)
    for tensor in op.state_dict().values():
        tensor.copy_(torch.randn_like(tensor) * 0.1)
    x = torch.randn(3, 32)
    mixed, residual, injection = op.forward(x)

    grouped = x.float().view(3, 4, 8)
    normalized = grouped * torch.rsqrt(grouped.square().mean(-1, keepdim=True) + 1e-6)
    normalized = normalized.flatten(-2) * (1 + op.hc_norm.weight.float())
    down = torch.nn.functional.linear(normalized, op.input_mix_weight_down.weight)
    weight = torch.sigmoid(torch.nn.functional.linear(
        torch.nn.functional.silu(down / 4), op.input_mix_weight_up.weight
    )).view(3, 4, 8)
    expected_mixed = (weight * normalized.view(3, 4, 8)).mean(1)
    expected_injection = 2 * torch.sigmoid(
        torch.nn.functional.linear(normalized, op.block_inject_weight.weight) / 4
    )
    torch.testing.assert_close(mixed, expected_mixed)
    torch.testing.assert_close(residual, x)
    torch.testing.assert_close(injection, expected_injection)


def test_grouped_norm_has_single_bfloat16_rounding():
    torch.manual_seed(23)
    op = GroupedPlusOneRMSNorm(16, 4, 1e-6)
    op.weight.copy_(torch.randn(16) * 0.7)
    x = torch.randn(5, 16).to(torch.bfloat16)
    grouped = x.float().view(5, 4, 4)
    normalized = grouped * torch.rsqrt(grouped.square().mean(-1, keepdim=True) + 1e-6)
    expected = (normalized.flatten(-2) * (1 + op.weight.float())).to(torch.bfloat16)
    torch.testing.assert_close(op.forward(x), expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_grouped_norm_cuda_kernel_is_reference_exact():
    torch.manual_seed(31)
    op = GroupedPlusOneRMSNorm(10240, 2560, 1e-6)
    op.weight = torch.randn(10240, dtype=torch.bfloat16, device="cuda")
    x = torch.randn(2, 10240, dtype=torch.bfloat16, device="cuda")
    grouped = x.float().view(2, 4, 2560)
    normalized = grouped * torch.rsqrt(
        grouped.square().mean(-1, keepdim=True) + 1e-6
    )
    expected = (normalized.flatten(-2) * (1 + op.weight.float())).to(torch.bfloat16)
    torch.testing.assert_close(op.forward(x), expected, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_hyper_connection_cuda_kernels_are_reference_exact():
    from sparklab.kernels.triton.qwen4 import (
        hyper_injection_weights,
        hyper_mix,
        hyper_residual_inject,
        scaled_silu,
    )

    torch.manual_seed(35)
    rows, groups, hidden, lowrank = 2, 4, 2560, 320
    width = groups * hidden
    normed = torch.randn(rows, width, dtype=torch.bfloat16, device="cuda")
    logits = torch.randn_like(normed)
    down = torch.randn(rows, lowrank, dtype=torch.bfloat16, device="cuda")
    injection_logits = torch.randn(rows, groups, dtype=torch.bfloat16, device="cuda")
    branch = torch.randn(rows, hidden, dtype=torch.bfloat16, device="cuda")
    injection = torch.randn(rows, groups, dtype=torch.bfloat16, device="cuda")

    expected_mix = (
        torch.sigmoid(logits).view(rows, groups, hidden)
        * normed.view(rows, groups, hidden)
    ).mean(-2)
    expected_residual = normed + (
        branch.unsqueeze(-2) * injection.unsqueeze(-1)
    ).flatten(-2)
    torch.testing.assert_close(
        scaled_silu(down, groups),
        torch.nn.functional.silu(down / groups),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        hyper_mix(logits, normed, groups=groups, group_size=hidden),
        expected_mix,
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        hyper_injection_weights(injection_logits, groups),
        2 * torch.sigmoid(injection_logits / groups),
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        hyper_residual_inject(branch, normed, injection, groups=groups),
        expected_residual,
        rtol=0,
        atol=0,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_ple_decode_conv_fuses_state_update_reference_exactly():
    from sparklab.kernels.triton.qwen4 import ple_conv_decode

    torch.manual_seed(37)
    batch, width, state_len, kernel, dilation = 2, 512, 9, 4, 3
    x = torch.randn(batch, width, dtype=torch.bfloat16, device="cuda")
    initial = torch.randn(4, width, state_len, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(width, 1, kernel, dtype=torch.bfloat16, device="cuda")
    indices = torch.tensor([1, 3], dtype=torch.int32, device="cuda")
    expected_state = initial.clone()
    expected = []
    for batch_index, slot in enumerate(indices.tolist()):
        current = x[batch_index:batch_index + 1].T.contiguous()
        history = torch.cat((expected_state[slot], current), -1)
        conv = torch.nn.functional.conv1d(
            history.unsqueeze(0), weight, groups=width, dilation=dilation
        ).squeeze(0).T
        expected_state[slot].copy_(history[:, -state_len:])
        expected.append(torch.nn.functional.silu(conv))
    expected = torch.cat(expected, 0)

    state = initial.clone()
    got = ple_conv_decode(x, state, weight, indices, dilation)
    torch.testing.assert_close(got, expected, rtol=0, atol=0)
    torch.testing.assert_close(state, expected_state, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_qsa_fused_index_scores_preserve_topk_selection():
    from sparklab.kernels.triton.qwen4 import qsa_index_scores

    torch.manual_seed(41)
    query = torch.randn(4, 128, dtype=torch.bfloat16, device="cuda")
    keys = torch.randn(777, 128, dtype=torch.bfloat16, device="cuda")
    expected = torch.relu(query.float() @ keys.float().T).sum(0) / (128**0.5)
    got = qsa_index_scores(query, keys)

    torch.testing.assert_close(got, expected, rtol=3e-3, atol=3e-3)
    torch.testing.assert_close(
        torch.topk(got, 512, sorted=False).indices.sort().values,
        torch.topk(expected, 512, sorted=False).indices.sort().values,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_qsa_fused_row_expansion_matches_chronological_reference():
    from sparklab.kernels.triton.qwen4 import qsa_expand_selected_rows

    torch.manual_seed(43)
    blocks = torch.randperm(777, device="cuda")[:512]
    physical = torch.randperm(4096, device="cuda", dtype=torch.int64).to(torch.int32)
    visible = 777 * 4 + 3
    offsets = torch.arange(4, device="cuda")
    logical = torch.sort(
        torch.cat(((blocks[:, None] * 4 + offsets).flatten(), torch.arange(3108, 3111, device="cuda")))
    ).values
    expected = physical.index_select(0, logical)

    got = qsa_expand_selected_rows(blocks, physical, ratio=4, visible=visible)

    torch.testing.assert_close(got, expected)


def test_external_ngram_artifact_streams_exact_rows(tmp_path):
    source, out = tmp_path / "source", tmp_path / "out"
    source.mkdir()
    out.mkdir()
    rows = [
        torch.arange(12, dtype=torch.bfloat16).view(3, 4),
        (100 + torch.arange(8, dtype=torch.bfloat16)).view(2, 4),
    ]
    weight_map = {}
    for index, tensor in enumerate(rows):
        name = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{index}.weight"
        filename = f"model-{index}.safetensors"
        save_file({name: tensor}, source / filename)
        weight_map[name] = filename
    (source / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8"
    )
    args = SimpleNamespace(
        split_ngram_parts=2, ple_embed_dim=64, ngram_size=3, heads_per_ngram=8
    )
    artifacts = copy_external_artifacts(
        str(source), str(out), SimpleNamespace(qwen4_exp_args=args)
    )
    manifest = json.loads((out / "qwen4_ngram.json").read_text(encoding="utf-8"))
    assert artifacts[0]["nbytes"] == 40
    assert manifest["rows"] == 5 and manifest["dim"] == 4
    store = RawNGramStore(str(out), manifest, dim=4)
    try:
        reads = 0
        read_one = store._read_one

        def counted(row):
            nonlocal reads
            reads += 1
            return read_one(row)

        store._read_one = counted
        got = store.lookup(torch.tensor([[4, 0, 2]]))
        again = store.lookup(torch.tensor([[4, 0, 2]]))
    finally:
        store.close()
    expected = torch.stack((rows[1][1], rows[0][0], rows[0][2])).view(1, 3, 4)
    torch.testing.assert_close(got, expected)
    torch.testing.assert_close(again, expected)
    assert reads == 3


@pytest.mark.parametrize("lookup_count", [3, 40])
@pytest.mark.parametrize("split_mtp", [False, True])
def test_nvidia_scaled_fp8_table_and_combined_sidecar(tmp_path, lookup_count, split_mtp):
    import safetensors
    from sparklab.models.qwen4_exp.ple import SafetensorNGramStore

    source, out = tmp_path / "source", tmp_path / "out"
    source.mkdir()
    out.mkdir()
    prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    values = torch.arange(12, dtype=torch.float32).view(3, 4).to(torch.float8_e4m3fn)
    draft_key = "mtp.layers.0.mlp.experts.0.gate_proj.weight_scale_inv"
    tensors = {
        prefix + ".shard_0.weight": values,
        prefix + ".weight_scale": torch.tensor([0.125], dtype=torch.bfloat16),
        draft_key: torch.ones(1, 1, dtype=torch.bfloat16),
        "mtp.fc_hidden.weight": torch.arange(4, dtype=torch.bfloat16).view(2, 2),
    }
    filename = "model-fp8-mtp-ple.safetensors"
    weight_map = {key: filename for key in tensors}
    combined = dict(tensors)
    if split_mtp:
        dense_key = "mtp.fc_hidden.weight"
        save_file({dense_key: combined.pop(dense_key)}, source / "dense.safetensors")
        weight_map[dense_key] = "dense.safetensors"
    save_file(combined, source / filename)
    (source / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": weight_map,
    }))
    args = SimpleNamespace(split_ngram_parts=1, ple_embed_dim=64, ngram_size=3, heads_per_ngram=8)
    artifacts = copy_external_artifacts(str(source), str(out), SimpleNamespace(qwen4_exp_args=args))
    manifest = json.loads((out / "qwen4_ngram.json").read_text())
    assert manifest["weight_scale"] == 0.125
    assert (out / "qwen4_ngram.bin").read_bytes() == values.view(torch.uint8).numpy().tobytes()
    assert artifacts[1]["format"] == "safetensors-fp8"
    with safetensors.safe_open(out / artifacts[1]["file"], framework="pt") as handle:
        assert set(handle.keys()) == {key for key in tensors if key.startswith("mtp.")}
        for key in handle.keys():
            torch.testing.assert_close(handle.get_tensor(key), tensors[key], rtol=0, atol=0)
    ids = torch.arange(lookup_count) % 3
    expected = (values.float() * 0.125).to(torch.bfloat16).index_select(0, ids)
    for store in (RawNGramStore(str(out), manifest, 4), SafetensorNGramStore(str(source), 1, 4)):
        try:
            torch.testing.assert_close(store.lookup(ids), expected, rtol=0, atol=0)
            torch.testing.assert_close(store.lookup_async(ids).result(), expected, rtol=0, atol=0)
        finally:
            store.close()


def test_external_ngram_artifact_can_stream_bf16_as_fp8(tmp_path):
    source, out = tmp_path / "source", tmp_path / "out"
    source.mkdir()
    out.mkdir()
    values = torch.tensor([
        [-3.25, -0.2, 0.0, 1.75],
        [2.5, 4.25, 17.0, 31.0],
    ], dtype=torch.bfloat16)
    name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
    save_file({name: values}, source / "model.safetensors")
    (source / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {name: "model.safetensors"}}), encoding="utf-8"
    )
    args = SimpleNamespace(
        split_ngram_parts=1, ple_embed_dim=64, ngram_size=3, heads_per_ngram=8
    )

    artifacts = copy_external_artifacts(
        str(source), str(out), SimpleNamespace(qwen4_exp_args=args),
        ngram_dtype="float8_e4m3fn",
    )

    manifest = json.loads((out / "qwen4_ngram.json").read_text(encoding="utf-8"))
    assert artifacts[0]["dtype"] == "float8_e4m3fn"
    assert manifest["nbytes"] == values.numel()
    store = RawNGramStore(str(out), manifest, dim=4)
    try:
        got = store.lookup(torch.tensor([0, 1]))
    finally:
        store.close()
    expected = values.to(torch.float8_e4m3fn).to(torch.bfloat16)
    torch.testing.assert_close(got, expected, rtol=0, atol=0)


def test_requantize_existing_raw_ngram_artifact(tmp_path):
    source, out = tmp_path / "source", tmp_path / "out"
    source.mkdir()
    values = torch.arange(24, dtype=torch.bfloat16).view(6, 4)
    (source / "qwen4_ngram.bin").write_bytes(values.view(torch.uint8).numpy().tobytes())
    (source / "qwen4_ngram.json").write_text(json.dumps({
        "schema_version": "1.0", "file": "qwen4_ngram.bin",
        "dtype": "bfloat16", "rows": 6, "dim": 4,
        "nbytes": values.numel() * 2, "parts": 1,
    }), encoding="utf-8")

    manifest = requantize_raw_ngram_artifact(
        str(source), str(out), chunk_rows=2
    )

    assert manifest["source_dtype"] == "bfloat16"
    assert manifest["dtype"] == "float8_e4m3fn"
    assert manifest["nbytes"] == values.numel()
    store = RawNGramStore(str(out), manifest, dim=4)
    try:
        got = store.lookup(torch.arange(6))
    finally:
        store.close()
    torch.testing.assert_close(
        got, values.to(torch.float8_e4m3fn).to(torch.bfloat16), rtol=0, atol=0
    )


def test_external_artifacts_copy_optional_mtp_sidecar(tmp_path):
    source, out = tmp_path / "source", tmp_path / "out"
    source.mkdir()
    out.mkdir()
    name = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
    save_file({name: torch.ones(2, 4, dtype=torch.bfloat16)}, source / "model.safetensors")
    (source / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {name: "model.safetensors"}}), encoding="utf-8"
    )
    sidecar = source / "nvfp4_experts_mtp.safetensors"
    save_file({"mtp.fc_hidden.weight": torch.ones(2, 2)}, sidecar)
    args = SimpleNamespace(
        split_ngram_parts=1, ple_embed_dim=64, ngram_size=3, heads_per_ngram=8
    )

    artifacts = copy_external_artifacts(
        str(source), str(out), SimpleNamespace(qwen4_exp_args=args)
    )

    assert artifacts[1] == {
        "kind": "qwen4_mtp",
        "file": "nvfp4_experts_mtp.safetensors",
        "nbytes": sidecar.stat().st_size,
        "format": "safetensors-nvfp4",
    }
    assert (out / "nvfp4_experts_mtp.safetensors").read_bytes() == sidecar.read_bytes()


def test_external_ngram_artifact_preserves_official_fp8_payload(tmp_path):
    source, out = tmp_path / "source", tmp_path / "out"
    source.mkdir()
    out.mkdir()
    rows = [
        torch.arange(12, dtype=torch.bfloat16).view(3, 4).to(torch.float8_e4m3fn),
        (16 + torch.arange(8, dtype=torch.bfloat16)).view(2, 4).to(torch.float8_e4m3fn),
    ]
    weight_map = {}
    source_payloads = []
    for index, tensor in enumerate(rows):
        name = f"model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_{index}.weight"
        filename = f"model-{index}.safetensors"
        path = source / filename
        save_file({name: tensor}, path)
        weight_map[name] = filename
        data = path.read_bytes()
        header_size = struct.unpack("<Q", data[:8])[0]
        meta = json.loads(data[8:8 + header_size])[name]
        begin, end = meta["data_offsets"]
        source_payloads.append(data[8 + header_size + begin:8 + header_size + end])
    (source / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8"
    )
    args = SimpleNamespace(
        split_ngram_parts=2, ple_embed_dim=64, ngram_size=3, heads_per_ngram=8
    )

    copy_external_artifacts(str(source), str(out), SimpleNamespace(qwen4_exp_args=args))
    manifest = json.loads((out / "qwen4_ngram.json").read_text(encoding="utf-8"))
    assert manifest["dtype"] == "float8_e4m3fn"
    assert manifest["nbytes"] == 20
    assert (out / "qwen4_ngram.bin").read_bytes() == b"".join(source_payloads)
    store = RawNGramStore(str(out), manifest, dim=4)
    try:
        got = store.lookup(torch.tensor([[4, 0, 2]]))
    finally:
        store.close()
    expected = torch.stack((rows[1][1], rows[0][0], rows[0][2])).to(torch.bfloat16)
    torch.testing.assert_close(got, expected.view(1, 3, 4), rtol=0, atol=0)


def test_official_per_expert_fp8_tensors_do_not_enter_dense_loader(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "sparklab.models.qwen4_exp.weight.get_tp_info",
        lambda: SimpleNamespace(size=1),
    )
    expert = "model.language_model.layers.0.mlp.experts.0.gate_proj"
    tensors = {
        "model.language_model.norm.weight": torch.ones(4, dtype=torch.bfloat16),
        expert + ".weight": torch.ones(4, 4, dtype=torch.float8_e4m3fn),
        expert + ".weight_scale_inv": torch.ones(1, 1, dtype=torch.bfloat16),
    }
    filename = "model.safetensors"
    save_file(tensors, tmp_path / filename)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {name: filename for name in tensors}}), encoding="utf-8"
    )
    got = list(iter_weights(
        str(tmp_path), torch.device("cpu"),
        include_moe_experts=False, include_non_moe=True,
    ))
    assert [name for name, _ in got] == ["model.norm.weight"]


def test_modelopt_nvfp4_expert_tensors_do_not_enter_dense_loader(tmp_path, monkeypatch):
    monkeypatch.setattr(
        "sparklab.models.qwen4_exp.weight.get_tp_info",
        lambda: SimpleNamespace(size=1),
    )
    expert = "model.language_model.layers.0.mlp.experts.0.gate_proj"
    tensors = {
        "model.language_model.norm.weight": torch.ones(4, dtype=torch.bfloat16),
        expert + ".weight": torch.ones(4, 2, dtype=torch.uint8),
        expert + ".weight_scale": torch.ones(4, 1, dtype=torch.float8_e4m3fn),
        expert + ".weight_scale_2": torch.ones(1, dtype=torch.float32),
        expert + ".input_scale": torch.ones(1, dtype=torch.float32),
    }
    filename = "model.safetensors"
    save_file(tensors, tmp_path / filename)
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {name: filename for name in tensors}}), encoding="utf-8"
    )

    got = list(iter_weights(
        str(tmp_path), torch.device("cpu"),
        include_moe_experts=False, include_non_moe=True,
    ))

    assert [name for name, _ in got] == ["model.norm.weight"]


def test_inferact_nvfp4_source_spec_matches_served_experts_only():
    from sparklab.models.qwen4_exp.weight import _NVFP4_SOURCE_SPEC

    name = (
        "model.language_model.layers.47.mlp.experts.511.down_proj.weight_scale_2"
    )
    match = _NVFP4_SOURCE_SPEC.key_pattern.match(name)
    assert match is not None
    assert match.groupdict() == {
        "layer": "47",
        "expert": "511",
        "proj": "down_proj",
        "kind": "weight_scale_2",
    }
    assert _NVFP4_SOURCE_SPEC.layer_to_bank(47, object()) == 47
    assert _NVFP4_SOURCE_SPEC.key_pattern.match(
        "mtp.layers.0.mlp.experts.0.down_proj.weight"
    ) is None


def test_expert_reader_pairs_layers_regardless_of_index_order(tmp_path):
    weight_map = {}
    expected = []
    # Deliberately publish layer 1 before layer 0 and down before gate-up.  The
    # streaming reader must still produce complete layer pairs in numeric order.
    for layer in (1, 0):
        for role in ("down_proj", "gate_up_proj"):
            raw = (
                f"model.language_model.layers.{layer}.mlp.experts.{role}"
            )
            filename = f"layer-{layer}-{role}.safetensors"
            tensor = torch.full((2, 3, 4), 10 * layer + (role == "down_proj"),
                                dtype=torch.bfloat16)
            save_file({raw: tensor}, tmp_path / filename)
            weight_map[raw] = filename
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map}), encoding="utf-8"
    )

    got = list(_iter_experts_layer_order(str(tmp_path), torch.device("cpu")))
    assert [name for name, _ in got] == [
        "model.layers.0.mlp.experts.gate_up_proj",
        "model.layers.0.mlp.experts.down_proj",
        "model.layers.1.mlp.experts.gate_up_proj",
        "model.layers.1.mlp.experts.down_proj",
    ]
    assert [tensor.flatten()[0].item() for _, tensor in got] == [0, 1, 10, 11]


def test_ple_reconstructs_overlap_decode_token_from_current_batch():
    args = SimpleNamespace(
        ngram_size=3,
        heads_per_ngram=2,
        ple_embed_dim=16,
        ngram_vocab_size_base=101,
        ngram_vocab_divisor=8,
        seed=1234,
        eos_token_id=99,
    )
    embedding = DiskNGramEmbedding(args, vocab_size=128, layer_index=0)
    full = torch.tensor([5, 6, 7], dtype=torch.int32)
    expected = embedding.ids_for_request(full, 2, 3)
    # The host Req still ends at cached_len while Batch.input_ids already holds
    # the sampled token for the overlapping decode that is about to run.
    got = embedding.ids_for_request(full[:2], 2, 3, full[2:])
    torch.testing.assert_close(got, expected)


def test_ple_span_hash_matches_full_history_reference_across_eos_boundaries():
    args = SimpleNamespace(
        ngram_size=3,
        heads_per_ngram=2,
        ple_embed_dim=16,
        ngram_vocab_size_base=101,
        ngram_vocab_divisor=8,
        seed=1234,
        eos_token_id=99,
    )
    embedding = DiskNGramEmbedding(args, vocab_size=128, layer_index=0)
    ids = torch.tensor([5, 6, 99, 7, 8, 9, 10, 99, 11, 12], dtype=torch.int32)
    for start, end in ((0, 10), (1, 4), (3, 9), (9, 10)):
        shifted_full = [
            embedding._shift(ids, n).long() for n in range(args.ngram_size)
        ]
        blocks = []
        for ngram in range(2, args.ngram_size + 1):
            h0 = (ngram - 2) * args.heads_per_ngram
            h1 = h0 + args.heads_per_ngram
            mixed = shifted_full[0] * embedding._multipliers[0]
            for position in range(1, ngram):
                mixed = torch.bitwise_xor(
                    mixed, shifted_full[position] * embedding._multipliers[position]
                )
            sizes = embedding._head_vocab_sizes[h0:h1]
            offsets = embedding._head_offsets[h0:h1]
            blocks.append(torch.remainder(mixed[:, None], sizes) + offsets)
        expected = torch.cat(blocks, -1)[start:end]
        torch.testing.assert_close(
            embedding.ids_for_request(ids, start, end), expected
        )


def test_ple_stages_disk_row_into_stable_graph_input():
    ple = Qwen4PLE.__new__(Qwen4PLE)
    rows = torch.arange(8, dtype=torch.bfloat16).view(1, 8)
    ple.embedding = SimpleNamespace(forward=lambda _batch: rows)
    ple.key_proj = SimpleNamespace(weight=torch.empty(4, 8, dtype=torch.bfloat16))
    ple._capture_embed = None

    ple.prepare_cuda_graph_inputs(SimpleNamespace())
    pointer = ple._capture_embed.data_ptr()
    assert ple._capture_embed.shape == (4, 8)
    torch.testing.assert_close(ple._capture_embed[:1], rows)

    replacement = rows + 1
    ple.embedding = SimpleNamespace(forward=lambda _batch: replacement)
    ple.prepare_cuda_graph_inputs(SimpleNamespace())
    assert ple._capture_embed.data_ptr() == pointer
    torch.testing.assert_close(ple._capture_embed[:1], replacement)


def test_ple_consumes_prelaunched_lookup_without_sync_fallback():
    ple = Qwen4PLE.__new__(Qwen4PLE)
    rows = torch.arange(8, dtype=torch.bfloat16).view(1, 8)
    calls = []

    class Embedding:
        def begin(self, batch):
            from concurrent.futures import Future
            calls.append(("begin", batch))
            future = Future()
            future.set_result(rows.view(1, 2, 4))
            return future

        def finish(self, future):
            calls.append(("finish", future))
            return future.result().flatten(-2)

        def forward(self, _batch):
            raise AssertionError("synchronous fallback must not run")

    ple.embedding = Embedding()
    ple.key_proj = SimpleNamespace(weight=torch.empty(4, 8, dtype=torch.bfloat16))
    ple._capture_embed = None
    ple._capture_host = None
    ple._pending_embed = None
    batch = SimpleNamespace()

    ple.begin_external_input(batch)
    assert [kind for kind, _ in calls] == ["begin"]
    ple.prepare_cuda_graph_inputs(batch)

    assert [kind for kind, _ in calls] == ["begin", "finish"]
    torch.testing.assert_close(ple._capture_embed[:1], rows)


@pytest.mark.parametrize("num_rows", [3, 5])
def test_ple_stages_smaller_batch_into_stable_graph_input_prefix(num_rows):
    ple = Qwen4PLE.__new__(Qwen4PLE)
    rows = torch.arange(num_rows * 8, dtype=torch.bfloat16).view(num_rows, 8)
    ple.embedding = SimpleNamespace(forward=lambda _batch: rows)
    ple.key_proj = SimpleNamespace(weight=torch.empty(4, 8, dtype=torch.bfloat16))
    ple._capture_embed = None

    ple.prepare_cuda_graph_inputs(SimpleNamespace())
    pointer = ple._capture_embed.data_ptr()
    replacement = rows[:2] + 1
    ple.embedding = SimpleNamespace(forward=lambda _batch: replacement)
    ple.prepare_cuda_graph_inputs(SimpleNamespace())

    assert ple._capture_embed.data_ptr() == pointer
    torch.testing.assert_close(ple._capture_embed[:2], replacement)


def test_ple_large_prefill_does_not_replace_graph_buffer():
    ple = Qwen4PLE.__new__(Qwen4PLE)
    ple.key_proj = SimpleNamespace(weight=torch.empty(4, 8, dtype=torch.bfloat16))
    ple._capture_embed = torch.zeros(4, 8, dtype=torch.bfloat16)
    graph_pointer = ple._capture_embed.data_ptr()
    rows = torch.arange(48, dtype=torch.bfloat16).view(6, 8)

    got = ple._copy_to_stable_device(rows)

    assert ple._capture_embed.data_ptr() == graph_pointer
    assert got.data_ptr() != graph_pointer
    torch.testing.assert_close(got, rows)


def test_ple_verification_updates_dynamic_state_slot(monkeypatch):
    width, state_len = 2, 2
    states = torch.arange(3 * width * state_len, dtype=torch.float32).view(
        3, width, state_len
    )
    original = states.clone()
    pool = SimpleNamespace(
        ensure_aux_state=lambda *_args, **_kwargs: states,
    )
    monkeypatch.setattr(
        "sparklab.models.qwen4_exp.ple.get_global_ctx",
        lambda: SimpleNamespace(linear_state_pool=pool),
    )
    ple = Qwen4PLE.__new__(Qwen4PLE)
    ple.layer_id = 0
    ple.width = width
    ple.state_len = state_len
    ple.dilation = 1
    ple.conv1d = SimpleNamespace(weight=torch.ones(width, 1, 3))
    x = torch.tensor([[20.0, 30.0], [21.0, 31.0], [22.0, 32.0]])
    batch = SimpleNamespace(
        is_verify=True,
        padded_reqs=[SimpleNamespace()],
        fla_metadata=SimpleNamespace(cache_indices=torch.tensor([1], dtype=torch.int32)),
    )

    out = ple._conv(x, batch)

    history = torch.cat((original[1], x.T), -1)
    expected = torch.nn.functional.silu(
        torch.nn.functional.conv1d(
            history.unsqueeze(0), ple.conv1d.weight, groups=width
        ).squeeze(0).T
    )
    torch.testing.assert_close(out, expected)
    torch.testing.assert_close(states[1], history[:, -state_len:])
    torch.testing.assert_close(states[0], original[0])
    torch.testing.assert_close(states[2], original[2])


@pytest.mark.parametrize("num_inputs,accepted_inputs", [(n, a) for n in (4, 5) for a in range(1, n + 1)])
@pytest.mark.parametrize("state_len", [2, 9])
def test_ple_verify_prefix_commits_only_accepted_history(monkeypatch, num_inputs, accepted_inputs, state_len):
    from sparklab.runtime.kvcache.linear_state_pool import LinearStatePool

    config = parse_config(_config())
    pool = LinearStatePool(config.linear_attention_group(), 3, torch.float32,
                           torch.device("cpu"), tp_size=1)
    pool.enable_verify_transactions(num_inputs)
    states = pool.ensure_aux_state("qwen4_ple_0_conv", (2, state_len), torch.float32)
    states[1].copy_(torch.arange(2 * state_len).view(2, state_len))
    pool.copy_from(1, 2)
    before = states[1].clone()
    monkeypatch.setattr("sparklab.models.qwen4_exp.ple.get_global_ctx",
                        lambda: SimpleNamespace(linear_state_pool=pool))
    ple = Qwen4PLE.__new__(Qwen4PLE)
    ple.layer_id, ple.width, ple.state_len, ple.dilation = 0, 2, state_len, 1
    ple.conv1d = SimpleNamespace(weight=torch.ones(2, 1, state_len + 1))
    x = torch.arange(num_inputs * 2, dtype=torch.float32).view(num_inputs, 2) + 20
    batch = SimpleNamespace(is_verify=True, cache_verify_states=True,
        padded_reqs=[SimpleNamespace()],
        fla_metadata=SimpleNamespace(cache_indices=torch.tensor([1], dtype=torch.int32)))
    ple._conv(x, batch)
    pool.verify_recurrent_states.zero_()
    pool.verify_conv_inputs.zero_()
    pool.commit_verify_prefix(2, 1, accepted_inputs)
    expected = torch.cat((before, x[:accepted_inputs].T), -1)[:, -state_len:]
    torch.testing.assert_close(states[1], expected, rtol=0, atol=0)
    torch.testing.assert_close(states[2], before, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("num_inputs,accepted_inputs", [(n, a) for n in (4, 5) for a in range(1, n + 1)])
@pytest.mark.parametrize("light_snapshot", [False, True])
def test_qwen4_gdn_verify_prefix_matches_replay(monkeypatch, num_inputs, accepted_inputs, light_snapshot):
    from sparklab.models.qwen3_5_moe import gdn as module
    from sparklab.runtime.kvcache.linear_state_pool import LinearStatePool
    from sparklab.runtime.distributed import info

    monkeypatch.setattr(info, "_TP_INFO", info.DistributedInfo(0, 1))

    torch.manual_seed(97)
    config = parse_config(_config())
    from dataclasses import replace
    group = replace(config.linear_attention_group(), layer_ids=(0,))
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        block = module.Qwen3_5GatedDeltaNet(config.hidden_size, group.num_key_heads,
            group.num_value_heads, group.key_head_dim, group.value_head_dim,
            group.conv_kernel_dim, config.rms_norm_eps, 0)
    finally:
        torch.set_default_dtype(previous)
    block.load_state_dict({name: torch.randn_like(value, device="cuda") * 0.05
                          for name, value in block.state_dict().items()})
    pool = LinearStatePool(group, 3, torch.bfloat16, torch.device("cuda"), tp_size=1)
    pool.enable_verify_transactions(num_inputs)
    pool.conv_states.normal_(std=0.1)
    pool.recurrent_states.normal_(std=0.1)
    pool.copy_from(1, 2)
    context = SimpleNamespace(linear_state_pool=pool)
    monkeypatch.setattr(module, "get_global_ctx", lambda: context)
    hidden = torch.randn(num_inputs + 1, config.hidden_size, device="cuda", dtype=torch.bfloat16)

    def run(x, capture=False):
        context.batch = SimpleNamespace(is_verify=capture, is_speculative_replay=not capture,
            cache_verify_states=capture, uses_prefill_kernels=True,
            fla_metadata=SimpleNamespace(track_dst=None, fresh_state_indices=None,
                cache_indices=torch.tensor([1], device="cuda", dtype=torch.int32),
                cu_seqlens=torch.tensor([0, len(x)], device="cuda", dtype=torch.int32),
                has_initial_state=torch.tensor([True], device="cuda")))
        return block.forward(x)

    expected_output = run(hidden[:accepted_inputs])
    expected_conv = pool.conv_states[:, 1].clone()
    expected_rec = pool.recurrent_states[:, 1].clone()
    expected_next = run(hidden[num_inputs:])
    pool.copy_from(2, 1)
    if light_snapshot:
        pool.snapshot_verify_inputs(1, 2)
        pool.recurrent_states[:, 2].fill_(float("nan"))
    original_recurrent = pool.recurrent_states[:, 1].clone()
    actual = run(hidden[:num_inputs], True)
    assert torch.equal(pool.recurrent_states[:, 1], original_recurrent)
    pool.commit_verify_prefix(2, 1, accepted_inputs)
    torch.testing.assert_close(pool.conv_states[:, 1], expected_conv)
    torch.testing.assert_close(pool.recurrent_states[:, 1], expected_rec, atol=1e-5, rtol=1e-4)
    torch.testing.assert_close(actual[:accepted_inputs], expected_output)
    torch.testing.assert_close(run(hidden[num_inputs:]), expected_next)


def test_ple_prefill_checkpoint_includes_convolution_history(monkeypatch):
    """A hybrid prefix restore needs PLE state from the same boundary as GDN."""
    width, state_len, length = 2, 2, 65
    states = torch.zeros(3, width, state_len)
    states[0] = torch.tensor([[100.0, 101.0], [200.0, 201.0]])
    pool = SimpleNamespace(ensure_aux_state=lambda *_args, **_kwargs: states)
    monkeypatch.setattr(
        "sparklab.models.qwen4_exp.ple.get_global_ctx",
        lambda: SimpleNamespace(linear_state_pool=pool),
    )
    ple = Qwen4PLE.__new__(Qwen4PLE)
    ple.layer_id = 0
    ple.width = width
    ple.state_len = state_len
    ple.dilation = 1
    ple.conv1d = SimpleNamespace(weight=torch.ones(width, 1, 3))
    req = SimpleNamespace(
        extend_len=length,
        linear_slot_idx=0,
        table_idx=0,
        mamba_ping_pong=(1, 2),
    )
    batch = SimpleNamespace(
        padded_reqs=[req],
        uses_prefill_kernels=True,
        fla_metadata=SimpleNamespace(track_dst=torch.tensor([1])),
    )
    current = torch.arange(length * width, dtype=torch.float32).view(length, width)

    ple._conv(current, batch)

    history = torch.cat((
        torch.tensor([[100.0, 101.0], [200.0, 201.0]]),
        current.T,
    ), -1)
    torch.testing.assert_close(states[1], history[:, 64:66])
    torch.testing.assert_close(states[0], history[:, -state_len:])


def test_qsa_selects_complete_blocks_and_always_keeps_tail():
    backend = QSAAttnBackend.__new__(QSAAttnBackend)
    backend.args = SimpleNamespace(
        index_compress_ratio=4, index_block_topk=2, index_head_dim=4
    )
    backend.config = SimpleNamespace(rms_norm_eps=1e-6)

    raw = torch.arange(14 * 4, dtype=torch.float32).view(14, 4) / 10
    index_q = torch.tensor([[1.0, -0.5, 0.25, 0.1], [-0.2, 0.4, 0.8, -0.1]])
    physical = torch.arange(14, dtype=torch.int32) * 3 + 7

    pooled = raw[:12].view(3, 4, 4).mean(1)
    pooled = pooled * torch.rsqrt(pooled.square().mean(-1, keepdim=True) + 1e-6)
    got = backend._selected_rows(index_q, pooled, physical, 14)
    score = torch.relu(index_q @ pooled.T).sum(0) / 2
    blocks = torch.topk(score, 2, sorted=False).indices
    logical = torch.cat((
        (blocks[:, None] * 4 + torch.arange(4)).flatten(),
        torch.tensor([12, 13]),
    )).sort().values
    torch.testing.assert_close(got, physical.index_select(0, logical))
    # The incomplete suffix bypasses top-k selection by definition.
    torch.testing.assert_close(got[-2:], physical[-2:])


def test_qsa_dense_budget_fast_path_does_not_need_index_keys():
    backend = QSAAttnBackend.__new__(QSAAttnBackend)
    backend.args = SimpleNamespace(index_compress_ratio=4, index_block_topk=512)
    physical = torch.arange(2051, dtype=torch.int32) * 2 + 1
    got = backend._selected_rows(torch.empty(4, 128), None, physical, 2051)
    torch.testing.assert_close(got, physical)


def test_qsa_materializes_each_completed_index_group_once(monkeypatch):
    physical = torch.tensor([9, 3, 12, 1, 8, 5, 14, 2], dtype=torch.int32)
    monkeypatch.setattr(
        "sparklab.attention.qsa.get_global_ctx",
        lambda: SimpleNamespace(page_table=physical.view(1, -1)),
    )
    backend = QSAAttnBackend.__new__(QSAAttnBackend)
    backend.args = SimpleNamespace(index_compress_ratio=4)
    backend.config = SimpleNamespace(rms_norm_eps=1e-6)
    backend.device = torch.device("cpu")
    raw = torch.arange(15 * 4, dtype=torch.float32).view(15, 4) / 10

    class FakeKVCache:
        @staticmethod
        def index_k_cache(_slot):
            return raw

    class IdentityRotary:
        @staticmethod
        def forward(positions, query, key):
            assert positions.tolist() == [0, 4]
            return query, key

    backend.kvcache = FakeKVCache()
    expected = raw.index_select(0, physical.long()).view(2, 4, 4).mean(1)
    expected = expected * torch.rsqrt(
        expected.square().mean(-1, keepdim=True) + 1e-6
    )
    untouched = raw.clone()
    backend._pool_completed_keys(
        0,
        [SimpleNamespace(cached_len=2, extend_len=6, device_len=8, table_idx=0)],
        torch.zeros(4),
        IdentityRotary(),
    )
    torch.testing.assert_close(raw[physical[[3, 7]].long()], expected)
    mask = torch.ones(raw.size(0), dtype=torch.bool)
    mask[physical[[3, 7]].long()] = False
    torch.testing.assert_close(raw[mask], untouched[mask])


def test_qsa_dense_metadata_is_built_once_and_supports_missing_index_query(monkeypatch):
    page_table = torch.tensor([[5, 6, 7, 8], [11, 12, 13, 14]], dtype=torch.int32)
    monkeypatch.setattr(
        "sparklab.attention.qsa.get_global_ctx",
        lambda: SimpleNamespace(page_table=page_table),
    )
    backend = QSAAttnBackend.__new__(QSAAttnBackend)
    backend.args = SimpleNamespace(index_compress_ratio=4, index_block_topk=512)
    backend.device = torch.device("cpu")
    backend._idx_slot = {3: 0}
    backend.config = SimpleNamespace(num_kv_heads=1, head_dim=2)
    backend.sm_scale = 0.5

    class FakeKVCache:
        def __init__(self):
            self.k = torch.zeros(16, 1, 2)
            self.v = torch.zeros_like(self.k)

        def store_kv(self, *args):
            pass

        def store_index_k(self, *args):
            pass

        def k_cache(self, _layer_id):
            return self.k

        def v_cache(self, _layer_id):
            return self.v

    backend.kvcache = FakeKVCache()
    reqs = [
        SimpleNamespace(extend_len=2, cached_len=1, device_len=3, table_idx=0),
        SimpleNamespace(extend_len=1, cached_len=0, device_len=1, table_idx=1),
    ]
    batch = SimpleNamespace(reqs=reqs, out_loc=torch.tensor([6, 7, 11]))
    backend.prepare_metadata(batch)
    md = batch.attn_metadata
    assert not backend.needs_index_query(batch)
    assert md.q_to_req.tolist() == [0, 1, 2]
    assert md.dense_indptr.tolist() == [0, 2, 5, 6]
    assert md.dense_indices.tolist() == [5, 6, 5, 6, 7, 11]
    assert md.dense_q_positions.tolist() == [1, 2, 0]

    captured = {}

    def fake_paged_attention(**kwargs):
        captured.update(kwargs)
        return torch.full((3, 1, 2), 9.0)

    monkeypatch.setattr(
        "sparklab.kernels.triton.attention.paged_attention", fake_paged_attention
    )
    result = backend.qsa_forward(
        q=torch.zeros(3, 1, 2),
        k=torch.zeros(3, 2),
        v=torch.zeros(3, 2),
        index_q=None,
        raw_index_k=torch.zeros(3, 2),
        k_norm_weight=torch.zeros(2),
        rotary=None,
        layer_id=3,
        batch=batch,
    )
    assert result.unique().item() == 9
    assert captured["indices"].data_ptr() == md.dense_indices.data_ptr()
    assert captured["q_to_req"].tolist() == [0, 1, 2]


def test_qsa_cuda_graph_domain_supports_dense_batches():
    backend = QSAAttnBackend.__new__(QSAAttnBackend)
    backend.args = SimpleNamespace(index_compress_ratio=4, index_block_topk=512)
    dense = SimpleNamespace(cached_len=2050, extend_len=1)
    sparse = SimpleNamespace(cached_len=2051, extend_len=1)

    assert backend.supports_cuda_graph(
        SimpleNamespace(is_decode=True, size=1, reqs=[dense])
    )
    assert not backend.supports_cuda_graph(
        SimpleNamespace(is_decode=True, size=1, reqs=[sparse])
    )
    assert backend.supports_cuda_graph(
        SimpleNamespace(is_decode=True, size=2, reqs=[dense, dense])
    )


def test_qsa_capture_stages_dense_rows_into_fixed_buffers():
    backend = QSAAttnBackend.__new__(QSAAttnBackend)
    backend.capture = QSACaptureData.create(7, torch.device("cpu"))
    source = QSAMetadata(
        qo_indptr=(0, 1),
        last_indices=torch.tensor([0], dtype=torch.int32),
        q_to_req=torch.tensor([0], dtype=torch.int32),
        dense_indptr=torch.tensor([0, 4], dtype=torch.int32),
        dense_indices=torch.tensor([9, 3, 12, 1], dtype=torch.int32),
        dense_q_positions=torch.tensor([3], dtype=torch.int64),
    )
    batch = SimpleNamespace(padded_size=1, attn_metadata=source)

    backend._point_to_capture(batch)

    md = batch.attn_metadata
    assert md.capture_decode
    assert md.dense_indices.data_ptr() == backend.capture.dense_indices.data_ptr()
    assert md.dense_indices.tolist() == [9, 3, 12, 1, 0, 0, 0]
    assert md.dense_indptr.tolist() == [0, 4]
    assert md.dense_q_positions.tolist() == [3]


def test_qsa_capture_stages_multiple_request_segments():
    backend = QSAAttnBackend.__new__(QSAAttnBackend)
    backend.capture = QSACaptureData.create(7, torch.device("cpu"), max_bs=2)
    source = QSAMetadata(
        qo_indptr=(0, 1, 2),
        last_indices=torch.tensor([0, 1], dtype=torch.int32),
        q_to_req=torch.tensor([0, 1], dtype=torch.int32),
        dense_indptr=torch.tensor([0, 4, 7], dtype=torch.int32),
        dense_indices=torch.tensor([9, 3, 12, 1, 8, 6, 2], dtype=torch.int32),
        dense_q_positions=torch.tensor([3, 2], dtype=torch.int64),
    )
    batch = SimpleNamespace(padded_size=2, attn_metadata=source)

    backend._point_to_capture(batch)

    md = batch.attn_metadata
    assert md.capture_decode
    assert md.qo_indptr == (0, 1, 2)
    assert md.q_to_req.tolist() == [0, 1]
    assert md.dense_indptr.tolist() == [0, 4, 7]
    assert md.dense_indices[:7].tolist() == [9, 3, 12, 1, 8, 6, 2]
    assert md.dense_q_positions.tolist() == [3, 2]


def test_qsa_capture_stages_multiple_queries_for_one_request():
    backend = QSAAttnBackend.__new__(QSAAttnBackend)
    backend.capture = QSACaptureData.create(
        7, torch.device("cpu"), max_queries_per_req=4
    )
    source = QSAMetadata(
        qo_indptr=(0, 3),
        last_indices=torch.tensor([2], dtype=torch.int32),
        q_to_req=torch.tensor([0, 1, 2], dtype=torch.int32),
        dense_indptr=torch.tensor([0, 4, 9, 15], dtype=torch.int32),
        dense_indices=torch.arange(15, dtype=torch.int32),
        dense_q_positions=torch.tensor([3, 4, 5], dtype=torch.int64),
    )
    batch = SimpleNamespace(padded_size=1, attn_metadata=source)

    backend._point_to_capture(batch)

    md = batch.attn_metadata
    assert md.capture_decode
    assert md.qo_indptr == (0, 1, 2, 3)
    assert md.last_indices.tolist() == [2]
    assert md.q_to_req.tolist() == [0, 1, 2]
    assert md.dense_indptr.tolist() == [0, 4, 9, 15]
    assert md.dense_q_positions.tolist() == [3, 4, 5]


def test_qsa_capture_pool_update_matches_completed_group():
    backend = QSAAttnBackend.__new__(QSAAttnBackend)
    backend.args = SimpleNamespace(index_compress_ratio=4)
    backend.config = SimpleNamespace(rms_norm_eps=1e-6)
    backend.device = torch.device("cpu")
    raw = torch.arange(15 * 4, dtype=torch.float32).view(15, 4) / 10

    class FakeKVCache:
        @staticmethod
        def index_k_cache(_slot):
            return raw

    class IdentityRotary:
        @staticmethod
        def forward(positions, query, key):
            assert positions.tolist() == [0]
            return query, key

    backend.kvcache = FakeKVCache()
    physical = torch.tensor([9, 3, 12, 1], dtype=torch.int32)
    md = QSAMetadata(
        qo_indptr=(0, 1),
        last_indices=torch.tensor([0], dtype=torch.int32),
        q_to_req=torch.tensor([0], dtype=torch.int32),
        dense_indptr=torch.tensor([0, 4], dtype=torch.int32),
        dense_indices=physical,
        dense_q_positions=torch.tensor([3], dtype=torch.int64),
        capture_decode=True,
    )
    expected = raw.index_select(0, physical.long()).mean(0, keepdim=True)
    expected = expected * torch.rsqrt(
        expected.square().mean(-1, keepdim=True) + 1e-6
    )

    backend._pool_completed_keys_capture(
        0,
        raw_index_k=raw[1].clone().view(1, -1),
        out_loc=torch.tensor([1], dtype=torch.int32),
        metadata=md,
        k_norm_weight=torch.zeros(4),
        rotary=IdentityRotary(),
    )

    torch.testing.assert_close(raw[1].view(1, -1), expected)


def test_qsa_capture_pool_update_clamps_incomplete_dense_boundary():
    backend = QSAAttnBackend.__new__(QSAAttnBackend)
    backend.args = SimpleNamespace(index_compress_ratio=4)
    backend.config = SimpleNamespace(rms_norm_eps=1e-6)
    backend.device = torch.device("cpu")
    cache = torch.arange(24, dtype=torch.float32).view(6, 4)
    backend.kvcache = SimpleNamespace(index_k_cache=lambda _slot: cache)
    md = QSAMetadata(
        qo_indptr=(0, 1),
        last_indices=torch.tensor([0], dtype=torch.int32),
        q_to_req=torch.tensor([0], dtype=torch.int32),
        dense_indptr=torch.tensor([0, 3], dtype=torch.int32),
        dense_indices=torch.tensor([1, 2, 3], dtype=torch.int32),
        dense_q_positions=torch.tensor([2], dtype=torch.int64),
        capture_decode=True,
    )
    raw = torch.tensor([[91.0, 92.0, 93.0, 94.0]])

    backend._pool_completed_keys_capture(
        0,
        raw_index_k=raw,
        out_loc=torch.tensor([3], dtype=torch.int32),
        metadata=md,
        k_norm_weight=torch.zeros(4),
        rotary=SimpleNamespace(forward=lambda positions, query, key: (query, key)),
    )

    torch.testing.assert_close(cache[3].view(1, -1), raw)


def test_qsa_capture_pool_update_keeps_request_segments_isolated():
    backend = QSAAttnBackend.__new__(QSAAttnBackend)
    backend.args = SimpleNamespace(index_compress_ratio=4)
    backend.config = SimpleNamespace(rms_norm_eps=1e-6)
    backend.device = torch.device("cpu")
    cache = torch.arange(48, dtype=torch.float32).view(12, 4)
    backend.kvcache = SimpleNamespace(index_k_cache=lambda _slot: cache)
    physical = torch.tensor([1, 2, 3, 4, 7, 8, 9], dtype=torch.int32)
    md = QSAMetadata(
        qo_indptr=(0, 1, 2),
        last_indices=torch.tensor([0, 1], dtype=torch.int32),
        q_to_req=torch.tensor([0, 1], dtype=torch.int32),
        dense_indptr=torch.tensor([0, 4, 7], dtype=torch.int32),
        dense_indices=physical,
        dense_q_positions=torch.tensor([3, 2], dtype=torch.int64),
        capture_decode=True,
    )
    raw = torch.tensor([
        [91.0, 92.0, 93.0, 94.0],
        [81.0, 82.0, 83.0, 84.0],
    ])
    expected = cache.index_select(0, physical[:4].long()).mean(0, keepdim=True)
    expected = expected * torch.rsqrt(
        expected.square().mean(-1, keepdim=True) + 1e-6
    )

    backend._pool_completed_keys_capture(
        0,
        raw_index_k=raw,
        out_loc=torch.tensor([4, 9], dtype=torch.int32),
        metadata=md,
        k_norm_weight=torch.zeros(4),
        rotary=SimpleNamespace(forward=lambda positions, query, key: (query, key)),
    )

    torch.testing.assert_close(cache[4].view(1, -1), expected)
    torch.testing.assert_close(cache[9].view(1, -1), raw[1].view(1, -1))


def test_registry_has_qwen_wrapper_and_text_architectures():
    from sparklab.models.register import get_model_spec

    for architecture in ("Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLM"):
        assert get_model_spec(architecture).module == "sparklab.models.qwen4_exp"


def test_released_qwen4_moe_fp8_dispatch(monkeypatch):
    from sparklab.runtime.distributed import DistributedInfo
    from sparklab.runtime.engine.config import EngineConfig

    hf = _config(layers=40)
    hf.model_type = "qwen4_moe"
    hf.architectures = ["Qwen4MoeForConditionalGeneration"]
    hf.quantization_config = {"quant_method": "fp8", "weight_block_size": [128, 128]}
    monkeypatch.delenv("SPARKLAB_QWEN4_MAX_LAYERS", raising=False)
    monkeypatch.setattr("sparklab.runtime.engine.config.cached_load_hf_config", lambda path: hf)
    config = EngineConfig("qwen4", DistributedInfo(0, 1), torch.bfloat16).model_config
    assert config.model_type == "qwen4_moe"
    assert config.expert_quant == "fp8_block"
    assert config.qwen4_exp_args.qsa_layer_ids == tuple(range(3, 40, 4))


def test_qwen4_moe_loads_compat_tokenizer_without_checkpoint_code(tmp_path, monkeypatch):
    from sparklab.utils import hf

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))
    tokenizer = object()

    def load(path, *, subfolder, trust_remote_code):
        assert path == str(tmp_path)
        assert subfolder == "tokenizer-compat"
        assert trust_remote_code is False
        return tokenizer

    monkeypatch.setattr(hf.AutoTokenizer, "from_pretrained", load)
    assert hf.load_tokenizer(str(tmp_path)) is tokenizer


def test_qwen4_resident_experts_preserve_fp8_layout(tmp_path, monkeypatch):
    from sparklab.models.qwen3_5_moe import weight as shared
    from sparklab.models.qwen4_exp import weight
    from sparklab.utils import hf

    config = _config(layers=4)
    config.model_type = "qwen4_moe"
    config.architectures = ["Qwen4MoeForConditionalGeneration"]
    config.quantization_config = {"quant_method": "fp8", "weight_block_size": [128, 128]}
    config.text_config.hidden_size = 256
    config.text_config.num_experts = 2
    config.text_config.moe_intermediate_size = 128
    monkeypatch.setattr(hf, "cached_load_hf_config", lambda path: config)
    tp = SimpleNamespace(size=1, is_primary=lambda: False)
    for module in (weight, shared):
        monkeypatch.setattr(module, "get_tp_info", lambda: tp)
    dropped = []
    monkeypatch.setattr(shared, "drop_page_cache", dropped.append)
    index = {}
    for layer in range(4):
        filename = f"layer-{layer}.safetensors"
        tensors = {}
        for expert in range(2):
            for offset, proj in enumerate(("gate", "up", "down")):
                name = f"model.language_model.layers.{layer}.mlp.experts.{expert}.{proj}_proj"
                shape = (256, 128) if proj == "down" else (128, 256)
                value = 1 + layer + expert + offset
                tensors[name + ".weight"] = torch.full(shape, value).to(torch.float8_e4m3fn)
                tensors[name + ".weight_scale_inv"] = torch.full(
                    tuple(dim // 128 for dim in shape), value + 10, dtype=torch.bfloat16,
                )
        save_file(tensors, tmp_path / filename)
        index.update(dict.fromkeys(tensors, filename))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": index}))
    got = dict(iter_weights(str(tmp_path), torch.device("cpu"),
                            include_moe_experts=True, include_non_moe=False))
    assert len(got) == 16
    assert len(dropped) == 4
    for layer in range(4):
        pre = f"model.layers.{layer}.mlp.experts."
        assert got[pre + "gate_up_proj"].dtype == torch.float8_e4m3fn
        for e in range(2):
            v = 1 + layer + e
            assert got[pre + "gate_up_proj"][e, ::128, 0].float().tolist() == [v, v + 1]
            assert got[pre + "gate_up_scale_inv"][e, :, 0].tolist() == [v + 10, v + 11]
            assert got[pre + "down_proj"][e, 0, 0].item() == v + 2
            assert got[pre + "down_scale_inv"][e, 0, 0].item() == v + 12


def test_mtp_reads_only_draft_tensors_across_indexed_shards(tmp_path):
    from sparklab.models.qwen4_exp.mtp import _open_draft

    save_file({"mtp.a": torch.ones(2), "target": torch.zeros(1)}, tmp_path / "a.safetensors")
    save_file({"mtp.b": torch.zeros(3)}, tmp_path / "b.safetensors")
    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": {
        "mtp.a": "a.safetensors", "mtp.b": "b.safetensors",
        "target": "a.safetensors", "other": "absent.safetensors",
    }}))
    with _open_draft(index) as draft:
        assert set(draft.keys()) == {"mtp.a", "mtp.b"}
        assert torch.equal(draft.get_tensor("mtp.a"), torch.ones(2))
        assert draft.get_slice("mtp.b").get_shape() == [3]
    with _open_draft(tmp_path / "b.safetensors") as draft:
        assert draft.keys() == ["mtp.b"]


@pytest.mark.parametrize("weights", [{}, {"mtp.a": "../escape.safetensors"}])
def test_mtp_rejects_invalid_index(tmp_path, weights):
    from sparklab.models.qwen4_exp.mtp import _open_draft

    index = tmp_path / "model.safetensors.index.json"
    index.write_text(json.dumps({"weight_map": weights}))
    with pytest.raises(ValueError, match="MTP"), _open_draft(index):
        pass


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_mtp_packed_expert_banks(tmp_path, dtype):
    from sparklab.models.qwen4_exp.mtp import _open_draft, _ResidentNvfp4MTPMoE

    prefix = "mtp.layers.0.mlp.experts."
    path = tmp_path / "draft.safetensors"
    gate_up = torch.ones((2, 6, 4), dtype=dtype)
    down = torch.zeros((2, 4, 3), dtype=dtype)
    save_file({prefix + "gate_up_proj": gate_up, prefix + "down_proj": down}, path)
    layer = SimpleNamespace(num_experts=2, hidden_size=4, intermediate_size=3)
    with _open_draft(path) as draft:
        if dtype != torch.bfloat16:
            with pytest.raises(ValueError, match="packed BF16"):
                _ResidentNvfp4MTPMoE.load_experts(layer, draft, torch.device("cpu"))
            return
        _ResidentNvfp4MTPMoE.load_experts(layer, draft, torch.device("cpu"))
    assert torch.equal(layer._expert_banks[0], gate_up)
    assert torch.equal(layer._expert_banks[1], down)
