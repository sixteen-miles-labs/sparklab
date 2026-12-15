from __future__ import annotations

import torch
from sparklab.runtime.distributed import get_tp_info
from sparklab.env import ENV
from sparklab.models.config import LinearGatedDeltaGroupConfig
from sparklab.utils import div_even

_SSM_DTYPES = {
    "float32": torch.float32,
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
}


def ssm_state_dtype() -> torch.dtype:
    """Recurrent (SSM) state dtype, from SPARKLAB_MAMBA_SSM_DTYPE (default fp32)."""
    return _SSM_DTYPES.get(str(ENV.MAMBA_SSM_DTYPE).lower(), torch.float32)


def _linear_local_dims(
    group: LinearGatedDeltaGroupConfig, tp_size: int
) -> tuple[int, int, int]:
    """TP-local ``(n_layers, conv_dim, v_heads)`` for the GDN state tensors -- the single
    source of the sharding math shared by the pool allocation and the byte estimate."""
    local_k_heads = div_even(group.num_key_heads, tp_size, allow_replicate=True)
    local_v_heads = div_even(group.num_value_heads, tp_size, allow_replicate=True)
    local_conv_dim = 2 * local_k_heads * group.key_head_dim + local_v_heads * group.value_head_dim
    return len(group.layer_ids), local_conv_dim, local_v_heads


class LinearStatePool:
    """Per-request recurrent state (conv + SSM) for GatedDeltaNet layers.

    Indexed by ``Req.table_idx`` (0..max_running_req), the same per-request slot the
    page table uses, so the scheduler's existing admit/free of ``table_idx`` covers the
    state's lifetime. One fixed slot per running request; no paging, no eviction.
    """

    def __init__(
        self,
        group: LinearGatedDeltaGroupConfig,
        num_slots: int,
        dtype: torch.dtype,
        device: torch.device,
        tp_size: int | None = None,
    ) -> None:
        if tp_size is None:
            tp_size = get_tp_info().size

        self._group = group
        self._num_slots = num_slots
        self._device = device
        self._conv_dtype = dtype
        self._aux_states: dict[str, torch.Tensor] = {}
        self._aux_specs: dict[str, tuple[tuple[int, ...], torch.dtype, float]] = {}
        self._verify_steps = 0
        self._verify_aux_inputs: dict[str, torch.Tensor] = {}
        self.verify_recurrent_states: torch.Tensor | None = None
        self.verify_conv_inputs: torch.Tensor | None = None
        self.verify_state_indices: torch.Tensor | None = None
        self.cached_initial_state_step: torch.Tensor | None = None
        self._pending_verify_state: tuple[int, int] | None = None

        n_layers, local_conv_dim, local_v_heads = _linear_local_dims(group, tp_size)

        # conv left-context: the last (kernel-1) timesteps of the conv input stream.
        self.conv_states = torch.zeros(
            (n_layers, num_slots, local_conv_dim, group.conv_kernel_dim - 1),
            dtype=dtype,
            device=device,
        )
        # SSM recurrent state. fp32 by default (matches HF mamba_ssm_dtype); the dtype is
        # overridable via SPARKLAB_MAMBA_SSM_DTYPE (see ssm_state_dtype).
        self.recurrent_states = torch.zeros(
            (n_layers, num_slots, local_v_heads, group.key_head_dim, group.value_head_dim),
            dtype=ssm_state_dtype(),
            device=device,
        )
        self._local_index = {layer_id: i for i, layer_id in enumerate(group.layer_ids)}

        # Free-list allocator over slots 1..num_slots-1 (slot 0 reserved as a padding sink,
        # sglang MambaPool convention). Live working slots, ping-pong track slots, and
        # radix-tree-donated snapshots are all drawn from this single free-list, so memory
        # flows between them by demand. Unused by the op harness (which assigns slots by hand).
        self.padding_slot = 0
        self._free_slots: list[int] = list(range(1, num_slots))

    def enable_verify_transactions(self, steps: int) -> None:
        """Allocate one batch-one intermediate-state lane for GDN verification."""
        steps = int(steps)
        if steps <= 0 or steps == self._verify_steps:
            return
        if self._verify_steps:
            raise ValueError(
                f"verify transaction width is already {self._verify_steps}, got {steps}"
            )
        n_layers, _, conv_dim, _ = self.conv_states.shape
        _, _, value_heads, key_dim, value_dim = self.recurrent_states.shape
        self.verify_recurrent_states = torch.empty(
            (n_layers, 1, steps, value_heads, key_dim, value_dim),
            dtype=self.recurrent_states.dtype,
            device=self._device,
        )
        self.verify_conv_inputs = torch.empty(
            (n_layers, steps, conv_dim),
            dtype=self._conv_dtype,
            device=self._device,
        )
        self.verify_state_indices = torch.zeros(
            1, dtype=torch.int32, device=self._device
        )
        self._verify_steps = steps

    def enable_deferred_verify_commits(self) -> None:
        """Let the next batch-one GDN verify read its accepted state in place.

        Each GDN CTA loads its own disjoint value tile before writing intermediate
        states, so the next verification may safely reuse the same state buffer.
        Canonical live state is materialized before other consumers or slot reuse.
        """
        if not self._verify_steps:
            raise RuntimeError("deferred commits require verify transactions")
        self.cached_initial_state_step = torch.full(
            (1,), -1, dtype=torch.int32, device=self._device
        )

    def materialize_verify_state(self) -> None:
        if self._pending_verify_state is None:
            return
        slot, step = self._pending_verify_state
        self.recurrent_states[:, slot].copy_(self.verify_recurrent_states[:, 0, step])
        self._pending_verify_state = None
        self.cached_initial_state_step.fill_(-1)

    def prepare_verify_state(self, live_slot: int) -> None:
        # There is one intermediate lane shared by all requests. A new owner
        # must preserve the previous owner's accepted state before overwriting it.
        if self._pending_verify_state is not None and self._pending_verify_state[0] != live_slot:
            self.materialize_verify_state()

    def commit_verify_prefix(self, snapshot_slot: int, live_slot: int, length: int) -> None:
        """Commit GDN state after ``length`` verified inputs from cached intermediates."""
        if (
            self.verify_recurrent_states is None
            or self.verify_conv_inputs is None
            or not 1 <= length <= self._verify_steps
        ):
            raise RuntimeError("GDN verify transaction is not initialized for this length")
        if self.cached_initial_state_step is not None:
            if self._pending_verify_state is not None and self._pending_verify_state[0] != live_slot:
                raise RuntimeError("verification changed owners without preparing its state")
            self._pending_verify_state = (live_slot, length - 1)
            self.cached_initial_state_step.fill_(length - 1)
        else:
            self.recurrent_states[:, live_slot].copy_(
                self.verify_recurrent_states[:, 0, length - 1]
            )
        history = self.conv_states.shape[-1]
        if length >= history:
            conv = self.verify_conv_inputs[:, length - history : length].transpose(1, 2)
            self.conv_states[:, live_slot].copy_(conv)
        else:
            self.conv_states[:, live_slot, :, : history - length].copy_(
                self.conv_states[:, snapshot_slot, :, length:]
            )
            self.conv_states[:, live_slot, :, history - length :].copy_(
                self.verify_conv_inputs[:, :length].transpose(1, 2)
            )
        for name, inputs in self._verify_aux_inputs.items():
            states = self._aux_states[name]
            history = states.shape[-1]
            if length >= history:
                states[live_slot].copy_(inputs[length - history:length].T)
            else:
                states[live_slot, :, :history - length].copy_(
                    states[snapshot_slot, :, length:]
                )
                states[live_slot, :, history - length:].copy_(inputs[:length].T)

    def ensure_aux_verify_inputs(self, name: str) -> torch.Tensor:
        """Stable raw-input lane for a model-owned convolution's prefix commit."""
        states = self._aux_states[name]
        if not self._verify_steps or states.ndim != 3:
            raise RuntimeError("auxiliary verify capture requires a convolution transaction")
        if name not in self._verify_aux_inputs:
            self._verify_aux_inputs[name] = torch.empty(
                (self._verify_steps, states.shape[1]), dtype=states.dtype,
                device=self._device,
            )
        return self._verify_aux_inputs[name]

    @property
    def num_free_slots(self) -> int:
        return len(self._free_slots)

    @property
    def verify_steps(self) -> int:
        return self._verify_steps

    def alloc(self, n: int = 1) -> list[int]:
        """Pop ``n`` free slot ids (LIFO). Raises if the pool is exhausted."""
        if n > len(self._free_slots):
            raise RuntimeError(
                f"LinearStatePool exhausted: need {n}, have {len(self._free_slots)}"
            )
        return [self._free_slots.pop() for _ in range(n)]

    def reclaim_all_slots(self) -> None:
        """Restore the free-list to all non-padding slots. Idle-only: the caller (e.g. a
        CacheManager rebuild that discards the tree owning donated snapshots) must guarantee no
        running request holds a slot, otherwise live state would be handed out twice."""
        self.materialize_verify_state()
        self._free_slots = list(range(1, self._num_slots))

    def rebuild(self, num_slots: int) -> None:
        """Reallocate the conv + recurrent state tensors for ``num_slots`` slots IN PLACE.

        Geometry (layers, conv dim, head dims) and dtypes are taken from the existing
        tensors; only the slot count changes. Object identity is preserved so cached
        references (ctx.linear_state_pool) stay valid. Idle-only and destructive: every
        live/snapshot state is dropped, so the caller must guarantee no running request
        holds a slot and the radix tree owning donated snapshots is discarded too.
        """
        self.materialize_verify_state()
        n_layers, _, local_conv_dim, km1 = self.conv_states.shape
        _, _, local_v_heads, key_head_dim, value_head_dim = self.recurrent_states.shape
        conv_dtype, rec_dtype = self.conv_states.dtype, self.recurrent_states.dtype
        device = self._device
        self.conv_states = None
        self.recurrent_states = None
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.empty_cache()
        self.conv_states = torch.zeros(
            (n_layers, num_slots, local_conv_dim, km1), dtype=conv_dtype, device=device
        )
        self.recurrent_states = torch.zeros(
            (n_layers, num_slots, local_v_heads, key_head_dim, value_head_dim),
            dtype=rec_dtype,
            device=device,
        )
        self._aux_states = {
            name: torch.full(
                (num_slots, *shape), fill, dtype=aux_dtype, device=device
            )
            for name, (shape, aux_dtype, fill) in self._aux_specs.items()
        }
        self._num_slots = num_slots
        self._free_slots = list(range(1, num_slots))

    def free(self, slots) -> None:
        """Return slot ids to the free-list. Accepts an int, list, or 1-D tensor."""
        self.materialize_verify_state()
        if isinstance(slots, torch.Tensor):
            slots = slots.flatten().tolist()
        elif isinstance(slots, int):
            slots = [slots]
        self._free_slots.extend(int(s) for s in slots)

    def clear_slots(self, slots) -> None:
        """Zero conv + recurrent state at ``slots`` across all linear layers (fresh sequence)."""
        self.materialize_verify_state()
        if isinstance(slots, (list, tuple)):
            slots = torch.as_tensor(slots, dtype=torch.long, device=self._device)
        self.conv_states[:, slots] = 0
        self.recurrent_states[:, slots] = 0
        for name, state in self._aux_states.items():
            state[slots] = self._aux_specs[name][2]

    def copy_from(self, src: int, dst: int) -> None:
        """Copy a whole-sequence snapshot (conv + recurrent, all layers) from slot ``src`` to
        ``dst``. Used for COW-on-restore (donated snapshot -> fresh live slot)."""
        self.materialize_verify_state()
        self.conv_states[:, dst].copy_(self.conv_states[:, src])
        self.recurrent_states[:, dst].copy_(self.recurrent_states[:, src])
        for state in self._aux_states.values():
            state[dst].copy_(state[src])

    def snapshot_verify_inputs(self, src: int, dst: int) -> None:
        """Save convolution history for a transactional prefix commit only.

        Transactional GDN verification does not overwrite the live recurrent
        state. Its commit reads verify_recurrent_states, never the snapshot's
        recurrent lane. This is NOT a whole-state snapshot for replay or COW.
        """
        if not self._verify_steps:
            raise RuntimeError("light verify snapshots require prefix transactions")
        self.conv_states[:, dst].copy_(self.conv_states[:, src])
        for state in self._aux_states.values():
            state[dst].copy_(state[src])

    def ensure_aux_state(
        self, name: str, shape: tuple[int, ...], dtype: torch.dtype, *, fill: float = 0.0
    ) -> torch.Tensor:
        """Create a small model-owned per-request state alongside GDN state.

        PLE's dilated convolution is not a GDN layer state, but it has the same
        request lifetime and must participate in slot clear/copy/rebuild.
        """
        spec = (tuple(shape), dtype, float(fill))
        old = self._aux_specs.get(name)
        if old is not None and old != spec:
            raise ValueError(f"aux state {name!r} already has spec {old}, requested {spec}")
        if name not in self._aux_states:
            self._aux_specs[name] = spec
            self._aux_states[name] = torch.full(
                (self._num_slots, *shape), fill, dtype=dtype, device=self._device
            )
        return self._aux_states[name]

    def is_linear_layer(self, layer_id: int) -> bool:
        return layer_id in self._local_index

    def local_index(self, layer_id: int) -> int:
        return self._local_index[layer_id]

    def conv_state(self, layer_id: int, table_idx: int) -> torch.Tensor:
        return self.conv_states[self._local_index[layer_id], table_idx]

    def recurrent_state(self, layer_id: int, table_idx: int) -> torch.Tensor:
        self.materialize_verify_state()
        return self.recurrent_states[self._local_index[layer_id], table_idx]

    def reset(self, table_idx: int) -> None:
        """Zero a slot across all linear layers (new request takes this table_idx)."""
        self.materialize_verify_state()
        self.conv_states[:, table_idx].zero_()
        self.recurrent_states[:, table_idx].zero_()
        for name, state in self._aux_states.items():
            state[table_idx].fill_(self._aux_specs[name][2])

    @property
    def num_linear_layers(self) -> int:
        return len(self._local_index)

    @property
    def num_slots(self) -> int:
        return self._num_slots

    @property
    def device(self) -> torch.device:
        return self._device

    def bytes_per_slot(self) -> int:
        """Total state bytes for one request (all linear layers)."""
        per = (
            self.conv_states[:, 0].numel() * self.conv_states.element_size()
            + self.recurrent_states[:, 0].numel() * self.recurrent_states.element_size()
        )
        per += sum(state[0].numel() * state.element_size() for state in self._aux_states.values())
        return int(per)


def linear_state_bytes_per_req(
    group: LinearGatedDeltaGroupConfig,
    tp_size: int,
    dtype: torch.dtype,
) -> int:
    """Linear-state bytes for one request across all linear layers (TP-local)."""
    n_layers, local_conv_dim, local_v_heads = _linear_local_dims(group, tp_size)

    conv_elems = local_conv_dim * (group.conv_kernel_dim - 1)
    rec_elems = local_v_heads * group.key_head_dim * group.value_head_dim
    conv_bytes = conv_elems * dtype.itemsize  # conv state in model dtype
    rec_bytes = rec_elems * ssm_state_dtype().itemsize  # recurrent state (default fp32)
    return int(n_layers * (conv_bytes + rec_bytes))


def verify_transaction_bytes(
    group: LinearGatedDeltaGroupConfig,
    tp_size: int,
    dtype: torch.dtype,
    steps: int,
) -> int:
    """Batch-one per-token recurrent states plus raw convolution inputs."""
    n_layers, local_conv_dim, local_v_heads = _linear_local_dims(group, tp_size)
    recurrent = local_v_heads * group.key_head_dim * group.value_head_dim
    per_step = recurrent * ssm_state_dtype().itemsize + local_conv_dim * dtype.itemsize
    return int(n_layers * steps * per_step)


__all__ = [
    "LinearStatePool",
    "linear_state_bytes_per_req",
    "verify_transaction_bytes",
]


def verify_transaction_steps(config) -> int:
    """Width of the batch-one recurrent-state transaction for speculative paths."""
    steps = int(getattr(config, "speculative_tokens", 0) or 0)
    method = getattr(config, "speculative_method", "none")
    if method == "dflash2":
        return steps
    if (
        steps > 0
        and method == "mtp"
        and getattr(config.model_config, "model_type", "")
        in {"qwen3_5", "qwen3_5_moe", "glm5_next", "qwen4_exp", "qwen4_moe"}
    ):
        return steps + 1  # anchor plus the proposed tokens
    return 0


def state_pool_bytes(config, num_slots: int | None = None) -> int:
    """Total GDN state-pool bytes at ``num_slots`` PHYSICAL slots (default: the startup
    slot count). The engine adds this to the KV family's fixed cost when budgeting --
    the state pool is a sibling pool, not a KV tier."""
    linear_group = config.model_config.linear_attention_group()
    if linear_group is None:
        return 0
    slots = num_slots if num_slots is not None else _linear_pool_num_slots(config)
    per_slot = linear_state_bytes_per_req(linear_group, config.tp_info.size, config.dtype)
    qwen = getattr(config.model_config, "qwen4_exp_args", None)
    if qwen is not None:
        # One BF16 dilated-conv history per PLE layer: [hc*H, (K-1)*dilation].
        state_len = (qwen.ple_conv_kernel_size - 1) * qwen.ngram_size
        per_slot += (
            len(qwen.ple_layer_ids)
            * qwen.hc_count
            * config.model_config.hidden_size
            * state_len
            * config.dtype.itemsize
        )
    total = per_slot * slots
    steps = verify_transaction_steps(config)
    if steps:
        if qwen is not None:
            total += (
                len(qwen.ple_layer_ids) * qwen.hc_count
                * config.model_config.hidden_size * steps * config.dtype.itemsize
            )
        total += verify_transaction_bytes(
            linear_group,
            config.tp_info.size,
            config.dtype,
            steps,
        )
    return total


def _linear_pool_num_slots(config) -> int:
    """LinearStatePool slot count. Hybrid-radix non-evictable peak is 4 slots per running request
    (1 live + 2 ping-pong + 1 committed snapshot locked through decode), plus a cross-request
    snapshot cache and a padding sink; naive GDN keeps the old (max_running_req + 1)."""
    mr = config.max_running_req
    if config.cache_type != "hybrid_radix":
        # Native MTP target verification mutates recurrent state for a short
        # candidate block. Models which deliberately keep the naive prefix
        # cache (GLM-5.3 Flash) need one persistent rollback slot in addition
        # to their table-indexed live slots and the dummy/padding slot.
        speculative = int(getattr(config, "speculative_tokens", 0) or 0) > 0
        return mr + 1 + int(speculative)
    ratio = config.linear_state_cache_ratio
    n_cache = max(4, int(ratio * mr))
    return 4 * mr + n_cache + 1  # live + 2 ping-pong + locked committed snapshot + cache + padding


def _linear_pool_min_slots(config) -> int:
    """Floor on LinearStatePool slots that still runs: the non-evictable working set with a
    zero snapshot cache. Hybrid-radix needs 4 per running request (1 live + 2 ping-pong + 1
    committed snapshot locked through decode) + the padding sink; naive needs 1 per request +
    padding. Below this, a full max_running_req batch can't get its slots and admission
    deadlocks -- so a runtime rebuild rejects a smaller request."""
    mr = config.max_running_req
    if config.cache_type != "hybrid_radix":
        speculative = int(getattr(config, "speculative_tokens", 0) or 0) > 0
        return mr + 1 + int(speculative)
    return 4 * mr + 1
