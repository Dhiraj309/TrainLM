"""Native pure-PyTorch Mixture-of-Experts (MoE) layer with grouped GEMM, aux-loss-free
load balancing, ClampedSwiGLU, and Megatron-Core RouterReplay.

Features:
- ``grouped_mm_or_eager``: dispatches to ``torch.nn.functional.grouped_mm`` on
  CUDA SM >= 80 with ``bf16``/``fp16`` activations, 3D ``(E, K, N)`` transposed
  expert weights, monotonically non-decreasing ``int32`` ``offs``, and
  ``bias=None``, with an exact sorted-index eager fallback for CPU and
  unsupported dtypes.
- DeepSeek-V3 aux-loss-free load balancing (``router_bias_update_rate``):
  detached ``expert_bias`` buffer updated outside autograd via
  ``b_i += u * sign(mean_c - c_i)``, reporting ``MaxVio``.
- Opt-in ``clamped_swiglu`` activation bounding for numerical stability.
- Megatron-Core ``RouterReplay`` with per-router mode (``disabled``, ``record``,
  ``forward_replay``, ``backward_replay``), FIFO ``replay_backward_list``, and
  ``torch.utils.checkpoint`` ``context_fn`` integration.
"""

from __future__ import annotations

import math
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from typing import Callable, Iterable, Iterator, Literal

import torch
import torch.nn as nn
import torch.nn.functional as F

RouterReplayMode = Literal["disabled", "record", "forward_replay", "backward_replay"]
ScoringFunc = Literal["sigmoid", "softmax"]

_VALID_ROUTER_REPLAY_MODES: tuple[RouterReplayMode, ...] = (
    "disabled",
    "record",
    "forward_replay",
    "backward_replay",
)


def _is_torch_compiling() -> bool:
    is_compiling = getattr(getattr(torch, "compiler", None), "is_compiling", None)
    return bool(callable(is_compiling) and is_compiling())


def _validate_positive_int(name: str, value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return int(value)


def _validate_finite_float(
    name: str,
    value: float,
    *,
    min_value: float | None = None,
    strict_min: bool = False,
) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    if min_value is not None:
        if strict_min and val <= min_value:
            raise ValueError(f"{name} must be > {min_value}, got {value}.")
        if not strict_min and val < min_value:
            raise ValueError(f"{name} must be >= {min_value}, got {value}.")
    return val


@dataclass
class MoELayerConfig:
    """Configuration for :class:`NativeMoERouter` and :class:`NativeMoELayer`."""

    hidden_size: int
    moe_intermediate_size: int
    num_experts: int
    top_k: int = 2
    scoring_func: ScoringFunc = "sigmoid"
    norm_topk_prob: bool = True
    routed_scaling_factor: float = 1.0
    router_bias_update_rate: float = 0.0
    use_clamped_swiglu: bool = False
    swiglu_clamp_limit: float = 7.0
    swiglu_gate_clamp_min: float | None = None
    router_replay_mode: RouterReplayMode = "disabled"
    router_bias: bool = False
    force_eager_grouped_mm: bool = False

    def __post_init__(self) -> None:
        self.hidden_size = _validate_positive_int("hidden_size", self.hidden_size)
        self.moe_intermediate_size = _validate_positive_int(
            "moe_intermediate_size", self.moe_intermediate_size
        )
        self.num_experts = _validate_positive_int("num_experts", self.num_experts)
        self.top_k = _validate_positive_int("top_k", self.top_k)
        if self.top_k > self.num_experts:
            raise ValueError(
                f"top_k ({self.top_k}) cannot exceed num_experts ({self.num_experts})."
            )
        if self.scoring_func not in {"sigmoid", "softmax"}:
            raise ValueError(
                f"Unsupported scoring_func={self.scoring_func!r}; expected 'sigmoid' or 'softmax'."
            )
        self.routed_scaling_factor = _validate_finite_float(
            "routed_scaling_factor", self.routed_scaling_factor, min_value=0.0, strict_min=True
        )
        self.router_bias_update_rate = _validate_finite_float(
            "router_bias_update_rate", self.router_bias_update_rate, min_value=0.0
        )
        self.swiglu_clamp_limit = _validate_finite_float(
            "swiglu_clamp_limit", self.swiglu_clamp_limit, min_value=0.0, strict_min=True
        )
        if self.swiglu_gate_clamp_min is not None:
            self.swiglu_gate_clamp_min = _validate_finite_float(
                "swiglu_gate_clamp_min", self.swiglu_gate_clamp_min
            )
            if self.swiglu_gate_clamp_min > self.swiglu_clamp_limit:
                raise ValueError(
                    f"swiglu_gate_clamp_min ({self.swiglu_gate_clamp_min}) cannot exceed "
                    f"swiglu_clamp_limit ({self.swiglu_clamp_limit})."
                )
        if self.router_replay_mode not in _VALID_ROUTER_REPLAY_MODES:
            raise ValueError(
                f"Unsupported router_replay_mode={self.router_replay_mode!r}; "
                f"expected one of {_VALID_ROUTER_REPLAY_MODES}."
            )


@dataclass
class MoELayerOutput:
    """Structured output returned by :meth:`NativeMoELayer.forward`."""

    hidden_states: torch.Tensor
    topk_idx: torch.Tensor
    topk_weights: torch.Tensor
    expert_counts: torch.Tensor
    max_vio: torch.Tensor


def clamped_swiglu(
    gate: torch.Tensor,
    up: torch.Tensor,
    *,
    clamp_limit: float | None = None,
    gate_clamp_min: float | None = None,
) -> torch.Tensor:
    """Compute SwiGLU ``F.silu(gate) * up`` with optional activation clamping.

    When ``clamp_limit`` is ``None``, behaves identically to standard SwiGLU.
    When configured (e.g. ``clamp_limit=7.0``), clamps ``gate`` upper bound to
    ``clamp_limit`` (and optional lower bound ``gate_clamp_min``) and symmetrically
    clamps ``up`` to ``[-clamp_limit, clamp_limit]`` inside autograd so outputs
    and gradients stay bounded and finite even for extreme activations.
    """
    if gate.shape != up.shape:
        raise ValueError(
            f"gate shape {tuple(gate.shape)} must match up shape {tuple(up.shape)}."
        )
    if clamp_limit is None:
        return F.silu(gate) * up

    limit = _validate_finite_float("clamp_limit", clamp_limit, min_value=0.0, strict_min=True)
    if gate_clamp_min is not None:
        gate_min = _validate_finite_float("gate_clamp_min", gate_clamp_min)
        if gate_min > limit:
            raise ValueError(
                f"gate_clamp_min ({gate_min}) cannot exceed clamp_limit ({limit})."
            )
        gate_clamped = gate.clamp(min=gate_min, max=limit)
    else:
        gate_clamped = gate.clamp(max=limit)
    up_clamped = up.clamp(min=-limit, max=limit)
    return F.silu(gate_clamped) * up_clamped


def _can_use_grouped_mm(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    offs: torch.Tensor,
) -> bool:
    """Return True when ``torch.nn.functional.grouped_mm`` hardware/dtype contracts are met."""
    grouped_mm_fn = getattr(F, "grouped_mm", None)
    if not callable(grouped_mm_fn):
        return False
    if not (mat_a.is_cuda and mat_b.is_cuda and offs.is_cuda):
        return False
    if mat_a.dtype not in (torch.bfloat16, torch.float16) or mat_b.dtype != mat_a.dtype:
        return False
    if offs.dtype != torch.int32 or offs.ndim != 1:
        return False
    if not torch.cuda.is_available():
        return False
    try:
        major, _minor = torch.cuda.get_device_capability(mat_a.device)
    except Exception:
        return False
    return int(major) >= 8


def grouped_mm_or_eager(
    mat_a: torch.Tensor,
    mat_b: torch.Tensor,
    offs: torch.Tensor,
    *,
    force_eager: bool = False,
) -> torch.Tensor:
    """Execute grouped GEMM via ``F.grouped_mm`` on CUDA SM >= 80 or exact eager fallback.

    Parameters
    ----------
    mat_a:
        2D token activation matrix of shape ``(M, K)``, sorted by group index.
    mat_b:
        3D expert weight tensor of shape ``(num_groups, K, N)``. For ``nn.Linear``
        weights stored as ``(num_groups, N, K)``, pass ``weight.transpose(-2, -1)``.
    offs:
        1D monotonically non-decreasing integer tensor of shape ``(num_groups,)``
        giving exclusive end row offsets in ``mat_a`` (``0 <= offs[0] <= ... <= offs[-1] <= M``).
    force_eager:
        When True, always execute the exact sorted-index per-group ``torch.matmul`` fallback.
    """
    if mat_a.ndim != 2:
        raise ValueError(f"mat_a must be 2D (M, K), got shape {tuple(mat_a.shape)}.")
    if mat_b.ndim != 3:
        raise ValueError(f"mat_b must be 3D (E, K, N), got shape {tuple(mat_b.shape)}.")
    if mat_b.shape[1] != mat_a.shape[1]:
        raise ValueError(
            f"Inner dimension mismatch: mat_a is {tuple(mat_a.shape)} and "
            f"mat_b is {tuple(mat_b.shape)}."
        )
    if offs.ndim != 1 or offs.shape[0] != mat_b.shape[0]:
        raise ValueError(
            f"offs must be 1D of length num_groups={mat_b.shape[0]}, "
            f"got shape {tuple(offs.shape)}."
        )
    if offs.dtype not in (torch.int32, torch.int64, torch.int16, torch.int8, torch.uint8):
        raise ValueError(f"offs must be an integer tensor, got dtype {offs.dtype}.")

    num_tokens = mat_a.shape[0]
    num_groups = mat_b.shape[0]
    out_features = mat_b.shape[2]

    if not _is_torch_compiling() and num_groups > 0:
        offs_list = offs.tolist()
        if offs_list[0] < 0:
            raise ValueError(f"offs must be non-negative, got offs[0]={offs_list[0]}.")
        for idx in range(1, num_groups):
            if offs_list[idx] < offs_list[idx - 1]:
                raise ValueError(
                    f"offs must be monotonically non-decreasing, got "
                    f"offs[{idx - 1}]={offs_list[idx - 1]} > offs[{idx}]={offs_list[idx]}."
                )
        if offs_list[-1] > num_tokens:
            raise ValueError(
                f"offs[-1]={offs_list[-1]} exceeds mat_a.shape[0]={num_tokens}."
            )

    if num_tokens == 0:
        if num_groups > 0:
            return torch.matmul(mat_a[:0], mat_b[0])
        return mat_a.new_empty((0, out_features))

    offs_i32 = offs if offs.dtype == torch.int32 else offs.to(dtype=torch.int32)
    if not force_eager and _can_use_grouped_mm(mat_a, mat_b, offs_i32):
        grouped_mm_fn = getattr(F, "grouped_mm")
        return grouped_mm_fn(
            mat_a.contiguous(),
            mat_b,
            offs=offs_i32.contiguous(),
            bias=None,
        )

    ends = offs_i32.tolist()
    chunks: list[torch.Tensor] = []
    start = 0
    for group_idx, end in enumerate(ends):
        if end > start:
            chunks.append(torch.matmul(mat_a[start:end], mat_b[group_idx]))
        start = end

    if not chunks:
        out = torch.matmul(mat_a[:0], mat_b[0]) if num_groups > 0 else mat_a.new_empty((0, out_features))
        if num_tokens > 0:
            return torch.cat((out, mat_a.new_zeros((num_tokens, out_features))), dim=0)
        return out

    result = torch.cat(chunks, dim=0)
    if start < num_tokens:
        result = torch.cat((result, result.new_zeros((num_tokens - start, out_features))), dim=0)
    return result


class RouterReplay:
    """Megatron-Core style per-router expert assignment recorder and FIFO replayer.

    Modes:
    - ``"disabled"``: normal routing, no recording or replay.
    - ``"record"``: normal routing; records detached ``topk_idx`` and appends it
      to the FIFO ``replay_backward_list``.
    - ``"forward_replay"``: replays ``target_topk_idx`` during forward (suppressing
      duplicate ``expert_bias`` updates) and appends it to ``replay_backward_list``.
    - ``"backward_replay"``: pops FIFO from ``replay_backward_list`` during
      activation-checkpointed backward recompute (suppressing ``expert_bias`` updates).
    """

    def __init__(self, mode: RouterReplayMode = "disabled") -> None:
        self.mode: RouterReplayMode = "disabled"
        self.target_topk_idx: torch.Tensor | None = None
        self.recorded_topk_idx: torch.Tensor | None = None
        self.recorded_history: list[torch.Tensor] = []
        self.replay_backward_list: list[torch.Tensor] = []
        self.set_mode(mode)

    def set_mode(self, mode: RouterReplayMode) -> None:
        if mode not in _VALID_ROUTER_REPLAY_MODES:
            raise ValueError(
                f"Unsupported RouterReplay mode={mode!r}; "
                f"expected one of {_VALID_ROUTER_REPLAY_MODES}."
            )
        self.mode = mode

    def set_target_indices(self, indices: torch.Tensor) -> None:
        if indices.ndim != 2:
            raise ValueError(
                f"target_topk_idx must have shape [N_tok, top_k], got {tuple(indices.shape)}."
            )
        self.target_topk_idx = indices.detach().clone()

    def record_indices(self, indices: torch.Tensor) -> None:
        detached = indices.detach().clone()
        self.recorded_topk_idx = detached
        self.recorded_history.append(detached)
        self.replay_backward_list.append(detached)

    def enqueue_backward_indices(self, indices: torch.Tensor) -> None:
        self.replay_backward_list.append(indices.detach().clone())

    def pop_backward_indices(self) -> torch.Tensor:
        if not self.replay_backward_list:
            raise RuntimeError(
                "RouterReplay.replay_backward_list is empty; ensure forward executed "
                "in 'record' or 'forward_replay' mode before 'backward_replay'."
            )
        return self.replay_backward_list.pop(0)

    def clear(self) -> None:
        self.target_topk_idx = None
        self.recorded_topk_idx = None
        self.recorded_history.clear()
        self.replay_backward_list.clear()

    def checkpoint_context_fn(
        self,
    ) -> Callable[[], tuple[AbstractContextManager[None], AbstractContextManager[None]]]:
        """Return a ``context_fn`` for ``torch.utils.checkpoint.checkpoint(..., use_reentrant=False)``."""
        return build_router_replay_context_fn([self])


def _extract_router_replays(
    target: RouterReplay | nn.Module | Iterable[RouterReplay | nn.Module],
) -> list[RouterReplay]:
    """Collect unique :class:`RouterReplay` instances from a module, router, or iterable."""
    items: list[RouterReplay | nn.Module]
    if isinstance(target, (RouterReplay, nn.Module)):
        items = [target]
    else:
        items = list(target)

    found: list[RouterReplay] = []
    seen: set[int] = set()

    def _add(replay: RouterReplay) -> None:
        rid = id(replay)
        if rid not in seen:
            seen.add(rid)
            found.append(replay)

    for item in items:
        if isinstance(item, RouterReplay):
            _add(item)
        elif isinstance(item, nn.Module):
            for mod in item.modules():
                replay = getattr(mod, "router_replay", None)
                if isinstance(replay, RouterReplay):
                    _add(replay)
        else:
            raise TypeError(
                f"Expected RouterReplay, nn.Module, or iterable thereof, got {type(item).__name__}."
            )
    return found


def set_global_router_replay_mode(
    model_or_routers: RouterReplay | nn.Module | Iterable[RouterReplay | nn.Module],
    mode: RouterReplayMode,
) -> list[RouterReplay]:
    """Set the replay mode across all discovered :class:`RouterReplay` instances."""
    replays = _extract_router_replays(model_or_routers)
    for replay in replays:
        replay.set_mode(mode)
    return replays


def build_router_replay_context_fn(
    model_or_routers: RouterReplay | nn.Module | Iterable[RouterReplay | nn.Module],
) -> Callable[[], tuple[AbstractContextManager[None], AbstractContextManager[None]]]:
    """Build a ``torch.utils.checkpoint`` ``context_fn`` enforcing exact RouterReplay parity.

    During the initial forward pass, any router in ``"disabled"`` mode is switched
    temporarily to ``"record"`` (routers already in ``"record"`` or ``"forward_replay"``
    keep their mode and enqueue their indices to ``replay_backward_list``). During
    backward recompute, every router enters ``"backward_replay"``, popping FIFO from
    ``replay_backward_list`` and suppressing duplicate ``expert_bias`` updates.
    """
    replays = _extract_router_replays(model_or_routers)

    @contextmanager
    def _forward_ctx() -> Iterator[None]:
        saved_modes = [r.mode for r in replays]
        try:
            for r in replays:
                if r.mode == "disabled":
                    r.set_mode("record")
            yield
        finally:
            for r, prev in zip(replays, saved_modes):
                r.set_mode(prev)

    @contextmanager
    def _recompute_ctx() -> Iterator[None]:
        saved_modes = [r.mode for r in replays]
        try:
            for r in replays:
                r.set_mode("backward_replay")
            yield
        finally:
            for r, prev in zip(replays, saved_modes):
                r.set_mode(prev)

    def _context_fn() -> tuple[AbstractContextManager[None], AbstractContextManager[None]]:
        return _forward_ctx(), _recompute_ctx()

    return _context_fn


class NativeMoERouter(nn.Module):
    """Top-K MoE router with DeepSeek-V3 aux-loss-free load balancing and RouterReplay."""

    expert_bias: torch.Tensor

    def __init__(self, config: MoELayerConfig) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_experts = config.num_experts
        self.top_k = config.top_k
        self.scoring_func: ScoringFunc = config.scoring_func
        self.norm_topk_prob = bool(config.norm_topk_prob)
        self.routed_scaling_factor = float(config.routed_scaling_factor)
        self.router_bias_update_rate = float(config.router_bias_update_rate)

        self.gate = nn.Linear(
            config.hidden_size,
            config.num_experts,
            bias=config.router_bias,
        )
        # Detached per-expert load-balancing bias buffer (never receives autograd gradients).
        self.register_buffer(
            "expert_bias",
            torch.zeros(config.num_experts, dtype=torch.float32),
        )
        self.router_replay = RouterReplay(mode=config.router_replay_mode)

    @staticmethod
    def compute_max_vio(expert_counts: torch.Tensor) -> torch.Tensor:
        """Compute DeepSeek-V3 MaxVio ``(max(c) - mean(c)) / mean(c)`` (0.0 when empty)."""
        with torch.no_grad():
            counts_f = expert_counts.detach().to(dtype=torch.float32)
            if counts_f.numel() == 0:
                return counts_f.new_zeros(())
            mean_load = counts_f.mean()
            return torch.where(
                mean_load > 0.0,
                (counts_f.max() - mean_load) / mean_load.clamp(min=1e-12),
                counts_f.new_zeros(()),
            )

    def update_expert_bias(
        self,
        expert_counts: torch.Tensor,
        *,
        update_rate: float | None = None,
    ) -> torch.Tensor:
        """Update detached ``expert_bias`` outside autograd via ``b_i += u * sign(mean_c - c_i)``."""
        rate = (
            self.router_bias_update_rate
            if update_rate is None
            else _validate_finite_float("update_rate", update_rate, min_value=0.0)
        )
        if expert_counts.ndim != 1 or expert_counts.shape[0] != self.num_experts:
            raise ValueError(
                f"expert_counts must have shape ({self.num_experts},), "
                f"got {tuple(expert_counts.shape)}."
            )
        with torch.no_grad():
            if rate == 0.0:
                return self.expert_bias
            counts_f = expert_counts.detach().to(
                device=self.expert_bias.device,
                dtype=self.expert_bias.dtype,
            )
            if counts_f.sum().item() == 0.0 if not _is_torch_compiling() else False:
                return self.expert_bias
            mean_load = counts_f.mean()
            load_error = mean_load - counts_f
            delta = torch.where(
                mean_load > 0.0,
                rate * torch.sign(load_error),
                torch.zeros_like(load_error),
            )
            self.expert_bias.add_(delta)
        return self.expert_bias

    def forward(
        self,
        hidden_states: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Route flattened or batched hidden states to top-K experts.

        Returns ``(topk_idx, topk_weights, expert_counts, max_vio)``.
        """
        if hidden_states.ndim < 2 or hidden_states.shape[-1] != self.hidden_size:
            raise ValueError(
                f"hidden_states must have shape [..., {self.hidden_size}], "
                f"got {tuple(hidden_states.shape)}."
            )
        x_flat = hidden_states.reshape(-1, self.hidden_size)
        num_tokens = x_flat.shape[0]

        if num_tokens == 0:
            empty_idx = torch.empty((0, self.top_k), device=x_flat.device, dtype=torch.long)
            empty_weights = torch.empty((0, self.top_k), device=x_flat.device, dtype=x_flat.dtype)
            zero_counts = torch.zeros(self.num_experts, device=x_flat.device, dtype=torch.long)
            zero_vio = torch.zeros((), device=x_flat.device, dtype=torch.float32)
            return empty_idx, empty_weights, zero_counts, zero_vio

        router_logits = self.gate(x_flat).float()
        if self.scoring_func == "sigmoid":
            scores = torch.sigmoid(router_logits)
        else:
            scores = F.softmax(router_logits, dim=-1)

        mode = self.router_replay.mode
        if mode == "forward_replay":
            if self.router_replay.target_topk_idx is None:
                raise RuntimeError(
                    "RouterReplay mode is 'forward_replay' but target_topk_idx is not set."
                )
            topk_idx = self.router_replay.target_topk_idx.to(
                device=x_flat.device,
                dtype=torch.long,
            )
            if topk_idx.shape != (num_tokens, self.top_k):
                raise ValueError(
                    f"target_topk_idx shape {tuple(topk_idx.shape)} does not match "
                    f"expected {(num_tokens, self.top_k)}."
                )
            self.router_replay.enqueue_backward_indices(topk_idx)
        elif mode == "backward_replay":
            topk_idx = self.router_replay.pop_backward_indices().to(
                device=x_flat.device,
                dtype=torch.long,
            )
            if topk_idx.shape != (num_tokens, self.top_k):
                raise ValueError(
                    f"Replayed backward topk_idx shape {tuple(topk_idx.shape)} does not match "
                    f"expected {(num_tokens, self.top_k)}."
                )
        else:
            # Selection uses s + b (detached bias), while gating weights use unbiased s.
            # Run topk index selection under torch.no_grad() so it creates no dead
            # TopkBackward0 node and matches backward_replay's saved-tensor count
            # under torch.utils.checkpoint(..., use_reentrant=False).
            with torch.no_grad():
                bias_term = self.expert_bias.detach().to(
                    device=scores.device,
                    dtype=scores.dtype,
                )
                selection_scores = scores.detach() + bias_term
                topk_idx = torch.topk(
                    selection_scores,
                    k=self.top_k,
                    dim=-1,
                    sorted=True,
                ).indices
            if mode == "record":
                self.router_replay.record_indices(topk_idx)

        # Gating weights are strictly gathered from unbiased affinities s.
        topk_weights = scores.gather(-1, topk_idx)
        if self.norm_topk_prob:
            topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        if self.routed_scaling_factor != 1.0:
            topk_weights = topk_weights * self.routed_scaling_factor
        topk_weights = topk_weights.to(dtype=hidden_states.dtype)

        with torch.no_grad():
            expert_counts = torch.bincount(
                topk_idx.reshape(-1),
                minlength=self.num_experts,
            )
            max_vio = self.compute_max_vio(expert_counts)
            if (
                self.training
                and self.router_bias_update_rate > 0.0
                and mode not in {"forward_replay", "backward_replay"}
            ):
                self.update_expert_bias(expert_counts)

        return topk_idx, topk_weights, expert_counts, max_vio


class NativeMoELayer(nn.Module):
    """Native pure-PyTorch MoE MLP block with 3D expert weights and grouped GEMM."""

    def __init__(self, config: MoELayerConfig) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.moe_intermediate_size = config.moe_intermediate_size
        self.num_experts = config.num_experts
        self.top_k = config.top_k

        self.router = NativeMoERouter(config)
        # Store expert projections in nn.Linear layout (E, out_features, in_features).
        self.gate_up_proj = nn.Parameter(
            torch.empty(
                config.num_experts,
                2 * config.moe_intermediate_size,
                config.hidden_size,
            )
        )
        self.down_proj = nn.Parameter(
            torch.empty(
                config.num_experts,
                config.hidden_size,
                config.moe_intermediate_size,
            )
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.gate_up_proj, mean=0.0, std=1.0 / math.sqrt(self.hidden_size))
        nn.init.normal_(
            self.down_proj,
            mean=0.0,
            std=1.0 / math.sqrt(self.moe_intermediate_size),
        )

    def forward(self, hidden_states: torch.Tensor) -> MoELayerOutput:
        """Compute routed MoE MLP output and routing telemetry."""
        if hidden_states.ndim < 2 or hidden_states.shape[-1] != self.hidden_size:
            raise ValueError(
                f"hidden_states must have shape [..., {self.hidden_size}], "
                f"got {tuple(hidden_states.shape)}."
            )
        orig_shape = hidden_states.shape
        x_flat = hidden_states.reshape(-1, self.hidden_size)
        num_tokens = x_flat.shape[0]

        topk_idx, topk_weights, expert_counts, max_vio = self.router(x_flat)

        if num_tokens == 0:
            zero_out = x_flat.new_empty((0, self.hidden_size)).reshape(orig_shape)
            return MoELayerOutput(
                hidden_states=zero_out,
                topk_idx=topk_idx,
                topk_weights=topk_weights,
                expert_counts=expert_counts,
                max_vio=max_vio,
            )

        flat_experts = topk_idx.reshape(-1)
        flat_weights = topk_weights.reshape(-1)
        flat_token_ids = torch.arange(
            num_tokens,
            device=x_flat.device,
            dtype=torch.long,
        ).repeat_interleave(self.top_k)

        sort_order = torch.argsort(flat_experts, stable=True)
        sorted_experts = flat_experts.index_select(0, sort_order)
        sorted_token_ids = flat_token_ids.index_select(0, sort_order)
        sorted_weights = flat_weights.index_select(0, sort_order)
        sorted_x = x_flat.index_select(0, sorted_token_ids)

        counts = torch.bincount(sorted_experts, minlength=self.num_experts)
        offs = torch.cumsum(counts, dim=0).to(dtype=torch.int32)

        gate_up = grouped_mm_or_eager(
            sorted_x,
            self.gate_up_proj.transpose(-2, -1),
            offs,
            force_eager=self.config.force_eager_grouped_mm,
        )
        gate, up = gate_up.chunk(2, dim=-1)
        act = clamped_swiglu(
            gate,
            up,
            clamp_limit=self.config.swiglu_clamp_limit if self.config.use_clamped_swiglu else None,
            gate_clamp_min=self.config.swiglu_gate_clamp_min,
        )
        expert_out = grouped_mm_or_eager(
            act,
            self.down_proj.transpose(-2, -1),
            offs,
            force_eager=self.config.force_eager_grouped_mm,
        )

        weighted_out = expert_out * sorted_weights.unsqueeze(-1).to(dtype=expert_out.dtype)
        output_flat = torch.zeros(
            (num_tokens, self.hidden_size),
            device=x_flat.device,
            dtype=weighted_out.dtype,
        ).index_add(0, sorted_token_ids, weighted_out)

        return MoELayerOutput(
            hidden_states=output_flat.reshape(orig_shape),
            topk_idx=topk_idx,
            topk_weights=topk_weights,
            expert_counts=expert_counts,
            max_vio=max_vio,
        )


__all__ = [
    "MoELayerConfig",
    "MoELayerOutput",
    "NativeMoELayer",
    "NativeMoERouter",
    "RouterReplay",
    "RouterReplayMode",
    "ScoringFunc",
    "build_router_replay_context_fn",
    "clamped_swiglu",
    "grouped_mm_or_eager",
    "set_global_router_replay_mode",
]
