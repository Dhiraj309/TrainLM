"""2D ``(dp, tp)`` parallelism, Context Parallelism validator, CPU activation offload & VRAM estimator.

Provides pure-PyTorch distributed planning and execution helpers:
- ``Parallel2DConfig`` & ``build_2d_mesh_plan`` / ``init_2d_device_mesh`` (PyTorch ``DeviceMesh``)
- ``validate_context_parallel_config`` (optional CP stub & divisibility validator)
- ``build_tp_parallelize_plan`` & ``apply_2d_parallel`` (TP first via ``parallelize_module``,
  then FSDP2 ``fully_shard`` bottom-up on ``mesh["dp"]``)
- ``cpu_activation_offload`` (pinned-CPU ``torch.autograd.graph.saved_tensors_hooks``)
- ``estimate_training_vram_gb`` (pure-math per-layer VRAM estimator for ``1x_l40s``,
  ``4x_l40s``, ``2x_rtx_pro_6000_we``, and ``2x_rtx_5090``)
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
import inspect
from typing import Any, Literal

import torch
import torch.nn as nn


@dataclass(frozen=True, slots=True)
class HardwareProfile:
    """Target GPU cluster geometry for pre-flight VRAM estimation."""

    name: str
    num_gpus: int
    vram_per_gpu_gb: float
    gpu_name: str
    sm_capability: tuple[int, int]
    interconnect: str = "pcie"


HARDWARE_PROFILES: dict[str, HardwareProfile] = {
    "1x_l40s": HardwareProfile(
        name="1x_l40s",
        num_gpus=1,
        vram_per_gpu_gb=48.0,
        gpu_name="NVIDIA L40S",
        sm_capability=(8, 9),
        interconnect="pcie",
    ),
    "4x_l40s": HardwareProfile(
        name="4x_l40s",
        num_gpus=4,
        vram_per_gpu_gb=48.0,
        gpu_name="NVIDIA L40S",
        sm_capability=(8, 9),
        interconnect="pcie",
    ),
    "2x_rtx_pro_6000_we": HardwareProfile(
        name="2x_rtx_pro_6000_we",
        num_gpus=2,
        vram_per_gpu_gb=96.0,
        gpu_name="NVIDIA RTX PRO 6000 WE",
        sm_capability=(12, 0),
        interconnect="pcie",
    ),
    "2x_rtx_5090": HardwareProfile(
        name="2x_rtx_5090",
        num_gpus=2,
        vram_per_gpu_gb=32.0,
        gpu_name="NVIDIA RTX 5090",
        sm_capability=(12, 0),
        interconnect="pcie",
    ),
}


def _require_pos_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}.")
    return value


@dataclass(frozen=True, slots=True)
class Parallel2DConfig:
    """Configuration for 2D ``(dp, tp)`` (plus optional ``cp``) hybrid parallelism."""

    dp_size: int = 1
    tp_size: int = 1
    cp_size: int = 1
    sequence_parallel: bool = False
    loss_parallel: bool = False
    reshard_after_forward: bool = True
    activation_offload: bool = False

    def __post_init__(self) -> None:
        _require_pos_int("dp_size", self.dp_size)
        _require_pos_int("tp_size", self.tp_size)
        _require_pos_int("cp_size", self.cp_size)
        if self.sequence_parallel and self.tp_size <= 1:
            raise ValueError("sequence_parallel=True requires tp_size > 1.")
        if self.loss_parallel and self.tp_size <= 1:
            raise ValueError("loss_parallel=True requires tp_size > 1.")

    @property
    def world_size(self) -> int:
        return int(self.dp_size * self.tp_size * self.cp_size)


@dataclass(frozen=True, slots=True)
class ContextParallelValidation:
    """Validation result for optional Context Parallelism (``cp``) configuration."""

    enabled: bool
    cp_size: int
    supported: bool
    message: str


def validate_context_parallel_config(
    cp_size: int,
    *,
    seq_len: int | None = None,
    num_kv_heads: int | None = None,
    tp_size: int = 1,
    strict: bool = False,
) -> ContextParallelValidation:
    """Validate optional Context Parallelism (``cp``) parameters and divisibility rules."""
    _require_pos_int("cp_size", cp_size)
    _require_pos_int("tp_size", tp_size)
    if cp_size == 1:
        return ContextParallelValidation(
            enabled=False,
            cp_size=1,
            supported=True,
            message="Context parallelism disabled (cp_size=1).",
        )
    if seq_len is not None:
        _require_pos_int("seq_len", seq_len)
        if seq_len % (2 * cp_size) != 0:
            raise ValueError(
                f"Context parallelism requires seq_len ({seq_len}) divisible by "
                f"2 * cp_size ({2 * cp_size}) for load-balanced causal ring/zigzag attention."
            )
    if num_kv_heads is not None:
        _require_pos_int("num_kv_heads", num_kv_heads)
        if tp_size > 1 and num_kv_heads % tp_size != 0:
            raise ValueError(
                f"num_kv_heads ({num_kv_heads}) must be divisible by tp_size ({tp_size})."
            )
    msg = (
        f"Context parallelism (cp_size={cp_size}) mesh configuration validated; "
        "ring-attention execution hook is a stub in TrainLM v2 (set cp_size=1 for standard 2D runs)."
    )
    if strict:
        raise NotImplementedError(msg)
    return ContextParallelValidation(
        enabled=True,
        cp_size=cp_size,
        supported=False,
        message=msg,
    )


@dataclass(frozen=True, slots=True)
class Mesh2DPlan:
    """Planned ``DeviceMesh`` geometry for 2D ``(dp, tp)`` or 3D ``(dp, cp, tp)``."""

    world_size: int
    mesh_shape: tuple[int, ...]
    mesh_dim_names: tuple[str, ...]
    dp_size: int
    tp_size: int
    cp_size: int
    sequence_parallel: bool
    loss_parallel: bool


def build_2d_mesh_plan(
    world_size: int,
    config: Parallel2DConfig,
    *,
    seq_len: int | None = None,
    num_kv_heads: int | None = None,
) -> Mesh2DPlan:
    """Validate ``world_size`` against ``config`` and return a concrete mesh plan."""
    _require_pos_int("world_size", world_size)
    expected = config.world_size
    if world_size != expected:
        raise ValueError(
            f"world_size ({world_size}) must equal dp_size * tp_size * cp_size "
            f"({config.dp_size} * {config.tp_size} * {config.cp_size} = {expected})."
        )
    if config.cp_size > 1:
        validate_context_parallel_config(
            config.cp_size,
            seq_len=seq_len,
            num_kv_heads=num_kv_heads,
            tp_size=config.tp_size,
            strict=False,
        )
        mesh_shape: tuple[int, ...] = (config.dp_size, config.cp_size, config.tp_size)
        mesh_dim_names: tuple[str, ...] = ("dp", "cp", "tp")
    else:
        mesh_shape = (config.dp_size, config.tp_size)
        mesh_dim_names = ("dp", "tp")
    return Mesh2DPlan(
        world_size=world_size,
        mesh_shape=mesh_shape,
        mesh_dim_names=mesh_dim_names,
        dp_size=config.dp_size,
        tp_size=config.tp_size,
        cp_size=config.cp_size,
        sequence_parallel=config.sequence_parallel,
        loss_parallel=config.loss_parallel,
    )


def init_2d_device_mesh(
    config: Parallel2DConfig,
    *,
    device_type: str | None = None,
    world_size: int | None = None,
) -> Any:
    """Initialize a PyTorch ``DeviceMesh`` with ``("dp", "tp")`` (or ``("dp", "cp", "tp")``)."""
    dist = getattr(torch, "distributed", None)
    if dist is None or not dist.is_initialized():
        raise RuntimeError(
            "init_2d_device_mesh requires torch.distributed to be initialized."
        )
    try:
        from torch.distributed.device_mesh import init_device_mesh  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError("torch.distributed.device_mesh.init_device_mesh is unavailable.") from exc

    ws = int(world_size) if world_size is not None else int(dist.get_world_size())
    plan = build_2d_mesh_plan(ws, config)
    dev_type = device_type or ("cuda" if torch.cuda.is_available() else "cpu")
    return init_device_mesh(
        dev_type,
        plan.mesh_shape,
        mesh_dim_names=plan.mesh_dim_names,
    )


def _find_decoder_blocks_with_prefixes(model: nn.Module) -> list[tuple[str, nn.Module]]:
    """Discover decoder transformer blocks structurally with their FQN prefixes."""
    root = getattr(model, "_orig_mod", model)
    containers: list[tuple[str, nn.Module]] = [("", root)]
    for attr in ("model", "transformer", "backbone", "decoder"):
        sub = getattr(root, attr, None)
        if isinstance(sub, nn.Module) and sub is not root:
            containers.append((attr, sub))

    for base_prefix, container in containers:
        for attr in ("layers", "h", "blocks", "prelude_layers", "core_layers", "coda_layers"):
            candidate = getattr(container, attr, None)
            if isinstance(candidate, nn.ModuleList) and len(candidate) > 0:
                prefix = f"{base_prefix}.{attr}" if base_prefix else attr
                return [(f"{prefix}.{i}", blk) for i, blk in enumerate(candidate)]
    return []


def build_tp_parallelize_plan(
    model: nn.Module,
    *,
    sequence_parallel: bool = False,
) -> dict[str, Any]:
    """Build a PyTorch ``parallelize_module`` TP plan by inspecting decoder blocks structurally.

    Supports HF Qwen3 / Llama / OLMoE (``self_attn.{q,k,v,o}_proj``, ``mlp.{gate,up,down}_proj``)
    and TrainLM decoder blocks (``attention.*`` / ``self_attn.qkv_proj`` / ``mlp.gate_up_proj``).
    """
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module.")
    try:
        from torch.distributed.tensor import Shard  # type: ignore[import-not-found]
        from torch.distributed.tensor.parallel import (  # type: ignore[import-not-found]
            ColwiseParallel,
            RowwiseParallel,
            SequenceParallel,
        )
    except ImportError as exc:
        raise RuntimeError(
            "PyTorch tensor parallel styles (torch.distributed.tensor.parallel) are unavailable."
        ) from exc

    plan: dict[str, Any] = {}
    blocks = _find_decoder_blocks_with_prefixes(model)

    def _make_colwise() -> Any:
        if sequence_parallel:
            return ColwiseParallel(input_layouts=Shard(1))
        return ColwiseParallel()

    def _make_rowwise() -> Any:
        if sequence_parallel:
            return RowwiseParallel(output_layouts=Shard(1))
        return RowwiseParallel()

    for block_prefix, block in blocks:
        # Attention projections
        for attn_attr in ("self_attn", "attention", "attn"):
            attn = getattr(block, attn_attr, None)
            if not isinstance(attn, nn.Module):
                continue
            attn_prefix = f"{block_prefix}.{attn_attr}"
            for col_attr in ("q_proj", "k_proj", "v_proj", "qkv_proj", "c_attn"):
                if isinstance(getattr(attn, col_attr, None), nn.Linear):
                    plan[f"{attn_prefix}.{col_attr}"] = _make_colwise()
            for row_attr in ("o_proj", "out_proj", "c_proj"):
                if isinstance(getattr(attn, row_attr, None), nn.Linear):
                    plan[f"{attn_prefix}.{row_attr}"] = _make_rowwise()
            break

        # Dense MLP projections
        for mlp_attr in ("mlp", "feed_forward", "ffn"):
            mlp = getattr(block, mlp_attr, None)
            if not isinstance(mlp, nn.Module):
                continue
            mlp_prefix = f"{block_prefix}.{mlp_attr}"
            for col_attr in ("gate_proj", "up_proj", "gate_up_proj", "w1", "w3", "fc1"):
                if isinstance(getattr(mlp, col_attr, None), nn.Linear):
                    plan[f"{mlp_prefix}.{col_attr}"] = _make_colwise()
            for row_attr in ("down_proj", "w2", "fc2"):
                if isinstance(getattr(mlp, row_attr, None), nn.Linear):
                    plan[f"{mlp_prefix}.{row_attr}"] = _make_rowwise()
            break

        if sequence_parallel:
            for norm_attr in (
                "input_layernorm",
                "post_attention_layernorm",
                "attn_norm",
                "ffn_norm",
                "ln_1",
                "ln_2",
            ):
                if isinstance(getattr(block, norm_attr, None), nn.Module):
                    plan[f"{block_prefix}.{norm_attr}"] = SequenceParallel()

    if sequence_parallel:
        root = getattr(model, "_orig_mod", model)
        for base_prefix, container in (
            ("model", getattr(root, "model", None)),
            ("transformer", getattr(root, "transformer", None)),
            ("", root),
        ):
            if not isinstance(container, nn.Module):
                continue
            for norm_attr in ("norm", "final_layernorm", "ln_f"):
                if isinstance(getattr(container, norm_attr, None), nn.Module):
                    fqn = f"{base_prefix}.{norm_attr}" if base_prefix else norm_attr
                    plan[fqn] = SequenceParallel()
                    break

    return plan


def apply_2d_parallel(
    model: nn.Module,
    mesh: Any,
    config: Parallel2DConfig,
    *,
    tp_plan: Mapping[str, Any] | None = None,
    mixed_precision_bf16: bool = False,
) -> nn.Module:
    """Apply 2D parallelism in canonical order: TP on ``mesh['tp']`` first, then FSDP2 on ``mesh['dp']``."""
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module.")

    if config.cp_size > 1:
        validate_context_parallel_config(config.cp_size, tp_size=config.tp_size, strict=True)

    # Step 1: Tensor Parallelism on mesh["tp"]
    if config.tp_size > 1:
        try:
            from torch.distributed.tensor.parallel import (  # type: ignore[import-not-found]
                parallelize_module,
            )
        except ImportError as exc:
            raise RuntimeError(
                "torch.distributed.tensor.parallel.parallelize_module is unavailable."
            ) from exc
        tp_mesh = mesh["tp"]
        resolved_plan = (
            dict(tp_plan)
            if tp_plan is not None
            else build_tp_parallelize_plan(
                model, sequence_parallel=config.sequence_parallel
            )
        )
        if not resolved_plan:
            raise ValueError(
                "build_tp_parallelize_plan found no TP-eligible Linear layers on model; "
                "pass an explicit tp_plan mapping."
            )
        parallelize_module(model, tp_mesh, resolved_plan)

    # Step 2: FSDP2 bottom-up on mesh["dp"]
    if config.dp_size > 1:
        try:
            from torch.distributed.fsdp import fully_shard  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "torch.distributed.fsdp.fully_shard is unavailable."
            ) from exc

        dp_mesh = mesh["dp"]
        mp_policy = None
        if mixed_precision_bf16:
            try:
                from torch.distributed.fsdp import (  # type: ignore[import-not-found]
                    MixedPrecisionPolicy,
                )

                mp_params = inspect.signature(MixedPrecisionPolicy).parameters
                mp_kwargs: dict[str, Any] = {}
                if "param_dtype" in mp_params:
                    mp_kwargs["param_dtype"] = torch.bfloat16
                if "reduce_dtype" in mp_params:
                    mp_kwargs["reduce_dtype"] = torch.float32
                mp_policy = MixedPrecisionPolicy(**mp_kwargs)
            except Exception:
                mp_policy = None

        fsdp_params = inspect.signature(fully_shard).parameters
        shard_kwargs: dict[str, Any] = {}
        if "mesh" in fsdp_params:
            shard_kwargs["mesh"] = dp_mesh
        if "reshard_after_forward" in fsdp_params:
            shard_kwargs["reshard_after_forward"] = bool(config.reshard_after_forward)
        if "mp_policy" in fsdp_params and mp_policy is not None:
            shard_kwargs["mp_policy"] = mp_policy

        for _prefix, block in _find_decoder_blocks_with_prefixes(model):
            fully_shard(block, **shard_kwargs)
        fully_shard(model, **shard_kwargs)

    return model


@contextmanager
def cpu_activation_offload(
    enabled: bool = True,
    *,
    pin_memory: bool = True,
    min_tensor_bytes: int = 0,
    stats: dict[str, int] | None = None,
) -> Iterator[dict[str, int]]:
    """Fine-grained pinned-CPU activation offloading via ``torch.autograd.graph.saved_tensors_hooks``.

    Leaves ``nn.Parameter`` tensors and tensors smaller than ``min_tensor_bytes`` untouched.
    On CUDA, copies saved activations to pinned host memory asynchronously and restores
    them to their original device during backward. On CPU, passes through cleanly while
    exercising the autograd hook lifecycle with exact forward/backward parity.
    """
    if min_tensor_bytes < 0:
        raise ValueError(f"min_tensor_bytes must be >= 0, got {min_tensor_bytes}.")

    counters: dict[str, int] = (
        stats
        if stats is not None
        else {"packed": 0, "offloaded": 0, "restored": 0, "skipped": 0}
    )
    for k in ("packed", "offloaded", "restored", "skipped"):
        counters.setdefault(k, 0)

    if not enabled:
        yield counters
        return

    def _pack_hook(tensor: torch.Tensor) -> tuple[bool, torch.device | None, torch.Tensor]:
        counters["packed"] += 1
        if isinstance(tensor, nn.Parameter):
            counters["skipped"] += 1
            return (False, None, tensor)
        nbytes = int(tensor.numel()) * int(tensor.element_size())
        if nbytes < min_tensor_bytes:
            counters["skipped"] += 1
            return (False, None, tensor)
        if tensor.device.type == "cuda":
            use_pin = bool(pin_memory) and torch.cuda.is_available()
            host = torch.empty(
                tensor.shape,
                dtype=tensor.dtype,
                device="cpu",
                pin_memory=use_pin,
            )
            host.copy_(tensor, non_blocking=use_pin)
            counters["offloaded"] += 1
            return (True, tensor.device, host)
        counters["skipped"] += 1
        return (False, tensor.device, tensor)

    def _unpack_hook(
        packed: tuple[bool, torch.device | None, torch.Tensor],
    ) -> torch.Tensor:
        was_offloaded, orig_device, buf = packed
        if was_offloaded and orig_device is not None:
            counters["restored"] += 1
            return buf.to(device=orig_device, non_blocking=bool(pin_memory))
        return buf

    with torch.autograd.graph.saved_tensors_hooks(_pack_hook, _unpack_hook):
        yield counters


@dataclass(frozen=True, slots=True)
class VRAMEstimate:
    """Per-GPU pre-flight VRAM breakdown in GiB."""

    hardware_profile: str
    num_gpus: int
    hardware_vram_gb: float
    student_params: int
    weights_gb: float
    teacher_gb: float
    gradients_gb: float
    optimizer_states_gb: float
    activations_gb: float
    overhead_gb: float
    total_per_gpu_gb: float
    fits_hardware: bool
    headroom_gb: float


_BYTES_PER_GIB = float(1024 ** 3)


def estimate_training_vram_gb(
    *,
    num_layers: int,
    hidden_size: int,
    intermediate_size: int,
    vocab_size: int,
    num_attention_heads: int | None = None,
    num_key_value_heads: int | None = None,
    head_dim: int | None = None,
    tie_word_embeddings: bool = False,
    batch_size: int = 1,
    seq_len: int = 2048,
    hardware_profile: str = "1x_l40s",
    parallel_config: Parallel2DConfig | None = None,
    dp_size: int | None = None,
    tp_size: int | None = None,
    optimizer: Literal["hybrid_muon_adamw", "adamw"] = "hybrid_muon_adamw",
    param_bytes: float = 2.0,
    grad_bytes: float = 2.0,
    muon_state_bytes: float = 2.0,
    adam_state_bytes: float = 8.0,
    fp32_master_weights: bool = False,
    fsdp_sharding: bool = True,
    grad_checkpointing: bool = True,
    activation_offload: bool = False,
    sequence_parallel: bool = False,
    teacher_params: int = 0,
    teacher_bytes_per_param: float = 2.0,
    teacher_sharded: bool = False,
    chunked_loss_tokens: int = 1024,
    overhead_gb: float = 1.5,
) -> VRAMEstimate:
    """Pure-math per-layer pre-flight VRAM estimator (GiB per GPU).

    Explicitly separates 2D Muon parameters (1 momentum buffer) from 1D / embedding /
    ``lm_head`` AdamW parameters (2 FP32 moments) under ``optimizer="hybrid_muon_adamw"``.
    """
    if hardware_profile not in HARDWARE_PROFILES:
        raise ValueError(
            f"Unknown hardware_profile={hardware_profile!r}; expected one of "
            f"{tuple(HARDWARE_PROFILES.keys())}."
        )
    profile = HARDWARE_PROFILES[hardware_profile]
    _require_pos_int("num_layers", num_layers)
    _require_pos_int("hidden_size", hidden_size)
    _require_pos_int("intermediate_size", intermediate_size)
    _require_pos_int("vocab_size", vocab_size)
    _require_pos_int("batch_size", batch_size)
    _require_pos_int("seq_len", seq_len)
    if teacher_params < 0:
        raise ValueError(f"teacher_params must be >= 0, got {teacher_params}.")
    if optimizer not in ("hybrid_muon_adamw", "adamw"):
        raise ValueError(
            f"Unsupported optimizer={optimizer!r}; expected 'hybrid_muon_adamw' or 'adamw'."
        )

    if parallel_config is not None:
        dp = parallel_config.dp_size
        tp = parallel_config.tp_size
        sp = parallel_config.sequence_parallel or sequence_parallel
        offload = parallel_config.activation_offload or activation_offload
    else:
        tp = _require_pos_int("tp_size", tp_size) if tp_size is not None else 1
        dp = (
            _require_pos_int("dp_size", dp_size)
            if dp_size is not None
            else max(1, profile.num_gpus // tp)
        )
        sp = bool(sequence_parallel)
        offload = bool(activation_offload)

    if dp * tp > profile.num_gpus:
        raise ValueError(
            f"dp_size * tp_size ({dp} * {tp} = {dp * tp}) exceeds "
            f"hardware_profile {hardware_profile!r} GPU count ({profile.num_gpus})."
        )

    n_heads = num_attention_heads if num_attention_heads is not None else max(1, hidden_size // 128)
    n_kv = num_key_value_heads if num_key_value_heads is not None else n_heads
    h_dim = head_dim if head_dim is not None else max(1, hidden_size // n_heads)
    q_dim = n_heads * h_dim
    kv_dim = n_kv * h_dim

    # Per-layer parameter count: 2D matrices (Muon-eligible) vs 1D norms (AdamW)
    attn_2d_per_layer = (
        hidden_size * q_dim
        + 2 * hidden_size * kv_dim
        + q_dim * hidden_size
    )
    mlp_2d_per_layer = 3 * hidden_size * intermediate_size  # SwiGLU gate/up/down
    norm_1d_per_layer = 2 * hidden_size + 2 * h_dim  # pre/post RMSNorm + QK norms

    muon_2d_params = num_layers * (attn_2d_per_layer + mlp_2d_per_layer)
    embed_params = vocab_size * hidden_size
    lm_head_params = 0 if tie_word_embeddings else vocab_size * hidden_size
    non_muon_params = embed_params + lm_head_params + num_layers * norm_1d_per_layer + hidden_size
    student_params = int(muon_2d_params + non_muon_params)

    # Sharding divisors
    param_shard_div = float(dp * tp) if fsdp_sharding else float(tp)
    grad_shard_div = float(dp * tp) if fsdp_sharding else float(tp)
    opt_shard_div = float(dp * tp) if fsdp_sharding else float(tp)

    weights_bytes = (student_params * float(param_bytes)) / param_shard_div
    grads_bytes = (student_params * float(grad_bytes)) / grad_shard_div

    if optimizer == "hybrid_muon_adamw":
        opt_total_bytes = (
            muon_2d_params * float(muon_state_bytes)
            + non_muon_params * float(adam_state_bytes)
        )
    else:
        opt_total_bytes = student_params * float(adam_state_bytes)
    if fp32_master_weights:
        opt_total_bytes += student_params * 4.0
    opt_bytes = opt_total_bytes / opt_shard_div

    # Optional frozen teacher memory
    if teacher_params > 0:
        teacher_div = float(dp * tp) if teacher_sharded else 1.0
        teacher_bytes = (float(teacher_params) * float(teacher_bytes_per_param)) / teacher_div
    else:
        teacher_bytes = 0.0

    # Per-layer activation memory (BF16 = 2 bytes/element)
    act_elem_bytes = 2.0
    tokens_b_s = float(batch_size * seq_len)
    sp_div = float(tp) if (sp and tp > 1) else 1.0
    tp_div = float(tp)

    # Boundary residual stream stored at each checkpointed layer
    boundary_per_layer_bytes = (tokens_b_s * float(hidden_size) * act_elem_bytes) / sp_div
    # Working activations inside one transformer layer (attention QKV/O + SwiGLU gate/up/act)
    working_layer_bytes = (
        tokens_b_s
        * (
            float(4 * hidden_size + 2 * kv_dim) / tp_div
            + float(3 * intermediate_size) / tp_div
        )
        * act_elem_bytes
    )
    if grad_checkpointing:
        stored_layers_bytes = float(num_layers) * boundary_per_layer_bytes
        if offload:
            # Saved boundary tensors live on pinned CPU RAM; only ~1 working layer stays on GPU.
            stored_layers_bytes *= 0.1
        act_bytes = stored_layers_bytes + working_layer_bytes
    else:
        full_layers_bytes = float(num_layers) * (boundary_per_layer_bytes + working_layer_bytes)
        if offload:
            full_layers_bytes *= 0.15
        act_bytes = full_layers_bytes

    # Chunked output logits working buffer (never full [B, S, V] FP32)
    chunk_toks = min(int(batch_size * seq_len), max(1, int(chunked_loss_tokens)))
    logits_buf_bytes = float(chunk_toks * vocab_size) * 4.0 / tp_div
    act_bytes += logits_buf_bytes

    weights_gb = weights_bytes / _BYTES_PER_GIB
    teacher_gb = teacher_bytes / _BYTES_PER_GIB
    gradients_gb = grads_bytes / _BYTES_PER_GIB
    optimizer_states_gb = opt_bytes / _BYTES_PER_GIB
    activations_gb = act_bytes / _BYTES_PER_GIB
    overhead_val = float(overhead_gb)

    total_per_gpu_gb = (
        weights_gb
        + teacher_gb
        + gradients_gb
        + optimizer_states_gb
        + activations_gb
        + overhead_val
    )
    headroom_gb = profile.vram_per_gpu_gb - total_per_gpu_gb
    return VRAMEstimate(
        hardware_profile=profile.name,
        num_gpus=profile.num_gpus,
        hardware_vram_gb=profile.vram_per_gpu_gb,
        student_params=student_params,
        weights_gb=round(weights_gb, 4),
        teacher_gb=round(teacher_gb, 4),
        gradients_gb=round(gradients_gb, 4),
        optimizer_states_gb=round(optimizer_states_gb, 4),
        activations_gb=round(activations_gb, 4),
        overhead_gb=round(overhead_val, 4),
        total_per_gpu_gb=round(total_per_gpu_gb, 4),
        fits_hardware=total_per_gpu_gb < profile.vram_per_gpu_gb,
        headroom_gb=round(headroom_gb, 4),
    )


__all__ = [
    "ContextParallelValidation",
    "HARDWARE_PROFILES",
    "HardwareProfile",
    "Mesh2DPlan",
    "Parallel2DConfig",
    "VRAMEstimate",
    "apply_2d_parallel",
    "build_2d_mesh_plan",
    "build_tp_parallelize_plan",
    "cpu_activation_offload",
    "estimate_training_vram_gb",
    "init_2d_device_mesh",
    "validate_context_parallel_config",
]
