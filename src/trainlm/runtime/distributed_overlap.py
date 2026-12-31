"""Multi-device DDP overlap and FSDP2 (``fully_shard``) model wrapping helpers."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal
import warnings

import torch
from torch import nn

_LOOPED_MAX_DDP_PARAMS = 1_000_000_000


@dataclass(frozen=True, slots=True)
class DistributedWrapResult:
    """Summary of multi-device DDP/FSDP2 model wrapping."""

    strategy: str
    wrapped: bool
    sharded_blocks: int = 0
    reason: str | None = None


def _is_distributed_ready() -> tuple[bool, int]:
    dist = getattr(torch, "distributed", None)
    if dist is None or not callable(getattr(dist, "is_available", None)) or not dist.is_available():
        return False, 1
    if not callable(getattr(dist, "is_initialized", None)) or not dist.is_initialized():
        return False, 1
    world_size = int(dist.get_world_size())
    return world_size > 1, world_size


def _is_looped_model(model: nn.Module) -> bool:
    """Detect looped-depth prelude/core/coda models structurally without family name guesses."""
    unwrapped = getattr(model, "_orig_mod", model)
    for root in (unwrapped, *unwrapped.children()):
        core = getattr(root, "core_layers", None)
        if isinstance(core, nn.ModuleList) and len(core) > 0:
            return True
    cfg = getattr(unwrapped, "config", None)
    return (
        cfg is not None
        and getattr(cfg, "num_core_layers", None) is not None
        and getattr(cfg, "num_loop_iterations", None) is not None
    )


def _unique_param_count(model: nn.Module) -> int:
    unwrapped = getattr(model, "_orig_mod", model)
    return sum({id(p): p.numel() for p in unwrapped.parameters()}.values())


def resolve_distributed_strategy(
    model: nn.Module,
    strategy: Literal["auto", "ddp", "fsdp2", "none"] = "auto",
    *,
    warn_on_looped_fsdp2: bool = True,
) -> Literal["ddp", "fsdp2", "none"]:
    """Resolve ``distributed_strategy='auto'`` to ``ddp`` (``fsdp2`` only when explicitly requested)."""
    if strategy == "none":
        return "none"
    if strategy not in {"auto", "ddp", "fsdp2"}:
        raise ValueError(f"Unsupported distributed_strategy: {strategy!r}")

    is_looped = _is_looped_model(model)
    if strategy == "fsdp2":
        if warn_on_looped_fsdp2 and is_looped:
            warnings.warn(
                "distributed_strategy='fsdp2' on looped models causes R-times core_layers "
                "resharding and TPU compile graph breaks; prefer distributed_strategy='ddp' "
                "or 'auto' for <=1B looped models.",
                RuntimeWarning,
                stacklevel=2,
            )
        return "fsdp2"
    if strategy == "ddp":
        return "ddp"
    if is_looped and _unique_param_count(model) <= _LOOPED_MAX_DDP_PARAMS:
        return "ddp"
    ready, _ = _is_distributed_ready()
    # Measured on 2x RTX 5090: DDP outperforms FSDP2 for models that fit per
    # device, so ``auto`` selects DDP; FSDP2 is opt-in (``distributed_strategy="fsdp2"``).
    return "ddp" if ready else "none"


def _find_decoder_blocks(model: nn.Module) -> list[nn.Module]:
    """Locate repeated transformer block containers structurally without family name guesses."""
    block_attrs = ("layers", "h", "blocks", "prelude_layers", "core_layers", "coda_layers")
    found: list[nn.Module] = []
    for root in (model, *model.children()):
        for attr in block_attrs:
            candidate = getattr(root, attr, None)
            if isinstance(candidate, nn.ModuleList) and len(candidate) > 0:
                found.extend(candidate)
        if found:
            return found
    return found


def apply_distributed_data_parallel(
    model: nn.Module,
    *,
    device: torch.device | None = None,
    bucket_cap_mb: int = 64,
    gradient_as_bucket_view: bool = True,
    static_graph: bool = True,
) -> tuple[nn.Module, DistributedWrapResult]:
    """Wrap ``model`` in ``DistributedDataParallel`` with comm-compute overlap settings."""
    ready, world_size = _is_distributed_ready()
    if not ready:
        return model, DistributedWrapResult(
            strategy="none",
            wrapped=False,
            reason=f"distributed process group not active (world_size={world_size})",
        )
    from torch.nn.parallel import DistributedDataParallel as DDP

    kwargs: dict[str, Any] = {
        "bucket_cap_mb": bucket_cap_mb,
        "gradient_as_bucket_view": gradient_as_bucket_view,
        "static_graph": static_graph,
    }
    if static_graph and _is_looped_model(model):
        cfg = getattr(getattr(model, "_orig_mod", model), "config", None)
        min_l = getattr(cfg, "train_min_loops", None)
        max_l = getattr(cfg, "train_max_loops", None)
        sched = getattr(cfg, "loop_depth_schedule", None)
        stoch = float(getattr(cfg, "loop_stochastic_depth", 0.0) or 0.0)
        if (
            sched is not None
            or stoch > 0.0
            or (min_l is not None and max_l is not None and int(min_l) < int(max_l))
        ):
            kwargs["static_graph"] = False
    if device is not None and device.type == "cuda" and device.index is not None:
        kwargs["device_ids"] = [device.index]
        kwargs["output_device"] = device.index
    try:
        wrapped = DDP(model, **kwargs)
    except TypeError:
        kwargs.pop("static_graph", None)
        kwargs.pop("gradient_as_bucket_view", None)
        wrapped = DDP(model, **kwargs)
    return wrapped, DistributedWrapResult(strategy="ddp", wrapped=True)


def apply_fsdp2_fully_shard(
    model: nn.Module,
    *,
    mesh: Any | None = None,
    reshard_after_forward: bool = False,
    mixed_precision_bf16: bool = False,
    strict: bool = False,
) -> tuple[nn.Module, DistributedWrapResult]:
    """Apply PyTorch FSDP2 ``fully_shard`` bottom-up to transformer blocks and root model."""
    import inspect

    ready, world_size = _is_distributed_ready()
    if not ready:
        msg = f"distributed process group not active (world_size={world_size})"
        if strict:
            raise RuntimeError(f"FSDP2 requires an active distributed group: {msg}")
        return model, DistributedWrapResult(strategy="none", wrapped=False, reason=msg)
    try:
        from torch.distributed.fsdp import fully_shard  # type: ignore[import-not-found]
    except ImportError as exc:
        if strict:
            raise RuntimeError("FSDP2 torch.distributed.fsdp.fully_shard is unavailable.") from exc
        return model, DistributedWrapResult(
            strategy="none",
            wrapped=False,
            reason="torch.distributed.fsdp.fully_shard unavailable",
        )

    mp_policy = None
    if mixed_precision_bf16:
        try:
            from torch.distributed.fsdp import MixedPrecisionPolicy  # type: ignore[import-not-found]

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
    if "mesh" in fsdp_params and mesh is not None:
        shard_kwargs["mesh"] = mesh
    if "reshard_after_forward" in fsdp_params:
        shard_kwargs["reshard_after_forward"] = bool(reshard_after_forward)
    if "mp_policy" in fsdp_params and mp_policy is not None:
        shard_kwargs["mp_policy"] = mp_policy

    blocks = _find_decoder_blocks(model)
    sharded_blocks = 0
    for block in blocks:
        fully_shard(block, **shard_kwargs)
        sharded_blocks += 1
    # Wrap the inner base model (``model.model``) as its own FSDP group so that
    # calling ``base_model(...)`` directly (e.g. task training views) still
    # triggers the pre-forward all-gather of ``embed_tokens``. It keeps its
    # parameters unsharded after forward (``reshard_after_forward=False``) so a
    # tied ``lm_head`` that shares ``embed_tokens.weight`` in the outer root
    # group keeps seeing a materialized weight.
    inner = getattr(model, "model", None)
    if isinstance(inner, nn.Module) and inner is not model and inner not in blocks:
        inner_kwargs = dict(shard_kwargs)
        if "reshard_after_forward" in fsdp_params:
            inner_kwargs["reshard_after_forward"] = False
        fully_shard(inner, **inner_kwargs)
    # Untied lm_head gets its own group so direct lm_head(...) calls unshard.
    lm_head = getattr(model, "lm_head", None)
    if isinstance(lm_head, nn.Module) and isinstance(inner, nn.Module):
        embed_w = getattr(getattr(inner, "embed_tokens", None), "weight", None)
        head_w = getattr(lm_head, "weight", None)
        if head_w is not None and head_w is not embed_w:
            fully_shard(lm_head, **shard_kwargs)
    fully_shard(model, **shard_kwargs)
    return model, DistributedWrapResult(
        strategy="fsdp2",
        wrapped=True,
        sharded_blocks=sharded_blocks,
    )


def set_fsdp2_requires_gradient_sync(model: nn.Module, enabled: bool) -> bool:
    """Toggle FSDP2 gradient reduce-scatter sync across all sharded modules."""
    root = getattr(model, "_orig_mod", model)
    fn = getattr(root, "set_requires_gradient_sync", None)
    if callable(fn):
        try:
            fn(bool(enabled), recurse=True)
            return True
        except TypeError:
            pass
    toggled = False
    for mod in root.modules():
        mod_fn = getattr(mod, "set_requires_gradient_sync", None)
        if callable(mod_fn):
            try:
                mod_fn(bool(enabled), recurse=False)
            except TypeError:
                mod_fn(bool(enabled))
            toggled = True
    return toggled


def prepare_distributed_model(
    model: nn.Module,
    *,
    strategy: Literal["auto", "ddp", "fsdp2", "none"] = "auto",
    device: torch.device | None = None,
    bucket_cap_mb: int = 64,
    mesh: Any | None = None,
    reshard_after_forward: bool = False,
    mixed_precision_bf16: bool = False,
) -> tuple[nn.Module, DistributedWrapResult]:
    """Prepare ``model`` for multi-device training according to ``strategy``."""
    resolved = resolve_distributed_strategy(model, strategy, warn_on_looped_fsdp2=True)
    if resolved == "none":
        return model, DistributedWrapResult(strategy="none", wrapped=False, reason="disabled")
    ready, world_size = _is_distributed_ready()
    if not ready:
        if strategy == "fsdp2":
            raise RuntimeError(
                f"distributed_strategy='fsdp2' requires world_size > 1 (got {world_size})."
            )
        if strategy == "ddp":
            raise RuntimeError(
                f"distributed_strategy='ddp' requires world_size > 1 (got {world_size})."
            )
        return model, DistributedWrapResult(
            strategy="none",
            wrapped=False,
            reason=f"single-device or uninitialized distributed group (world_size={world_size})",
        )
    if resolved == "fsdp2":
        return apply_fsdp2_fully_shard(
            model,
            mesh=mesh,
            reshard_after_forward=reshard_after_forward,
            mixed_precision_bf16=mixed_precision_bf16,
            strict=True,
        )
    return apply_distributed_data_parallel(
        model,
        device=device,
        bucket_cap_mb=bucket_cap_mb,
    )
