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
    """Resolve ``distributed_strategy='auto'`` cleanly, preferring DDP for <=1B looped models."""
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
    return "ddp"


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
    bucket_cap_mb: int = 50,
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
    reshard_after_forward: bool = True,
    strict: bool = False,
) -> tuple[nn.Module, DistributedWrapResult]:
    """Apply PyTorch FSDP2 ``fully_shard`` to transformer blocks and root model."""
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

    blocks = _find_decoder_blocks(model)
    sharded_blocks = 0
    for block in blocks:
        fully_shard(block, reshard_after_forward=reshard_after_forward)
        sharded_blocks += 1
    fully_shard(model, reshard_after_forward=reshard_after_forward)
    return model, DistributedWrapResult(
        strategy="fsdp2",
        wrapped=True,
        sharded_blocks=sharded_blocks,
    )


def prepare_distributed_model(
    model: nn.Module,
    *,
    strategy: Literal["auto", "ddp", "fsdp2", "none"] = "auto",
    device: torch.device | None = None,
    bucket_cap_mb: int = 50,
    reshard_after_forward: bool = True,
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
            reshard_after_forward=reshard_after_forward,
            strict=True,
        )
    return apply_distributed_data_parallel(
        model,
        device=device,
        bucket_cap_mb=bucket_cap_mb,
    )
