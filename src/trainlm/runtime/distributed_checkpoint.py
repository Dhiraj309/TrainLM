"""Distributed (DCP) checkpoint save/load helpers with a registered Gloo group.

``dcp`` runs its planning collectives (``gather_object`` / ``all_reduce`` of
write plans) on a process group. That group must be registered in the current
process; the default NCCL group is unsuitable for object collectives and an
unregistered group raises ``ValueError: Group ... is not registered``. We use
one cached, dedicated Gloo group and fall back to synchronous ``dcp.save`` on
the default group when none can be created.
"""

from __future__ import annotations

import inspect
import os
from pathlib import Path
from typing import Any

_GLOO_GROUP: Any | None = None
_GLOO_GROUP_WORLD: int | None = None


def _dist() -> Any | None:
    try:
        import torch.distributed as dist
    except ImportError:  # pragma: no cover
        return None
    if not (dist.is_available() and dist.is_initialized()):
        return None
    return dist


def _is_registered(dist: Any, group: Any) -> bool:
    if group is None:
        return False
    try:
        dist.get_rank(group)
        return True
    except Exception:
        return False


def get_dcp_process_group() -> Any | None:
    """Return a cached, registered Gloo group (collective on first call)."""

    global _GLOO_GROUP, _GLOO_GROUP_WORLD
    dist = _dist()
    if dist is None:
        return None
    world = int(dist.get_world_size())
    if _GLOO_GROUP is not None and _GLOO_GROUP_WORLD == world and _is_registered(
        dist, _GLOO_GROUP
    ):
        return _GLOO_GROUP
    _GLOO_GROUP = None
    try:
        group = dist.new_group(backend="gloo")
    except Exception:
        return None
    if not _is_registered(dist, group):
        return None
    _GLOO_GROUP, _GLOO_GROUP_WORLD = group, world
    return group


def reset_dcp_process_group() -> None:
    global _GLOO_GROUP, _GLOO_GROUP_WORLD
    _GLOO_GROUP, _GLOO_GROUP_WORLD = None, None


def wait_for_checkpoint_future(future: Any | None) -> None:
    if future is not None:
        future.result()


def _ensure_dir(path: Path, group: Any | None) -> None:
    dist = _dist()
    rank = int(dist.get_rank()) if dist is not None else 0
    if rank == 0:
        os.makedirs(path, exist_ok=True)
    if dist is not None:
        dist.barrier(group=group) if group is not None else dist.barrier()


def save_distributed_checkpoint(
    state: dict[str, Any],
    checkpoint_dir: str | Path,
    *,
    async_save: bool = False,
    previous_future: Any | None = None,
) -> Any | None:
    """Save ``state`` with DCP. Returns an async future (or ``None`` when sync).

    Any ``previous_future`` is awaited first. Async saves are used only when a
    registered Gloo group is available; otherwise the save is synchronous.
    """

    import torch.distributed.checkpoint as dcp  # type: ignore[import-not-found]

    wait_for_checkpoint_future(previous_future)
    checkpoint_dir = Path(checkpoint_dir)
    group = get_dcp_process_group()
    _ensure_dir(checkpoint_dir, group)

    async_fn = getattr(dcp, "async_save", None)
    if async_save and callable(async_fn) and group is not None:
        params = inspect.signature(async_fn).parameters
        kwargs: dict[str, Any] = {}
        if "checkpoint_id" in params:
            kwargs["checkpoint_id"] = str(checkpoint_dir)
        if "process_group" in params:
            kwargs["process_group"] = group
        return async_fn(state, **kwargs)

    params = inspect.signature(dcp.save).parameters
    kwargs = {}
    if "checkpoint_id" in params:
        kwargs["checkpoint_id"] = str(checkpoint_dir)
    if "process_group" in params:
        kwargs["process_group"] = group  # None -> default group
    dcp.save(state, **kwargs)
    return None


def load_distributed_checkpoint(
    state: dict[str, Any], checkpoint_dir: str | Path
) -> None:
    import torch.distributed.checkpoint as dcp  # type: ignore[import-not-found]

    dist = _dist()
    params = inspect.signature(dcp.load).parameters
    kwargs: dict[str, Any] = {}
    if "checkpoint_id" in params:
        kwargs["checkpoint_id"] = str(checkpoint_dir)
    if "no_dist" in params:
        kwargs["no_dist"] = dist is None
    if dist is not None and "process_group" in params:
        kwargs["process_group"] = get_dcp_process_group()
    dcp.load(state, **kwargs)


__all__ = [
    "get_dcp_process_group",
    "load_distributed_checkpoint",
    "reset_dcp_process_group",
    "save_distributed_checkpoint",
    "wait_for_checkpoint_future",
]
