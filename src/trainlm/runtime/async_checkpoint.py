"""Bounded single-worker asynchronous checkpoint staging and disk serialization."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor
from copy import deepcopy
from typing import Any

try:
    import torch
except ModuleNotFoundError:  # pragma: no cover - optional pure-Python fallback
    torch = None  # type: ignore[assignment]


class AsyncCheckpointWriter:
    """Snapshot host checkpoint payloads safely and serialize on one background thread.

    CUDA tensors are staged into reusable pinned CPU buffers on a dedicated D2H
    stream synchronized before returning to the training loop, while CPU and TPU
    tensors are cloned to independent host storage. Only one disk write can run
    at a time; any active save is awaited and its exceptions propagated before
    staging a subsequent checkpoint or completing trainer shutdown.
    """

    def __init__(self) -> None:
        self._executor: ThreadPoolExecutor | None = None
        self._pending_future: Future[Any] | None = None
        self._pinned_pool: dict[tuple[Any, ...], Any] = {}
        self._cuda_streams: dict[Any, Any] = {}

    def _ensure_executor(self) -> ThreadPoolExecutor:
        if self._executor is None:
            self._executor = ThreadPoolExecutor(
                max_workers=1,
                thread_name_prefix="trainlm-ckpt-writer",
            )
        return self._executor

    def _cuda_stream_for(self, device: Any) -> Any:
        stream = self._cuda_streams.get(device)
        if stream is None:
            stream = torch.cuda.Stream(device=device)
            self._cuda_streams[device] = stream
        return stream

    def _alloc_pinned_cpu_buffer(self, shape: Any, dtype: Any, key_path: tuple[Any, ...]) -> Any:
        assert torch is not None
        cached = self._pinned_pool.get(key_path)
        if cached is not None and cached.shape == shape and cached.dtype == dtype:
            return cached
        try:
            buf = torch.empty(shape, dtype=dtype, device="cpu", pin_memory=True)
        except (RuntimeError, NotImplementedError, TypeError):
            buf = torch.empty(shape, dtype=dtype, device="cpu")
        self._pinned_pool[key_path] = buf
        return buf

    def snapshot_payload(self, payload: Any) -> Any:
        """Flush any active write, then capture an isolated host copy of ``payload``."""
        self.flush()
        if payload is None or torch is None:
            return deepcopy(payload)

        used_streams: dict[Any, Any] = {}
        cuda_keepalive: list[Any] = []

        def _clone_value(value: Any, key_path: tuple[Any, ...]) -> Any:
            if isinstance(value, torch.Tensor):
                detached = value.detach()
                dev_type = getattr(getattr(detached, "device", None), "type", "cpu")
                if dev_type == "cuda":
                    device = detached.device
                    stream = used_streams.get(device)
                    if stream is None:
                        stream = self._cuda_stream_for(device)
                        stream.wait_stream(torch.cuda.current_stream(device))
                        used_streams[device] = stream
                    with torch.cuda.stream(stream):
                        src = detached if detached.is_contiguous() else detached.contiguous()
                        cuda_keepalive.append(src)
                        dst = self._alloc_pinned_cpu_buffer(src.shape, src.dtype, key_path)
                        dst.copy_(src, non_blocking=True)
                    return dst
                return detached.cpu().clone()
            if isinstance(value, dict):
                return {
                    k: _clone_value(v, (*key_path, k))
                    for k, v in value.items()
                }
            if isinstance(value, Mapping):
                return {
                    k: _clone_value(v, (*key_path, k))
                    for k, v in value.items()
                }
            if isinstance(value, tuple):
                return tuple(
                    _clone_value(item, (*key_path, idx))
                    for idx, item in enumerate(value)
                )
            if isinstance(value, list):
                return [
                    _clone_value(item, (*key_path, idx))
                    for idx, item in enumerate(value)
                ]
            if isinstance(value, bytearray):
                return bytearray(value)
            return deepcopy(value)

        snapshot = _clone_value(payload, ())
        for stream in used_streams.values():
            stream.synchronize()
        cuda_keepalive.clear()
        return snapshot

    def submit(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Future[Any]:
        """Flush any prior pending write, then run ``fn`` on the single writer thread."""
        self.flush()
        executor = self._ensure_executor()
        future = executor.submit(fn, *args, **kwargs)
        self._pending_future = future
        return future

    def flush(self) -> None:
        """Wait for any pending background write and propagate any failure."""
        future = self._pending_future
        if future is None:
            return
        self._pending_future = None
        future.result()

    def close(self, *, raise_on_error: bool = True) -> None:
        """Flush pending writes and shut down the background writer thread."""
        try:
            if raise_on_error:
                self.flush()
            else:
                future = self._pending_future
                self._pending_future = None
                if future is not None:
                    try:
                        future.result()
                    except BaseException:
                        pass
        finally:
            executor = self._executor
            self._executor = None
            if executor is not None:
                executor.shutdown(wait=True)
            self._pinned_pool.clear()
            self._cuda_streams.clear()
