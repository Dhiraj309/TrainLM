"""Decoupled thread-safe async rollout queue and worker adapters for Stage 4 RL post-training.

Pure Python standard-library implementation with zero required third-party dependencies.
Supports weight-version tracking (``policy_version``), configurable ``max_staleness_steps``
with ``"drop"`` or ``"flag"`` policies, bounded queue backpressure, a mockable
``RolloutWorkerBackend`` protocol, and an OpenAI-compatible ``vLLM`` HTTP server adapter
ready for decoupled 2-GPU setups (e.g., vLLM on GPU 0 + trainer on GPU 1 on 2x RTX 5090).
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
import json
import threading
import time
from typing import Any, Literal, Protocol, runtime_checkable
import urllib.error
import urllib.request

StalenessPolicy = Literal["drop", "flag"]


@dataclass(frozen=True, slots=True)
class AsyncRolloutItem:
    """Single generated rollout item queued between rollout workers and the policy trainer."""

    prompt_id: str
    item: Mapping[str, Any]
    trace: Any
    policy_version: int
    score: Any | None = None
    rollout_logps: tuple[float, ...] | None = None
    created_at: float = field(default_factory=time.monotonic)
    is_stale: bool = False
    staleness_steps: int = 0


@dataclass(frozen=True, slots=True)
class AsyncRolloutStats:
    """Point-in-time snapshot of ``AsyncRolloutBuffer`` telemetry counters."""

    enqueued: int
    dequeued: int
    dropped_stale: int
    flagged_stale: int
    backpressure_waits: int
    current_policy_version: int
    queue_size: int
    worker_errors: int


class AsyncRolloutBuffer:
    """Thread-safe bounded producer/consumer rollout queue with policy-version staleness control."""

    def __init__(
        self,
        max_size: int = 64,
        max_staleness_steps: int = 2,
        *,
        staleness_policy: StalenessPolicy = "drop",
        initial_policy_version: int = 0,
    ) -> None:
        if max_size < 1:
            raise ValueError(f"max_size must be >= 1, got {max_size}.")
        if max_staleness_steps < 0:
            raise ValueError(f"max_staleness_steps must be >= 0, got {max_staleness_steps}.")
        if staleness_policy not in {"drop", "flag"}:
            raise ValueError(f"Unsupported staleness_policy={staleness_policy!r}; expected 'drop' or 'flag'.")
        if initial_policy_version < 0:
            raise ValueError(f"initial_policy_version must be >= 0, got {initial_policy_version}.")

        self._max_size = int(max_size)
        self._max_staleness_steps = int(max_staleness_steps)
        self._staleness_policy: StalenessPolicy = staleness_policy
        self._policy_version = int(initial_policy_version)

        self._lock = threading.Lock()
        self._not_empty = threading.Condition(self._lock)
        self._not_full = threading.Condition(self._lock)
        self._queue: deque[AsyncRolloutItem] = deque()
        self._closed = False

        self._enqueued = 0
        self._dequeued = 0
        self._dropped_stale = 0
        self._flagged_stale = 0
        self._backpressure_waits = 0
        self._worker_errors = 0

    @property
    def max_size(self) -> int:
        return self._max_size

    @property
    def max_staleness_steps(self) -> int:
        return self._max_staleness_steps

    @property
    def staleness_policy(self) -> StalenessPolicy:
        return self._staleness_policy

    @property
    def policy_version(self) -> int:
        with self._lock:
            return self._policy_version

    @property
    def is_closed(self) -> bool:
        with self._lock:
            return self._closed

    def qsize(self) -> int:
        with self._lock:
            return len(self._queue)

    def record_worker_error(self) -> None:
        with self._lock:
            self._worker_errors += 1

    def _purge_stale_locked(self) -> int:
        if self._staleness_policy != "drop" or not self._queue:
            return 0
        kept: deque[AsyncRolloutItem] = deque()
        dropped = 0
        for queued in self._queue:
            staleness = max(0, self._policy_version - int(queued.policy_version))
            if staleness > self._max_staleness_steps:
                dropped += 1
            else:
                kept.append(queued)
        if dropped > 0:
            self._queue = kept
            self._dropped_stale += dropped
            self._not_full.notify_all()
        return dropped

    def set_policy_version(self, version: int, *, purge_stale: bool = False) -> int:
        """Monotonically update the trainer's current policy weight version."""
        target = int(version)
        with self._lock:
            if target < self._policy_version:
                raise ValueError(
                    f"policy_version must be monotonic: attempted {target} < current {self._policy_version}."
                )
            self._policy_version = target
            if purge_stale:
                self._purge_stale_locked()
            return self._policy_version

    def advance_policy_version(self, delta: int = 1, *, purge_stale: bool = False) -> int:
        """Increment the policy weight version by ``delta`` and optionally purge stale items."""
        step = int(delta)
        if step < 0:
            raise ValueError(f"delta must be >= 0, got {delta}.")
        with self._lock:
            self._policy_version += step
            if purge_stale:
                self._purge_stale_locked()
            return self._policy_version

    def put(self, item: AsyncRolloutItem, *, timeout: float | None = None) -> bool:
        """Enqueue a rollout item, enforcing staleness checks and bounded queue backpressure.

        Returns ``True`` if enqueued, or ``False`` if dropped as stale, timed out, or closed.
        """
        if timeout is not None and timeout < 0.0:
            raise ValueError(f"timeout must be >= 0 or None, got {timeout}.")
        deadline = None if timeout is None else (time.monotonic() + float(timeout))

        with self._lock:
            if self._closed:
                return False

            staleness = max(0, self._policy_version - int(item.policy_version))
            if staleness > self._max_staleness_steps and self._staleness_policy == "drop":
                self._dropped_stale += 1
                return False

            while len(self._queue) >= self._max_size and not self._closed:
                if deadline is not None:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0.0:
                        return False
                else:
                    remaining = None
                self._backpressure_waits += 1
                self._not_full.wait(timeout=remaining)

            if self._closed:
                return False

            # Re-evaluate staleness after waking because policy_version may have advanced.
            staleness = max(0, self._policy_version - int(item.policy_version))
            if staleness > self._max_staleness_steps:
                if self._staleness_policy == "drop":
                    self._dropped_stale += 1
                    return False
                stored = replace(item, is_stale=True, staleness_steps=staleness)
            else:
                stored = replace(item, is_stale=False, staleness_steps=staleness)

            self._queue.append(stored)
            self._enqueued += 1
            self._not_empty.notify()
            return True

    def get(self, *, timeout: float | None = None) -> AsyncRolloutItem | None:
        """Pop the next valid rollout item, dropping or flagging stale entries at dequeue time."""
        if timeout is not None and timeout < 0.0:
            raise ValueError(f"timeout must be >= 0 or None, got {timeout}.")
        deadline = None if timeout is None else (time.monotonic() + float(timeout))

        with self._lock:
            while True:
                while not self._queue:
                    if self._closed:
                        return None
                    if deadline is not None:
                        remaining = deadline - time.monotonic()
                        if remaining <= 0.0:
                            return None
                    else:
                        remaining = None
                    self._not_empty.wait(timeout=remaining)

                item = self._queue.popleft()
                self._not_full.notify()

                staleness = max(0, self._policy_version - int(item.policy_version))
                if staleness > self._max_staleness_steps:
                    if self._staleness_policy == "drop":
                        self._dropped_stale += 1
                        continue
                    flagged = replace(item, is_stale=True, staleness_steps=staleness)
                    self._flagged_stale += 1
                    self._dequeued += 1
                    return flagged

                fresh = replace(item, is_stale=False, staleness_steps=staleness)
                self._dequeued += 1
                return fresh

    def get_batch(self, batch_size: int, *, timeout: float | None = None) -> list[AsyncRolloutItem]:
        """Collect up to ``batch_size`` rollout items within an overall ``timeout`` budget."""
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
        if timeout is not None and timeout < 0.0:
            raise ValueError(f"timeout must be >= 0 or None, got {timeout}.")

        deadline = None if timeout is None else (time.monotonic() + float(timeout))
        batch: list[AsyncRolloutItem] = []
        while len(batch) < batch_size:
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
            else:
                remaining = None
            item = self.get(timeout=remaining)
            if item is None:
                break
            batch.append(item)
        return batch

    def close(self) -> None:
        """Close the buffer and unblock any waiting producer/consumer threads."""
        with self._lock:
            self._closed = True
            self._not_empty.notify_all()
            self._not_full.notify_all()

    def stats(self) -> AsyncRolloutStats:
        """Return a consistent snapshot of queue statistics."""
        with self._lock:
            return AsyncRolloutStats(
                enqueued=self._enqueued,
                dequeued=self._dequeued,
                dropped_stale=self._dropped_stale,
                flagged_stale=self._flagged_stale,
                backpressure_waits=self._backpressure_waits,
                current_policy_version=self._policy_version,
                queue_size=len(self._queue),
                worker_errors=self._worker_errors,
            )


@runtime_checkable
class RolloutWorkerBackend(Protocol):
    """Protocol implemented by mock, local, or vLLM-backed async rollout workers."""

    def generate(self, item: Mapping[str, Any], *, policy_version: int) -> AsyncRolloutItem: ...

    def sync_weights(self, state_dict: Mapping[str, Any], *, policy_version: int) -> None: ...


class CallableRolloutWorker:
    """Lightweight mockable ``RolloutWorkerBackend`` wrapping a Python callable."""

    def __init__(
        self,
        generate_fn: Callable[[Mapping[str, Any], int], AsyncRolloutItem],
        *,
        sync_weights_fn: Callable[[Mapping[str, Any], int], None] | None = None,
    ) -> None:
        self._generate_fn = generate_fn
        self._sync_weights_fn = sync_weights_fn
        self.last_synced_version: int | None = None

    def generate(self, item: Mapping[str, Any], *, policy_version: int) -> AsyncRolloutItem:
        return self._generate_fn(item, int(policy_version))

    def sync_weights(self, state_dict: Mapping[str, Any], *, policy_version: int) -> None:
        self.last_synced_version = int(policy_version)
        if self._sync_weights_fn is not None:
            self._sync_weights_fn(state_dict, int(policy_version))


@dataclass(frozen=True, slots=True)
class VLLMServerWorkerConfig:
    """Configuration for an OpenAI-compatible ``vLLM`` rollout worker endpoint."""

    base_url: str = "http://127.0.0.1:8000"
    model: str = "default"
    api_key: str | None = None
    max_tokens: int = 160
    temperature: float = 0.7
    top_p: float = 1.0
    logprobs: int = 1
    timeout_s: float = 60.0
    weights_sync_endpoint: str | None = None

    def __post_init__(self) -> None:
        if not self.base_url.strip():
            raise ValueError("base_url must be non-empty.")
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be >= 1.")
        if self.temperature < 0.0:
            raise ValueError("temperature must be >= 0.")
        if not (0.0 < self.top_p <= 1.0):
            raise ValueError("top_p must be in (0, 1].")
        if self.timeout_s <= 0.0:
            raise ValueError("timeout_s must be > 0.")


class VLLMServerRolloutBackend:
    """Pure-stdlib OpenAI ``/v1/completions`` client capturing rollout token logprobs for vLLM."""

    def __init__(
        self,
        config: VLLMServerWorkerConfig | None = None,
        *,
        tokenizer: Any | None = None,
        transport: Callable[[str, dict[str, Any], dict[str, str], float], dict[str, Any]] | None = None,
    ) -> None:
        self.config = config or VLLMServerWorkerConfig()
        self.tokenizer = tokenizer
        self._transport = transport or self._default_http_post
        self.last_synced_version: int | None = None

    @staticmethod
    def _default_http_post(
        url: str,
        payload: dict[str, Any],
        headers: dict[str, str],
        timeout_s: float,
    ) -> dict[str, Any]:
        body = json.dumps(payload).encode("utf-8")
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        try:
            with urllib.request.urlopen(req, timeout=timeout_s) as resp:
                raw = resp.read().decode("utf-8")
        except urllib.error.URLError as exc:
            raise RuntimeError(f"vLLM rollout HTTP request to {url} failed: {exc}") from exc
        parsed = json.loads(raw)
        if not isinstance(parsed, dict):
            raise RuntimeError(f"Unexpected non-object JSON response from {url}.")
        return parsed

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = f"Bearer {self.config.api_key}"
        return headers

    def generate(self, item: Mapping[str, Any], *, policy_version: int) -> AsyncRolloutItem:
        prompt_text = str(item.get("prompt", ""))
        prompt_id = str(item.get("id", item.get("prompt_id", prompt_text[:32])))
        url = f"{self.config.base_url.rstrip('/')}/v1/completions"
        payload: dict[str, Any] = {
            "model": self.config.model,
            "prompt": prompt_text,
            "max_tokens": int(self.config.max_tokens),
            "temperature": float(self.config.temperature),
            "top_p": float(self.config.top_p),
            "logprobs": int(self.config.logprobs),
        }
        response = self._transport(url, payload, self._headers(), float(self.config.timeout_s))
        choices = response.get("choices") or []
        if not choices or not isinstance(choices[0], Mapping):
            raise RuntimeError(f"vLLM /v1/completions returned no choices: {response!r}")
        choice = choices[0]
        text = str(choice.get("text", ""))
        finish_reason = str(choice.get("finish_reason", "stop") or "stop")

        raw_lp = choice.get("logprobs")
        rollout_logps: tuple[float, ...] | None = None
        if isinstance(raw_lp, Mapping):
            tok_lps = raw_lp.get("token_logprobs")
            if isinstance(tok_lps, Sequence):
                parsed_lps = [float(v) for v in tok_lps if v is not None]
                rollout_logps = tuple(parsed_lps) if parsed_lps else None

        prompt_ids: tuple[int, ...] = ()
        response_ids: tuple[int, ...] = ()
        response_mask: tuple[int, ...] = ()
        if self.tokenizer is not None and hasattr(self.tokenizer, "encode"):
            prompt_ids = tuple(int(t) for t in self.tokenizer.encode(prompt_text, add_special_tokens=False))
            response_ids = tuple(int(t) for t in self.tokenizer.encode(text, add_special_tokens=False))
            response_mask = tuple(1 for _ in response_ids)

        try:
            from .tool_loop import ToolLoopTrace

            trace: Any = ToolLoopTrace(
                prompt=prompt_text,
                answer=text.strip(),
                raw_assistant_text=text,
                events=(),
                tool_hops=0,
                generated_tokens=len(response_ids) if response_ids else (len(rollout_logps) if rollout_logps else 0),
                stopped_reason="max_new_tokens" if finish_reason == "length" else finish_reason,
                prompt_token_ids=prompt_ids,
                response_token_ids=response_ids,
                response_loss_mask=response_mask,
            )
        except Exception:
            trace = {
                "prompt": prompt_text,
                "answer": text.strip(),
                "raw_assistant_text": text,
                "stopped_reason": finish_reason,
                "prompt_token_ids": prompt_ids,
                "response_token_ids": response_ids,
                "response_loss_mask": response_mask,
            }

        return AsyncRolloutItem(
            prompt_id=prompt_id,
            item=dict(item),
            trace=trace,
            policy_version=int(policy_version),
            rollout_logps=rollout_logps,
        )

    def sync_weights(self, state_dict: Mapping[str, Any], *, policy_version: int) -> None:
        self.last_synced_version = int(policy_version)
        if self.config.weights_sync_endpoint:
            url = self.config.weights_sync_endpoint
            if not url.startswith(("http://", "https://")):
                url = f"{self.config.base_url.rstrip('/')}/{url.lstrip('/')}"
            payload = {
                "model": self.config.model,
                "policy_version": int(policy_version),
                "num_tensors": len(state_dict),
            }
            self._transport(url, payload, self._headers(), float(self.config.timeout_s))


class AsyncRolloutProducer:
    """Background producer thread continuously generating rollouts into an ``AsyncRolloutBuffer``."""

    def __init__(
        self,
        buffer: AsyncRolloutBuffer,
        worker: RolloutWorkerBackend,
        prompts: Iterable[Mapping[str, Any]],
        *,
        cycle: bool = True,
        put_timeout: float = 0.25,
        stop_on_error: bool = False,
        name: str = "AsyncRolloutProducer",
    ) -> None:
        self._buffer = buffer
        self._worker = worker
        self._prompts: list[Mapping[str, Any]] = list(prompts)
        self._cycle = bool(cycle)
        self._put_timeout = float(put_timeout)
        self._stop_on_error = bool(stop_on_error)
        self._name = name
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._last_error: BaseException | None = None
        self._generated_count = 0
        self._state_lock = threading.Lock()

    @property
    def last_error(self) -> BaseException | None:
        with self._state_lock:
            return self._last_error

    @property
    def generated_count(self) -> int:
        with self._state_lock:
            return self._generated_count

    def is_alive(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _run(self) -> None:
        if not self._prompts:
            return
        idx = 0
        while not self._stop_event.is_set() and not self._buffer.is_closed:
            if idx >= len(self._prompts):
                if not self._cycle:
                    break
                idx = 0
            prompt_item = self._prompts[idx]
            idx += 1
            version = self._buffer.policy_version
            try:
                rollout = self._worker.generate(prompt_item, policy_version=version)
            except BaseException as exc:  # pragma: no cover - defensive worker error tracking
                with self._state_lock:
                    self._last_error = exc
                self._buffer.record_worker_error()
                if self._stop_on_error:
                    break
                continue

            with self._state_lock:
                self._generated_count += 1

            while not self._stop_event.is_set() and not self._buffer.is_closed:
                if self._buffer.put(rollout, timeout=self._put_timeout):
                    break
                # Stop retrying if the item became too stale to enqueue under drop policy.
                if (
                    self._buffer.staleness_policy == "drop"
                    and max(0, self._buffer.policy_version - rollout.policy_version)
                    > self._buffer.max_staleness_steps
                ):
                    break

    def start(self) -> AsyncRolloutProducer:
        if self._thread is not None and self._thread.is_alive():
            return self
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run, name=self._name, daemon=True)
        self._thread.start()
        return self

    def stop(self, timeout: float | None = 5.0) -> None:
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def join(self, timeout: float | None = None) -> None:
        if self._thread is not None:
            self._thread.join(timeout=timeout)

    def __enter__(self) -> AsyncRolloutProducer:
        return self.start()

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.stop()


__all__ = [
    "AsyncRolloutBuffer",
    "AsyncRolloutItem",
    "AsyncRolloutProducer",
    "AsyncRolloutStats",
    "CallableRolloutWorker",
    "RolloutWorkerBackend",
    "StalenessPolicy",
    "VLLMServerRolloutBackend",
    "VLLMServerWorkerConfig",
]
