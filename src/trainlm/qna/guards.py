"""Credit-burn guards: ephemeral HF checkpoint sync, NaN early abort, and webhooks."""

from __future__ import annotations

from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
import importlib.util
import logging
import math
import os
from pathlib import Path
import re
import shutil
import sys
from typing import Any
import urllib.request

try:
    from trainlm.training.callback import TrainerCallback
except ImportError:  # pragma: no cover - pure-Python fallback when torch is absent
    class TrainerCallback:  # type: ignore[no-redef]
        """Lightweight fallback base class when torch-backed training package is unavailable."""

_LOGGER = logging.getLogger(__name__)


def _enable_hf_xet_if_installed() -> bool:
    present = sys.modules.get("hf_xet") is not None
    if not present:
        try:
            present = importlib.util.find_spec("hf_xet") is not None
        except ValueError:
            present = "hf_xet" in sys.modules
    if present:
        os.environ.setdefault("HF_XET_HIGH_PERFORMANCE", "1")
        return True
    return False


def _resolve_hf_token(hf_token: str | None = None) -> str | None:
    if hf_token is not None and str(hf_token).strip():
        return str(hf_token).strip()
    env_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    return env_tok.strip() if env_tok and env_tok.strip() else None


def is_rank_zero_runtime(runtime: Any) -> bool:
    """Return True when executing on rank 0 (or non-distributed single runtime)."""
    if runtime is None:
        return True
    is_main = getattr(runtime, "is_main_process", None)
    if is_main is not None:
        return bool(is_main)
    is_primary = getattr(runtime, "is_primary_process", None)
    if is_primary is not None:
        return bool(is_primary)
    return int(getattr(runtime, "rank", 0)) == 0


def send_notify_webhook(
    notify_url: str | None,
    *,
    title: str,
    message: str,
    tags: str | None = None,
    priority: str | None = None,
    timeout_s: float = 5.0,
    opener: Callable[..., Any] | None = None,
) -> bool:
    """Best-effort HTTP POST notification (e.g. ntfy.sh); never raises on network failure."""
    if not notify_url or not str(notify_url).strip():
        return False
    url = str(notify_url).strip()
    headers = {"Title": title}
    if tags:
        headers["Tags"] = tags
    if priority:
        headers["Priority"] = priority
    req = urllib.request.Request(
        url,
        data=message.encode("utf-8"),
        headers=headers,
        method="POST",
    )
    active_opener = opener if opener is not None else urllib.request.urlopen
    try:
        resp = active_opener(req, timeout=float(timeout_s))
        if hasattr(resp, "__enter__"):
            with resp:
                pass
        elif hasattr(resp, "close"):
            resp.close()
        return True
    except Exception as exc:
        _LOGGER.warning("Notification webhook POST to %s failed (ignored): %s", url, exc)
        return False


def upload_checkpoint_directory(
    local_dir: str | Path,
    *,
    hf_repo: str,
    path_in_repo: str | None = None,
    private: bool = False,
    hf_token: str | None = None,
    commit_message: str | None = None,
    hf_api: Any = None,
    fail_silently: bool = True,
) -> bool:
    """Upload a saved checkpoint directory to Hugging Face Hub."""
    src_dir = Path(local_dir).expanduser().resolve()
    if not src_dir.is_dir():
        raise FileNotFoundError(f"Checkpoint directory does not exist: {src_dir}")
    repo_subdir = path_in_repo.strip("/") if path_in_repo else src_dir.name
    msg = commit_message or f"Sync checkpoint {src_dir.name}"
    _enable_hf_xet_if_installed()

    try:
        if hf_api is None:
            try:
                from huggingface_hub import HfApi
            except ImportError as exc:
                raise RuntimeError(
                    "Syncing checkpoints to Hugging Face Hub requires 'huggingface-hub'."
                ) from exc
            api = HfApi(token=_resolve_hf_token(hf_token))
            api.create_repo(
                repo_id=hf_repo,
                repo_type="model",
                private=bool(private),
                exist_ok=True,
            )
            api.upload_folder(
                folder_path=str(src_dir),
                path_in_repo=repo_subdir,
                repo_id=hf_repo,
                repo_type="model",
                commit_message=msg,
            )
        else:
            hf_api.create_repo(
                repo_id=hf_repo,
                repo_type="model",
                private=bool(private),
                exist_ok=True,
            )
            if callable(getattr(hf_api, "upload_folder", None)):
                hf_api.upload_folder(
                    folder_path=str(src_dir),
                    path_in_repo=repo_subdir,
                    repo_id=hf_repo,
                    repo_type="model",
                    commit_message=msg,
                )
            else:
                for fpath in sorted(src_dir.rglob("*")):
                    if fpath.is_file():
                        rel = fpath.relative_to(src_dir).as_posix()
                        hf_api.upload_file(
                            path_or_fileobj=str(fpath),
                            path_in_repo=f"{repo_subdir}/{rel}" if repo_subdir else rel,
                            repo_id=hf_repo,
                            repo_type="model",
                        )
        return True
    except Exception as exc:
        if fail_silently:
            _LOGGER.warning(
                "HF checkpoint sync for %s -> %s failed (continuing training): %s",
                src_dir,
                hf_repo,
                exc,
            )
            return False
        raise


def pull_latest_hf_checkpoint(
    hf_repo: str,
    output_dir: str | Path,
    *,
    hf_prefix: str | None = None,
    hf_token: str | None = None,
    list_files_fn: Callable[..., Any] | None = None,
    snapshot_fn: Callable[..., Any] | None = None,
) -> Path | None:
    """Download the newest ``checkpoint-<step>`` from ``hf_repo`` into ``output_dir``."""
    token = _resolve_hf_token(hf_token)
    _enable_hf_xet_if_installed()
    prefix = hf_prefix.strip("/") if hf_prefix else ""

    if list_files_fn is None:
        try:
            from huggingface_hub import list_repo_files
        except ImportError as exc:
            raise RuntimeError(
                "Resuming checkpoints from Hugging Face Hub requires 'huggingface-hub'."
            ) from exc
        files = list(list_repo_files(repo_id=hf_repo, repo_type="model", token=token))
    else:
        files = list(list_files_fn(repo_id=hf_repo, repo_type="model", token=token))

    escaped_prefix = f"{re.escape(prefix)}/" if prefix else ""
    pattern = re.compile(rf"^{escaped_prefix}checkpoint-(\d+)/(?:trainer_state\.pt|manifest\.json)$")
    steps: list[int] = []
    for rel_path in files:
        match = pattern.match(str(rel_path))
        if match:
            steps.append(int(match.group(1)))
    if not steps:
        return None

    latest_step = max(steps)
    ckpt_name = f"checkpoint-{latest_step}"
    repo_subpath = f"{prefix}/{ckpt_name}" if prefix else ckpt_name
    out_root = Path(output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    target_dir = out_root / ckpt_name

    staging_dir = out_root / f".hf_ckpt_staging_{os.getpid()}"
    cache_dir = staging_dir / ".hf_cache"
    staging_dir.mkdir(parents=True, exist_ok=True)
    try:
        allow_patterns = [f"{repo_subpath}/*"]
        if snapshot_fn is None:
            from huggingface_hub import snapshot_download

            kwargs: dict[str, Any] = {
                "repo_id": hf_repo,
                "repo_type": "model",
                "local_dir": str(staging_dir),
                "cache_dir": str(cache_dir),
                "allow_patterns": allow_patterns,
            }
            if token is not None:
                kwargs["token"] = token
            snapshot_download(**kwargs)
        else:
            snapshot_fn(
                repo_id=hf_repo,
                repo_type="model",
                local_dir=str(staging_dir),
                allow_patterns=allow_patterns,
                token=token,
            )

        downloaded_ckpt = staging_dir / repo_subpath
        if not downloaded_ckpt.is_dir():
            return None
        if target_dir.exists():
            shutil.rmtree(target_dir)
        shutil.move(str(downloaded_ckpt), str(target_dir))
    finally:
        if staging_dir.exists():
            shutil.rmtree(staging_dir, ignore_errors=True)

    return target_dir if target_dir.is_dir() else None


class HFCheckpointSyncCallback(TrainerCallback):
    """Sync saved step checkpoints to HF Hub on rank 0 without disabling local retention."""

    def __init__(
        self,
        *,
        output_dir: str | Path,
        hf_repo: str,
        hf_prefix: str | None = None,
        private: bool = False,
        hf_token: str | None = None,
        flush_fn: Callable[[], None] | None = None,
        is_rank_zero_fn: Callable[[], bool] | None = None,
        hf_api: Any = None,
        fail_silently: bool = True,
        async_upload: bool = False,
    ) -> None:
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.hf_repo = hf_repo
        self.hf_prefix = hf_prefix.strip("/") if hf_prefix else None
        self.private = bool(private)
        self.hf_token = hf_token
        self.flush_fn = flush_fn
        self.is_rank_zero_fn = is_rank_zero_fn or (lambda: True)
        self.hf_api = hf_api
        self.fail_silently = bool(fail_silently)
        self.async_upload = bool(async_upload)
        self._executor: ThreadPoolExecutor | None = None
        self._pending_future: Future[bool] | None = None
        self.synced_steps: list[int] = []
        self.synced_paths: list[Path] = []

    def flush(self) -> None:
        """Wait for any in-flight asynchronous checkpoint upload."""
        fut = self._pending_future
        self._pending_future = None
        if fut is not None:
            fut.result()

    def _upload_step(self, ckpt_dir: Path, step: int) -> bool:
        path_in_repo = (
            f"{self.hf_prefix}/{ckpt_dir.name}" if self.hf_prefix else ckpt_dir.name
        )
        ok = upload_checkpoint_directory(
            ckpt_dir,
            hf_repo=self.hf_repo,
            path_in_repo=path_in_repo,
            private=self.private,
            hf_token=self.hf_token,
            commit_message=f"Sync {ckpt_dir.name} at step {step}",
            hf_api=self.hf_api,
            fail_silently=self.fail_silently,
        )
        if ok:
            self.synced_steps.append(step)
            self.synced_paths.append(ckpt_dir)
        return ok

    def on_save_checkpoint(self, state, control) -> None:
        del control
        if not self.is_rank_zero_fn():
            return
        self.flush()
        if self.flush_fn is not None:
            self.flush_fn()
        step = int(state.step)
        ckpt_dir = self.output_dir / f"checkpoint-{step}"
        if not ckpt_dir.is_dir():
            return
        if self.async_upload:
            if self._executor is None:
                self._executor = ThreadPoolExecutor(max_workers=1)
            self._pending_future = self._executor.submit(self._upload_step, ckpt_dir, step)
        else:
            self._upload_step(ckpt_dir, step)

    def on_train_end(self, state, control) -> None:
        del state, control
        try:
            self.flush()
        finally:
            if self._executor is not None:
                self._executor.shutdown(wait=True)
                self._executor = None


class NanAbortCallback(TrainerCallback):
    """Request clean trainer stop after N consecutive materialized non-finite losses."""

    def __init__(self, max_consecutive_nan_steps: int = 3) -> None:
        if int(max_consecutive_nan_steps) < 1:
            raise ValueError("max_consecutive_nan_steps must be >= 1.")
        self.max_consecutive_nan_steps = int(max_consecutive_nan_steps)
        self.consecutive_nan_steps: int = 0
        self.last_checked_step: int = -1
        self.aborted: bool = False
        self.abort_reason: str | None = None

    def _observe_loss(self, step: int, loss: Any, control) -> None:
        if loss is None or step == self.last_checked_step:
            return
        self.last_checked_step = int(step)
        try:
            loss_val = float(loss)
        except (TypeError, ValueError):
            loss_val = float("nan")
        if math.isfinite(loss_val):
            self.consecutive_nan_steps = 0
            return
        self.consecutive_nan_steps += 1
        _LOGGER.warning(
            "Observed non-finite loss (%s) at step %d (%d/%d consecutive before abort).",
            loss,
            step,
            self.consecutive_nan_steps,
            self.max_consecutive_nan_steps,
        )
        if self.consecutive_nan_steps >= self.max_consecutive_nan_steps:
            self.aborted = True
            self.abort_reason = (
                f"Aborted after {self.consecutive_nan_steps} consecutive non-finite loss "
                f"steps (last step={step}, loss={loss})."
            )
            control.request_stop()

    def on_step_end(self, state, control) -> None:
        self._observe_loss(int(state.step), getattr(state, "loss", None), control)

    def on_metrics(self, state, control, metrics) -> None:
        loss = metrics.get("loss") if isinstance(metrics, dict) else None
        if loss is None and hasattr(metrics, "get"):
            loss = metrics.get("loss")
        if loss is not None:
            self._observe_loss(int(state.step), loss, control)


__all__ = [
    "HFCheckpointSyncCallback",
    "NanAbortCallback",
    "is_rank_zero_runtime",
    "pull_latest_hf_checkpoint",
    "send_notify_webhook",
    "upload_checkpoint_directory",
]
