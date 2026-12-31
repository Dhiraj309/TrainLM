from __future__ import annotations

from collections.abc import Callable, Iterator, Sequence
import logging
import signal
import threading
import time
from typing import Any
import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader

from trainlm.config import TrainConfig
from trainlm.runtime import ExecutionBackend
from trainlm.tasks import (
    LanguageModelTask,
    LossTaskAdapter,
    TaskResult,
)

from .callback import TrainerCallback
from .callback_handler import CallbackHandler
from .control import TrainerControl
from .ema import ExponentialMovingAverage
from .loss import Loss
from .state import TrainerPhase, TrainerState

_LOGGER = logging.getLogger(__name__)


def resolve_scheduled_num_loops(
    schedule: Sequence[int] | None,
    *,
    step: int,
    micro_idx: int,
    grad_accum: int,
) -> int | None:
    """Resolve deterministic host-side active loop count for DDP-lockstep cycling."""
    if not schedule:
        return None
    idx = (int(step) * max(1, int(grad_accum)) + int(micro_idx)) % len(schedule)
    return int(schedule[idx])


class _PreparedHostBatch:
    """Container for host-prepared tensors produced on the prefetcher thread."""

    __slots__ = ("task_batch", "counts")

    def __init__(self, task_batch: Any, counts: Any) -> None:
        self.task_batch = task_batch
        self.counts = counts


class Trainer:
    """Coordinates the end-to-end training lifecycle."""

    def __init__(
        self,
        *,
        config: TrainConfig,
        model: nn.Module,
        runtime: ExecutionBackend,
        optimizer: Optimizer,
        scheduler: LRScheduler,
        train_dataloader: DataLoader,
        task: LanguageModelTask | None = None,
        loss_fn: Loss | None = None,
        eval_dataloader: DataLoader | None = None,
        callbacks: Sequence[TrainerCallback] | None = None,
        checkpoint_saver: Callable[["Trainer", object | None], object] | None = None,
        checkpoint_loader: Callable[["Trainer", object], object] | None = None,
    ) -> None:
        self.config = config

        self.runtime = runtime
        self.model = runtime.prepare_model(model)

        self.optimizer = runtime.prepare_optimizer(optimizer)
        self.scheduler = scheduler
        if task is not None and loss_fn is not None:
            raise ValueError("Set either 'task' or legacy 'loss_fn', not both.")
        if task is None:
            if loss_fn is None:
                raise ValueError("Trainer requires a language-model 'task'.")
            task = LossTaskAdapter(loss_fn)
        self.task = task

        self.train_dataloader = runtime.prepare_dataloader(train_dataloader)
        try:
            self._train_batches_per_epoch = len(self.train_dataloader)
        except (TypeError, NotImplementedError, ValueError):
            self._train_batches_per_epoch = None
        checkpoint_config = getattr(config, "checkpoint", None)
        evaluation_config = getattr(config, "evaluation", None)
        if (
            getattr(config.trainer, "stop_at_epoch_end", False)
            or getattr(checkpoint_config, "save_training_at_epoch_end", False)
            or getattr(evaluation_config, "eval_at_epoch_end", False)
        ) and self._train_batches_per_epoch is None:
            raise ValueError(
                "Epoch-based trainer actions require a finite training loader."
            )
        self.eval_dataloader = (
            runtime.prepare_dataloader(eval_dataloader)
            if eval_dataloader is not None
            else None
        )
        evaluation_config = getattr(config, "evaluation", None)
        if (
            getattr(evaluation_config, "eval_at_epoch_end", False)
            or getattr(evaluation_config, "eval_every_steps", None) is not None
        ) and self.eval_dataloader is None:
            raise ValueError(
                "Scheduled evaluation requires an evaluation dataloader."
            )

        self.state = TrainerState()
        self.control = TrainerControl()

        self.callback_handler = CallbackHandler(callbacks)

        self._checkpoint_saver = checkpoint_saver
        self._checkpoint_loader = checkpoint_loader
        self._last_checkpoint_step: int | None = None
        self._last_checkpoint_path: Any = None
        self._async_checkpoint_writer: Any = None
        self._async_checkpoint_active: bool = False
        self._sigterm_event = threading.Event()
        self._previous_sigterm_handler: Any = None
        self._sigterm_handler_installed: bool = False

        ema_decay = getattr(config.trainer, "ema_decay", None)
        self.ema: ExponentialMovingAverage | None = (
            ExponentialMovingAverage(
                self.model,
                decay=float(ema_decay),
                start_step=int(getattr(config.trainer, "ema_start_step", 0)),
                update_every_steps=int(
                    getattr(config.trainer, "ema_update_every_steps", 1)
                ),
            )
            if ema_decay is not None
            else None
        )

        self._train_iterator: Iterator | None = None
        self._active_prefetcher: Any = None
        self._prefetch_batches: bool = False
        self._global_tokens_seen: int | None = None
        self._epoch_end_pending = False
        self._compiled_single_step_fn = None
        self._compiled_single_step_fns: dict[int | None, Any] = {}
        self._compiled_single_step_active = False
        self._compiled_microbatch_step_fn = None
        self._compiled_microbatch_step_fns: dict[int | None, Any] = {}
        self._compiled_microbatch_step_active = False
        self._compiled_stateless_opt_fn = None
        self._compiled_stateless_opt_active = False
        self._compiled_stateless_opt_params: tuple[torch.nn.Parameter, ...] = ()
        self._lr_tensors: list[torch.Tensor] | None = None
        self._lr_values: list[float] | None = None
        self._performance_model = model
        self._performance_window_started: float | None = None
        self._performance_window_tokens = 0
        self._performance_window_step = 0
        self._performance_window_data_wait = 0.0
        self._performance = {
            "measured_optimizer_steps": 0,
            "supervised_tokens": 0,
            "wall_seconds": 0.0,
            "tokens_per_second": 0.0,
            "dataloader_wait_seconds": 0.0,
            "dataloader_wait_fraction": 0.0,
        }
        self._last_performance_window: dict[str, float] = {}
        self._performance_windows: list[dict[str, float]] = []

    def prepare(self) -> TrainerState:
        """Initialize backend resources and enter the prepared phase."""

        if self.state.phase == TrainerPhase.PREPARED:
            return self.state
        if self.state.phase != TrainerPhase.CREATED:
            raise RuntimeError(
                f"Cannot prepare trainer in phase '{self.state.phase.value}'."
            )
        try:
            configure_shapes = getattr(
                self.runtime,
                "configure_static_shapes",
                None,
            )
            if callable(configure_shapes):
                accumulation_steps = getattr(
                    self.config.trainer,
                    "gradient_accumulation_steps",
                    1,
                )
                configure_shapes(
                    accumulation_steps=accumulation_steps,
                )
            self.runtime.initialize()
            self.state.transition(TrainerPhase.PREPARED)
        except BaseException as exc:
            self.state.mark_failed(exc)
            try:
                self.runtime.finalize()
            finally:
                raise
        return self.state

    @property
    def preempted(self) -> bool:
        """Whether training stopped due to an OS preemption signal (SIGTERM)."""
        return self._sigterm_event.is_set()

    def _install_sigterm_handler(self) -> None:
        checkpoint = getattr(self.config, "checkpoint", None)
        if not getattr(checkpoint, "graceful_sigterm_checkpoint", True):
            return
        sigterm = getattr(signal, "SIGTERM", None)
        if sigterm is None or threading.current_thread() is not threading.main_thread():
            return
        try:
            previous = signal.getsignal(sigterm)

            def _handle_sigterm(signum: int, frame: Any) -> None:
                del signum, frame
                self._sigterm_event.set()
                self.control.should_stop = True
                self.state.should_stop = True

            self._previous_sigterm_handler = previous
            signal.signal(sigterm, _handle_sigterm)
            self._sigterm_handler_installed = True
        except (ValueError, OSError):
            self._previous_sigterm_handler = None
            self._sigterm_handler_installed = False

    def _restore_sigterm_handler(self) -> None:
        if not self._sigterm_handler_installed:
            return
        sigterm = getattr(signal, "SIGTERM", None)
        previous = self._previous_sigterm_handler
        self._sigterm_handler_installed = False
        self._previous_sigterm_handler = None
        if sigterm is None or threading.current_thread() is not threading.main_thread():
            return
        try:
            signal.signal(
                sigterm,
                signal.SIG_DFL if previous is None else previous,
            )
        except (ValueError, OSError):
            pass

    def train(self) -> TrainerState:
        self._sigterm_event.clear()
        self.prepare()
        self.state.transition(TrainerPhase.TRAINING)
        self.state.is_training = True
        self._install_sigterm_handler()

        try:
            self._initialize_global_token_budget()
            self.model.train()

            self.runtime.on_train_begin()

            self.callback_handler.on_train_begin(
                self.state,
                self.control,
            )
            self._start_performance_measurement()

            while not self._should_stop():
                self.control.reset()

                self.callback_handler.on_step_begin(
                    self.state,
                    self.control,
                )

                previous_epoch = self.state.epoch
                _compile_mode = (
                    getattr(getattr(self, "config", None), "compile_mode", None)
                    or getattr(getattr(getattr(self, "config", None), "runtime", None), "compile_mode", None)
                    or getattr(self.runtime, "compile_mode", None)
                )
                if (
                    _compile_mode == "reduce-overhead"
                    and hasattr(torch.compiler, "cudagraph_mark_step_begin")
                ):
                    torch.compiler.cudagraph_mark_step_begin()
                self._train_step()
                self._epoch_end_pending = self.state.epoch > previous_epoch

                self.callback_handler.on_step_end(
                    self.state,
                    self.control,
                )
                self._emit_step_metrics()
                self._run_scheduled_actions()

        except BaseException as exc:
            self.state.mark_failed(exc)
            raise
        finally:
            try:
                self._finish_training()
            finally:
                self._restore_sigterm_handler()

        return self.state

    def _run_scheduled_actions(self) -> None:
        """Honor configured and callback-requested save/evaluation boundaries."""

        evaluation = getattr(self.config, "evaluation", None)
        eval_interval = getattr(evaluation, "eval_every_steps", None)
        should_evaluate = self.control.should_evaluate or (
            eval_interval is not None and self.state.step % eval_interval == 0
        ) or (
            getattr(evaluation, "eval_at_epoch_end", False)
            and self._epoch_end_pending
        )
        checkpoint = getattr(self.config, "checkpoint", None)
        save_interval = getattr(checkpoint, "save_training_every_steps", None)
        if should_evaluate:
            self.evaluate()
        # Evaluation callbacks may request a checkpoint for a newly selected
        # best model. Read the control flag after evaluation so that checkpoint
        # is published at the same optimizer step as its metric.
        should_save = self.control.should_save_checkpoint or (
            save_interval is not None and self.state.step % save_interval == 0
        ) or (
            getattr(checkpoint, "save_training_at_epoch_end", False)
            and self._epoch_end_pending
        )
        if should_save:
            self.save_checkpoint(f"checkpoint-{self.state.step}")
        self._epoch_end_pending = False

    def _finish_training(self) -> None:
        """Run end hooks and finalize resources exactly once."""

        self.state.is_training = False
        preempted = self._sigterm_event.is_set()
        if preempted:
            self.state.should_stop = True
        self.state.should_stop = self.state.should_stop or self.control.should_stop
        try:
            if self.state.phase != TrainerPhase.FAILED:
                self._record_performance_window(emit_metrics=True)
            self._save_final_training_checkpoint()
            if self.state.phase != TrainerPhase.FAILED:
                self.flush_checkpoints()
                if self.runtime.is_distributed:
                    self.runtime.barrier("after-flush-checkpoints")
                if preempted:
                    is_main = getattr(self.runtime, "is_main_process", None)
                    is_primary = (
                        bool(is_main)
                        if is_main is not None
                        else bool(getattr(self.runtime, "is_primary_process", True))
                    )
                    if is_primary:
                        if self._last_checkpoint_path is not None:
                            _LOGGER.warning(
                                "SIGTERM received; saved emergency checkpoint at step %d to %s. "
                                "Resume with resume_from_checkpoint=%r (CLI: --resume %s).",
                                self.state.step,
                                self._last_checkpoint_path,
                                str(self._last_checkpoint_path),
                                self._last_checkpoint_path,
                            )
                        else:
                            _LOGGER.warning(
                                "SIGTERM received at step %d before saving an emergency checkpoint.",
                                self.state.step,
                            )
            self.state.transition(TrainerPhase.STOPPING)
            self.callback_handler.on_train_end(
                self.state,
                self.control,
            )
        except BaseException as exc:
            self.state.mark_failed(exc)
            raise
        finally:
            self._close_prefetcher()
            try:
                self._close_checkpoint_writer(
                    raise_on_error=(self.state.phase != TrainerPhase.FAILED)
                )
            except BaseException as exc:
                self.state.mark_failed(exc)
                raise
            finally:
                try:
                    self.runtime.on_train_end()
                except BaseException as exc:
                    self.state.mark_failed(exc)
                    raise
                finally:
                    try:
                        self.runtime.finalize()
                    except BaseException as exc:
                        self.state.mark_failed(exc)
                        raise
                    finally:
                        if self.state.phase == TrainerPhase.FAILED:
                            self.state.transition(TrainerPhase.STOPPING)
                        if self.state.phase == TrainerPhase.STOPPING:
                            self.state.transition(TrainerPhase.FINALIZED)

    def _active_token_budget(self) -> int | None:
        """Return the effective stopping token threshold (min of max_tokens and stop_at_tokens)."""
        trainer = self.config.trainer
        max_tok = getattr(trainer, "max_tokens", None)
        stop_tok = getattr(trainer, "stop_at_tokens", None)
        if max_tok is not None and stop_tok is not None:
            return min(int(max_tok), int(stop_tok))
        if max_tok is not None:
            return int(max_tok)
        if stop_tok is not None:
            return int(stop_tok)
        return None

    def _reached_milestone_stop(self) -> bool:
        stop_tok = getattr(self.config.trainer, "stop_at_tokens", None)
        if stop_tok is None:
            return False
        seen = (
            self._global_tokens_seen
            if self._global_tokens_seen is not None
            else self.state.tokens_seen
        )
        return seen >= int(stop_tok)

    def _save_final_training_checkpoint(self) -> None:
        """Save a terminal or SIGTERM emergency step checkpoint when needed."""
        checkpoint = getattr(self.config, "checkpoint", None)
        save_interval = getattr(checkpoint, "save_training_every_steps", None)
        save_at_epoch_end = getattr(checkpoint, "save_training_at_epoch_end", False)
        preempted = self._sigterm_event.is_set()
        milestone_stopped = self._reached_milestone_stop()
        if (
            self.state.phase == TrainerPhase.FAILED
            or (
                not preempted
                and not milestone_stopped
                and save_interval is None
                and not save_at_epoch_end
            )
            or self._checkpoint_saver is None
            or self.state.step < 1
            or self._last_checkpoint_step == self.state.step
        ):
            return
        self.save_checkpoint(f"checkpoint-{self.state.step}")

    def _should_stop(self) -> bool:
        if self._sigterm_event.is_set():
            self.state.should_stop = True
            return True
        if self.control.should_stop or self.state.should_stop:
            return True

        trainer = self.config.trainer
        if trainer.max_steps is not None and self.state.step >= trainer.max_steps:
            return True
        max_train_batches = getattr(trainer, "max_train_batches", None)
        if (
            max_train_batches is not None
            and self.state.micro_step >= max_train_batches
        ):
            return True
        token_budget = self._active_token_budget()
        if (
            token_budget is not None
            and (
                self._global_tokens_seen
                if self._global_tokens_seen is not None
                else self.state.tokens_seen
            )
            >= token_budget
        ):
            return True
        return False

    def _initialize_global_token_budget(self) -> None:
        """Restore the global token counter from per-rank checkpoint state."""

        if self._active_token_budget() is None:
            self._global_tokens_seen = None
            return
        self._global_tokens_seen = self._sum_tokens(self.state.tokens_seen)

    def _sum_tokens(self, local_tokens: int) -> int:
        """Return a global token count while preserving single-rank behavior."""

        if not self.runtime.is_distributed:
            return local_tokens
        value = torch.tensor(
            local_tokens,
            dtype=torch.int64,
            device=self.runtime.device,
        )
        return int(self.runtime.reduce_sum(value).item())

    def _sum_progress_counters(self) -> tuple[int, int]:
        """Return global progress values for distributed logging snapshots."""

        if not self.runtime.is_distributed:
            return self.state.tokens_seen, self.state.samples_seen
        counters = torch.tensor(
            (self.state.tokens_seen, self.state.samples_seen),
            dtype=torch.int64,
            device=self.runtime.device,
        )
        totals = self.runtime.reduce_sum(counters)
        return int(totals[0].item()), int(totals[1].item())

    def _global_microbatch_tokens(self, *, local_tokens: int, exact: bool) -> int:
        """Synchronize token counts and validate exact global-budget inputs."""

        if not self.runtime.is_distributed:
            if not exact:
                raise ValueError(
                    "max_tokens stopping requires exact supervised-token counts."
                )
            return local_tokens

        counts = torch.tensor(
            (local_tokens, int(exact)),
            dtype=torch.int64,
            device=self.runtime.device,
        )
        reduced = self.runtime.reduce_sum(counts)
        global_tokens = int(reduced[0].item())
        exact_ranks = int(reduced[1].item())
        if exact_ranks != self.runtime.world_size:
            raise ValueError(
                "Distributed max_tokens stopping requires exact supervised-token "
                "counts on every rank."
            )
        if global_tokens <= 0:
            raise ValueError(
                "Distributed max_tokens update produced no supervised tokens."
            )
        return global_tokens

    def _emit_step_metrics(self) -> None:
        """Emit a sparse host-only snapshot according to logging policy."""

        logging_config = getattr(self.config, "logging", None)
        interval = getattr(logging_config, "log_every_steps", None)
        if interval is None:
            return
        if (
            isinstance(interval, bool)
            or not isinstance(interval, int)
            or interval < 1
        ):
            raise ValueError("logging.log_every_steps must be positive.")
        if self.state.step % interval != 0:
            return
        self._record_performance_window(emit_metrics=False)
        tokens_seen, samples_seen = self._sum_progress_counters()
        metrics: dict[str, float] = {
            "step": float(self.state.step),
            "tokens_seen": float(tokens_seen),
            "samples_seen": float(samples_seen),
            "learning_rate": self.state.learning_rate,
        }
        if self.state.loss is not None:
            metrics["loss"] = self.state.loss
        if self.state.grad_norm is not None:
            metrics["grad_norm"] = self.state.grad_norm
        metrics.update(self._last_performance_window)
        self.callback_handler.on_metrics(self.state, self.control, metrics)

    @property
    def performance_measurements(self) -> dict[str, float | int]:
        """Return aggregate synchronized training-window observations."""

        return dict(self._performance)

    def performance_summary(self) -> dict[str, object]:
        """Return measured throughput, input-wait, and supported MFU details."""

        from .performance import build_performance_summary

        measurements = {
            **self._performance,
            "recent_windows": list(self._performance_windows),
        }
        wall_seconds = float(self._performance.get("wall_seconds", 0.0))
        global_tokens = float(self._performance.get("global_supervised_tokens", 0))
        if self.runtime.world_size > 1 and wall_seconds > 0 and global_tokens > 0:
            measurements["global_tokens_per_second"] = global_tokens / wall_seconds
        return build_performance_summary(
            measurements=measurements,
            model=self._performance_model,
            runtime=self.runtime,
            sequence_length=int(
                getattr(getattr(self.config, "dataset", None), "sequence_length", 0)
            ),
        )

    def _start_performance_measurement(self) -> None:
        self._performance_window_started = time.perf_counter()
        self._performance_window_tokens = self.state.tokens_seen
        self._performance_window_step = self.state.step

    def _record_performance_window(self, *, emit_metrics: bool) -> None:
        """Close a sparse synchronized wall-clock window and update counters."""

        started = self._performance_window_started
        if started is None:
            return
        self.runtime.synchronize()
        ended = time.perf_counter()
        wall_seconds = ended - started
        tokens = self.state.tokens_seen - self._performance_window_tokens
        steps = self.state.step - self._performance_window_step
        data_wait = min(self._performance_window_data_wait, wall_seconds)
        self._performance_window_started = ended
        self._performance_window_tokens = self.state.tokens_seen
        self._performance_window_step = self.state.step
        self._performance_window_data_wait = 0.0
        if wall_seconds <= 0 or tokens <= 0 or steps <= 0:
            return

        throughput = tokens / wall_seconds
        global_tokens = (
            self._sum_tokens(tokens) if self.runtime.world_size > 1 else tokens
        )
        global_throughput = global_tokens / wall_seconds
        self._performance["measured_optimizer_steps"] += steps
        self._performance["supervised_tokens"] += tokens
        self._performance["global_supervised_tokens"] = (
            int(self._performance.get("global_supervised_tokens", 0)) + global_tokens
        )
        self._performance["wall_seconds"] += wall_seconds
        self._performance["tokens_per_second"] = (
            self._performance["supervised_tokens"] / self._performance["wall_seconds"]
        )
        self._performance["dataloader_wait_seconds"] += data_wait
        self._performance["dataloader_wait_fraction"] = (
            self._performance["dataloader_wait_seconds"]
            / self._performance["wall_seconds"]
        )
        self._last_performance_window = {
            "train_wall_seconds": wall_seconds,
            "train_tokens_per_second": throughput,
            "dataloader_wait_seconds": data_wait,
            "dataloader_wait_fraction": data_wait / wall_seconds,
        }
        if self.runtime.world_size > 1:
            self._last_performance_window["global_tokens_per_second"] = global_throughput
        from .performance import build_performance_summary

        window_measurements: dict[str, object] = {
            "measured_optimizer_steps": steps,
            "supervised_tokens": tokens,
            "wall_seconds": wall_seconds,
            "tokens_per_second": throughput,
            "dataloader_wait_seconds": data_wait,
            "dataloader_wait_fraction": data_wait / wall_seconds,
        }
        if self.runtime.world_size > 1:
            window_measurements["global_tokens_per_second"] = global_throughput
        summary = build_performance_summary(
            measurements=window_measurements,
            model=self._performance_model,
            runtime=self.runtime,
            sequence_length=int(
                getattr(getattr(self.config, "dataset", None), "sequence_length", 0)
            ),
        )
        if summary.get("mfu_status") == "measured":
            self._last_performance_window["non_embedding_mfu"] = float(
                summary["non_embedding_mfu"]
            )
            self._last_performance_window["logits_inclusive_mfu"] = float(
                summary["logits_inclusive_mfu"]
            )
        self._performance_windows.append({
            "step": float(self.state.step),
            "supervised_tokens": float(tokens),
            **self._last_performance_window,
        })
        if len(self._performance_windows) > 100:
            del self._performance_windows[:-100]
        if emit_metrics:
            tokens_seen, samples_seen = self._sum_progress_counters()
            metrics = {
                "step": float(self.state.step),
                "tokens_seen": float(tokens_seen),
                "samples_seen": float(samples_seen),
                "learning_rate": self.state.learning_rate,
                **self._last_performance_window,
            }
            if self.state.loss is not None:
                metrics["loss"] = self.state.loss
            if self.state.grad_norm is not None:
                metrics["grad_norm"] = self.state.grad_norm
            self.callback_handler.on_metrics(self.state, self.control, metrics)

    def request_stop(self) -> None:
        """Request a graceful stop at the next completed-step boundary."""

        self.control.request_stop()
        self.state.should_stop = True

    def _close_prefetcher(self) -> None:
        prefetcher = getattr(self, "_active_prefetcher", None)
        if prefetcher is not None:
            try:
                prefetcher.close()
            finally:
                self._active_prefetcher = None

    def _prepare_batch_for_prefetch(self, raw_batch: Any) -> Any:
        prepare_fn = getattr(self.task, "prepare_batch_on_host", None)
        if not callable(prepare_fn) or not self._can_prepare_on_host(raw_batch):
            return raw_batch
        task_batch, counts = prepare_fn(raw_batch)
        if getattr(counts, "exact", False) and getattr(counts, "supervised_tokens", 0) > 0:
            return _PreparedHostBatch(task_batch, counts)
        return raw_batch

    def _wrap_train_iterator(self, raw_iter: Iterator) -> Iterator:
        self._close_prefetcher()
        if getattr(self, "_prefetch_batches", False):
            from trainlm.runtime.prefetch import AsyncBatchPrefetcher

            transform = (
                self._prepare_batch_for_prefetch
                if callable(getattr(self.task, "prepare_batch_on_host", None))
                and callable(getattr(self.task, "training_step_prepared", None))
                else None
            )
            dataset = getattr(self.train_dataloader, "dataset", None)
            snapshot_state = (
                dataset.state_dict
                if (
                    getattr(self.train_dataloader, "num_workers", 0) == 0
                    and callable(getattr(dataset, "state_dict", None))
                )
                else None
            )
            prefetcher = AsyncBatchPrefetcher(
                raw_iter,
                transform=transform,
                snapshot_state=snapshot_state,
                prefetch_depth=2,
            )
            self._active_prefetcher = prefetcher
            return prefetcher
        return raw_iter

    def _new_train_iterator(self) -> Iterator:
        return self._wrap_train_iterator(iter(self.train_dataloader))

    def _next_batch(self):
        if self._train_iterator is None:
            self._train_iterator = self._new_train_iterator()

        started = time.perf_counter()
        try:
            return next(self._train_iterator)

        except StopIteration:
            self._train_iterator = self._new_train_iterator()
            return next(self._train_iterator)
        finally:
            if self._performance_window_started is not None:
                self._performance_window_data_wait += time.perf_counter() - started

    def _current_learning_rate(self) -> float:
        """Return the current learning rate."""

        lr_values = getattr(self, "_lr_values", None)
        if lr_values:
            return float(lr_values[0])
        lr = self.scheduler.get_last_lr()[0]
        return float(lr.item() if isinstance(lr, torch.Tensor) else lr)

    def _update_state(
        self,
        *,
        result: TaskResult,
    ) -> None:
        """Update trainer state after a completed optimization step."""

        self.state.step += 1
        self.state.tokens_seen += result.tokens.supervised_tokens
        self.state.samples_seen += result.tokens.sequences
        self.state.loss = (
            result.loss.detach().item()
            if self._should_materialize_loss()
            else None
        )
        self.state.learning_rate = self._current_learning_rate()

    def _should_materialize_loss(self) -> bool:
        """Whether this completed update should synchronize its loss.

        XLA executes asynchronously. Materializing a scalar with ``item()``
        is a synchronization point, so high-throughput runs should request
        loss snapshots at the same cadence as host logging rather than every
        optimizer update.
        """

        interval = getattr(
            self.config.trainer,
            "materialize_loss_every_steps",
            1,
        )
        # Always retain a final loss/gradient snapshot, even when the run ends
        # between logging intervals or a token budget stops mid-accumulation.
        return self.state.step % interval == 0 or self._should_stop()

    def _update_accumulated_state(
        self,
        *,
        total_tokens: int,
        total_sequences: int,
        loss_numerator: torch.Tensor,
        exact_tokens: bool,
        grad_norm: torch.Tensor | None,
        global_loss_numerator: torch.Tensor | None = None,
        global_tokens: int | None = None,
        global_sequences: int | None = None,
    ) -> None:
        """Commit one optimizer update after all microbatches are reduced."""

        self.state.step += 1
        self.state.tokens_seen += total_tokens
        self.state.samples_seen += total_sequences
        self.state.global_batch_size = (
            global_sequences if global_sequences is not None else total_sequences
        )
        if self._should_materialize_loss():
            if global_loss_numerator is not None and global_tokens is not None:
                loss_value = global_loss_numerator.detach().item()
                loss_denominator = global_tokens
            else:
                loss_value = loss_numerator.detach().item()
                loss_denominator = total_tokens
            self.state.loss = (
                loss_value / loss_denominator
                if exact_tokens and loss_denominator > 0
                else loss_value
            )
            self.state.grad_norm = (
                float(grad_norm.detach().item()) if grad_norm is not None else None
            )
        else:
            self.state.loss = None
            self.state.grad_norm = None
        self.state.learning_rate = self._current_learning_rate()

    def _train_step(self) -> None:
        self.runtime.on_step_begin(self.state.step)
        self.runtime.zero_grad(self.optimizer)

        accumulation_steps = getattr(
            self.config.trainer,
            "gradient_accumulation_steps",
            1,
        )
        if (
            isinstance(accumulation_steps, bool)
            or not isinstance(accumulation_steps, int)
            or accumulation_steps < 1
        ):
            raise ValueError("gradient_accumulation_steps must be positive.")

        microbatch_limit = accumulation_steps
        max_train_batches = getattr(self.config.trainer, "max_train_batches", None)
        stop_at_epoch_end = getattr(
            self.config.trainer, "stop_at_epoch_end", False
        )
        if max_train_batches is not None or stop_at_epoch_end:
            if not self._train_batches_per_epoch:
                raise ValueError(
                    "Epoch-bounded accumulation requires a finite training loader."
                )
            if max_train_batches is not None:
                remaining_batches = max_train_batches - self.state.micro_step
                if remaining_batches < 1:
                    raise RuntimeError(
                        "The configured training-batch budget is exhausted."
                    )
                microbatch_limit = min(microbatch_limit, remaining_batches)
            batches_to_epoch_end = self._train_batches_per_epoch - (
                self.state.micro_step % self._train_batches_per_epoch
            )
            microbatch_limit = min(microbatch_limit, batches_to_epoch_end)

        loop_schedule = getattr(self.config.trainer, "loop_depth_schedule", None)
        if (
            microbatch_limit == 1
            and not self.runtime.is_distributed
            and callable(getattr(self.task, "prepare_batch_on_host", None))
            and callable(getattr(self.task, "training_step_prepared", None))
        ):
            raw_batch = self._next_batch()
            prepared_from_prefetch = isinstance(raw_batch, _PreparedHostBatch)
            if prepared_from_prefetch or self._can_prepare_on_host(raw_batch):
                if prepared_from_prefetch:
                    task_batch, counts = raw_batch.task_batch, raw_batch.counts
                else:
                    task_batch, counts = self.task.prepare_batch_on_host(raw_batch)
                self.state.micro_step += 1
                if self._train_batches_per_epoch:
                    self.state.epoch = (
                        self.state.micro_step // self._train_batches_per_epoch
                    )
                token_count = counts.supervised_tokens
                if self.config.trainer.max_tokens is not None:
                    global_microbatch_tokens = self._global_microbatch_tokens(
                        local_tokens=token_count,
                        exact=counts.exact,
                    )
                    if self._global_tokens_seen is None:
                        raise RuntimeError("Global token budget was not initialized.")
                    self._global_tokens_seen += global_microbatch_tokens
                active_loops = resolve_scheduled_num_loops(
                    loop_schedule,
                    step=self.state.step,
                    micro_idx=0,
                    grad_accum=accumulation_steps,
                )
                step_fn = self._resolve_single_step_fn(num_loops=active_loops)
                task_batch = self.runtime.prepare_batch(task_batch)
                mean_loss, grad_norm = step_fn(task_batch, counts)
                if not getattr(self.runtime, "compile_optimizer_in_step", True):
                    grad_norm = self._run_clip_and_optimizer_step()
                observe_accumulation = getattr(
                    self.runtime,
                    "observe_accumulation_steps",
                    None,
                )
                if callable(observe_accumulation):
                    observe_accumulation(1)
                self._update_accumulated_state(
                    total_tokens=token_count,
                    total_sequences=counts.sequences,
                    loss_numerator=mean_loss,
                    exact_tokens=False,
                    grad_norm=grad_norm,
                )
                self._advance_scheduler(total_tokens=token_count)
                self.state.learning_rate = self._current_learning_rate()
                self._update_ema()
                self.runtime.on_step_end(self.state.step)
                return
            self._train_iterator = self._prepend_batch(raw_batch)

        total_tokens = 0
        total_sequences = 0
        loss_numerator: torch.Tensor | None = None
        exact_tokens = True
        micro_steps = 0
        runtime_dev_type = getattr(getattr(self.runtime, "device", None), "type", None)
        use_compiled_microbatch = (
            runtime_dev_type in {"cuda", "tpu"}
            and bool(getattr(self.runtime, "_compile_enabled", False))
            and callable(getattr(self.task, "prepare_batch_on_host", None))
            and callable(getattr(self.task, "training_step_prepared", None))
            and callable(getattr(self.runtime, "compile_training_step", None))
        )

        for micro_idx in range(microbatch_limit):
            active_loops = resolve_scheduled_num_loops(
                loop_schedule,
                step=self.state.step,
                micro_idx=micro_idx,
                grad_accum=accumulation_steps,
            )
            if use_compiled_microbatch:
                raw_batch = self._next_batch()
                prepared_from_prefetch = isinstance(raw_batch, _PreparedHostBatch)
                if prepared_from_prefetch or self._can_prepare_on_host(raw_batch):
                    if prepared_from_prefetch:
                        task_batch, counts = raw_batch.task_batch, raw_batch.counts
                    else:
                        task_batch, counts = self.task.prepare_batch_on_host(raw_batch)
                    if counts.exact and counts.supervised_tokens > 0:
                        self.state.micro_step += 1
                        if self._train_batches_per_epoch:
                            self.state.epoch = (
                                self.state.micro_step // self._train_batches_per_epoch
                            )
                        micro_steps += 1
                        token_count = counts.supervised_tokens
                        stop_after_microbatch = False
                        max_tokens = self._active_token_budget()
                        if max_tokens is not None:
                            global_microbatch_tokens = self._global_microbatch_tokens(
                                local_tokens=token_count,
                                exact=counts.exact,
                            )
                            if self._global_tokens_seen is None:
                                raise RuntimeError("Global token budget was not initialized.")
                            self._global_tokens_seen += global_microbatch_tokens
                            stop_after_microbatch = self._global_tokens_seen >= max_tokens
                        is_last_microbatch = (
                            (micro_idx == microbatch_limit - 1) or stop_after_microbatch
                        )
                        accelerator = getattr(self.runtime, "_accelerator", None)
                        if microbatch_limit > 1 and accelerator is None:
                            from trainlm.runtime.distributed_overlap import (
                                set_fsdp2_requires_gradient_sync,
                            )

                            set_fsdp2_requires_gradient_sync(
                                self.model,
                                is_last_microbatch,
                            )
                        microbatch_fn = self._resolve_microbatch_step_fn(num_loops=active_loops)
                        task_batch = self.runtime.prepare_batch(task_batch)
                        if accelerator is not None and not is_last_microbatch:
                            with accelerator.no_sync(self.model):
                                detached_weighted_loss = microbatch_fn(task_batch, counts)
                        elif (
                            microbatch_limit > 1
                            and not is_last_microbatch
                            and callable(getattr(self.model, "no_sync", None))
                        ):
                            with self.model.no_sync():
                                detached_weighted_loss = microbatch_fn(task_batch, counts)
                        else:
                            detached_weighted_loss = microbatch_fn(task_batch, counts)
                        total_tokens += token_count
                        total_sequences += counts.sequences
                        loss_numerator = (
                            detached_weighted_loss
                            if loss_numerator is None
                            else loss_numerator + detached_weighted_loss
                        )
                        if stop_after_microbatch:
                            break
                        continue
                self._train_iterator = self._prepend_batch(raw_batch)

            next_item = self._next_batch()
            if isinstance(next_item, _PreparedHostBatch):
                if active_loops is not None:
                    result = self.task.training_step_prepared(
                        self.model,
                        next_item.task_batch,
                        next_item.counts,
                        self.runtime,
                        num_loops=active_loops,
                    )
                else:
                    result = self.task.training_step_prepared(
                        self.model,
                        next_item.task_batch,
                        next_item.counts,
                        self.runtime,
                    )
            elif active_loops is not None:
                result = self.task.training_step(
                    self.model,
                    next_item,
                    self.runtime,
                    num_loops=active_loops,
                )
            else:
                result = self.task.training_step(
                    self.model,
                    next_item,
                    self.runtime,
                )
            self.state.micro_step += 1
            if self._train_batches_per_epoch:
                self.state.epoch = (
                    self.state.micro_step // self._train_batches_per_epoch
                )
            micro_steps += 1
            token_count = result.tokens.supervised_tokens
            stop_after_microbatch = False
            max_tokens = self._active_token_budget()
            if max_tokens is not None:
                global_microbatch_tokens = self._global_microbatch_tokens(
                    local_tokens=token_count,
                    exact=result.tokens.exact,
                )
                if self._global_tokens_seen is None:
                    raise RuntimeError("Global token budget was not initialized.")
                self._global_tokens_seen += global_microbatch_tokens
                stop_after_microbatch = self._global_tokens_seen >= max_tokens

            if not result.tokens.exact or token_count <= 0:
                if accumulation_steps != 1:
                    raise ValueError(
                        "Gradient accumulation requires exact positive "
                        "supervised-token counts."
                    )
                exact_tokens = False
                self.runtime.backward(result.loss)
                loss_numerator = result.loss.detach()
                total_sequences = result.tokens.sequences
                break

            is_last_microbatch = (
                (micro_idx == microbatch_limit - 1) or stop_after_microbatch
            )
            accelerator = getattr(self.runtime, "_accelerator", None)
            if microbatch_limit > 1 and accelerator is None:
                from trainlm.runtime.distributed_overlap import (
                    set_fsdp2_requires_gradient_sync,
                )

                set_fsdp2_requires_gradient_sync(
                    self.model,
                    is_last_microbatch,
                )
            weighted_loss = result.loss * token_count
            if accelerator is not None and not is_last_microbatch:
                with accelerator.no_sync(self.model):
                    self.runtime.backward(weighted_loss)
            else:
                self.runtime.backward(weighted_loss)
            total_tokens += token_count
            total_sequences += result.tokens.sequences
            detached_weighted_loss = weighted_loss.detach()
            loss_numerator = (
                detached_weighted_loss
                if loss_numerator is None
                else loss_numerator + detached_weighted_loss
            )

            if stop_after_microbatch:
                break

        if loss_numerator is None:
            raise RuntimeError("Training update produced no loss.")
        global_loss_numerator = None
        global_token_tensor = None
        global_tokens = None
        global_sequences = None
        if (
            self.runtime.is_distributed
            and exact_tokens
            and getattr(
                self.runtime,
                "mean_reduces_gradients_before_clipping",
                False,
            )
        ):
            detached_loss_numerator = loss_numerator.detach()
            local_update_stats = torch.stack(
                (
                    detached_loss_numerator.to(dtype=torch.float32),
                    detached_loss_numerator.new_tensor(
                        float(total_tokens), dtype=torch.float32
                    ),
                    detached_loss_numerator.new_tensor(
                        float(total_sequences), dtype=torch.float32
                    ),
                )
            )
            global_update_stats = self.runtime.reduce_sum(local_update_stats)
            global_loss_numerator = global_update_stats[0]
            global_token_tensor = global_update_stats[1]
            global_tokens = int(global_update_stats[1].item())
            global_sequences = int(global_update_stats[2].item())

        observe_accumulation = getattr(
            self.runtime,
            "observe_accumulation_steps",
            None,
        )
        if callable(observe_accumulation):
            observe_accumulation(micro_steps)
        if exact_tokens:
            if total_tokens <= 0:
                raise ValueError("Training update produced no supervised tokens.")
            if (
                self.runtime.is_distributed
                and getattr(
                    self.runtime,
                    "mean_reduces_gradients_before_clipping",
                    False,
                )
            ):
                # Convert each rank's accumulated loss sum into the global
                # supervised-token mean before a backend's pre-clip gradient
                # average: (world_size / global_tokens) * mean_r(local_sum).
                if global_token_tensor is None:
                    raise RuntimeError(
                        "Distributed token totals were not reduced before scaling."
                    )
                gradient_scale = self.runtime.world_size / global_token_tensor
            else:
                gradient_scale = 1.0 / total_tokens
            self.runtime.scale_gradients(self.model.parameters(), gradient_scale)

        grad_norm = self._run_clip_and_optimizer_step()

        # XLA flushes the optimizer update in ``on_step_end`` below. Calling
        # synchronize here as well creates two mark_step boundaries per update
        # and fragments the lazy graph on TPU. Other runtimes keep their normal
        # optimizer semantics through their own on_step_end hook.

        self._update_accumulated_state(
            total_tokens=total_tokens,
            total_sequences=total_sequences,
            loss_numerator=loss_numerator,
            exact_tokens=exact_tokens,
            grad_norm=grad_norm,
            global_loss_numerator=global_loss_numerator,
            global_tokens=global_tokens,
            global_sequences=global_sequences,
        )
        self._advance_scheduler(total_tokens=total_tokens)
        self.state.learning_rate = self._current_learning_rate()
        self._update_ema()

        self.runtime.on_step_end(self.state.step)

    def _update_ema(self) -> None:
        ema = getattr(self, "ema", None)
        if ema is not None:
            ema.update(self.model, step=self.state.step)

    @staticmethod
    def _can_prepare_on_host(raw_batch: Any) -> bool:
        from collections.abc import Mapping

        if not isinstance(raw_batch, Mapping):
            return False
        return all(
            not isinstance(value, torch.Tensor) or value.device.type == "cpu"
            for value in raw_batch.values()
        )

    def _prepend_batch(self, raw_batch: Any) -> Iterator:
        from itertools import chain

        assert self._train_iterator is not None
        return chain((raw_batch,), self._train_iterator)

    def _resolve_single_step_fn(self, *, num_loops: int | None = None):
        key = int(num_loops) if num_loops is not None else None
        if key is None and self._compiled_single_step_fn is not None:
            return self._compiled_single_step_fn
        cached = self._compiled_single_step_fns.get(key)
        if cached is not None:
            return cached

        include_optimizer = bool(
            getattr(self.runtime, "compile_optimizer_in_step", True)
        )
        static_loops = key

        def _single_step_tensors(task_batch, counts):
            step_model = (
                getattr(self.model, "_orig_mod", self.model)
                if self._compiled_single_step_active
                else self.model
            )
            if static_loops is not None:
                result = self.task.training_step_prepared(
                    step_model,
                    task_batch,
                    counts,
                    self.runtime,
                    num_loops=static_loops,
                )
            else:
                result = self.task.training_step_prepared(
                    step_model,
                    task_batch,
                    counts,
                    self.runtime,
                )
            self.runtime.backward(result.loss)
            grad_norm = None
            if include_optimizer:
                if self.config.trainer.max_grad_norm > 0:
                    grad_norm = self.runtime.clip_gradients(
                        step_model.parameters(),
                        self.config.trainer.max_grad_norm,
                    )
                self.runtime.optimizer_step(self.optimizer)
            return result.loss.detach(), grad_norm

        compile_fn = getattr(self.runtime, "compile_training_step", None)
        if callable(compile_fn):
            compiled = compile_fn(_single_step_tensors)
            self._compiled_single_step_active = compiled is not _single_step_tensors
        else:
            self._compiled_single_step_active = False
            compiled = _single_step_tensors
        self._compiled_single_step_fns[key] = compiled
        if key is None:
            self._compiled_single_step_fn = compiled
        if self._compiled_single_step_active and include_optimizer:
            self._sync_optimizer_lr_tensors()
        return compiled

    def _resolve_microbatch_step_fn(self, *, num_loops: int | None = None):
        key = int(num_loops) if num_loops is not None else None
        if key is None and self._compiled_microbatch_step_fn is not None:
            return self._compiled_microbatch_step_fn
        cached = self._compiled_microbatch_step_fns.get(key)
        if cached is not None:
            return cached

        static_loops = key

        def _microbatch_step_tensors(task_batch, counts):
            step_model = (
                getattr(self.model, "_orig_mod", self.model)
                if self._compiled_microbatch_step_active
                else self.model
            )
            if static_loops is not None:
                result = self.task.training_step_prepared(
                    step_model,
                    task_batch,
                    counts,
                    self.runtime,
                    num_loops=static_loops,
                )
            else:
                result = self.task.training_step_prepared(
                    step_model,
                    task_batch,
                    counts,
                    self.runtime,
                )
            weighted_loss = result.loss * counts.supervised_tokens
            self.runtime.backward(weighted_loss)
            return weighted_loss.detach()

        compile_fn = getattr(self.runtime, "compile_training_step", None)
        if callable(compile_fn):
            compiled = compile_fn(_microbatch_step_tensors)
            self._compiled_microbatch_step_active = compiled is not _microbatch_step_tensors
        else:
            self._compiled_microbatch_step_active = False
            compiled = _microbatch_step_tensors
        self._compiled_microbatch_step_fns[key] = compiled
        if key is None:
            self._compiled_microbatch_step_fn = compiled
        return compiled

    def _compiled_lr_tensors_active(self) -> bool:
        return bool(
            (
                getattr(self, "_compiled_single_step_active", False)
                and getattr(self.runtime, "compile_optimizer_in_step", True)
            )
            or getattr(self, "_compiled_stateless_opt_active", False)
        )

    def _resolve_stateless_optimizer_step_fn(self):
        if not getattr(self.runtime, "compile_stateless_optimizer_step", False):
            return None
        compile_fn = getattr(self.runtime, "compile_training_step", None)
        if not callable(compile_fn):
            return None
        if not isinstance(self.optimizer, torch.optim.AdamW):
            return None
        param_groups = getattr(self.optimizer, "param_groups", None)
        if not param_groups:
            return None
        for group in param_groups:
            if (
                group.get("amsgrad", False)
                or group.get("maximize", False)
                or group.get("differentiable", False)
            ):
                return None

        active_params: list[torch.nn.Parameter] = []
        for group in param_groups:
            for param in group.get("params", ()):
                if (
                    isinstance(param, torch.Tensor)
                    and param.requires_grad
                    and param.grad is not None
                ):
                    active_params.append(param)
        if not active_params:
            return None
        active_tuple = tuple(active_params)
        clip_max_norm = float(self.config.trainer.max_grad_norm)
        if (
            self._compiled_stateless_opt_fn is not None
            and self._compiled_stateless_opt_params == active_tuple
            and getattr(self, "_compiled_stateless_opt_clip_norm", None) == clip_max_norm
        ):
            return self._compiled_stateless_opt_fn

        state_policy = getattr(self.optimizer, "state_policy", None)
        mu_dtype = state_policy.mu_dtype if state_policy is not None else torch.float32
        nu_dtype = state_policy.nu_dtype if state_policy is not None else torch.float32

        group_specs = []
        with torch.no_grad():
            for group in param_groups:
                beta1, beta2 = group.get("betas", (0.9, 0.999))
                eps = float(group.get("eps", 1e-8))
                weight_decay = float(group.get("weight_decay", 0.0))
                g_params = []
                g_exp_avgs = []
                g_exp_avg_sqs = []
                g_steps = []
                for param in group.get("params", ()):
                    if not (
                        isinstance(param, torch.Tensor)
                        and param.requires_grad
                        and param.grad is not None
                    ):
                        continue
                    state = self.optimizer.state[param]
                    step_t = state.get("step")
                    if (
                        not isinstance(step_t, torch.Tensor)
                        or step_t.device != param.device
                        or step_t.dtype != torch.float32
                        or step_t.ndim != 0
                    ):
                        step_val = (
                            float(step_t.item())
                            if isinstance(step_t, torch.Tensor)
                            else float(step_t or 0.0)
                        )
                        step_t = torch.tensor(
                            step_val, dtype=torch.float32, device=param.device
                        )
                        state["step"] = step_t
                    exp_avg = state.get("exp_avg")
                    if (
                        not isinstance(exp_avg, torch.Tensor)
                        or exp_avg.device != param.device
                        or exp_avg.dtype != mu_dtype
                    ):
                        exp_avg = (
                            exp_avg.to(device=param.device, dtype=mu_dtype)
                            if isinstance(exp_avg, torch.Tensor)
                            else torch.zeros_like(param, dtype=mu_dtype)
                        )
                        state["exp_avg"] = exp_avg
                    exp_avg_sq = state.get("exp_avg_sq")
                    if (
                        not isinstance(exp_avg_sq, torch.Tensor)
                        or exp_avg_sq.device != param.device
                        or exp_avg_sq.dtype != nu_dtype
                    ):
                        exp_avg_sq = (
                            exp_avg_sq.to(device=param.device, dtype=nu_dtype)
                            if isinstance(exp_avg_sq, torch.Tensor)
                            else torch.zeros_like(param, dtype=nu_dtype)
                        )
                        state["exp_avg_sq"] = exp_avg_sq
                    g_params.append(param)
                    g_exp_avgs.append(exp_avg)
                    g_exp_avg_sqs.append(exp_avg_sq)
                    g_steps.append(step_t)
                group_specs.append(
                    (
                        tuple(g_params),
                        tuple(g_exp_avgs),
                        tuple(g_exp_avg_sqs),
                        tuple(g_steps),
                        float(beta1),
                        float(beta2),
                        eps,
                        weight_decay,
                    )
                )

        specs_tuple = tuple(group_specs)
        needs_explicit_all_reduce = callable(
            getattr(self.runtime, "needs_explicit_grad_all_reduce", None)
        ) and bool(
            self.runtime.needs_explicit_grad_all_reduce(
                model=self.model,
                has_training_view=getattr(self.task, "training_view", None) is not None,
            )
        )
        all_reduce_fn = (
            getattr(self.runtime, "all_reduce_gradients", None)
            if needs_explicit_all_reduce
            else None
        )

        def _stateless_opt_step(
            grads: list[torch.Tensor],
            lr_tensors: list[torch.Tensor],
        ) -> torch.Tensor | None:
            with torch.no_grad():
                if callable(all_reduce_fn) and grads:
                    all_reduce_fn(grads)
                total_norm: torch.Tensor | None = None
                if clip_max_norm > 0.0 and grads:
                    sq_norms = [torch.sum(g.float() * g.float()) for g in grads]
                    total_norm = torch.sqrt(torch.stack(sq_norms).sum())
                    clip_coef = torch.clamp(
                        clip_max_norm / (total_norm + 1e-6), max=1.0
                    )
                    for g in grads:
                        g.mul_(clip_coef.to(g.dtype))

                grad_offset = 0
                for idx, (
                    g_params,
                    g_exp_avgs,
                    g_exp_avg_sqs,
                    g_steps,
                    beta1,
                    beta2,
                    eps,
                    weight_decay,
                ) in enumerate(specs_tuple):
                    n_group = len(g_params)
                    if n_group == 0:
                        continue
                    group_grads = grads[grad_offset : grad_offset + n_group]
                    grad_offset += n_group
                    lr_t = lr_tensors[idx]
                    for s in g_steps:
                        s.add_(1.0)
                    step_t = g_steps[0]
                    bias_correction1 = 1.0 - (beta1 ** step_t)
                    bias_correction2_sqrt = torch.sqrt(1.0 - (beta2 ** step_t))
                    neg_step_size = -lr_t / bias_correction1
                    decay_scale = (
                        1.0 - lr_t * weight_decay if weight_decay != 0.0 else None
                    )
                    for p, g, exp_avg, exp_avg_sq in zip(
                        g_params, group_grads, g_exp_avgs, g_exp_avg_sqs
                    ):
                        if decay_scale is not None:
                            p.mul_(decay_scale.to(p.dtype))
                        g_mu = g.to(exp_avg.dtype) if g.dtype != exp_avg.dtype else g
                        g_nu = (
                            g.to(exp_avg_sq.dtype)
                            if g.dtype != exp_avg_sq.dtype
                            else g
                        )
                        exp_avg.lerp_(g_mu, 1.0 - beta1)
                        exp_avg_sq.mul_(beta2).addcmul_(g_nu, g_nu, value=1.0 - beta2)
                        denom = (exp_avg_sq.float().sqrt() / bias_correction2_sqrt).add_(
                            eps
                        )
                        update = (exp_avg.float() / denom) * neg_step_size
                        p.add_(update.to(p.dtype))
                return total_norm

        self._compiled_stateless_opt_active = True
        self._sync_optimizer_lr_tensors()
        compiled = compile_fn(_stateless_opt_step)
        if compiled is _stateless_opt_step:
            self._compiled_stateless_opt_active = False
            self._compiled_stateless_opt_fn = None
            self._compiled_stateless_opt_params = ()
            return None
        self._compiled_stateless_opt_fn = compiled
        self._compiled_stateless_opt_params = active_tuple
        self._compiled_stateless_opt_clip_norm = clip_max_norm
        return compiled

    def _run_clip_and_optimizer_step(self) -> torch.Tensor | None:
        stateless_fn = self._resolve_stateless_optimizer_step_fn()
        if stateless_fn is not None:
            grads = [p.grad for p in self._compiled_stateless_opt_params]
            lr_tensors = self._lr_tensors or []
            grad_norm = stateless_fn(grads, lr_tensors)
            self.optimizer._opt_called = True
            return grad_norm
        if callable(
            getattr(self.runtime, "needs_explicit_grad_all_reduce", None)
        ) and self.runtime.needs_explicit_grad_all_reduce(
            model=self.model,
            has_training_view=getattr(self.task, "training_view", None) is not None,
        ):
            all_reduce_fn = getattr(self.runtime, "all_reduce_gradients", None)
            if callable(all_reduce_fn):
                all_reduce_fn(
                    [
                        p.grad
                        for p in self.model.parameters()
                        if p.requires_grad and p.grad is not None
                    ]
                )
        grad_norm = None
        if self.config.trainer.max_grad_norm > 0:
            grad_norm = self.runtime.clip_gradients(
                self.model.parameters(),
                self.config.trainer.max_grad_norm,
            )
            if grad_norm is not None and hasattr(grad_norm, "full_tensor"):
                grad_norm = grad_norm.full_tensor()
        self.runtime.optimizer_step(self.optimizer)
        return grad_norm

    def _sync_optimizer_lr_tensors(self) -> None:
        """Keep ``group['lr']`` as persistent 0-D tensors when compiled to prevent Dynamo recompiles."""
        if not (
            (
                getattr(self, "_compiled_single_step_active", False)
                and getattr(getattr(self, "runtime", None), "compile_optimizer_in_step", True)
            )
            or getattr(self, "_compiled_stateless_opt_active", False)
        ):
            return
        param_groups = getattr(self.optimizer, "param_groups", None)
        if not param_groups:
            return
        is_adamw = isinstance(self.optimizer, torch.optim.AdamW)
        if getattr(self, "_lr_tensors", None) is None:
            self._lr_tensors = []
        if getattr(self, "_lr_values", None) is None:
            self._lr_values = []
        default_device = getattr(self.runtime, "device", None) or torch.device("cpu")
        for idx, group in enumerate(param_groups):
            if is_adamw and "capturable" in group:
                group["capturable"] = True
            current_lr = group.get("lr")
            if current_lr is None:
                continue
            if idx < len(self._lr_tensors) and current_lr is self._lr_tensors[idx]:
                lr_value = self._lr_values[idx]
            else:
                lr_value = float(
                    current_lr.item()
                    if isinstance(current_lr, torch.Tensor)
                    else current_lr
                )
            if idx >= len(self._lr_tensors):
                target_device = default_device
                for param in group.get("params", ()):
                    if isinstance(param, torch.Tensor):
                        target_device = param.device
                        break
                self._lr_tensors.append(
                    torch.tensor(lr_value, dtype=torch.float32, device=target_device)
                )
                self._lr_values.append(lr_value)
            elif lr_value != self._lr_values[idx]:
                self._lr_tensors[idx].fill_(lr_value)
                self._lr_values[idx] = lr_value
            group["lr"] = self._lr_tensors[idx]

    def _advance_scheduler(self, *, total_tokens: int) -> None:
        """Advance token-indexed schedules by cumulative consumed tokens."""

        if (
            (
                (
                    getattr(self, "_compiled_single_step_active", False)
                    and getattr(
                        getattr(self, "runtime", None), "compile_optimizer_in_step", True
                    )
                )
                or getattr(self, "_compiled_stateless_opt_active", False)
            )
            and getattr(self, "_lr_values", None)
            and getattr(self, "_lr_tensors", None)
        ):
            param_groups = getattr(self.optimizer, "param_groups", None) or ()
            for idx, group in enumerate(param_groups):
                if (
                    idx < len(self._lr_values)
                    and group.get("lr") is self._lr_tensors[idx]
                ):
                    group["lr"] = self._lr_values[idx]

        step_tokens = getattr(self.scheduler, "step_tokens", None)
        if callable(step_tokens):
            # Use exact global counts when the backend advertises mean-reduced
            # gradients or when global token-budget tracking is active.
            global_tokens_seen = getattr(self, "_global_tokens_seen", None)
            if global_tokens_seen is None:
                if getattr(
                    self.runtime,
                    "mean_reduces_gradients_before_clipping",
                    False,
                ):
                    global_tokens_seen = self._sum_tokens(self.state.tokens_seen)
                else:
                    global_tokens_seen = (
                        self.state.tokens_seen * self.runtime.world_size
                    )
            step_tokens(global_tokens_seen)
        else:
            del total_tokens
            self.scheduler.step()
        sync_lr = getattr(self, "_sync_optimizer_lr_tensors", None)
        if callable(sync_lr):
            sync_lr()

    def _evaluation_step(self, batch) -> TaskResult:
        """Dispatch one evaluation batch through the selected task."""

        return self.task.evaluation_step(
            self.model,
            batch,
            self.runtime,
        )

    def _evaluation_results(self):
        """Yield evaluation results without retaining the evaluation set."""

        evaluation = getattr(self.config, "evaluation", None)
        maximum = getattr(evaluation, "max_batches", None)
        for batch_index, batch in enumerate(self.eval_dataloader):
            if maximum is not None and batch_index >= maximum:
                break
            yield self._evaluation_step(batch)

    def evaluate(self) -> dict[str, float]:
        """Run evaluation, including after training has finalized."""

        if self.eval_dataloader is None:
            raise RuntimeError(
                "Evaluation requested but no evaluation dataloader is configured."
            )

        previous_phase = self.state.phase
        if previous_phase not in {
            TrainerPhase.CREATED,
            TrainerPhase.PREPARED,
            TrainerPhase.TRAINING,
            TrainerPhase.FINALIZED,
        }:
            raise RuntimeError(
                f"Cannot evaluate trainer in phase '{previous_phase.value}'."
            )
        self.state.transition(TrainerPhase.EVALUATING)
        was_training = self.model.training
        self.model.eval()

        try:
            with torch.no_grad():
                distributed_aggregator = getattr(
                    self.task,
                    "aggregate_distributed_evaluation_stream",
                    None,
                )
                stream_aggregator = getattr(
                    self.task,
                    "aggregate_evaluation_stream",
                    None,
                )
                if self.runtime.is_distributed and callable(distributed_aggregator):
                    metrics = distributed_aggregator(
                        self._evaluation_results(), self.runtime
                    )
                elif callable(stream_aggregator):
                    metrics = stream_aggregator(self._evaluation_results())
                else:
                    results: list[TaskResult] = []
                    for result in self._evaluation_results():
                        results.append(result)
                    metrics = self.task.aggregate_evaluation(results)
            self.callback_handler.on_evaluate(self.state, self.control)
            self.callback_handler.on_metrics(
                self.state,
                self.control,
                metrics,
            )
            return metrics
        except BaseException as exc:
            self.state.mark_failed(exc)
            raise
        finally:
            if was_training:
                self.model.train()
            if self.state.phase == TrainerPhase.EVALUATING:
                self.state.transition(previous_phase)

    def _get_async_checkpoint_writer(self):
        writer = getattr(self, "_async_checkpoint_writer", None)
        if writer is None:
            from trainlm.runtime.async_checkpoint import AsyncCheckpointWriter

            writer = AsyncCheckpointWriter()
            self._async_checkpoint_writer = writer
        return writer

    def flush_checkpoints(self) -> None:
        """Wait for any pending async checkpoint write and propagate errors."""
        writer = getattr(self, "_async_checkpoint_writer", None)
        if writer is not None:
            writer.flush()

    def _close_checkpoint_writer(self, *, raise_on_error: bool = True) -> None:
        writer = getattr(self, "_async_checkpoint_writer", None)
        if writer is not None:
            try:
                writer.close(raise_on_error=raise_on_error)
            finally:
                self._async_checkpoint_writer = None

    def save_model(self):
        raise NotImplementedError

    def save_checkpoint(self, destination: object | None = None) -> object:
        """Run a checkpoint save hook within backend coordination barriers."""

        if self._checkpoint_saver is None:
            raise NotImplementedError(
                "Provide checkpoint_saver; checkpoint file formats are owned by M7."
            )
        previous_phase = self.state.phase
        if previous_phase not in {
            TrainerPhase.CREATED,
            TrainerPhase.PREPARED,
            TrainerPhase.TRAINING,
        }:
            raise RuntimeError(
                f"Cannot save checkpoint in phase '{previous_phase.value}'."
            )
        name = str(destination) if destination is not None else "manual"
        saved_step = self.state.step
        try:
            self.flush_checkpoints()
        except BaseException as exc:
            self.state.mark_failed(exc)
            raise
        self.state.transition(TrainerPhase.SAVING)
        success = False
        try:
            self.runtime.before_checkpoint(name)
            self._async_checkpoint_active = bool(
                getattr(
                    getattr(self.config, "checkpoint", None),
                    "async_checkpoint",
                    True,
                )
            )
            try:
                result = self._checkpoint_saver(self, destination)
            finally:
                self._async_checkpoint_active = False
            self.callback_handler.on_save_checkpoint(self.state, self.control)
            self._last_checkpoint_step = saved_step
            self._last_checkpoint_path = result
            success = True
            return result
        except BaseException as exc:
            self.state.mark_failed(exc)
            raise
        finally:
            try:
                self.runtime.after_checkpoint(name, success=success)
            except BaseException as exc:
                self.state.mark_failed(exc)
                raise
            finally:
                if self.state.phase == TrainerPhase.SAVING:
                    self.state.transition(previous_phase)

    def load_checkpoint(self, source: object | None = None) -> object:
        """Restore through a checkpoint hook and publish a resume event."""

        if self._checkpoint_loader is None:
            raise NotImplementedError(
                "Provide checkpoint_loader; checkpoint file formats are owned by M7."
            )
        if self.state.phase == TrainerPhase.CREATED:
            self.prepare()
        if self.state.phase != TrainerPhase.PREPARED:
            raise RuntimeError(
                f"Cannot resume trainer in phase '{self.state.phase.value}'."
            )
        try:
            self.flush_checkpoints()
        except BaseException as exc:
            self.state.mark_failed(exc)
            raise
        self.state.transition(TrainerPhase.RESUMING)
        success = False
        try:
            self.runtime.before_checkpoint("resume")
            self._close_prefetcher()
            result = self._checkpoint_loader(self, source)
            self._compiled_stateless_opt_fn = None
            self._compiled_stateless_opt_active = False
            self._compiled_stateless_opt_params = ()
            self._lr_tensors = None
            self._lr_values = None
            self.callback_handler.on_resume(self.state, self.control)
            self._last_checkpoint_step = self.state.step
            success = True
            return result
        except BaseException as exc:
            self.state.mark_failed(exc)
            raise
        finally:
            try:
                self.runtime.after_checkpoint("resume", success=success)
            except BaseException as exc:
                self.state.mark_failed(exc)
                raise
            finally:
                if self.state.phase == TrainerPhase.RESUMING:
                    self.state.transition(TrainerPhase.PREPARED)

    def finalize(self) -> TrainerState:
        """Finalize a prepared trainer that is not actively training."""

        if self.state.phase == TrainerPhase.FINALIZED:
            return self.state
        if self.state.phase == TrainerPhase.TRAINING:
            raise RuntimeError("Request stop and let train() finalize the trainer.")
        if self.state.phase != TrainerPhase.FAILED:
            self.state.transition(TrainerPhase.STOPPING)
        try:
            try:
                self._close_checkpoint_writer(
                    raise_on_error=(self.state.phase != TrainerPhase.FAILED)
                )
            finally:
                self.runtime.finalize()
        finally:
            if self.state.phase == TrainerPhase.FAILED:
                self.state.transition(TrainerPhase.STOPPING)
            if self.state.phase == TrainerPhase.STOPPING:
                self.state.transition(TrainerPhase.FINALIZED)
        return self.state
