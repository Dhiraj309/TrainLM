"""Phase 2 Run A / B / C ceiling ablation benchmark for TrainLM.

Quantifies the hard Amdahl's Law ceiling on end-to-end pretraining host/input
overhead across three synchronized steady-state arms (default 25 steps, warmup
steps 1..5, measured steady-state window steps 6..25):

- Run A (Production Host Pipeline, Post-Phase-1):
  ``PackedBinDataset`` -> trivial-mask omission -> ``AsyncBatchPrefetcher`` ->
  off-thread ``prepare_batch_on_host`` -> H2D -> device step.
- Run B (Host Prep Removed):
  Pre-allocated CPU (pinned on CUDA/ROCm) ``_PreparedHostBatch`` iterator ->
  H2D -> device step (zero shard I/O, zero ``prepare_batch_on_host``).
- Run C (Device-Staged Ceiling):
  Pre-staged on-device HBM ``_PreparedHostBatch`` iterator with
  ``materialize_loss_every_steps = steps`` (zero shard I/O, zero host prep,
  zero H2D transfer, zero per-step loss ``.item()`` sync).

Also supports optional 100 MiB shard validation throughput benchmarking,
checkpoint pause measurement, and ``torch.profiler`` capture over steps 6..15.
Never alters production defaults in ``src/trainlm/``.
"""

from __future__ import annotations

import argparse
from array import array
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys
import tempfile
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))


def _resolve_device_mode(requested: str, torch_mod: Any) -> str:
    if requested != "auto":
        return requested
    accel_mod = getattr(torch_mod, "accelerator", None)
    if accel_mod is not None:
        try:
            current = accel_mod.current_accelerator()
            if getattr(current, "type", None) == "tpu" and accel_mod.is_available():
                return "native_tpu"
        except Exception:
            pass
    if torch_mod.cuda.is_available():
        return "cuda"
    return "cpu"


def _resolve_precision(requested: str, device_mode: str, torch_mod: Any) -> str:
    if requested != "auto":
        return requested
    if device_mode == "native_tpu":
        return "bf16"
    if device_mode == "cuda":
        if torch_mod.cuda.is_bf16_supported():
            return "bf16"
        return "fp16"
    return "fp32"


def _percentile(sorted_values: list[float], p: float) -> float:
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    idx = min(len(sorted_values) - 1, max(0, math.ceil(p * len(sorted_values)) - 1))
    return float(sorted_values[idx])


def _parse_schedule(spec: str | None) -> tuple[int, ...] | None:
    if spec is None or not spec.strip():
        return None
    parts = [int(part.strip()) for part in spec.split(",") if part.strip()]
    if not parts or any(val < 1 for val in parts):
        raise ValueError(f"Invalid --loop-depth-schedule value: {spec!r}")
    return tuple(parts)


class _RepeatingPreparedLoader:
    """Deterministic finite iterable yielding pre-built ``_PreparedHostBatch`` items."""

    def __init__(self, template_batch: Any, num_batches: int, batch_size: int) -> None:
        self._template_batch = template_batch
        self._num_batches = max(1, int(num_batches))
        self.batch_size = int(batch_size)
        self.num_workers = 0

    def __len__(self) -> int:
        return self._num_batches

    def __iter__(self):
        for _ in range(self._num_batches):
            yield self._template_batch


def _clone_batch_to_pinned_cpu(batch: Any, torch_mod: Any) -> Any:
    if isinstance(batch, torch_mod.Tensor):
        t = batch.detach().cpu()
        if torch_mod.cuda.is_available():
            try:
                return t.pin_memory()
            except Exception:
                return t
        return t
    if isinstance(batch, dict):
        return {k: _clone_batch_to_pinned_cpu(v, torch_mod) for k, v in batch.items()}
    if isinstance(batch, tuple):
        return tuple(_clone_batch_to_pinned_cpu(v, torch_mod) for v in batch)
    if isinstance(batch, list):
        return [_clone_batch_to_pinned_cpu(v, torch_mod) for v in batch]
    return batch


def _build_model_and_config(args: argparse.Namespace) -> Any:
    from trainlm.config import LaughLMLoopConfig
    from trainlm.model import LaughLMLoopForCausalLM

    schedule = _parse_schedule(args.loop_depth_schedule)
    use_pallas_norm = bool(args.device_mode == "native_tpu" and not args.smoke)

    if args.smoke and args.preset == "nano-31m":
        vocab_size = args.vocab_size if args.vocab_size != 8192 else 256
        cfg = LaughLMLoopConfig(
            vocab_size=vocab_size,
            hidden_size=32,
            intermediate_size=64,
            num_prelude_layers=1,
            num_core_layers=1,
            num_coda_layers=1,
            num_loop_iterations=max(2, max(schedule)) if schedule else 2,
            truncated_bptt_steps=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            max_position_embeddings=args.sequence_length,
            tie_word_embeddings=True,
            pack_doc_boundary_mask=args.doc_boundary_mask,
            use_value_residual=True,
            use_fused_projections=True,
            use_pallas_recurrent_norm=False,
            loop_depth_schedule=schedule,
            mtp_num_heads=1,
        )
    elif args.preset == "nano-31m":
        cfg = LaughLMLoopConfig.laughlm_nano_31m(
            vocab_size=args.vocab_size,
            max_position_embeddings=args.sequence_length,
            pack_doc_boundary_mask=args.doc_boundary_mask,
            use_value_residual=True,
            use_fused_projections=True,
            use_pallas_recurrent_norm=use_pallas_norm,
            loop_depth_schedule=schedule,
            deep_init_scale=True,
            mtp_num_heads=1,
        )
    elif args.preset == "micro-44m":
        cfg = LaughLMLoopConfig.laughlm_micro_44m(
            vocab_size=args.vocab_size,
            max_position_embeddings=args.sequence_length,
            pack_doc_boundary_mask=args.doc_boundary_mask,
            use_value_residual=True,
            use_fused_projections=True,
            use_pallas_recurrent_norm=use_pallas_norm,
            loop_depth_schedule=schedule,
            deep_init_scale=True,
            mtp_num_heads=1,
        )
    else:
        cfg = LaughLMLoopConfig.laughlm_loop_135m(
            vocab_size=args.vocab_size,
            max_position_embeddings=args.sequence_length,
            pack_doc_boundary_mask=args.doc_boundary_mask,
            use_value_residual=True,
            use_fused_projections=True,
            use_pallas_recurrent_norm=use_pallas_norm,
            loop_depth_schedule=schedule,
            deep_init_scale=True,
            mtp_num_heads=1,
        )
    return cfg, LaughLMLoopForCausalLM(cfg)


def _create_synthetic_shard_dir(
    root: Path,
    *,
    vocab_size: int,
    sequence_length: int,
    micro_batch_size: int,
    grad_accum: int,
    steps: int,
    token_dtype: str,
) -> Path:
    import torch
    from trainlm.data.writer import write_packed_binary_shard

    shard_dir = root / "synthetic_shards"
    total_seqs = micro_batch_size * grad_accum * steps + 4
    total_tokens = total_seqs * sequence_length + 64
    gen = torch.Generator().manual_seed(2026)
    tokens = torch.randint(1, vocab_size, (total_tokens,), generator=gen).tolist()
    doc_stride = max(8, sequence_length // 2)
    for pos in range(doc_stride - 1, len(tokens), doc_stride):
        tokens[pos] = 0
    write_packed_binary_shard(
        [tokens],
        shard_dir,
        shard_id="ablation_0000",
        vocab_size=vocab_size,
        token_dtype=token_dtype,
    )
    return shard_dir


def _run_shard_validation_benchmark(
    tmp_dir: Path, *, size_mb: int, vocab_size: int
) -> dict[str, Any]:
    from trainlm.data.manifest import PackedBinaryShardManifest, validate_packed_binary_shard

    target_bytes = max(1, int(size_mb)) * 1024 * 1024
    num_tokens = target_bytes // 4
    block_tokens = min(65_536, num_tokens)
    num_tokens = (num_tokens // block_tokens) * block_tokens
    pattern = array("I", [(i * 131) % max(2, vocab_size) for i in range(block_tokens)])
    if sys.byteorder != "little":
        pattern.byteswap()
    block = pattern.tobytes()
    repeats = num_tokens // block_tokens
    shard_path = tmp_dir / f"bench_{size_mb}mb.bin"
    digest = hashlib.sha256()
    with shard_path.open("wb") as handle:
        for _ in range(repeats):
            handle.write(block)
            digest.update(block)
    actual_bytes = num_tokens * 4
    manifest = PackedBinaryShardManifest(
        schema_version=1,
        shard_id=f"bench_{size_mb}mb",
        data_path=shard_path.name,
        compatibility_profile="explicit_v1",
        header_bytes=0,
        token_dtype="uint32",
        byte_order="little",
        token_count=num_tokens,
        token_id_min=0,
        token_id_max=min(vocab_size - 1, max(pattern)),
        vocab_size=vocab_size,
        file_size_bytes=actual_bytes,
        sha256=digest.hexdigest(),
    )
    t0 = time.perf_counter()
    validated = validate_packed_binary_shard(manifest, shard_path)
    wall = time.perf_counter() - t0
    mib = actual_bytes / (1024.0 * 1024.0)
    return {
        "file_size_mib": mib,
        "token_count": validated.token_count,
        "validate_wall_seconds": wall,
        "throughput_mib_per_second": mib / max(1e-9, wall),
    }


def _collect_runtime_diagnostics(trainer: Any, torch_mod: Any, device_mode: str) -> dict[str, Any]:
    diag_values: dict[str, Any] = {}
    try:
        diag = trainer.runtime.diagnostics()
        diag_values = dict(getattr(diag, "values", {}) or {})
    except Exception:
        diag_values = {}

    def _int_or_zero(key: str) -> int:
        val = diag_values.get(key)
        try:
            return max(0, int(val)) if val is not None else 0
        except (TypeError, ValueError):
            return 0

    peak_hbm_gib = 0.0
    if device_mode == "cuda" and torch_mod.cuda.is_available():
        try:
            peak_hbm_gib = float(torch_mod.cuda.max_memory_allocated()) / float(1024**3)
        except Exception:
            peak_hbm_gib = 0.0
    else:
        for key in ("peak_hbm_gib", "hbm_peak_gib"):
            if diag_values.get(key) is not None:
                try:
                    peak_hbm_gib = float(diag_values[key])
                    break
                except (TypeError, ValueError):
                    pass

    return {
        "compile_count": _int_or_zero("compile_count"),
        "unexpected_compile_count": _int_or_zero("unexpected_compile_count"),
        "cpu_fallback_count": _int_or_zero("cpu_fallback_count")
        + _int_or_zero("aten_fallback_count"),
        "peak_hbm_gib": peak_hbm_gib,
        "raw_diagnostics": {
            k: v
            for k, v in diag_values.items()
            if isinstance(v, (str, int, float, bool)) or v is None
        },
    }


def _execute_arm(
    *,
    arm_name: str,
    base_model: Any,
    shard_dir: Path,
    work_dir: Path,
    args: argparse.Namespace,
) -> dict[str, Any]:
    import torch
    from trainlm import PackedBinDataset, TrainLMTrainer, TrainLMTrainingArguments
    from trainlm.benchmark import BenchmarkResult, calculate_causal_lm_flops
    from trainlm.training.callback import TrainerCallback
    from trainlm.training.performance import build_performance_summary
    from trainlm.training.trainer import _PreparedHostBatch

    model = deepcopy(base_model)
    steps = int(args.steps)
    warmup_steps = int(args.warmup_steps)
    measured_steps = steps - warmup_steps
    trace_start, trace_end = (int(args.trace_start), int(args.trace_end))
    out_dir = work_dir / f"arm_{arm_name}"
    out_dir.mkdir(parents=True, exist_ok=True)

    train_dataset = PackedBinDataset.from_directory(
        shard_dir,
        sequence_length=args.sequence_length,
        split="train",
        seed=42,
    )

    is_cuda = args.device_mode == "cuda"
    if is_cuda and torch.cuda.is_available():
        try:
            torch.cuda.reset_peak_memory_stats()
        except Exception:
            pass

    logging_steps = max(1, warmup_steps) if arm_name != "C" else steps
    accelerator = args.device_mode
    use_prefetch = True if arm_name == "A" else False

    training_args = TrainLMTrainingArguments(
        output_dir=str(out_dir),
        accelerator=accelerator,
        per_device_train_batch_size=args.micro_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        sequence_length=args.sequence_length,
        max_steps=steps,
        learning_rate=1e-4,
        lr_scheduler_type="constant",
        optim="adamw_bf16" if args.precision == "bf16" else "adamw",
        bf16=(args.precision == "bf16"),
        fp16=(args.precision == "fp16"),
        torch_compile=bool(args.torch_compile),
        torch_compile_mode=args.torch_compile_mode,
        compile_training_step=bool(args.compile_training_step),
        dataloader_num_workers=0,
        prefetch_batches=use_prefetch,
        loss_implementation="chunked_linear",
        logits_chunk_size=128 if args.smoke else 4096,
        logging_steps=logging_steps,
        save_strategy="no",
        seed=42,
    )

    profiler_obj: Any = None
    trace_saved_path: str | None = None

    class _AblationTimingCallback(TrainerCallback):
        def __init__(self) -> None:
            self.runtime: Any = None
            self.train_start_t = 0.0
            self.warmup_end_t: float | None = None
            self.steady_end_t: float | None = None
            self._step_t0 = 0.0
            self.step_wall_seconds: list[float] = []
            self.warmup_tokens_seen = 0
            self.steady_tokens_seen = 0
            self._ckpt_t0: float | None = None
            self.checkpoint_pause_seconds: float | None = None

        def on_train_begin(self, state: Any, control: Any) -> None:
            if self.runtime is not None:
                self.runtime.synchronize()
            self.train_start_t = time.perf_counter()

        def on_step_begin(self, state: Any, control: Any) -> None:
            nonlocal profiler_obj
            next_step = int(state.step) + 1
            if (
                args.trace_dir
                and arm_name in {"A", "C"}
                and next_step == trace_start
                and profiler_obj is None
            ):
                activities = [torch.profiler.ProfilerActivity.CPU]
                if is_cuda and torch.cuda.is_available():
                    activities.append(torch.profiler.ProfilerActivity.CUDA)
                profiler_obj = torch.profiler.profile(
                    activities=activities,
                    record_shapes=False,
                    with_stack=False,
                )
                profiler_obj.__enter__()
            self._step_t0 = time.perf_counter()

        def on_step_end(self, state: Any, control: Any) -> None:
            nonlocal profiler_obj, trace_saved_path
            step_num = int(state.step)
            if self.runtime is not None and (
                args.sync_each_step or step_num in (warmup_steps, steps)
            ):
                self.runtime.synchronize()
            now = time.perf_counter()
            if step_num == warmup_steps:
                self.warmup_end_t = now
                self.warmup_tokens_seen = int(state.tokens_seen)
            elif step_num > warmup_steps:
                self.step_wall_seconds.append(now - self._step_t0)
                if step_num == steps:
                    self.steady_end_t = now
                    self.steady_tokens_seen = (
                        int(state.tokens_seen) - self.warmup_tokens_seen
                    )
            if profiler_obj is not None and step_num == trace_end:
                profiler_obj.__exit__(None, None, None)
                trace_out_dir = Path(args.trace_dir)
                trace_out_dir.mkdir(parents=True, exist_ok=True)
                trace_path = trace_out_dir / f"arm_{arm_name}_steps_{trace_start}_{trace_end}.json"
                profiler_obj.export_chrome_trace(str(trace_path))
                trace_saved_path = str(trace_path)
                profiler_obj = None
            if args.check_checkpoint_pause and arm_name == "A" and step_num == steps:
                # Request save after steady_end_t is recorded so checkpoint I/O
                # never contaminates the steady-state step measurement window.
                self._ckpt_t0 = time.perf_counter()
                control.should_save_checkpoint = True

        def on_save_checkpoint(self, state: Any, control: Any) -> None:
            if self._ckpt_t0 is not None:
                self.checkpoint_pause_seconds = time.perf_counter() - self._ckpt_t0
                self._ckpt_t0 = None

    timing_cb = _AblationTimingCallback()
    trainer = TrainLMTrainer(
        model=model,
        train_dataset=train_dataset,
        args=training_args,
        callbacks=[timing_cb],
    )
    timing_cb.runtime = trainer.runtime

    try:
        if arm_name in {"B", "C"}:
            # Stage one representative batch before starting the timed loop so
            # Arm B isolates H2D + device compute and Arm C isolates pure device.
            sample_raw = next(iter(trainer.engine.train_dataloader))
            task_batch, counts = trainer.engine.task.prepare_batch_on_host(sample_raw)
            if arm_name == "B":
                staged_batch = _clone_batch_to_pinned_cpu(task_batch, torch)
            else:
                staged_batch = trainer.engine.task.move_batch_to_device(
                    task_batch, trainer.runtime
                )
            prepared = _PreparedHostBatch(staged_batch, counts)
            trainer.engine.train_dataloader = _RepeatingPreparedLoader(
                prepared,
                num_batches=steps * args.grad_accum + 2,
                batch_size=args.micro_batch_size,
            )
            if arm_name == "C":
                # Suppress intermediate host .item() loss syncs inside the ceiling arm.
                trainer.engine.config.trainer.materialize_loss_every_steps = steps

        trainer.train()

        summary = trainer.performance_summary()
        perf_meas = trainer.engine.performance_measurements
        steady_block = summary.get("steady_state")
        if isinstance(steady_block, dict) and float(steady_block.get("wall_seconds", 0.0)) > 0:
            wait_seconds = float(steady_block["wall_seconds"]) * float(
                steady_block.get("dataloader_wait_fraction", 0.0)
            )
            wait_fraction = float(steady_block.get("dataloader_wait_fraction", 0.0))
        else:
            wait_seconds = float(perf_meas.get("dataloader_wait_seconds", 0.0))
            wait_fraction = float(perf_meas.get("dataloader_wait_fraction", 0.0))

        warmup_t = timing_cb.warmup_end_t or timing_cb.train_start_t
        steady_end_t = timing_cb.steady_end_t or time.perf_counter()
        steady_wall = max(1e-9, steady_end_t - warmup_t)
        compile_and_warmup_seconds = max(0.0, warmup_t - timing_cb.train_start_t)
        step_times = sorted(timing_cb.step_wall_seconds)
        p50 = float(statistics.median(step_times)) if step_times else steady_wall / max(1, measured_steps)
        p95 = _percentile(step_times, 0.95) if step_times else p50

        world_size = max(1, int(trainer.runtime.world_size))
        steady_tokens_local = max(
            1,
            timing_cb.steady_tokens_seen
            or args.micro_batch_size * args.grad_accum * (args.sequence_length - 1) * measured_steps,
        )
        supervised_per_replica = tuple([steady_tokens_local] * world_size)
        ignored_local = max(0, args.micro_batch_size * args.grad_accum * measured_steps)
        ignored_per_replica = tuple([ignored_local] * world_size)

        geom = summary.get("model_geometry")
        if not isinstance(geom, dict):
            geom = build_performance_summary(
                measurements={
                    "measured_optimizer_steps": measured_steps,
                    "supervised_tokens": steady_tokens_local,
                    "wall_seconds": steady_wall,
                    "tokens_per_second": steady_tokens_local / steady_wall,
                },
                model=trainer.model,
                runtime=trainer.runtime,
                sequence_length=args.sequence_length,
            ).get("model_geometry")

        flops = calculate_causal_lm_flops(
            parameter_count=int(geom["parameter_count"]),
            vocabulary_size=int(geom["vocabulary_size"]),
            hidden_size=int(geom["hidden_size"]),
            num_hidden_layers=int(geom["num_hidden_layers"]),
            sequence_length=args.sequence_length,
            tie_word_embeddings=bool(geom["tie_word_embeddings"]),
            num_prelude_layers=geom.get("num_prelude_layers"),
            num_core_layers=geom.get("num_core_layers"),
            num_coda_layers=geom.get("num_coda_layers"),
            num_loop_iterations=geom.get("num_loop_iterations"),
            truncated_bptt_steps=geom.get("truncated_bptt_steps"),
            mtp_num_heads=int(geom.get("mtp_num_heads", 0) or 0),
            non_looped_aux_parameters=int(geom.get("non_looped_aux_parameters", 0) or 0),
        )
        hw_peak = summary.get("hardware", {}).get("peak_flops_per_device")
        peak_measured = hw_peak is not None and float(hw_peak) > 0.0
        schema_peak = float(hw_peak) if peak_measured else 1.0

        diag_stats = _collect_runtime_diagnostics(trainer, torch, args.device_mode)
        input_idle_fraction = min(1.0, max(0.0, wait_fraction))
        scheduled_tokens_per_update = (
            args.micro_batch_size * args.grad_accum * args.sequence_length * world_size
        )

        bench_result = BenchmarkResult.from_measurement(
            schema_version=1,
            run_id=f"ablation-abc-arm-{arm_name.lower()}",
            workload_id=f"trainlm-{args.preset}-ablation-{arm_name.lower()}",
            workload_version=1,
            framework="TrainLM",
            framework_revision="local-checkout",
            backend=str(getattr(trainer.runtime, "name", args.device_mode)),
            accelerator_type=str(
                diag_stats["raw_diagnostics"].get("device_name") or args.device_mode
            ),
            measurement_kind="steady_state",
            cache_state="warm" if warmup_steps > 0 else "cold",
            device_synchronized=True,
            device_count=world_size,
            host_count=1,
            data_parallel_replicas=world_size,
            warmup_steps=warmup_steps,
            measured_steps=measured_steps,
            scheduled_tokens_per_update=scheduled_tokens_per_update,
            supervised_tokens_per_replica=supervised_per_replica,
            ignored_tokens_per_replica=ignored_per_replica,
            measurement_wall_seconds=steady_wall,
            measurement_device_seconds=steady_wall,
            total_step_seconds_median=p50,
            device_step_seconds_median=p50,
            compile_seconds=compile_and_warmup_seconds,
            peak_hbm_gib=diag_stats["peak_hbm_gib"],
            input_idle_fraction=input_idle_fraction,
            collective_seconds_median=0.0,
            compile_count=diag_stats["compile_count"],
            unexpected_compile_count=diag_stats["unexpected_compile_count"],
            cpu_fallback_count=diag_stats["cpu_fallback_count"],
            non_embedding_flops_per_token=flops.non_embedding_flops_per_token,
            logits_inclusive_flops_per_token=flops.logits_inclusive_flops_per_token,
            peak_flops_per_device=schema_peak,
            metadata={
                "arm": arm_name,
                "smoke": bool(args.smoke),
                "peak_flops_measured": peak_measured,
                "sync_each_step": bool(args.sync_each_step),
                "trace_path": trace_saved_path,
            },
        )

        return {
            "arm": arm_name,
            "steps": steps,
            "warmup_steps": warmup_steps,
            "measured_steps": measured_steps,
            "step_timing_mode": (
                "per_step_synchronized" if args.sync_each_step else "window_synchronized"
            ),
            "measurement_wall_seconds": steady_wall,
            "compile_and_warmup_seconds": compile_and_warmup_seconds,
            "p50_step_seconds": p50,
            "p95_step_seconds": p95,
            "mean_step_seconds": steady_wall / max(1, measured_steps),
            "step_wall_seconds": timing_cb.step_wall_seconds,
            "dataloader_wait_seconds": wait_seconds,
            "dataloader_wait_fraction": wait_fraction,
            "supervised_tokens": int(sum(supervised_per_replica)),
            "global_tokens_per_second": bench_result.global_tokens_per_second,
            "device_tokens_per_second": bench_result.device_tokens_per_second,
            "peak_flops_measured": peak_measured,
            "non_embedding_mfu": bench_result.non_embedding_mfu if peak_measured else None,
            "logits_inclusive_mfu": bench_result.logits_inclusive_mfu if peak_measured else None,
            "compile_count": bench_result.compile_count,
            "unexpected_compile_count": bench_result.unexpected_compile_count,
            "cpu_fallback_count": bench_result.cpu_fallback_count,
            "peak_hbm_gib": bench_result.peak_hbm_gib,
            "checkpoint_pause_seconds": timing_cb.checkpoint_pause_seconds,
            "trace_path": trace_saved_path,
            "benchmark_result": bench_result.to_dict(),
        }
    finally:
        if profiler_obj is not None:
            try:
                profiler_obj.__exit__(None, None, None)
            except Exception:
                pass
        train_dataset.close()


def run_ablation(args: argparse.Namespace) -> dict[str, Any]:
    import torch

    args.device_mode = _resolve_device_mode(args.device, torch)
    args.precision = _resolve_precision(args.precision, args.device_mode, torch)
    if args.smoke:
        if args.sequence_length == 2048:
            args.sequence_length = 64
        if args.micro_batch_size == 16:
            args.micro_batch_size = 2
        if args.grad_accum == 4:
            args.grad_accum = 2
        if args.steps == 25:
            args.steps = 8
        if args.warmup_steps == 5:
            args.warmup_steps = 2
    if args.warmup_steps >= args.steps:
        raise ValueError("--warmup-steps must be strictly less than --steps.")

    with tempfile.TemporaryDirectory(prefix="trainlm_abc_") as tmp_root_str:
        tmp_root = Path(tmp_root_str)
        cfg, base_model = _build_model_and_config(args)
        if args.shard_dir:
            shard_dir = Path(args.shard_dir).expanduser().resolve()
        else:
            shard_dir = _create_synthetic_shard_dir(
                tmp_root,
                vocab_size=int(cfg.vocab_size),
                sequence_length=args.sequence_length,
                micro_batch_size=args.micro_batch_size,
                grad_accum=args.grad_accum,
                steps=args.steps,
                token_dtype=args.dtype,
            )

        arms: dict[str, Any] = {}
        for arm_name in ("A", "B", "C"):
            arms[arm_name] = _execute_arm(
                arm_name=arm_name,
                base_model=base_model,
                shard_dir=shard_dir,
                work_dir=tmp_root,
                args=args,
            )

        shard_validation = None
        if args.include_shard_validation_mb > 0:
            shard_validation = _run_shard_validation_benchmark(
                tmp_root,
                size_mb=args.include_shard_validation_mb,
                vocab_size=int(cfg.vocab_size),
            )

    t_a = float(arms["A"]["measurement_wall_seconds"])
    t_b = float(arms["B"]["measurement_wall_seconds"])
    t_c = float(arms["C"]["measurement_wall_seconds"])
    unhidden_fraction = max(0.0, (t_a - t_c) / max(1e-9, t_a))
    wait_a = float(arms["A"]["dataloader_wait_fraction"])
    is_accel = args.device_mode != "cpu"
    rust_gate_exceeded = bool(
        is_accel and (unhidden_fraction > 0.03 or wait_a > 0.03)
    )

    payload = {
        "schema_version": 1,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "config": {
            "device_mode": args.device_mode,
            "precision": args.precision,
            "preset": args.preset,
            "smoke": bool(args.smoke),
            "vocab_size": int(cfg.vocab_size),
            "sequence_length": args.sequence_length,
            "micro_batch_size": args.micro_batch_size,
            "grad_accum": args.grad_accum,
            "steps": args.steps,
            "warmup_steps": args.warmup_steps,
            "dtype": args.dtype,
            "loop_depth_schedule": args.loop_depth_schedule,
            "doc_boundary_mask": bool(args.doc_boundary_mask),
            "torch_compile": bool(args.torch_compile),
            "torch_compile_mode": args.torch_compile_mode,
            "compile_training_step": bool(args.compile_training_step),
            "model_parameters": sum(int(p.numel()) for p in base_model.parameters()),
        },
        "arms": arms,
        "comparison": {
            "t_run_a_seconds": t_a,
            "t_run_b_seconds": t_b,
            "t_run_c_seconds": t_c,
            "ratio_run_a_over_run_c": t_a / max(1e-9, t_c),
            "ratio_run_b_over_run_c": t_b / max(1e-9, t_c),
            "host_prep_overhead_fraction": (t_a - t_b) / max(1e-9, t_a),
            "h2d_and_sync_overhead_fraction": (t_b - t_c) / max(1e-9, t_a),
            "total_unhidden_input_ceiling_fraction": unhidden_fraction,
            "dataloader_wait_fraction_run_a": wait_a,
            "rust_gate_threshold_fraction": 0.03,
            "accelerator_hardware_run": is_accel,
            "rust_gate_exceeded": rust_gate_exceeded,
            "verdict_note": (
                "CPU smoke measurement is not accelerator certification; "
                "run on TPU v5e-1 / MI300X before evaluating the 3% Rust gate."
                if not is_accel
                else (
                    "Unhidden input/host overhead exceeds 3% threshold."
                    if rust_gate_exceeded
                    else "Unhidden input/host overhead <= 3% threshold; zero-Rust suffices."
                )
            ),
        },
        "shard_validation_benchmark": shard_validation,
    }
    return payload


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run A/B/C dummy-batch ceiling ablation benchmark for TrainLM."
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda", "native_tpu"),
        default="auto",
        help="Execution device mode.",
    )
    parser.add_argument(
        "--precision",
        choices=("auto", "bf16", "fp16", "fp32"),
        default="auto",
        help="Training compute precision.",
    )
    parser.add_argument(
        "--preset",
        choices=("nano-31m", "micro-44m", "loop-135m"),
        default="nano-31m",
        help="LaughLM-Loop model preset.",
    )
    parser.add_argument("--vocab-size", type=int, default=8192)
    parser.add_argument("--sequence-length", type=int, default=2048)
    parser.add_argument("--micro-batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--steps", type=int, default=25)
    parser.add_argument("--warmup-steps", type=int, default=5)
    parser.add_argument("--dtype", choices=("uint16", "uint32"), default="uint16")
    parser.add_argument("--loop-depth-schedule", type=str, default=None)
    parser.add_argument(
        "--doc-boundary-mask",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument(
        "--torch-compile",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--torch-compile-mode", type=str, default="default")
    parser.add_argument(
        "--compile-training-step",
        action=argparse.BooleanOptionalAction,
        default=False,
    )
    parser.add_argument("--shard-dir", type=str, default=None)
    parser.add_argument("--include-shard-validation-mb", type=int, default=0)
    parser.add_argument(
        "--check-checkpoint-pause",
        action="store_true",
        default=False,
    )
    parser.add_argument(
        "--sync-each-step",
        action="store_true",
        default=False,
        help="Call runtime.synchronize() after every steady-state step for per-step p50/p95.",
    )
    parser.add_argument("--trace-dir", type=str, default=None)
    parser.add_argument("--trace-start", type=int, default=6)
    parser.add_argument("--trace-end", type=int, default=15)
    parser.add_argument("--output-json", type=str, default=None)
    parser.add_argument(
        "--smoke",
        action="store_true",
        default=False,
        help="Use tiny model/sequence dimensions for fast functional verification.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    report = run_ablation(args)
    rendered = json.dumps(report, indent=2, sort_keys=True)
    if args.output_json:
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
