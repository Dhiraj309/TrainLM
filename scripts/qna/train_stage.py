"""Train Stage 1 (pretrain), Stage 2 (midtrain), or Stage 3 (sidecar SFT) for Q&A."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any

# torchrun defaults OMP_NUM_THREADS to 1; give host-side work a few threads.
os.environ.setdefault("OMP_NUM_THREADS", "4")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from trainlm.qna.export import (
    atomic_save_model_snapshot,
    detect_accelerator_kind,
    make_synthetic_dataset,
    resolve_logits_chunk_size,
    resolve_loss_rematerialization,
    resolve_save_strategy_and_steps,
)
from trainlm.qna.presets import (
    QNA_ARCH_PRESETS,
    build_qna_model,
    resolve_preset_vocab_size,
    resolve_stage_preset_learning_rate,
)

DEFAULT_STAGE_CONFIGS: dict[str, Path] = {
    "stage1": REPO_ROOT / "configs" / "qna" / "stage1_pretrain.yaml",
    "stage2": REPO_ROOT / "configs" / "qna" / "stage2_midtrain.yaml",
    "stage3": REPO_ROOT / "configs" / "qna" / "stage3_sft.yaml",
}


def load_stage_yaml(path: str | Path) -> dict[str, Any]:
    import yaml

    target = Path(path).expanduser().resolve()
    data = yaml.safe_load(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {target}.")
    return dict(data)


_KNOWN_STAGE_YAML_KEYS: frozenset[str] = frozenset(
    {
        "arch_preset", "arloop_window", "batch_size", "beta", "bf16",
        "clip_high", "clip_low", "compile_mode", "data_dir", "data_format",
        "distributed_strategy", "dtype", "dynamic_sampling", "ema_decay",
        "gradient_accumulation_steps", "group_size", "grpo_learning_rate",
        "intermediate_size", "kl_beta", "kv_cache_mode", "learning_rate",
        "logging_steps", "logits_chunk_size", "loop_stochastic_depth",
        "loss_implementation", "loss_rematerialization", "lr_scheduler_type",
        "max_candidate_multiplier", "max_grad_norm", "max_length",
        "max_new_tokens", "max_steps", "max_tokens", "max_tool_hops",
        "min_lr_ratio", "mlp_activation", "mode", "num_loop_iterations",
        "num_train_epochs", "optim", "overlong_penalty",
        "pack_doc_boundary_mask", "per_device_train_batch_size",
        "ref_offload_to_cpu", "rope_theta", "save_steps", "save_strategy",
        "save_total_limit", "selective_op_sac", "sequence_length",
        "simpo_gamma", "stage", "temperature", "tokenizer_mode",
        "torch_compile", "torch_compile_mode", "tpu_compile_cache_dir",
        "train_max_loops", "train_min_loops", "use_arloop",
        "use_input_injection", "use_value_embeddings", "value_embed_dim_mode",
        "val_dir", "vocab_size", "warmup_ratio", "warmup_steps",
        "weight_decay", "wsd_decay_ratio", "wsd_decay_steps",
        "wsd_decay_style", "wsd_stable_fraction",
        "cautious_weight_decay", "pin_pre_anneal_checkpoint",
        "init_optimizer_from",
        "z_loss_weight",
        "shard_indices", "expected_shard_count", "min_total_tokens",
        "max_total_tokens", "telemetry_jsonl", "bytes_per_token",
        "eval_bpb_every_steps",
    }
)


_SECRET_KEY_PARTS = ("token", "secret", "password", "api_key")


def apply_set_overrides(cfg: dict[str, Any], overrides: list[str] | None) -> dict[str, Any]:
    """Apply repeatable dotted ``key=value`` overrides parsed via ``yaml.safe_load``."""
    import yaml

    out = dict(cfg)
    for item in overrides or ():
        if "=" not in item:
            raise ValueError(f"Invalid --set override {item!r}; expected key=value.")
        raw_key, raw_val = item.split("=", 1)
        key_path = raw_key.strip()
        if not key_path:
            raise ValueError(f"Empty key in --set override {item!r}.")
        val = yaml.safe_load(raw_val)
        parts = key_path.split(".")
        cursor = out
        for seg in parts[:-1]:
            if seg not in cursor or not isinstance(cursor[seg], dict):
                cursor[seg] = {}
            cursor = cursor[seg]
        cursor[parts[-1]] = val
    return out


def validate_stage_yaml_keys(cfg: dict[str, Any]) -> list[str]:
    """Warn gently on unknown top-level config keys (returns unknown key list)."""
    import warnings

    unknown = sorted(k for k in cfg.keys() if k not in _KNOWN_STAGE_YAML_KEYS)
    if unknown:
        warnings.warn(
            f"Unknown top-level config key(s) in stage YAML: {unknown}",
            UserWarning,
            stacklevel=2,
        )
    return unknown


def _redact_secrets(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {
            k: ("<redacted>" if any(p in str(k).lower() for p in _SECRET_KEY_PARTS) else _redact_secrets(v))
            for k, v in obj.items()
        }
    if isinstance(obj, list):
        return [_redact_secrets(x) for x in obj]
    return obj


def write_resolved_config(cfg: dict[str, Any], out_root: Path) -> Path:
    """Write ``run_config.resolved.yaml`` (redacting any secret/token keys)."""
    import yaml

    out_root.mkdir(parents=True, exist_ok=True)
    target = out_root / "run_config.resolved.yaml"
    safe_cfg = _redact_secrets(cfg)
    target.write_text(yaml.safe_dump(safe_cfg, sort_keys=True), encoding="utf-8")
    return target


def check_adjacent_val_meta(data_dir: str | Path | None, out_root: Path | None = None) -> dict[str, Any] | None:
    """Locate adjacent ``val_meta.json``, copy to ``out_root`` if given, and fail if ``val_bytes_match`` is False."""
    import json

    if data_dir is None:
        return None
    d = Path(data_dir)
    for candidate in (d / "val_meta.json", d.parent / "val_meta.json", d.parent.parent / "val_meta.json"):
        if candidate.is_file():
            meta = json.loads(candidate.read_text(encoding="utf-8"))
            if isinstance(meta, dict) and meta.get("val_bytes_match") is False:
                raise ValueError(
                    f"val_meta.json at {candidate} reports val_bytes_match=False "
                    f"(bpe_val_bytes={meta.get('bpe_val_bytes')}, "
                    f"superbpe_val_bytes={meta.get('superbpe_val_bytes')}). "
                    "Refusing comparative BPB run on mismatched held-out shards."
                )
            if out_root is not None:
                out_root.mkdir(parents=True, exist_ok=True)
                (out_root / "val_meta.json").write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
            return meta if isinstance(meta, dict) else None
    return None


def parse_shard_indices(spec: str | list[int] | None) -> list[int] | None:
    """Parse shard index specs like ``'4..23'``, ``'4-23'``, or ``'0,1,4..23'``."""
    if spec is None:
        return None
    if isinstance(spec, list):
        return [int(x) for x in spec]
    text = str(spec).strip()
    if not text:
        return None
    indices: list[int] = []
    for part in text.split(","):
        tok = part.strip()
        if not tok:
            continue
        if ".." in tok:
            a_s, b_s = tok.split("..", 1)
            indices.extend(range(int(a_s), int(b_s) + 1))
        elif "-" in tok:
            a_s, b_s = tok.split("-", 1)
            indices.extend(range(int(a_s), int(b_s) + 1))
        else:
            indices.append(int(tok))
    return sorted(set(indices))


def _resolve_val_bin_path(val_dir: Path | None) -> Path | None:
    if val_dir is None or not val_dir.is_dir():
        return None
    bins = sorted(val_dir.glob("val_*.bin"))
    if bins:
        return bins[0]
    bins = sorted(val_dir.glob("*.bin"))
    return bins[0] if bins else None


class _TelemetryAndBpbCallback:
    """Lightweight TrainLM callback emitting telemetry JSONL and periodic/final exact val_bpb."""

    def on_train_begin(self, state: Any, control: Any) -> None:
        pass

    def on_step_begin(self, state: Any, control: Any) -> None:
        pass

    def on_step_end(self, state: Any, control: Any) -> None:
        pass

    def on_epoch_begin(self, state: Any, control: Any) -> None:
        pass

    def on_epoch_end(self, state: Any, control: Any) -> None:
        pass

    def on_save_checkpoint(self, state: Any, control: Any) -> None:
        pass

    def on_evaluate(self, state: Any, control: Any, metrics: Any = None) -> None:
        pass

    def __init__(
        self,
        *,
        out_root: Path,
        telemetry_path: Path | None = None,
        bytes_per_token: float | None = None,
        val_bin_path: Path | None = None,
        val_utf8_bytes: int | None = None,
        seq_len: int = 2048,
        eval_bpb_every_steps: int = 0,
        trainer_holder: dict[str, Any] | None = None,
    ) -> None:
        self.out_root = out_root
        self.telemetry_path = telemetry_path
        self.val_bin_path = val_bin_path
        self.val_utf8_bytes = val_utf8_bytes
        self.seq_len = int(seq_len)
        self.eval_bpb_every_steps = max(0, int(eval_bpb_every_steps))
        self.trainer_holder = trainer_holder if trainer_holder is not None else {}
        self.last_bpb: dict[str, Any] | None = None
        self._logger: Any = None
        if telemetry_path is not None:
            from trainlm.training.telemetry import TelemetryLogger

            self._logger = TelemetryLogger(telemetry_path, bytes_per_token=bytes_per_token)

    def _run_val_bpb(self, step: int) -> dict[str, Any] | None:
        import json

        if self.val_bin_path is None or not self.val_utf8_bytes:
            return None
        trainer = self.trainer_holder.get("trainer")
        model = getattr(trainer, "model", None) if trainer is not None else None
        if model is None:
            return None
        from trainlm.qna.ablation_eval import compute_exact_val_bpb

        res = compute_exact_val_bpb(
            model,
            self.val_bin_path,
            val_utf8_bytes=int(self.val_utf8_bytes),
            seq_len=self.seq_len,
            dtype="uint16",
            batch_size=4,
        )
        res["step"] = int(step)
        self.out_root.mkdir(parents=True, exist_ok=True)
        (self.out_root / "val_bpb.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
        with (self.out_root / "val_bpb_history.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(res) + "\n")
        self.last_bpb = res
        print(
            f"[val_bpb] step={step} val_loss={res['val_loss']:.4f} val_bpb={res['val_bpb']:.5f} "
            f"scored={res['val_tokens_scored']} dropped={res['dropped_tokens']}",
            flush=True,
        )
        return res

    def on_metrics(self, state: Any, control: Any, metrics: dict[str, Any]) -> None:
        step = int(getattr(state, "step", 0) or 0)
        if self._logger is not None:
            lr_groups: dict[str, float] | None = None
            trainer = self.trainer_holder.get("trainer")
            opt = getattr(getattr(trainer, "engine", None), "optimizer", None) if trainer is not None else None
            if opt is not None and hasattr(opt, "param_groups"):
                lr_groups = {
                    f"group_{i}": float(g.get("lr", 0.0))
                    for i, g in enumerate(opt.param_groups)
                }
            loss_val = metrics.get("loss")
            if loss_val is None:
                loss_val = getattr(state, "loss", None)

            tok_per_sec = (
                metrics.get("global_tokens_per_second")
                or metrics.get("train_tokens_per_second")
                or metrics.get("tokens_per_second")
                or metrics.get("tok_per_sec")
            )
            mfu_val = metrics.get("mfu_bf16_pct")
            if mfu_val is None:
                raw_mfu = metrics.get("non_embedding_mfu")
                if raw_mfu is None:
                    raw_mfu = metrics.get("mfu")
                if isinstance(raw_mfu, (int, float)):
                    mfu_val = float(raw_mfu) * 100.0 if float(raw_mfu) <= 1.5 else float(raw_mfu)
            step_ms = metrics.get("step_ms")
            prev_step = int(getattr(self, "_last_logged_step", 0) or 0)
            delta_steps = max(1, step - prev_step) if step > prev_step else 1
            self._last_logged_step = step
            if step_ms is None and isinstance(metrics.get("train_wall_seconds"), (int, float)):
                step_ms = (float(metrics["train_wall_seconds"]) / float(delta_steps)) * 1000.0

            self._logger.log_step(
                step=step,
                tokens_per_sec=round(float(tok_per_sec), 2) if isinstance(tok_per_sec, (int, float)) else None,
                mfu_bf16_pct=round(float(mfu_val), 3) if isinstance(mfu_val, (int, float)) else None,
                step_ms=round(float(step_ms), 3) if isinstance(step_ms, (int, float)) else None,
                data_ms=(
                    round(float(metrics["dataloader_wait_seconds"]) * 1000.0 / float(delta_steps), 3)
                    if isinstance(metrics.get("dataloader_wait_seconds"), (int, float))
                    else metrics.get("data_ms")
                ),
                fwd_bwd_ms=metrics.get("fwd_bwd_ms"),
                opt_ms=metrics.get("opt_ms"),
                train_loss=float(loss_val) if isinstance(loss_val, (int, float)) else None,
                grad_norm=float(metrics["grad_norm"]) if isinstance(metrics.get("grad_norm"), (int, float)) else None,
                lr_groups=lr_groups,
                query_nvml=True,
            )
        if self.eval_bpb_every_steps > 0 and step > 0 and step % self.eval_bpb_every_steps == 0:
            self._run_val_bpb(step)

    def on_train_end(self, state: Any, control: Any) -> None:
        step = int(getattr(state, "step", 0) or 0)
        if self._logger is not None and self._logger.step_ms_window == [] and not self._logger.output_path.is_file():
            loss_val = getattr(state, "loss", None)
            self._logger.log_step(
                step=step,
                train_loss=float(loss_val) if isinstance(loss_val, (int, float)) else None,
                query_nvml=True,
            )
        self._run_val_bpb(step)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Q&A Stage 1/2/3 training with TrainLMTrainer."
    )
    parser.add_argument("--stage", default="stage1", choices=("stage1", "stage2", "stage3"))
    parser.add_argument("--config", default=None, help="Path to YAML config under configs/qna/.")
    parser.add_argument(
        "--set",
        dest="set_overrides",
        action="append",
        default=[],
        help="Dotted key=value YAML override applied on top of --config (repeatable).",
    )
    parser.add_argument(
        "--shard-indices",
        default=None,
        help="Optional shard index filter (e.g. '4..23' or '0,1,4..23') enforced via select_and_rebuild_shard_manifests.",
    )
    parser.add_argument("--expected-shard-count", type=int, default=None)
    parser.add_argument("--min-total-tokens", type=int, default=None)
    parser.add_argument("--max-total-tokens", type=int, default=None)
    parser.add_argument(
        "--telemetry-jsonl",
        default=None,
        help="Optional path to append structured TelemetryLogger JSONL rows.",
    )
    parser.add_argument("--bytes-per-token", type=float, default=None)
    parser.add_argument("--val-dir", default=None)
    parser.add_argument("--eval-bpb-every-steps", type=int, default=0)
    parser.add_argument("--arch-preset", default=None, choices=QNA_ARCH_PRESETS)
    parser.add_argument("--vocab-size", type=int, default=None)
    parser.add_argument(
        "--max-seq-len",
        "--sequence-length",
        dest="max_seq_len",
        type=int,
        default=None,
        help="Optional sequence_length / max_position_embeddings override (e.g. 4096 for Stage 2).",
    )
    parser.add_argument(
        "--rope-theta",
        type=float,
        default=None,
        help="Optional RoPE base frequency override (e.g. 500000.0 for Stage 2 4k context extension).",
    )
    parser.add_argument(
        "--use-attn-output-gate",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable SDPA elementwise attention output gating (default: preset).",
    )
    parser.add_argument(
        "--pack-doc-boundary-mask",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Enable/disable EOS doc-boundary masking on packed sequences.",
    )
    parser.add_argument(
        "--attn-impl",
        choices=("auto", "flex", "sdpa", "varlen"),
        default="auto",
        help="Attention backend: auto (default), flex (require compiled flex_attention), sdpa (force native SDPA), or varlen (PyTorch varlen_attn).",
    )
    parser.add_argument(
        "--use-liger-kernels",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt in to Liger-Kernel Triton ops and LigerFusedLinearCrossEntropyLoss (default: False).",
    )
    parser.add_argument(
        "--loss-implementation",
        choices=("auto", "chunked_linear", "model"),
        default=None,
        help="Override loss implementation (default: stage YAML config, typically chunked_linear).",
    )
    parser.add_argument(
        "--activation-checkpointing",
        choices=("none", "selective_op", "selective_layer", "full"),
        default="none",
        help="Activation checkpointing policy: none, selective_op (save GEMMs/attn, recompute pointwise), selective_layer, or full.",
    )
    parser.add_argument(
        "--checkpoint-every-n-layers",
        type=int,
        default=2,
        help="Layer stride for --activation-checkpointing selective_layer (default: 2).",
    )
    parser.add_argument(
        "--compile-mode",
        choices=("full", "regional", "none", "default", "reduce-overhead", "max-autotune-no-cudagraphs"),
        default="full",
        help="torch.compile scope (full, regional, none) or Inductor mode (default, reduce-overhead, max-autotune-no-cudagraphs; uses regional scope).",
    )
    parser.add_argument(
        "--profile-steps",
        type=int,
        default=0,
        help="Opt-in torch.profiler active steps after short warmup (0 disables profiler).",
    )
    parser.add_argument(
        "--fp8-recipe",
        choices=("none", "tensorwise", "rowwise", "mxfp8"),
        default="none",
        help="Opt-in torchao FP8 training recipe for Linear layers (embed_tokens/lm_head stay bf16). Requires torchao.",
    )
    parser.add_argument(
        "--fsdp-reshard-after-forward",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Enable FSDP2 ZeRO-3 reshard_after_forward=True (default: False for ZeRO-2 overlap).",
    )
    parser.add_argument(
        "--use-accelerate",
        action="store_true",
        default=False,
        help="Opt-in Hugging Face Accelerate training loop (DDP/FSDP2 + save_state/load_state).",
    )
    parser.add_argument("--data-dir", default=None, help="Packed binary shard directory.")
    parser.add_argument("--tokenizer-dir", default=None, help="Tokenizer directory.")
    parser.add_argument(
        "--init-from-checkpoint",
        "--init-checkpoint",
        dest="init_checkpoint",
        default=None,
        help="Weights-only checkpoint path/directory for cross-device or next-stage initialization.",
    )
    parser.add_argument(
        "--resume-from-checkpoint",
        "--resume",
        dest="resume_from_checkpoint",
        default=None,
        help="Full-state resume checkpoint directory, 'latest', or 'auto' (pulls from HF if missing; starts fresh if none exists).",
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument(
        "--hf-checkpoint-repo",
        "--hf-repo-id",
        dest="hf_checkpoint_repo",
        default=None,
        help="Optional HF model repo ID to sync saved checkpoints and upload self-contained final_model on rank 0.",
    )
    parser.add_argument("--hf-checkpoint-prefix", default=None)
    parser.add_argument(
        "--hf-save-total-limit",
        type=int,
        default=None,
        help="Rolling intermediate checkpoint retention count on HF Hub (defaults to --save-total-limit; 0 disables).",
    )
    parser.add_argument(
        "--hf-sync-strict",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Propagate background HF checkpoint upload errors on flush/exit (use --no-hf-sync-strict for best-effort).",
    )
    parser.add_argument("--hf-private", action="store_true")
    parser.add_argument("--hf-token", default=None)
    parser.add_argument(
        "--abort-on-nan-steps",
        type=int,
        default=3,
        help="Cleanly abort training after N consecutive materialized non-finite loss steps (0 disables).",
    )
    parser.add_argument(
        "--notify-url",
        default=None,
        help="Optional webhook URL (e.g. https://ntfy.sh/<topic>) for best-effort finish/abort/failure POST.",
    )
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument(
        "--stop-at-tokens",
        type=int,
        default=None,
        help="Optional milestone token threshold to save, sync to HF, and exit 0 without altering --max-tokens LR schedule.",
    )
    parser.add_argument(
        "--per-device-train-batch-size",
        "--batch-size",
        dest="per_device_train_batch_size",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        "--grad-accum",
        dest="gradient_accumulation_steps",
        type=int,
        default=None,
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--learning-rate", "--muon-lr", dest="learning_rate", type=float, default=None)
    parser.add_argument("--adamw-lr", type=float, default=None, help="Optional explicit AdamW LR for 1D/embed/lm_head parameters under HybridMuonAdamW.")
    parser.add_argument("--lr-scheduler-type", default=None, choices=("constant", "linear", "cosine", "wsd", "wso"))
    parser.add_argument("--warmup-steps", type=int, default=None)
    parser.add_argument("--warmup-ratio", type=float, default=None, help="Optional warmup fraction (e.g. 0.025) when --warmup-steps is unset.")
    parser.add_argument("--min-lr-ratio", type=float, default=None)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--z-loss-weight", type=float, default=None)
    parser.add_argument("--optim", default=None)
    parser.add_argument("--save-steps", type=int, default=None)
    parser.add_argument("--save-total-limit", type=int, default=None, help="Rolling checkpoint rotation limit (defaults to 2 for step saving).")
    parser.add_argument("--logging-steps", type=int, default=None)
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--distributed-strategy", default=None, choices=("auto", "ddp", "fsdp2", "none"))
    parser.add_argument("--teacher-model", default=None, help="Optional frozen teacher HF model path/ID for online chunked KD.")
    parser.add_argument("--teacher-top-k", type=int, default=None, help="Expand MoE teacher routing top-k (e.g. 16 = 2k) during online KD.")
    parser.add_argument("--kd-top-k", type=int, default=None, help="Optional vocabulary Top-K truncation for chunked online KL/JSD.")
    parser.add_argument("--kd-alpha", type=float, default=1.0, help="KD weight in kd_alpha * KL + (1 - kd_alpha) * CE (default 1.0).")
    parser.add_argument("--kl-mode", default="forward_kl", choices=("forward_kl", "reverse_kl", "jsd"))
    parser.add_argument("--jsd-alpha", type=float, default=0.5, help="JSD mixing parameter alpha (0=fwd KL, 0.5=JSD, 1=rev KL).")
    parser.add_argument("--kd-temperature", type=float, default=1.0, help="Softmax temperature for online KD (default 1.0).")
    parser.add_argument("--cautious-weight-decay", action="store_true", default=None, help="Enable cautious decoupled weight decay in HybridMuonAdamW.")
    parser.add_argument("--wsd-decay-ratio", type=float, default=None, help="Fraction of horizon reserved for WSD cooldown.")
    parser.add_argument("--wsd-decay-steps", type=int, default=None, help="Number of steps reserved for WSD cooldown.")
    parser.add_argument(
        "--init-optimizer-from",
        default=None,
        help="Optional Stage 1 checkpoint dir/file to load optimizer state (Muon momentum + AdamW moments) for Stage 2 handoff without inheriting shard cursor.",
    )
    parser.add_argument(
        "--pin-pre-anneal-checkpoint",
        default=None,
        help="Optional path to copy/pin a pre-anneal snapshot outside rolling save_total_limit cleanup.",
    )
    parser.add_argument("--compile-cache-dir", default=None)
    parser.add_argument("--no-compile", action="store_true")
    parser.add_argument("--no-pallas-recurrent-norm", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Run a 2-step CPU synthetic check.")
    return parser.parse_args(argv)


def build_stage_training_arguments(
    cfg: dict[str, Any],
    *,
    output_dir: str | Path,
    accel_kind: str,
    stage: str | None = None,
    arch_preset: str | None = None,
    use_preset_lr_default: bool = False,
    no_compile: bool = False,
    max_steps_override: int | None = None,
    max_tokens_override: int | None = None,
    stop_at_tokens_override: int | None = None,
    seq_len_override: int | None = None,
    distributed_strategy_override: str | None = None,
    batch_size_override: int | None = None,
    grad_accum_override: int | None = None,
    gradient_checkpointing_override: bool | None = None,
    learning_rate_override: float | None = None,
    warmup_steps_override: int | None = None,
    optim_override: str | None = None,
    save_steps_override: int | None = None,
    save_total_limit_override: int | None = None,
    logging_steps_override: int | None = None,
    pack_doc_boundary_override: bool | None = None,
    bf16_override: bool | None = None,
    use_liger_kernels_override: bool | None = None,
    loss_implementation_override: str | None = None,
    activation_checkpointing_override: str | None = None,
    checkpoint_every_n_layers_override: int | None = None,
    compile_mode_override: str | None = None,
    fsdp_reshard_after_forward_override: bool | None = None,
    fp8_recipe_override: str | None = None,
    use_accelerate_override: bool | None = None,
    lr_scheduler_type_override: str | None = None,
    warmup_ratio_override: float | None = None,
    min_lr_ratio_override: float | None = None,
    weight_decay_override: float | None = None,
    cautious_weight_decay_override: bool | None = None,
    wsd_decay_ratio_override: float | None = None,
    wsd_decay_steps_override: int | None = None,
    z_loss_weight_override: float | None = None,
    muon_adamw_lr_override: float | None = None,
    world_size: int | None = None,
) -> Any:
    from trainlm import TrainLMTrainingArguments

    save_strategy, save_steps, save_total_limit = resolve_save_strategy_and_steps(
        save_steps_override=save_steps_override,
        save_total_limit_override=save_total_limit_override,
        cfg=cfg,
    )
    remat = "chunked" if resolve_loss_rematerialization(cfg=cfg) else str(cfg.get("loss_rematerialization", "auto"))
    chunk_size = resolve_logits_chunk_size(
        int(cfg.get("sequence_length", 2048)), cfg=cfg
    )
    seq_len = int(seq_len_override if seq_len_override is not None else cfg.get("sequence_length", 2048))

    # Resolve mutually exclusive training budgets cleanly: explicit CLI overrides
    # (--max-steps / --max-tokens) clear num_train_epochs so distributed TPU v5e-8
    # DDP runs never hit TrainLMTrainingArguments epoch restrictions.
    if max_steps_override is not None:
        resolved_max_steps: int | None = int(max_steps_override)
        resolved_max_tokens: int | None = int(max_tokens_override) if max_tokens_override is not None else None
        resolved_epochs: float | None = None
    elif max_tokens_override is not None:
        resolved_max_steps = None
        resolved_max_tokens = int(max_tokens_override)
        resolved_epochs = None
    else:
        resolved_max_steps = cfg.get("max_steps")
        resolved_max_tokens = cfg.get("max_tokens")
        resolved_epochs = cfg.get("num_train_epochs")

    packing = bool(
        pack_doc_boundary_override
        if pack_doc_boundary_override is not None
        else cfg.get("pack_doc_boundary_mask", True)
    )
    grad_ckpt = bool(
        gradient_checkpointing_override
        if gradient_checkpointing_override is not None
        else cfg.get("gradient_checkpointing", False)
    )
    use_bf16 = (
        bool(bf16_override)
        if bf16_override is not None
        else (bool(cfg.get("bf16", True)) and accel_kind in {"tpu", "cuda"})
    )
    preset_lr = (
        resolve_stage_preset_learning_rate(arch_preset, stage)
        if use_preset_lr_default and arch_preset is not None and stage is not None
        else None
    )
    resolved_lr = float(
        learning_rate_override
        if learning_rate_override is not None
        else (preset_lr if preset_lr is not None else cfg.get("learning_rate", 3e-4))
    )

    resolved_batch_size = int(
        batch_size_override
        if batch_size_override is not None
        else cfg.get("per_device_train_batch_size", 8)
    )
    resolved_grad_accum = int(
        grad_accum_override
        if grad_accum_override is not None
        else cfg.get("gradient_accumulation_steps", 1)
    )
    resolved_world = (
        max(1, int(world_size))
        if world_size is not None
        else max(1, int(os.environ.get("WORLD_SIZE", "1") or 1))
    )
    resolved_warmup_ratio = (
        warmup_ratio_override if warmup_ratio_override is not None else cfg.get("warmup_ratio")
    )
    if warmup_steps_override is not None:
        resolved_warmup_steps = int(warmup_steps_override)
    elif resolved_warmup_ratio is not None and (
        warmup_ratio_override is not None or cfg.get("warmup_steps") is None
    ):
        if resolved_max_steps is not None:
            horizon_steps_est = max(1, int(resolved_max_steps))
        elif resolved_max_tokens is not None:
            import math as _math

            tok_per_step = max(1, resolved_batch_size * resolved_grad_accum * seq_len * resolved_world)
            horizon_steps_est = max(1, _math.ceil(int(resolved_max_tokens) / tok_per_step))
        else:
            horizon_steps_est = 1
        resolved_warmup_steps = max(1, int(round(horizon_steps_est * float(resolved_warmup_ratio))))
    else:
        resolved_warmup_steps = int(cfg.get("warmup_steps", 0))

    return TrainLMTrainingArguments(
        output_dir=str(output_dir),
        accelerator="native_tpu" if accel_kind == "tpu" else ("cuda" if accel_kind == "cuda" else "cpu"),
        per_device_train_batch_size=resolved_batch_size,
        gradient_accumulation_steps=resolved_grad_accum,
        sequence_length=seq_len,
        max_steps=resolved_max_steps,
        max_tokens=resolved_max_tokens,
        stop_at_tokens=stop_at_tokens_override,
        write_console_metrics_jsonl=True,
        num_train_epochs=resolved_epochs,
        optim=str(optim_override or cfg.get("optim", "muon")),
        learning_rate=resolved_lr,
        muon_adamw_lr=(
            float(muon_adamw_lr_override)
            if muon_adamw_lr_override is not None
            else cfg.get("muon_adamw_lr")
        ),
        weight_decay=float(
            weight_decay_override
            if weight_decay_override is not None
            else cfg.get("weight_decay", 0.1)
        ),
        cautious_weight_decay=bool(
            cautious_weight_decay_override
            if cautious_weight_decay_override is not None
            else cfg.get("cautious_weight_decay", False)
        ),
        max_grad_norm=float(cfg.get("max_grad_norm", 1.0)),
        lr_scheduler_type=str(
            lr_scheduler_type_override
            if lr_scheduler_type_override is not None
            else cfg.get("lr_scheduler_type", "wso")
        ),
        wsd_stable_fraction=cfg.get("wsd_stable_fraction"),
        wsd_decay_ratio=(
            float(wsd_decay_ratio_override)
            if wsd_decay_ratio_override is not None
            else cfg.get("wsd_decay_ratio")
        ),
        wsd_decay_steps=(
            int(wsd_decay_steps_override)
            if wsd_decay_steps_override is not None
            else cfg.get("wsd_decay_steps")
        ),
        wsd_decay_style=str(cfg.get("wsd_decay_style", "linear")),
        warmup_steps=resolved_warmup_steps,
        min_lr_ratio=float(
            min_lr_ratio_override
            if min_lr_ratio_override is not None
            else cfg.get("min_lr_ratio", 0.0)
        ),
        z_loss_weight=float(
            z_loss_weight_override
            if z_loss_weight_override is not None
            else cfg.get("z_loss_weight", 1e-4)
        ),
        ema_decay=cfg.get("ema_decay"),
        loss_implementation=str(
            loss_implementation_override
            if loss_implementation_override is not None
            else cfg.get("loss_implementation", "chunked_linear")
        ),
        logits_chunk_size=chunk_size,
        loss_rematerialization=remat,
        use_liger_kernel=bool(use_liger_kernels_override) if use_liger_kernels_override is not None else False,
        activation_checkpointing=(
            str(activation_checkpointing_override)
            if activation_checkpointing_override is not None
            else ("full" if grad_ckpt else "none")
        ),
        checkpoint_every_n_layers=int(
            checkpoint_every_n_layers_override if checkpoint_every_n_layers_override is not None else 2
        ),
        compile_scope=(
            "none"
            if no_compile or compile_mode_override == "none"
            else (
                "regional"
                if compile_mode_override in {"default", "reduce-overhead", "max-autotune-no-cudagraphs"}
                else (str(compile_mode_override) if compile_mode_override is not None else "full")
            )
        ),
        torch_compile_mode=(
            str(compile_mode_override)
            if compile_mode_override in {"default", "reduce-overhead", "max-autotune-no-cudagraphs"}
            else str(cfg.get("torch_compile_mode", "default"))
        ),
        fsdp_reshard_after_forward=bool(
            fsdp_reshard_after_forward_override
            if fsdp_reshard_after_forward_override is not None
            else cfg.get("fsdp_reshard_after_forward", False)
        ),
        use_accelerate=bool(
            use_accelerate_override
            if use_accelerate_override is not None
            else cfg.get("use_accelerate", False)
        ),
        fp8_recipe=str(
            fp8_recipe_override
            if fp8_recipe_override is not None
            else cfg.get("fp8_recipe", "none")
        ),
        packing=packing,
        gradient_checkpointing=grad_ckpt,
        distributed_strategy=str(
            distributed_strategy_override
            if distributed_strategy_override is not None
            else (
                "auto"
                if accel_kind != "tpu" and cfg.get("distributed_strategy", "ddp") == "ddp"
                else cfg.get("distributed_strategy", "ddp")
            )
        ),
        bf16=use_bf16,
        torch_compile=(not no_compile) and (compile_mode_override != "none") and accel_kind in {"tpu", "cuda"},
        tpu_compile_cache_dir=str(cfg.get("tpu_compile_cache_dir", "auto")),
        save_strategy=save_strategy,
        save_steps=save_steps,
        save_total_limit=save_total_limit,
        logging_steps=int(
            logging_steps_override
            if logging_steps_override is not None
            else cfg.get("logging_steps", 10)
        ),
        report_to="none",
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg_path = Path(args.config) if args.config else DEFAULT_STAGE_CONFIGS[args.stage]
    cfg = load_stage_yaml(cfg_path)
    if args.set_overrides:
        cfg = apply_set_overrides(cfg, args.set_overrides)
    validate_stage_yaml_keys(cfg)
    arch_preset = str(args.arch_preset or cfg.get("arch_preset", "trainlm_qna_85m"))
    if args.vocab_size is not None:
        vocab_size = int(args.vocab_size)
    elif args.arch_preset is not None:
        vocab_size = resolve_preset_vocab_size(arch_preset)
    else:
        vocab_size = int(cfg.get("vocab_size", resolve_preset_vocab_size(arch_preset)))
    seq_len = int(args.max_seq_len if args.max_seq_len is not None else cfg.get("sequence_length", 2048))
    rope_theta = (
        float(args.rope_theta)
        if args.rope_theta is not None
        else (float(cfg["rope_theta"]) if cfg.get("rope_theta") is not None else None)
    )
    pack_doc_boundary = bool(
        args.pack_doc_boundary_mask
        if args.pack_doc_boundary_mask is not None
        else cfg.get("pack_doc_boundary_mask", True)
    )

    if (
        args.init_checkpoint is not None
        and args.resume_from_checkpoint is not None
        and args.resume_from_checkpoint not in {"auto", "latest"}
    ):
        raise ValueError(
            "Pass either --init-from-checkpoint (weights-only next stage) "
            "or an explicit --resume-from-checkpoint path, not both."
        )


    from trainlm import PackedBinDataset, TrainLMTrainer, TrainLMTrainingArguments
    from trainlm.qna.guards import (
        HFCheckpointSyncCallback,
        NanAbortCallback,
        is_rank_zero_runtime,
        pull_latest_hf_checkpoint,
        send_notify_webhook,
        upload_checkpoint_directory,
    )

    if args.dry_run:
        dry_vocab = 256
        ds = make_synthetic_dataset(4, 32, vocab_size=dry_vocab)
        with tempfile.TemporaryDirectory() as tmp:
            model = build_qna_model(
                arch_preset,
                vocab_size=dry_vocab,
                hidden_size=64,
                intermediate_size=128,
                num_attention_heads=4,
                num_key_value_heads=2,
                num_hidden_layers=4 if arch_preset == "laughlm_micro_44m" else 2,
                max_position_embeddings=32,
                rope_theta=rope_theta,
                use_attn_output_gate=args.use_attn_output_gate,
                use_pallas_recurrent_norm=False,
            )
            t_args = TrainLMTrainingArguments(
                output_dir=tmp,
                accelerator="cpu",
                per_device_train_batch_size=2,
                gradient_accumulation_steps=1,
                sequence_length=32,
                max_steps=2,
                logging_steps=1,
                save_strategy="no",
                bf16=False,
                torch_compile=False,
                loss_implementation="chunked_linear",
                logits_chunk_size=32,
                optim=str(args.optim or cfg.get("optim", "muon")),
                lr_scheduler_type=str(cfg.get("lr_scheduler_type", "wso")),
                z_loss_weight=float(cfg.get("z_loss_weight", 1e-4)),
                report_to="none",
            )
            callbacks = []
            if args.abort_on_nan_steps is not None and int(args.abort_on_nan_steps) > 0:
                callbacks.append(NanAbortCallback(int(args.abort_on_nan_steps)))
            trainer = TrainLMTrainer(
                model=model,
                args=t_args,
                train_dataset=ds,
                callbacks=callbacks,
            )
            state = trainer.train()
            if args.output_dir is not None:
                write_resolved_config(cfg, Path(args.output_dir))
            print(
                f"[qna-train:{args.stage}:dry-run] arch={arch_preset} step={state.step} loss={state.loss}",
                flush=True,
            )
        return 0

    if args.data_dir is None:
        raise ValueError("--data-dir is required unless --dry-run is specified.")

    accel_kind = detect_accelerator_kind()
    output_dir = args.output_dir or f"runs/qna_{args.stage}_{arch_preset}"
    out_root = Path(output_dir)
    val_meta = check_adjacent_val_meta(args.data_dir, out_root)
    write_resolved_config(cfg, out_root)

    def _has_local_ckpt(root: Path) -> bool:
        return any(
            (p / "trainer_state.pt").is_file() or (p / "manifest.json").is_file()
            for p in root.glob("checkpoint-*")
            if p.is_dir() and not p.is_symlink()
        )

    effective_resume: str | None = args.resume_from_checkpoint
    if args.resume_from_checkpoint in {"latest", "auto"}:
        if not _has_local_ckpt(out_root) and args.hf_checkpoint_repo is not None:
            pulled_ckpt = pull_latest_hf_checkpoint(
                args.hf_checkpoint_repo,
                out_root,
                hf_prefix=args.hf_checkpoint_prefix,
                hf_token=args.hf_token,
            )
            if pulled_ckpt is not None:
                print(
                    f"[qna-train:{args.stage}] Pulled remote checkpoint {pulled_ckpt.name} "
                    f"from {args.hf_checkpoint_repo}; resuming.",
                    flush=True,
                )
        if _has_local_ckpt(out_root):
            effective_resume = "latest"
        elif args.resume_from_checkpoint == "auto" or args.hf_checkpoint_repo is not None:
            effective_resume = None
            print(
                f"[qna-train:{args.stage}] No local or remote checkpoint found under {out_root}; "
                "starting fresh (step=0).",
                flush=True,
            )

    model_max_pos: int | None
    if args.max_seq_len is not None:
        model_max_pos = int(args.max_seq_len)
    elif args.init_checkpoint is not None and effective_resume is None and args.stage == "stage3":
        model_max_pos = None
    else:
        model_max_pos = seq_len

    loop_yaml_overrides: dict[str, Any] = {}
    for _key in (
        "intermediate_size",
        "num_loop_iterations",
        "train_min_loops",
        "train_max_loops",
        "use_arloop",
        "arloop_window",
        "use_value_embeddings",
        "value_embed_dim_mode",
        "mlp_activation",
        "use_input_injection",
        "loop_stochastic_depth",
        "kv_cache_mode",
    ):
        if _key in cfg and cfg[_key] is not None:
            loop_yaml_overrides[_key] = cfg[_key]

    effective_init_ckpt = args.init_checkpoint if effective_resume is None else None
    model = build_qna_model(
        arch_preset,
        init_checkpoint=effective_init_ckpt,
        vocab_size=vocab_size,
        max_position_embeddings=model_max_pos,
        rope_theta=rope_theta,
        pack_doc_boundary_mask=pack_doc_boundary,
        use_attn_output_gate=args.use_attn_output_gate,
        use_pallas_recurrent_norm=(not args.no_pallas_recurrent_norm) and accel_kind == "tpu",
        attn_impl=args.attn_impl,
        **loop_yaml_overrides,
    )
    effective_seq_len = (
        int(args.max_seq_len)
        if args.max_seq_len is not None
        else int(getattr(model.config, "max_position_embeddings", seq_len))
    )

    t_args = build_stage_training_arguments(
        cfg,
        output_dir=output_dir,
        accel_kind=accel_kind,
        stage=args.stage,
        arch_preset=arch_preset,
        use_preset_lr_default=(args.config is None),
        no_compile=args.no_compile,
        max_steps_override=args.max_steps,
        max_tokens_override=args.max_tokens,
        stop_at_tokens_override=args.stop_at_tokens,
        seq_len_override=effective_seq_len,
        distributed_strategy_override=args.distributed_strategy,
        batch_size_override=args.per_device_train_batch_size,
        grad_accum_override=args.gradient_accumulation_steps,
        gradient_checkpointing_override=args.gradient_checkpointing,
        learning_rate_override=args.learning_rate,
        warmup_steps_override=args.warmup_steps,
        optim_override=args.optim,
        save_steps_override=args.save_steps,
        save_total_limit_override=args.save_total_limit,
        logging_steps_override=args.logging_steps,
        pack_doc_boundary_override=args.pack_doc_boundary_mask,
        bf16_override=args.bf16,
        use_liger_kernels_override=args.use_liger_kernels,
        loss_implementation_override=args.loss_implementation,
        activation_checkpointing_override=args.activation_checkpointing,
        checkpoint_every_n_layers_override=args.checkpoint_every_n_layers,
        compile_mode_override=args.compile_mode,
        fsdp_reshard_after_forward_override=args.fsdp_reshard_after_forward,
        fp8_recipe_override=args.fp8_recipe,
        use_accelerate_override=args.use_accelerate,
        lr_scheduler_type_override=args.lr_scheduler_type,
        warmup_ratio_override=args.warmup_ratio,
        min_lr_ratio_override=args.min_lr_ratio,
        weight_decay_override=args.weight_decay,
        cautious_weight_decay_override=args.cautious_weight_decay,
        wsd_decay_ratio_override=args.wsd_decay_ratio,
        wsd_decay_steps_override=args.wsd_decay_steps,
        z_loss_weight_override=args.z_loss_weight,
        muon_adamw_lr_override=args.adamw_lr,
    )
    print(
        f"[qna-train:{args.stage}] effective_config "
        f"arch={arch_preset} vocab={vocab_size} seq_len={effective_seq_len} "
        f"loop_overrides={loop_yaml_overrides} "
        f"optim={t_args.optim} lr={t_args.learning_rate} wd={t_args.weight_decay} "
        f"cwd={t_args.cautious_weight_decay} "
        f"sched={t_args.lr_scheduler_type} warmup_steps={t_args.warmup_steps} "
        f"wsd_stable_fraction={t_args.wsd_stable_fraction} "
        f"wsd_decay_ratio={t_args.wsd_decay_ratio} wsd_decay_steps={t_args.wsd_decay_steps} "
        f"min_lr_ratio={t_args.min_lr_ratio}",
        flush=True,
    )
    tokenizer = None
    if args.tokenizer_dir is not None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer_dir))
    else:
        for tok_cand in (
            Path(args.init_checkpoint) if args.init_checkpoint else None,
            Path(args.init_checkpoint).parent if args.init_checkpoint else None,
            Path(args.data_dir) if args.data_dir else None,
            Path(args.data_dir).parent if args.data_dir else None,
        ):
            if tok_cand is not None and (tok_cand / "tokenizer.json").is_file():
                try:
                    from transformers import AutoTokenizer

                    tokenizer = AutoTokenizer.from_pretrained(str(tok_cand))
                    break
                except Exception:
                    pass

    dp_rank = int(os.environ.get("RANK", "0"))
    dp_world_size = max(1, int(os.environ.get("WORLD_SIZE", "1")))
    try:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            dp_rank = int(dist.get_rank())
            dp_world_size = max(1, int(dist.get_world_size()))
    except Exception:
        pass

    parsed_shard_indices = parse_shard_indices(
        args.shard_indices if args.shard_indices is not None else cfg.get("shard_indices")
    )
    expected_shard_count = (
        args.expected_shard_count
        if args.expected_shard_count is not None
        else cfg.get("expected_shard_count")
    )
    min_total_tokens = (
        args.min_total_tokens
        if args.min_total_tokens is not None
        else cfg.get("min_total_tokens")
    )
    max_total_tokens = (
        args.max_total_tokens
        if args.max_total_tokens is not None
        else cfg.get("max_total_tokens")
    )
    if (
        parsed_shard_indices is not None
        or expected_shard_count is not None
        or min_total_tokens is not None
        or max_total_tokens is not None
    ):
        from trainlm.qna.ablation_eval import select_and_rebuild_shard_manifests

        shard_summary = select_and_rebuild_shard_manifests(
            args.data_dir,
            shard_indices=parsed_shard_indices,
            expected_shard_count=(
                int(expected_shard_count) if expected_shard_count is not None else None
            ),
            min_total_tokens=(int(min_total_tokens) if min_total_tokens is not None else None),
            max_total_tokens=(int(max_total_tokens) if max_total_tokens is not None else None),
            write_summary_path=out_root / "rebuilt_manifest.json",
        )
        print(
            f"[qna-train:{args.stage}] Validated {shard_summary['shard_count']} shards "
            f"({shard_summary['total_tokens']:,} tokens) -> {out_root / 'rebuilt_manifest.json'}",
            flush=True,
        )

    train_dataset = PackedBinDataset.from_directory(
        args.data_dir,
        sequence_length=effective_seq_len,
        shard_indices=parsed_shard_indices,
        rank=dp_rank,
        world_size=dp_world_size,
    )

    if args.teacher_model is not None:
        from trainlm.tasks.chunked_loss import (
            chunked_linear_causal_cross_entropy,
            chunked_teacher_student_kl_loss,
            override_moe_teacher_top_k,
            resolve_packed_doc_ids,
        )
        from trainlm.model.trainlm.modeling_trainlm import configure_activation_checkpointing
        from trainlm.runtime.distributed_overlap import apply_fsdp2_fully_shard
        from trainlm.runtime.runtime import TorchRuntime
        import torch
        from transformers import AutoModelForCausalLM

        runtime = TorchRuntime()
        dev = runtime.device
        use_bf16 = bool(getattr(t_args, "bf16", True) and dev.type == "cuda")
        load_dtype = torch.bfloat16 if use_bf16 else torch.float32
        dist_strategy = str(getattr(t_args, "distributed_strategy", "auto"))
        use_fsdp2 = runtime.world_size > 1 and dist_strategy == "fsdp2"

        # Host-RAM-safe teacher load (low_cpu_mem_usage=True; direct GPU or FSDP2 rank-sharded).
        teacher = AutoModelForCausalLM.from_pretrained(
            str(args.teacher_model),
            dtype=load_dtype,
            low_cpu_mem_usage=True,
            trust_remote_code=True,
        )
        teacher.eval()
        for p in teacher.parameters():
            p.requires_grad_(False)
        teacher = teacher.to(dev)

        student = model.to(dev, dtype=load_dtype)
        want_ckpt = bool(args.gradient_checkpointing) or args.activation_checkpointing != "none"
        student_model_type = str(getattr(getattr(student, "config", None), "model_type", "") or "").lower()
        if want_ckpt:
            if student_model_type in {"trainlm", "laughlm_loop"} and hasattr(student, "_set_gradient_checkpointing"):
                ckpt_mode = args.activation_checkpointing if args.activation_checkpointing != "none" else "full"
                configure_activation_checkpointing(
                    student,
                    mode=ckpt_mode,
                    every_n_layers=int(args.checkpoint_every_n_layers),
                )
            elif hasattr(student, "gradient_checkpointing_enable"):
                student.gradient_checkpointing_enable()
        if use_fsdp2:
            teacher, _ = apply_fsdp2_fully_shard(
                teacher,
                mesh=runtime.dp_mesh,
                reshard_after_forward=True,
                mixed_precision_bf16=use_bf16,
            )
            student, _ = apply_fsdp2_fully_shard(
                student,
                mesh=runtime.dp_mesh,
                reshard_after_forward=bool(args.fsdp_reshard_after_forward),
                mixed_precision_bf16=use_bf16,
            )

        optim_name = str(getattr(t_args, "optim", "adamw_torch")).lower()
        lr = float(getattr(t_args, "learning_rate", 1e-4))
        wd = float(getattr(t_args, "weight_decay", 0.1))
        if "muon" in optim_name:
            from trainlm.optimization.optimizers import HybridMuonAdamW

            optimizer = HybridMuonAdamW(
                [p for p in student.parameters() if p.requires_grad], lr=lr, weight_decay=wd
            )
        else:
            optimizer = torch.optim.AdamW(
                [p for p in student.parameters() if p.requires_grad], lr=lr, weight_decay=wd
            )

        kd_alpha = float(args.kd_alpha)
        batch_size = int(args.per_device_train_batch_size or cfg.get("per_device_train_batch_size", 1))
        grad_accum = max(1, int(args.gradient_accumulation_steps or cfg.get("gradient_accumulation_steps", 1)))
        if args.max_steps is not None:
            max_steps = int(args.max_steps)
        elif args.max_tokens is not None:
            import math as _math

            tok_per_step = max(1, batch_size * grad_accum * effective_seq_len * dp_world_size)
            max_steps = max(1, _math.ceil(int(args.max_tokens) / tok_per_step))
        else:
            max_steps = int(cfg.get("max_steps", 100))
        save_every = int(getattr(t_args, "save_steps", 0) or 0)
        raw_save_lim = getattr(t_args, "save_total_limit", None)
        save_limit = 2 if raw_save_lim is None else int(raw_save_lim)
        chunk_sz = int(getattr(t_args, "logits_chunk_size", 1024))
        data_iter = iter(train_dataset)
        rank_zero = bool(runtime.is_primary_process)
        out_root.mkdir(parents=True, exist_ok=True)
        last_loss = 0.0
        saved_ckpts: list[Path] = []

        def _next_batch() -> dict[str, torch.Tensor]:
            nonlocal data_iter
            rows = []
            for _ in range(batch_size):
                try:
                    sample = next(data_iter)
                except StopIteration:
                    data_iter = iter(train_dataset)
                    sample = next(data_iter)
                ids = sample["input_ids"] if isinstance(sample, dict) else sample
                rows.append(torch.as_tensor(ids, dtype=torch.long))
            stacked = torch.stack(rows, dim=0).to(dev)
            return {"input_ids": stacked, "labels": stacked}

        student.train()
        import inspect
        _s_base_params = set(inspect.signature(getattr(student, "model").forward).parameters.keys()) if hasattr(student, "model") else set()
        with override_moe_teacher_top_k(teacher, args.teacher_top_k):
            for step_idx in range(1, max_steps + 1):
                optimizer.zero_grad(set_to_none=True)
                step_loss = 0.0
                for _ga in range(grad_accum):
                    batch = _next_batch()
                    inp = batch["input_ids"]
                    s_base = getattr(student, "model", None)
                    t_base = getattr(teacher, "model", None)
                    if callable(s_base) and callable(t_base) and hasattr(student, "lm_head") and hasattr(teacher, "lm_head"):
                        s_kwargs: dict[str, Any] = {"input_ids": inp, "use_cache": False}
                        if pack_doc_boundary and "segment_ids" in _s_base_params:
                            seg_ids = resolve_packed_doc_ids(getattr(student, "config", None), inp)
                            if seg_ids is not None:
                                s_kwargs["segment_ids"] = seg_ids
                        s_hidden = s_base(**s_kwargs).last_hidden_state
                        with torch.no_grad():
                            t_hidden = t_base(input_ids=inp, use_cache=False).last_hidden_state
                        kd_loss = chunked_teacher_student_kl_loss(
                            s_hidden[:, :-1, :],
                            student.lm_head.weight,
                            t_hidden[:, :-1, :],
                            teacher_weight=teacher.lm_head.weight,
                            top_k=args.kd_top_k,
                            kl_mode=args.kl_mode,
                            alpha=float(args.jsd_alpha),
                            temperature=float(args.kd_temperature),
                            chunk_size=chunk_sz,
                        )
                        if kd_alpha < 1.0:
                            ce_loss = chunked_linear_causal_cross_entropy(
                                s_hidden,
                                student.lm_head.weight,
                                batch["labels"],
                                chunk_size=chunk_sz,
                            )
                            micro_loss = kd_alpha * kd_loss + (1.0 - kd_alpha) * ce_loss
                        else:
                            micro_loss = kd_loss
                    else:
                        s_out = student(input_ids=inp, use_cache=False)
                        with torch.no_grad():
                            t_out = teacher(input_ids=inp, use_cache=False)
                        kd_loss = chunked_teacher_student_kl_loss(
                            s_out.logits[:, :-1, :],
                            None,
                            t_out.logits[:, :-1, :],
                            top_k=args.kd_top_k,
                            kl_mode=args.kl_mode,
                            alpha=float(args.jsd_alpha),
                            temperature=float(args.kd_temperature),
                            chunk_size=chunk_sz,
                        )
                        micro_loss = kd_loss
                    (micro_loss / float(grad_accum)).backward()
                    step_loss += float(micro_loss.detach().item()) / float(grad_accum)
                torch.nn.utils.clip_grad_norm_(student.parameters(), float(getattr(t_args, "max_grad_norm", 1.0)))
                optimizer.step()
                last_loss = step_loss
                if rank_zero and step_idx % max(1, int(args.logging_steps or 10)) == 0:
                    print(
                        f"[qna-kd:{args.stage}] step={step_idx}/{max_steps} kl_mode={args.kl_mode} loss={last_loss:.4f}",
                        flush=True,
                    )
                if rank_zero and save_every > 0 and step_idx % save_every == 0:
                    ckpt_dir = out_root / f"checkpoint-{step_idx}"
                    atomic_save_model_snapshot(student, tokenizer, ckpt_dir)
                    saved_ckpts.append(ckpt_dir)
                    while save_limit > 0 and len(saved_ckpts) > save_limit:
                        old = saved_ckpts.pop(0)
                        shutil.rmtree(old, ignore_errors=True)

        final_dir = out_root / "final_model"
        if rank_zero:
            atomic_save_model_snapshot(student, tokenizer, final_dir)
            print(f"[qna-kd:{args.stage}] completed step={max_steps} loss={last_loss:.4f} -> {final_dir}", flush=True)
        return 0

    trainer_holder: dict[str, Any] = {}
    callbacks = []
    nan_callback: NanAbortCallback | None = None
    if args.abort_on_nan_steps is not None and int(args.abort_on_nan_steps) > 0:
        nan_callback = NanAbortCallback(int(args.abort_on_nan_steps))
        callbacks.append(nan_callback)
    if args.hf_checkpoint_repo is not None:
        hf_limit = (
            int(args.hf_save_total_limit)
            if args.hf_save_total_limit is not None
            else getattr(t_args, "save_total_limit", None)
        )
        callbacks.append(
            HFCheckpointSyncCallback(
                output_dir=out_root,
                hf_repo=args.hf_checkpoint_repo,
                hf_prefix=args.hf_checkpoint_prefix,
                private=args.hf_private,
                hf_token=args.hf_token,
                async_upload=True,
                fail_silently=(not args.hf_sync_strict),
                hf_save_total_limit=hf_limit,
                write_completion_marker=True,
                flush_fn=lambda: (
                    trainer_holder["trainer"].engine.flush_checkpoints()
                    if trainer_holder.get("trainer") is not None
                    and getattr(trainer_holder["trainer"], "engine", None) is not None
                    else None
                ),
                is_rank_zero_fn=lambda: is_rank_zero_runtime(
                    getattr(trainer_holder.get("trainer"), "runtime", None)
                ),
            )
        )

    telemetry_arg = args.telemetry_jsonl or cfg.get("telemetry_jsonl")
    telemetry_path = Path(str(telemetry_arg)) if telemetry_arg else None
    raw_val_dir = args.val_dir or cfg.get("val_dir")
    val_bin_path = _resolve_val_bin_path(Path(str(raw_val_dir))) if raw_val_dir else None
    val_utf8_bytes = (
        int(val_meta["val_utf8_bytes"])
        if isinstance(val_meta, dict) and val_meta.get("val_utf8_bytes")
        else None
    )
    bpt_val = args.bytes_per_token if args.bytes_per_token is not None else cfg.get("bytes_per_token")
    if bpt_val is None and isinstance(val_meta, dict):
        is_bpe = str(cfg.get("tokenizer_mode", "")).lower() == "bpe"
        meta_bpt = val_meta.get("bpe_bytes_per_token" if is_bpe else "superbpe_bytes_per_token")
        if isinstance(meta_bpt, (int, float)) and meta_bpt > 0:
            bpt_val = float(meta_bpt)
    eval_bpb_every = int(args.eval_bpb_every_steps or cfg.get("eval_bpb_every_steps") or 0)
    if telemetry_path is not None or (val_bin_path is not None and val_utf8_bytes is not None):
        callbacks.append(
            _TelemetryAndBpbCallback(
                out_root=out_root,
                telemetry_path=telemetry_path,
                bytes_per_token=float(bpt_val) if bpt_val is not None else None,
                val_bin_path=val_bin_path,
                val_utf8_bytes=val_utf8_bytes,
                seq_len=effective_seq_len,
                eval_bpb_every_steps=eval_bpb_every,
                trainer_holder=trainer_holder,
            )
        )

    trainer = TrainLMTrainer(
        model=model,
        args=t_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
        callbacks=callbacks,
    )
    trainer_holder["trainer"] = trainer
    rank_zero = is_rank_zero_runtime(getattr(trainer, "runtime", None))

    init_opt_from = args.init_optimizer_from or cfg.get("init_optimizer_from")
    if init_opt_from and effective_resume is None and getattr(trainer, "optimizer", None) is not None:
        import torch

        opt_src = Path(str(init_opt_from)).expanduser().resolve()
        opt_file = opt_src / "trainer_state.pt" if opt_src.is_dir() else opt_src
        if not opt_file.is_file():
            raise FileNotFoundError(f"Optimizer handoff checkpoint not found: {opt_file}")
        ckpt_payload = torch.load(opt_file, map_location="cpu", weights_only=False)
        opt_state = ckpt_payload.get("optimizer") if isinstance(ckpt_payload, dict) else None
        if not isinstance(opt_state, dict):
            raise ValueError(f"No 'optimizer' state_dict found in {opt_file}.")
        trainer.optimizer.load_state_dict(opt_state)
        print(
            f"[qna-train:{args.stage}] Loaded optimizer state (Muon momentum + AdamW moments) "
            f"from {opt_file}; shard cursor reset to 0; fresh LR schedule active.",
            flush=True,
        )

    pin_dest_arg = args.pin_pre_anneal_checkpoint or cfg.get("pin_pre_anneal_checkpoint")

    try:
        if int(getattr(args, "profile_steps", 0) or 0) > 0:
            import torch

            activities = [torch.profiler.ProfilerActivity.CPU]
            has_cuda = torch.cuda.is_available()
            if has_cuda:
                activities.append(torch.profiler.ProfilerActivity.CUDA)
            with torch.profiler.profile(
                activities=activities,
                schedule=torch.profiler.schedule(wait=2, warmup=1, active=int(args.profile_steps), repeat=1),
                record_shapes=False,
                with_stack=False,
            ) as prof:
                state = trainer.train(resume_from_checkpoint=effective_resume)
                prof.step()
            sort_key = "cuda_time_total" if has_cuda else "cpu_time_total"
            print(prof.key_averages().table(sort_by=sort_key, row_limit=15))
        else:
            state = trainer.train(resume_from_checkpoint=effective_resume)
    except BaseException as exc:
        if rank_zero:
            send_notify_webhook(
                args.notify_url,
                title=f"TrainLM {args.stage} FAILED ({arch_preset})",
                message=f"{type(exc).__name__}: {str(exc)[:300]}",
                tags="x",
                priority="high",
            )
        raise

    if nan_callback is not None and nan_callback.aborted:
        reason = nan_callback.abort_reason or "Aborted due to consecutive non-finite losses."
        print(f"[qna-train:{args.stage}:aborted] {reason}", file=sys.stderr, flush=True)
        if rank_zero:
            send_notify_webhook(
                args.notify_url,
                title=f"TrainLM {args.stage} ABORTED ({arch_preset})",
                message=reason,
                tags="warning",
                priority="high",
            )
        return 1

    final_dir = out_root / "final_model"
    runtime = getattr(trainer, "runtime", None)
    is_dist = bool(getattr(runtime, "is_distributed", False))
    barrier = getattr(runtime, "barrier", None)
    if is_dist and callable(barrier):
        barrier("before-final-model")
    is_fsdp2 = (
        getattr(trainer, "_distributed_wrap_result", None) is not None
        and trainer._distributed_wrap_result.strategy == "fsdp2"
    )
    if is_fsdp2:
        final_dir = trainer.save_model(final_dir)
    elif rank_zero:
        final_dir = atomic_save_model_snapshot(
            trainer.model, tokenizer, final_dir
        )
    if rank_zero:
        from trainlm.qna.export import finalize_hf_export_dir

        unwrapped_model = getattr(trainer.model, "_orig_mod", trainer.model)
        unwrapped_model = getattr(unwrapped_model, "module", unwrapped_model)
        finalize_hf_export_dir(
            final_dir,
            model_config=getattr(unwrapped_model, "config", None),
            tokenizer=tokenizer,
            tokenizer_dir=args.tokenizer_dir,
            init_checkpoint=args.init_checkpoint,
            data_dir=args.data_dir,
            metrics_jsonl_path=out_root / "metrics.jsonl",
            arch_preset=arch_preset,
            stage=args.stage,
            step=int(state.step),
            tokens_seen=getattr(state, "tokens_seen", None),
            loss=getattr(state, "loss", None),
            hf_repo_id=args.hf_checkpoint_repo,
        )
        if args.hf_checkpoint_repo is not None:
            prefix = args.hf_checkpoint_prefix.strip("/") if args.hf_checkpoint_prefix else ""
            upload_checkpoint_directory(
                final_dir,
                hf_repo=args.hf_checkpoint_repo,
                path_in_repo=f"{prefix}/final_model" if prefix else ".",
                private=args.hf_private,
                hf_token=args.hf_token,
                commit_message=f"Upload final_model at step {state.step}",
            )
        if pin_dest_arg:
            pin_dir = Path(str(pin_dest_arg)).expanduser().resolve()
            pin_dir.mkdir(parents=True, exist_ok=True)
            shutil.copytree(final_dir, pin_dir / "final_model", dirs_exist_ok=True)
            if getattr(trainer, "engine", None) is not None and hasattr(
                trainer, "_training_checkpoint_payload"
            ):
                import torch

                tmp_state = pin_dir / "trainer_state.pt.tmp"
                torch.save(trainer._training_checkpoint_payload(trainer.engine), tmp_state)
                tmp_state.replace(pin_dir / "trainer_state.pt")
            print(
                f"[qna-train:{args.stage}] Pinned pre-anneal snapshot -> {pin_dir}",
                flush=True,
            )
        send_notify_webhook(
            args.notify_url,
            title=f"TrainLM {args.stage} COMPLETED ({arch_preset})",
            message=f"step={state.step} loss={state.loss} -> {final_dir}",
            tags="white_check_mark",
        )
        print(
            f"[qna-train:{args.stage}] arch={arch_preset} step={state.step} loss={state.loss} -> {final_dir}",
            flush=True,
        )
    if is_dist and callable(barrier):
        barrier("after-final-model")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
