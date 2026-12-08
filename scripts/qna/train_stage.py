"""Train Stage 1 (pretrain), Stage 2 (midtrain), or Stage 3 (sidecar SFT) for Q&A."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.laughlm.common import (
    atomic_save_model_snapshot,
    configure_preimport_tpu_compile_cache,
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


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Q&A Stage 1/2/3 training with TrainLMTrainer."
    )
    parser.add_argument("--stage", default="stage1", choices=("stage1", "stage2", "stage3"))
    parser.add_argument("--config", default=None, help="Path to YAML config under configs/qna/.")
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
    parser.add_argument("--data-dir", default=None, help="Packed binary shard directory.")
    parser.add_argument("--tokenizer-dir", default=None, help="Tokenizer directory.")
    parser.add_argument(
        "--init-from-checkpoint",
        "--init-checkpoint",
        dest="init_checkpoint",
        default=None,
        help="Weights-only checkpoint path/directory for cross-device or next-stage initialization.",
    )
    parser.add_argument("--resume", default=None, help="Resume checkpoint directory or 'latest'.")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--distributed-strategy", default=None, choices=("auto", "ddp", "fsdp2", "none"))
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
    no_compile: bool = False,
    max_steps_override: int | None = None,
    max_tokens_override: int | None = None,
    seq_len_override: int | None = None,
    distributed_strategy_override: str | None = None,
) -> Any:
    from trainlm import TrainLMTrainingArguments

    save_strategy, save_steps = resolve_save_strategy_and_steps(cfg.get("save_steps"))
    remat = resolve_loss_rematerialization(
        str(cfg.get("loss_rematerialization", "auto")), accel_kind=accel_kind
    )
    chunk_size = resolve_logits_chunk_size(
        int(cfg.get("logits_chunk_size", 2048)), accel_kind=accel_kind
    )
    seq_len = int(seq_len_override if seq_len_override is not None else cfg.get("sequence_length", 2048))
    return TrainLMTrainingArguments(
        output_dir=str(output_dir),
        accelerator="native_tpu" if accel_kind == "tpu" else ("cuda" if accel_kind == "cuda" else "cpu"),
        per_device_train_batch_size=int(cfg.get("per_device_train_batch_size", 8)),
        gradient_accumulation_steps=int(cfg.get("gradient_accumulation_steps", 1)),
        sequence_length=seq_len,
        max_steps=max_steps_override if max_steps_override is not None else cfg.get("max_steps"),
        max_tokens=max_tokens_override if max_tokens_override is not None else cfg.get("max_tokens"),
        num_train_epochs=cfg.get("num_train_epochs"),
        optim=str(cfg.get("optim", "muon")),
        learning_rate=float(cfg.get("learning_rate", 3e-4)),
        weight_decay=float(cfg.get("weight_decay", 0.1)),
        max_grad_norm=float(cfg.get("max_grad_norm", 1.0)),
        lr_scheduler_type=str(cfg.get("lr_scheduler_type", "wso")),
        wsd_stable_fraction=cfg.get("wsd_stable_fraction"),
        wsd_decay_style=str(cfg.get("wsd_decay_style", "linear")),
        warmup_steps=int(cfg.get("warmup_steps", 0)),
        min_lr_ratio=float(cfg.get("min_lr_ratio", 0.0)),
        z_loss_weight=float(cfg.get("z_loss_weight", 1e-4)),
        ema_decay=cfg.get("ema_decay"),
        loss_implementation=str(cfg.get("loss_implementation", "chunked_linear")),
        logits_chunk_size=chunk_size,
        loss_rematerialization=remat,
        packing=bool(cfg.get("pack_doc_boundary_mask", True)),
        distributed_strategy=str(
            distributed_strategy_override or cfg.get("distributed_strategy", "ddp")
        ),
        bf16=bool(cfg.get("bf16", True)) and accel_kind in {"tpu", "cuda"},
        torch_compile=(not no_compile) and accel_kind in {"tpu", "cuda"},
        tpu_compile_cache_dir=str(cfg.get("tpu_compile_cache_dir", "auto")),
        save_strategy=save_strategy,
        save_steps=save_steps,
        logging_steps=int(cfg.get("logging_steps", 10)),
        report_to="none",
    )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg_path = Path(args.config) if args.config else DEFAULT_STAGE_CONFIGS[args.stage]
    cfg = load_stage_yaml(cfg_path)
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

    if not args.dry_run:
        configure_preimport_tpu_compile_cache(args.compile_cache_dir)

    from trainlm import PackedBinDataset, TrainLMTrainer, TrainLMTrainingArguments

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
                optim=str(cfg.get("optim", "muon")),
                lr_scheduler_type=str(cfg.get("lr_scheduler_type", "wso")),
                z_loss_weight=float(cfg.get("z_loss_weight", 1e-4)),
                report_to="none",
            )
            trainer = TrainLMTrainer(model=model, args=t_args, train_dataset=ds)
            state = trainer.train()
            print(
                f"[qna-train:{args.stage}:dry-run] arch={arch_preset} step={state.step} loss={state.loss}",
                flush=True,
            )
        return 0

    if args.data_dir is None:
        raise ValueError("--data-dir is required unless --dry-run is specified.")

    accel_kind = detect_accelerator_kind()
    output_dir = args.output_dir or f"runs/qna_{args.stage}_{arch_preset}"
    t_args = build_stage_training_arguments(
        cfg,
        output_dir=output_dir,
        accel_kind=accel_kind,
        no_compile=args.no_compile,
        max_steps_override=args.max_steps,
        max_tokens_override=args.max_tokens,
        seq_len_override=seq_len,
        distributed_strategy_override=args.distributed_strategy,
    )
    model = build_qna_model(
        arch_preset,
        init_checkpoint=args.init_checkpoint,
        vocab_size=vocab_size,
        max_position_embeddings=seq_len,
        rope_theta=rope_theta,
        pack_doc_boundary_mask=bool(cfg.get("pack_doc_boundary_mask", True)),
        use_pallas_recurrent_norm=(not args.no_pallas_recurrent_norm) and accel_kind == "tpu",
    )
    tokenizer = None
    if args.tokenizer_dir is not None:
        from transformers import AutoTokenizer

        tokenizer = AutoTokenizer.from_pretrained(str(args.tokenizer_dir))

    train_dataset = PackedBinDataset.from_directory(
        args.data_dir,
        sequence_length=seq_len,
    )
    trainer = TrainLMTrainer(
        model=model,
        args=t_args,
        train_dataset=train_dataset,
        processing_class=tokenizer,
    )
    state = trainer.train(resume_from_checkpoint=args.resume)
    final_dir = atomic_save_model_snapshot(
        trainer.model, tokenizer, Path(output_dir) / "final_model"
    )
    print(
        f"[qna-train:{args.stage}] arch={arch_preset} step={state.step} loss={state.loss} -> {final_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
