"""Stage 4 post-training CLI: SimPO / DPO / APO-zero preference alignment and Tool-GRPO."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.laughlm.common import atomic_save_model_snapshot
from trainlm.qna.presets import (
    QNA_ARCH_PRESETS,
    build_qna_model,
    resolve_preset_vocab_size,
)

DEFAULT_STAGE4_CONFIG = REPO_ROOT / "configs" / "qna" / "stage4_posttrain.yaml"


def load_stage4_yaml(path: str | Path) -> dict[str, Any]:
    import yaml

    target = Path(path).expanduser().resolve()
    data = yaml.safe_load(target.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Expected YAML mapping in {target}.")
    return dict(data)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run Stage 4 post-training (SimPO, DPO, APO-zero, or verifiable Tool-GRPO)."
    )
    parser.add_argument("--config", default=str(DEFAULT_STAGE4_CONFIG))
    parser.add_argument("--mode", default=None, choices=("simpo", "dpo", "apo_zero", "grpo"))
    parser.add_argument("--arch-preset", default="trainlm_qna_85m", choices=QNA_ARCH_PRESETS)
    parser.add_argument("--vocab-size", type=int, default=None)
    parser.add_argument(
        "--init-from-checkpoint",
        "--init-checkpoint",
        dest="init_checkpoint",
        default=None,
        help="Stage 3 SFT checkpoint (weights-only cross-device load).",
    )
    parser.add_argument("--tokenizer-dir", default=None)
    parser.add_argument("--preference-jsonl", default=None)
    parser.add_argument("--use-smoltalk2-preference", action="store_true")
    parser.add_argument("--grpo-dataset", default=str(REPO_ROOT / "benchmarks" / "qna_eval_100.json"))
    parser.add_argument("--hf-token", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--group-size", type=int, default=None)
    parser.add_argument("--optim", default=None, choices=("adamw_torch", "muon"))
    parser.add_argument("--no-ref-cpu-offload", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_stage4_yaml(args.config)
    mode = str(args.mode or cfg.get("mode", "simpo"))

    from trainlm.qna.data_prep import stream_smoltalk2_preferences
    from trainlm.qna.eval_harness import load_qna_eval_suite
    from trainlm.qna.posttrain import (
        GRPOConfig,
        PreferenceConfig,
        PreferenceStageTrainer,
        ToolGRPOTrainer,
        build_builtin_preference_pairs,
        load_preference_jsonl,
    )
    from trainlm.qna.tokenizer import build_qna_bpe_tokenizer

    if args.dry_run:
        with tempfile.TemporaryDirectory() as tmp:
            tok = build_qna_bpe_tokenizer(
                ["strawberry has three r characters and RMSNorm stabilizes transformers."] * 16,
                vocab_size=512,
                min_frequency=1,
            )
            model = build_qna_model(
                args.arch_preset,
                vocab_size=len(tok),
                hidden_size=64,
                intermediate_size=128,
                num_attention_heads=4,
                num_key_value_heads=2,
                num_hidden_layers=4 if args.arch_preset == "laughlm_micro_44m" else 2,
                max_position_embeddings=256,
                use_pallas_recurrent_norm=False,
            )
            if mode == "grpo":
                items = load_qna_eval_suite(args.grpo_dataset)[:2]
                grpo_cfg = GRPOConfig(
                    group_size=int(args.group_size or 2),
                    max_new_tokens=24,
                    max_tool_hops=1,
                    temperature=0.0,
                    max_steps=1,
                    optim=str(args.optim or "adamw_torch"),
                )
                trainer = ToolGRPOTrainer(model, tok, config=grpo_cfg)
                summary = trainer.train(items)
            else:
                ref_model = None
                if mode in {"dpo", "apo_zero"}:
                    ref_model = build_qna_model(
                        args.arch_preset,
                        vocab_size=len(tok),
                        hidden_size=64,
                        intermediate_size=128,
                        num_attention_heads=4,
                        num_key_value_heads=2,
                        num_hidden_layers=4 if args.arch_preset == "laughlm_micro_44m" else 2,
                        max_position_embeddings=256,
                        use_pallas_recurrent_norm=False,
                    )
                pref_cfg = PreferenceConfig(
                    mode=mode,  # type: ignore[arg-type]
                    beta=float(args.beta or cfg.get("beta", 2.0)),
                    batch_size=int(args.batch_size or 2),
                    max_length=128,
                    max_steps=int(args.max_steps or 2),
                    optim=str(args.optim or "adamw_torch"),
                    ref_offload_to_cpu=not args.no_ref_cpu_offload,
                )
                trainer = PreferenceStageTrainer(model, tok, config=pref_cfg, ref_model=ref_model)
                summary = trainer.train(build_builtin_preference_pairs())
            atomic_save_model_snapshot(model, tok, Path(tmp) / "final_model")
            print(f"[qna-posttrain:{mode}:dry-run] {summary}", flush=True)
        return 0

    if args.init_checkpoint is None:
        raise ValueError("--init-from-checkpoint is required unless --dry-run is specified.")

    from transformers import AutoTokenizer

    tok_dir = args.tokenizer_dir or args.init_checkpoint
    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir))
    vocab_size = resolve_preset_vocab_size(args.arch_preset, args.vocab_size)
    model = build_qna_model(
        args.arch_preset,
        init_checkpoint=args.init_checkpoint,
        vocab_size=vocab_size,
        use_pallas_recurrent_norm=False,
    )
    output_dir = Path(args.output_dir or f"runs/qna_stage4_{mode}_{args.arch_preset}")

    if mode == "grpo":
        items = load_qna_eval_suite(args.grpo_dataset)
        grpo_cfg = GRPOConfig(
            group_size=int(args.group_size or cfg.get("group_size", 4)),
            max_new_tokens=int(cfg.get("max_new_tokens", 160)),
            max_tool_hops=int(cfg.get("max_tool_hops", 2)),
            temperature=float(cfg.get("temperature", 0.7)),
            learning_rate=float(cfg.get("grpo_learning_rate", 1e-6)),
            kl_beta=float(cfg.get("kl_beta", 0.02)),
            optim=str(args.optim or cfg.get("optim", "adamw_torch")),
            max_steps=int(args.max_steps or cfg.get("max_steps", 100)),
        )
        trainer = ToolGRPOTrainer(model, tokenizer, config=grpo_cfg)
        summary = trainer.train(items)
    else:
        ref_model = None
        if mode in {"dpo", "apo_zero"}:
            ref_model = build_qna_model(
                args.arch_preset,
                init_checkpoint=args.init_checkpoint,
                vocab_size=vocab_size,
                use_pallas_recurrent_norm=False,
            )
        if args.preference_jsonl is not None:
            pairs = load_preference_jsonl(args.preference_jsonl)
        elif args.use_smoltalk2_preference:
            pairs = list(stream_smoltalk2_preferences(hf_token=args.hf_token))
        else:
            pairs = build_builtin_preference_pairs()
        pref_cfg = PreferenceConfig(
            mode=mode,  # type: ignore[arg-type]
            beta=float(args.beta or cfg.get("beta", 2.0)),
            simpo_gamma=float(cfg.get("simpo_gamma", 0.5)),
            max_length=int(cfg.get("max_length", 2048)),
            learning_rate=float(cfg.get("learning_rate", 5e-7)),
            batch_size=int(args.batch_size or cfg.get("batch_size", 4)),
            gradient_accumulation_steps=int(cfg.get("gradient_accumulation_steps", 1)),
            max_steps=int(args.max_steps or cfg.get("max_steps", 200)),
            optim=str(args.optim or cfg.get("optim", "adamw_torch")),
            ref_offload_to_cpu=not args.no_ref_cpu_offload,
        )
        trainer = PreferenceStageTrainer(model, tokenizer, config=pref_cfg, ref_model=ref_model)
        summary = trainer.train(pairs)

    final_dir = atomic_save_model_snapshot(model, tokenizer, output_dir / "final_model")
    print(f"[qna-posttrain:{mode}] steps={summary['steps']} -> {final_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
