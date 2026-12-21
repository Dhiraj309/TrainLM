"""Stage 4 post-training CLI: SimPO / DPO / APO-zero preference alignment and Tool-GRPO."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import tempfile
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
for _p in (str(SRC_ROOT), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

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
        description="Run Stage 4 post-training (SimPO, DPO, APO-zero, SFT/DFT, verifiable Tool-GRPO, OPD/IW-OPD, SDPO, or QAD)."
    )
    parser.add_argument("--config", default=str(DEFAULT_STAGE4_CONFIG))
    parser.add_argument(
        "--mode",
        default=None,
        choices=("simpo", "dpo", "apo_zero", "grpo", "opd", "sdpo", "sft", "qad"),
    )
    parser.add_argument("--arch-preset", default="trainlm_qna_85m", choices=QNA_ARCH_PRESETS)
    parser.add_argument("--vocab-size", type=int, default=None)
    parser.add_argument(
        "--init-from-checkpoint",
        "--init-checkpoint",
        dest="init_checkpoint",
        default=None,
        help="Stage 3 SFT checkpoint (weights-only cross-device load).",
    )
    parser.add_argument("--teacher-checkpoint", default=None, help="Frozen teacher checkpoint (HF or preset) for --mode opd or --mode qad.")
    parser.add_argument("--teacher-arch-preset", default=None, choices=QNA_ARCH_PRESETS)
    parser.add_argument("--teacher-offload-cpu", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--ref-checkpoint", default=None, help="Optional reference checkpoint (pre-RL teacher) for ExOPD reward correction.")
    parser.add_argument("--exopd-lambda", type=float, default=1.0, help="ExOPD reward extrapolation factor (1.0=standard OPD, 1.25 recommended; warns >=1.5).")
    parser.add_argument("--opd-mode", default="reverse_kl", choices=("reverse_kl", "iw_forward_kl"), help="OPD objective mode (default reverse_kl; iw_forward_kl enables prefix-weighted Forward-KL).")
    parser.add_argument("--iw-alpha", type=float, default=0.5, help="IW-OPD prefix log-ratio damping exponent in (0, 1].")
    parser.add_argument("--kl-chunk-size", type=int, default=1024, help="Token chunk size for chunked KL/JSD in OPD/SDPO/QAD.")
    parser.add_argument("--kl-mode", default="reverse_kl", choices=("reverse_kl", "forward_kl", "jsd"))
    parser.add_argument("--jsd-alpha", type=float, default=0.5, help="JSD mixing weight alpha (0=fwd KL, 0.5=symmetric JSD, 1=rev KL).")
    parser.add_argument("--teacher-model-kind", default="ema", choices=("ema", "live", "base"), help="Self-teacher kind for --mode sdpo.")
    parser.add_argument("--teacher-update-rate", type=float, default=0.05, help="EMA sync rate for --mode sdpo.")
    parser.add_argument("--sdpo-top-k", type=int, default=64, help="Top-K support size for chunked JSD in --mode sdpo.")
    parser.add_argument(
        "--empty-success-fallback",
        default="traceback_teacher",
        choices=("traceback_teacher", "grpo", "skip"),
        help="Handling when zero rollouts pass verification in --mode sdpo.",
    )
    parser.add_argument(
        "--sft-loss-type",
        default="ce",
        choices=("ce", "dft"),
        help="SFT loss objective when --mode sft is selected (ce or Dynamic Fine-Tuning dft).",
    )
    parser.add_argument(
        "--qad-bits",
        type=int,
        default=4,
        choices=(4, 8),
        help="Weight quantization bitwidth for --mode qad (4 or 8).",
    )
    parser.add_argument(
        "--qad-backend",
        default="auto",
        choices=("auto", "ste", "torchao"),
        help="Fake-quantization backend for --mode qad (pure-PyTorch STE fallback when torchao absent).",
    )
    parser.add_argument("--tokenizer-dir", default=None)
    parser.add_argument(
        "--preference-jsonl",
        default=None,
        help="Optional preference JSONL, Parquet file/dir, or HF dataset repo (optionally repo::config).",
    )
    parser.add_argument("--custom-config", default=None, help="Optional dataset config for --preference-jsonl.")
    parser.add_argument("--custom-split", default="train", help="Dataset split for --preference-jsonl HF/Parquet.")
    parser.add_argument("--use-smoltalk2-preference", action="store_true")
    parser.add_argument("--max-examples", type=int, default=10_000)
    parser.add_argument(
        "--grpo-prompts-jsonl",
        "--grpo-dataset",
        dest="grpo_dataset",
        default=None,
        help="Optional GRPO/OPD/SDPO prompts JSONL/JSON (defaults to disjoint 4-behavior prompt generator).",
    )
    parser.add_argument(
        "--allow-eval-as-grpo",
        action="store_true",
        help="Explicitly allow training GRPO/OPD/SDPO on --eval-benchmark (forbidden by default to avoid leakage).",
    )
    parser.add_argument(
        "--max-grpo-prompts",
        type=int,
        default=80,
        help="Maximum generated disjoint GRPO/OPD/SDPO prompts when --grpo-prompts-jsonl is omitted.",
    )
    parser.add_argument("--eval-benchmark", default=str(REPO_ROOT / "benchmarks" / "qna_eval_100.json"))
    parser.add_argument("--decontaminate-eval", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dedup-prompts", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--hf-token", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--hf-checkpoint-repo", "--hf-repo-id", dest="hf_checkpoint_repo", default=None)
    parser.add_argument("--hf-checkpoint-prefix", default=None)
    parser.add_argument("--hf-private", action="store_true")
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=None)
    parser.add_argument("--max-length", type=int, default=None)
    parser.add_argument("--learning-rate", type=float, default=None)
    parser.add_argument("--beta", type=float, default=None)
    parser.add_argument("--simpo-gamma", type=float, default=None)
    parser.add_argument("--group-size", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=None)
    parser.add_argument("--max-tool-hops", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=None)
    parser.add_argument("--kl-beta", type=float, default=None)
    parser.add_argument("--clip-low", type=float, default=None)
    parser.add_argument("--clip-high", type=float, default=None)
    parser.add_argument(
        "--grpo-loss-type",
        default=None,
        choices=("grpo", "dapo", "dr_grpo", "cispo", "sapo", "luspo"),
        help="TRL-2026 GRPO policy loss variant (default dapo).",
    )
    parser.add_argument(
        "--importance-sampling-level",
        default=None,
        choices=("token", "sequence"),
        help="GRPO importance sampling level (auto-set to sequence when --grpo-loss-type luspo and omitted).",
    )
    parser.add_argument("--sapo-temperature-pos", type=float, default=1.0)
    parser.add_argument("--sapo-temperature-neg", type=float, default=1.05)
    parser.add_argument("--entropy-mask-top-rho", type=float, default=None)
    parser.add_argument(
        "--is-mismatch-mode",
        default="none",
        choices=("none", "token_mask", "sequence_truncate"),
        help="Training-inference IS mismatch handling mode.",
    )
    parser.add_argument("--is-clip-min", type=float, default=0.5)
    parser.add_argument("--is-clip-max", type=float, default=2.0)
    parser.add_argument("--off-policy-mask-threshold", type=float, default=None)
    parser.add_argument("--dynamic-sampling", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--max-candidate-multiplier", type=int, default=None)
    parser.add_argument("--overlong-penalty", type=float, default=None)
    parser.add_argument("--optim", default=None, choices=("adamw_torch", "muon"))
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "tpu", "cpu"))
    parser.add_argument("--dtype", default="auto", choices=("auto", "bf16", "fp16", "fp32"))
    parser.add_argument("--bf16", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--compile-decode", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument(
        "--chat-format",
        default=None,
        choices=("trainlm", "olmoe_native", "qwen3_coder_xml"),
        help="Chat/tool prompt and masking format (default: trainlm; use olmoe_native or qwen3_coder_xml for unmodified HF tokenizers).",
    )
    parser.add_argument("--no-ref-cpu-offload", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cfg = load_stage4_yaml(args.config)
    mode = str(args.mode or cfg.get("mode", "simpo"))
    chat_format = str(args.chat_format or cfg.get("chat_format", "trainlm"))
    resolved_dtype = "bf16" if args.bf16 is True else ("fp32" if args.bf16 is False else args.dtype)
    grad_ckpt = bool(
        args.gradient_checkpointing
        if args.gradient_checkpointing is not None
        else cfg.get("gradient_checkpointing", False)
    )

    from trainlm.qna.data_prep import (
        build_disjoint_grpo_prompts,
        build_grounded_tool_preference_pairs,
        deduplicate_and_decontaminate_preferences,
        load_custom_preference_pairs,
        load_grpo_prompts_jsonl,
        stream_smoltalk2_preferences,
    )
    from trainlm.qna.posttrain import (
        GRPOConfig,
        NativeSDPOTrainer,
        OPDConfig,
        OnPolicyDistillationTrainer,
        PreferenceConfig,
        PreferenceStageTrainer,
        QADConfig,
        QADTrainer,
        SDPOConfig,
        SFTConfig,
        SFTStageTrainer,
        ToolGRPOTrainer,
        build_builtin_preference_pairs,
        load_preference_jsonl,
        load_sft_jsonl,
        unwrap_qad_fake_quantization,
    )
    from trainlm.qna.tokenizer import build_qna_bpe_tokenizer

    def _resolve_grpo_loss_and_is_level() -> tuple[str, str]:
        grpo_loss_type = str(args.grpo_loss_type or cfg.get("grpo_loss_type", "dapo"))
        if args.importance_sampling_level is not None:
            is_level = str(args.importance_sampling_level)
        elif grpo_loss_type == "luspo" and cfg.get("importance_sampling_level") is None:
            is_level = "sequence"
        else:
            is_level = str(cfg.get("importance_sampling_level", "token"))
        return grpo_loss_type, is_level

    def _load_hf_or_qna_model(ckpt_path: str, preset_fallback: str | None = None) -> Any:
        import torch
        from transformers import AutoModelForCausalLM

        dtype_map = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
        t_dtype = dtype_map.get(resolved_dtype, torch.bfloat16)
        try:
            return AutoModelForCausalLM.from_pretrained(
                ckpt_path,
                dtype=t_dtype,
                low_cpu_mem_usage=True,
                trust_remote_code=True,
            )
        except Exception:
            if preset_fallback is None:
                raise
            return build_qna_model(
                preset_fallback,
                init_checkpoint=ckpt_path,
                vocab_size=resolve_preset_vocab_size(preset_fallback, args.vocab_size),
                use_pallas_recurrent_norm=False,
            )

    def _load_grpo_or_opd_items(*, limit: int | None = None) -> list[dict[str, Any]]:
        if args.grpo_dataset is not None:
            grpo_resolved = Path(args.grpo_dataset).expanduser().resolve()
            eval_resolved = Path(args.eval_benchmark).expanduser().resolve()
            if grpo_resolved == eval_resolved and not args.allow_eval_as_grpo:
                raise ValueError(
                    f"Refusing to train GRPO/OPD/SDPO directly on eval benchmark {eval_resolved}. "
                    "Omit --grpo-prompts-jsonl/--grpo-dataset to use disjoint prompts, "
                    "provide a decontaminated prompt file, or pass --allow-eval-as-grpo explicitly."
                )
            loaded = load_grpo_prompts_jsonl(
                grpo_resolved,
                eval_path=args.eval_benchmark,
                decontaminate=(args.decontaminate_eval and not args.allow_eval_as_grpo),
                deduplicate_prompts=args.dedup_prompts,
            )
            return loaded[:limit] if limit is not None else loaded
        return build_disjoint_grpo_prompts(
            max_prompts=int(limit if limit is not None else args.max_grpo_prompts),
            eval_path=args.eval_benchmark,
        )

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
            if mode == "opd":
                teacher = build_qna_model(
                    args.teacher_arch_preset or args.arch_preset,
                    vocab_size=len(tok),
                    hidden_size=64,
                    intermediate_size=128,
                    num_attention_heads=4,
                    num_key_value_heads=2,
                    num_hidden_layers=2,
                    max_position_embeddings=256,
                    use_pallas_recurrent_norm=False,
                )
                ref_m = None
                if abs(float(args.exopd_lambda) - 1.0) > 1e-12:
                    ref_m = build_qna_model(
                        args.arch_preset,
                        vocab_size=len(tok),
                        hidden_size=64,
                        intermediate_size=128,
                        num_attention_heads=4,
                        num_key_value_heads=2,
                        num_hidden_layers=2,
                        max_position_embeddings=256,
                        use_pallas_recurrent_norm=False,
                    )
                items = _load_grpo_or_opd_items(limit=2)
                opd_cfg = OPDConfig(
                    max_new_tokens=24,
                    max_tool_hops=1,
                    temperature=0.0,
                    max_steps=1,
                    optim=str(args.optim or "adamw_torch"),
                    device=args.device,
                    dtype=resolved_dtype,
                    gradient_checkpointing=grad_ckpt,
                    teacher_offload_to_cpu=args.teacher_offload_cpu,
                    compile_decode=args.compile_decode,
                    exopd_lambda=float(args.exopd_lambda),
                    kl_chunk_size=int(args.kl_chunk_size),
                    kl_mode=args.kl_mode,
                    jsd_alpha=float(args.jsd_alpha),
                    opd_mode=args.opd_mode,
                    iw_alpha=float(args.iw_alpha),
                    chat_format=chat_format,  # type: ignore[arg-type]
                )
                trainer = OnPolicyDistillationTrainer(model, teacher, tok, config=opd_cfg, ref_model=ref_m)
                summary = trainer.train(items)
            elif mode == "sdpo":
                items = _load_grpo_or_opd_items(limit=2)
                sdpo_cfg = SDPOConfig(
                    group_size=int(args.group_size or 2),
                    max_new_tokens=24,
                    max_tool_hops=1,
                    temperature=0.0,
                    max_steps=1,
                    optim=str(args.optim or "adamw_torch"),
                    device=args.device,
                    dtype=resolved_dtype,
                    gradient_checkpointing=grad_ckpt,
                    compile_decode=args.compile_decode,
                    teacher_model_kind=args.teacher_model_kind,
                    teacher_update_rate=float(args.teacher_update_rate),
                    top_k=int(args.sdpo_top_k),
                    jsd_alpha=float(args.jsd_alpha),
                    kl_chunk_size=int(args.kl_chunk_size),
                    empty_success_fallback=args.empty_success_fallback,
                    chat_format=chat_format,  # type: ignore[arg-type]
                )
                trainer = NativeSDPOTrainer(model, tok, config=sdpo_cfg)
                summary = trainer.train(items)
            elif mode == "grpo":
                items = _load_grpo_or_opd_items(limit=2)
                grpo_loss_type, is_level = _resolve_grpo_loss_and_is_level()
                grpo_cfg = GRPOConfig(
                    group_size=int(args.group_size or 2),
                    max_new_tokens=24,
                    max_tool_hops=1,
                    temperature=0.0,
                    max_steps=1,
                    optim=str(args.optim or "adamw_torch"),
                    device=args.device,
                    dtype=resolved_dtype,
                    gradient_checkpointing=grad_ckpt,
                    clip_low=float(args.clip_low if args.clip_low is not None else cfg.get("clip_low", 0.20)),
                    clip_high=float(args.clip_high if args.clip_high is not None else cfg.get("clip_high", 0.28)),
                    dynamic_sampling=bool(
                        args.dynamic_sampling
                        if args.dynamic_sampling is not None
                        else cfg.get("dynamic_sampling", True)
                    ),
                    max_candidate_multiplier=int(
                        args.max_candidate_multiplier or cfg.get("max_candidate_multiplier", 2)
                    ),
                    overlong_penalty=float(
                        args.overlong_penalty if args.overlong_penalty is not None else cfg.get("overlong_penalty", 0.25)
                    ),
                    compile_decode=args.compile_decode,
                    loss_type=grpo_loss_type,  # type: ignore[arg-type]
                    importance_sampling_level=is_level,  # type: ignore[arg-type]
                    sapo_temperature_pos=float(args.sapo_temperature_pos),
                    sapo_temperature_neg=float(args.sapo_temperature_neg),
                    entropy_mask_top_rho=args.entropy_mask_top_rho,
                    is_mismatch_mode=args.is_mismatch_mode,
                    is_clip_min=float(args.is_clip_min),
                    is_clip_max=float(args.is_clip_max),
                    off_policy_mask_threshold=args.off_policy_mask_threshold,
                    chat_format=chat_format,  # type: ignore[arg-type]
                )
                trainer = ToolGRPOTrainer(model, tok, config=grpo_cfg)
                summary = trainer.train(items)
            elif mode == "sft":
                sft_cfg = SFTConfig(
                    loss_type=args.sft_loss_type,
                    batch_size=int(args.batch_size or 2),
                    max_length=128,
                    max_steps=int(args.max_steps or 2),
                    optim=str(args.optim or "adamw_torch"),
                    device=args.device,
                    dtype=resolved_dtype,
                    gradient_checkpointing=grad_ckpt,
                    chat_format=chat_format,  # type: ignore[arg-type]
                )
                trainer = SFTStageTrainer(model, tok, config=sft_cfg)
                summary = trainer.train(build_builtin_preference_pairs())
            elif mode == "qad":
                qad_cfg = QADConfig(
                    bits=int(args.qad_bits),
                    backend=args.qad_backend,
                    kl_chunk_size=int(args.kl_chunk_size),
                    batch_size=int(args.batch_size or 2),
                    max_length=128,
                    max_steps=int(args.max_steps or 2),
                    optim=str(args.optim or "adamw_torch"),
                    teacher_offload_to_cpu=args.teacher_offload_cpu,
                    device=args.device,
                    dtype=resolved_dtype,
                    gradient_checkpointing=grad_ckpt,
                    chat_format=chat_format,  # type: ignore[arg-type]
                )
                trainer = QADTrainer(model, tok, config=qad_cfg)
                summary = trainer.train(build_builtin_preference_pairs())
                trainer.unwrap()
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
                    device=args.device,
                    dtype=resolved_dtype,
                    gradient_checkpointing=grad_ckpt,
                    chat_format=chat_format,  # type: ignore[arg-type]
                )
                trainer = PreferenceStageTrainer(model, tok, config=pref_cfg, ref_model=ref_model)
                summary = trainer.train(build_builtin_preference_pairs())
            atomic_save_model_snapshot(trainer.model, tok, Path(tmp) / "final_model")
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

    if mode == "opd":
        if args.teacher_checkpoint is None:
            raise ValueError("--teacher-checkpoint is required when --mode opd is selected.")
        teacher_preset = args.teacher_arch_preset or args.arch_preset
        teacher_model = _load_hf_or_qna_model(args.teacher_checkpoint, teacher_preset)
        ref_model = (
            _load_hf_or_qna_model(args.ref_checkpoint, args.arch_preset)
            if args.ref_checkpoint is not None
            else None
        )
        items = _load_grpo_or_opd_items()
        opd_cfg = OPDConfig(
            max_new_tokens=int(args.max_new_tokens or cfg.get("max_new_tokens", 160)),
            max_tool_hops=int(args.max_tool_hops or cfg.get("max_tool_hops", 2)),
            temperature=float(args.temperature if args.temperature is not None else cfg.get("temperature", 0.7)),
            learning_rate=float(args.learning_rate or cfg.get("grpo_learning_rate", 1e-6)),
            optim=str(args.optim or cfg.get("optim", "adamw_torch")),
            max_steps=int(args.max_steps or cfg.get("max_steps", 100)),
            device=args.device,
            dtype=resolved_dtype,
            gradient_checkpointing=grad_ckpt,
            teacher_offload_to_cpu=args.teacher_offload_cpu,
            compile_decode=args.compile_decode,
            exopd_lambda=float(args.exopd_lambda),
            kl_chunk_size=int(args.kl_chunk_size),
            kl_mode=args.kl_mode,
            jsd_alpha=float(args.jsd_alpha),
            opd_mode=args.opd_mode,
            iw_alpha=float(args.iw_alpha),
            chat_format=chat_format,  # type: ignore[arg-type]
        )
        trainer = OnPolicyDistillationTrainer(model, teacher_model, tokenizer, config=opd_cfg, ref_model=ref_model)
        summary = trainer.train(items)
    elif mode == "sdpo":
        items = _load_grpo_or_opd_items()
        sdpo_cfg = SDPOConfig(
            group_size=int(args.group_size or cfg.get("group_size", 4)),
            max_new_tokens=int(args.max_new_tokens or cfg.get("max_new_tokens", 160)),
            max_tool_hops=int(args.max_tool_hops or cfg.get("max_tool_hops", 2)),
            temperature=float(args.temperature if args.temperature is not None else cfg.get("temperature", 0.7)),
            learning_rate=float(args.learning_rate or cfg.get("grpo_learning_rate", 1e-6)),
            optim=str(args.optim or cfg.get("optim", "adamw_torch")),
            max_steps=int(args.max_steps or cfg.get("max_steps", 100)),
            device=args.device,
            dtype=resolved_dtype,
            gradient_checkpointing=grad_ckpt,
            compile_decode=args.compile_decode,
            teacher_model_kind=args.teacher_model_kind,
            teacher_update_rate=float(args.teacher_update_rate),
            top_k=int(args.sdpo_top_k),
            jsd_alpha=float(args.jsd_alpha),
            kl_chunk_size=int(args.kl_chunk_size),
            empty_success_fallback=args.empty_success_fallback,
            overlong_penalty=float(
                args.overlong_penalty if args.overlong_penalty is not None else cfg.get("overlong_penalty", 0.25)
            ),
            chat_format=chat_format,  # type: ignore[arg-type]
        )
        trainer = NativeSDPOTrainer(model, tokenizer, config=sdpo_cfg)
        summary = trainer.train(items)
    elif mode == "grpo":
        items = _load_grpo_or_opd_items()
        grpo_loss_type, is_level = _resolve_grpo_loss_and_is_level()
        grpo_cfg = GRPOConfig(
            group_size=int(args.group_size or cfg.get("group_size", 4)),
            max_new_tokens=int(args.max_new_tokens or cfg.get("max_new_tokens", 160)),
            max_tool_hops=int(args.max_tool_hops or cfg.get("max_tool_hops", 2)),
            temperature=float(args.temperature if args.temperature is not None else cfg.get("temperature", 0.7)),
            learning_rate=float(args.learning_rate or cfg.get("grpo_learning_rate", 1e-6)),
            kl_beta=float(args.kl_beta if args.kl_beta is not None else cfg.get("kl_beta", 0.02)),
            optim=str(args.optim or cfg.get("optim", "adamw_torch")),
            max_steps=int(args.max_steps or cfg.get("max_steps", 100)),
            device=args.device,
            dtype=resolved_dtype,
            gradient_checkpointing=grad_ckpt,
            clip_low=float(args.clip_low if args.clip_low is not None else cfg.get("clip_low", 0.20)),
            clip_high=float(args.clip_high if args.clip_high is not None else cfg.get("clip_high", 0.28)),
            dynamic_sampling=bool(
                args.dynamic_sampling
                if args.dynamic_sampling is not None
                else cfg.get("dynamic_sampling", True)
            ),
            max_candidate_multiplier=int(
                args.max_candidate_multiplier or cfg.get("max_candidate_multiplier", 2)
            ),
            overlong_penalty=float(
                args.overlong_penalty if args.overlong_penalty is not None else cfg.get("overlong_penalty", 0.25)
            ),
            compile_decode=args.compile_decode,
            loss_type=grpo_loss_type,  # type: ignore[arg-type]
            importance_sampling_level=is_level,  # type: ignore[arg-type]
            sapo_temperature_pos=float(args.sapo_temperature_pos),
            sapo_temperature_neg=float(args.sapo_temperature_neg),
            entropy_mask_top_rho=args.entropy_mask_top_rho,
            is_mismatch_mode=args.is_mismatch_mode,
            is_clip_min=float(args.is_clip_min),
            is_clip_max=float(args.is_clip_max),
            off_policy_mask_threshold=args.off_policy_mask_threshold,
            chat_format=chat_format,  # type: ignore[arg-type]
        )
        trainer = ToolGRPOTrainer(model, tokenizer, config=grpo_cfg)
        summary = trainer.train(items)
    elif mode in {"sft", "qad"}:
        if args.preference_jsonl is not None:
            pref_path = Path(args.preference_jsonl).expanduser()
            if pref_path.exists() and pref_path.is_file() and pref_path.suffix.lower() == ".jsonl":
                items_for_distill = load_sft_jsonl(pref_path)
            else:
                items_for_distill = load_custom_preference_pairs(
                    args.preference_jsonl,
                    config_name=args.custom_config,
                    split=args.custom_split,
                    max_examples=int(args.max_examples),
                    hf_token=args.hf_token,
                )
        else:
            items_for_distill = build_grounded_tool_preference_pairs(
                target_count=16,
                eval_path=args.eval_benchmark,
                decontaminate=args.decontaminate_eval,
            )
        if args.decontaminate_eval or args.dedup_prompts:
            items_for_distill = deduplicate_and_decontaminate_preferences(
                items_for_distill,
                eval_path=args.eval_benchmark,
                decontaminate=args.decontaminate_eval,
                deduplicate_prompts=args.dedup_prompts,
            )
        if mode == "sft":
            sft_cfg = SFTConfig(
                loss_type=args.sft_loss_type,
                max_length=int(args.max_length or cfg.get("max_length", 4096)),
                learning_rate=float(args.learning_rate or cfg.get("learning_rate", 2e-5)),
                batch_size=int(args.batch_size or cfg.get("batch_size", 4)),
                gradient_accumulation_steps=int(
                    args.gradient_accumulation_steps or cfg.get("gradient_accumulation_steps", 1)
                ),
                max_steps=int(args.max_steps or cfg.get("max_steps", 200)),
                optim=str(args.optim or cfg.get("optim", "adamw_torch")),
                device=args.device,
                dtype=resolved_dtype,
                gradient_checkpointing=grad_ckpt,
                chat_format=chat_format,  # type: ignore[arg-type]
            )
            trainer = SFTStageTrainer(model, tokenizer, config=sft_cfg)
            summary = trainer.train(items_for_distill)
        else:
            teacher_model = (
                _load_hf_or_qna_model(args.teacher_checkpoint, args.teacher_arch_preset or args.arch_preset)
                if args.teacher_checkpoint is not None
                else None
            )
            qad_cfg = QADConfig(
                bits=int(args.qad_bits),
                backend=args.qad_backend,
                kl_chunk_size=int(args.kl_chunk_size),
                max_length=int(args.max_length or cfg.get("max_length", 4096)),
                learning_rate=float(args.learning_rate or cfg.get("learning_rate", 1e-5)),
                batch_size=int(args.batch_size or cfg.get("batch_size", 4)),
                gradient_accumulation_steps=int(
                    args.gradient_accumulation_steps or cfg.get("gradient_accumulation_steps", 1)
                ),
                max_steps=int(args.max_steps or cfg.get("max_steps", 200)),
                optim=str(args.optim or cfg.get("optim", "adamw_torch")),
                teacher_offload_to_cpu=args.teacher_offload_cpu,
                device=args.device,
                dtype=resolved_dtype,
                gradient_checkpointing=grad_ckpt,
                chat_format=chat_format,  # type: ignore[arg-type]
            )
            trainer = QADTrainer(model, tokenizer, config=qad_cfg, teacher_model=teacher_model)
            summary = trainer.train(items_for_distill)
            unwrap_qad_fake_quantization(trainer.model)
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
            pref_path = Path(args.preference_jsonl).expanduser()
            if pref_path.exists() and pref_path.is_file() and pref_path.suffix.lower() == ".jsonl":
                pairs = load_preference_jsonl(pref_path)
            else:
                pairs = load_custom_preference_pairs(
                    args.preference_jsonl,
                    config_name=args.custom_config,
                    split=args.custom_split,
                    max_examples=int(args.max_examples),
                    hf_token=args.hf_token,
                )
        elif args.use_smoltalk2_preference:
            grounded_pairs = build_grounded_tool_preference_pairs(
                target_count=40,
                eval_path=args.eval_benchmark,
                decontaminate=args.decontaminate_eval,
            )
            pairs = grounded_pairs + list(
                stream_smoltalk2_preferences(
                    max_examples=int(args.max_examples),
                    hf_token=args.hf_token,
                )
            )
        else:
            pairs = build_grounded_tool_preference_pairs(
                target_count=16,
                eval_path=args.eval_benchmark,
                decontaminate=args.decontaminate_eval,
            )
        if args.decontaminate_eval or args.dedup_prompts:
            pairs = deduplicate_and_decontaminate_preferences(
                pairs,
                eval_path=args.eval_benchmark,
                decontaminate=args.decontaminate_eval,
                deduplicate_prompts=args.dedup_prompts,
            )
        pref_cfg = PreferenceConfig(
            mode=mode,  # type: ignore[arg-type]
            beta=float(args.beta or cfg.get("beta", 2.0)),
            simpo_gamma=float(args.simpo_gamma if args.simpo_gamma is not None else cfg.get("simpo_gamma", 0.5)),
            max_length=int(args.max_length or cfg.get("max_length", 4096)),
            learning_rate=float(args.learning_rate or cfg.get("learning_rate", 5e-7)),
            batch_size=int(args.batch_size or cfg.get("batch_size", 4)),
            gradient_accumulation_steps=int(
                args.gradient_accumulation_steps or cfg.get("gradient_accumulation_steps", 1)
            ),
            max_steps=int(args.max_steps or cfg.get("max_steps", 200)),
            optim=str(args.optim or cfg.get("optim", "adamw_torch")),
            ref_offload_to_cpu=not args.no_ref_cpu_offload,
            device=args.device,
            dtype=resolved_dtype,
            gradient_checkpointing=grad_ckpt,
            chat_format=chat_format,  # type: ignore[arg-type]
        )
        trainer = PreferenceStageTrainer(model, tokenizer, config=pref_cfg, ref_model=ref_model)
        summary = trainer.train(pairs)

    final_dir = atomic_save_model_snapshot(trainer.model, tokenizer, output_dir / "final_model")
    from trainlm.qna.export import finalize_hf_export_dir

    unwrapped_model = getattr(trainer.model, "_orig_mod", trainer.model)
    unwrapped_model = getattr(unwrapped_model, "module", unwrapped_model)
    finalize_hf_export_dir(
        final_dir,
        model_config=getattr(unwrapped_model, "config", None),
        tokenizer=tokenizer,
        tokenizer_dir=args.tokenizer_dir,
        init_checkpoint=args.init_checkpoint,
        arch_preset=args.arch_preset,
        stage=f"posttrain_{mode}",
        step=int(summary.get("steps", 0)),
        loss=summary.get("loss"),
        hf_repo_id=args.hf_checkpoint_repo,
    )
    if args.hf_checkpoint_repo is not None:
        from trainlm.qna.guards import upload_checkpoint_directory

        prefix = args.hf_checkpoint_prefix.strip("/") if args.hf_checkpoint_prefix else ""
        upload_checkpoint_directory(
            final_dir,
            hf_repo=args.hf_checkpoint_repo,
            path_in_repo=f"{prefix}/final_model" if prefix else ".",
            private=args.hf_private,
            hf_token=args.hf_token,
            commit_message=f"Upload posttrain {mode} final_model ({summary['steps']} steps)",
            fail_silently=False,
        )
    print(f"[qna-posttrain:{mode}] steps={summary['steps']} -> {final_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
