"""Prepare Stage 1-3 packed binary shards (with TokenSidecar loss_mask for Stage 3)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Pack Stage 1 pretraining, Stage 2 mid-training, and Stage 3 sidecar SFT shards."
    )
    parser.add_argument("--stage", required=True, choices=("stage1", "stage2", "stage3"))
    parser.add_argument("--tokenizer-dir", required=True, help="Saved Q&A tokenizer directory.")
    parser.add_argument("--output-dir", required=True, help="Directory for output packed shards.")
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--vocab-size", type=int, default=None)
    parser.add_argument("--shard-tokens", type=int, default=50_000_000)
    parser.add_argument("--max-total-tokens", type=int, default=None)
    parser.add_argument("--max-docs-per-source", type=int, default=100_000)
    parser.add_argument("--max-conversations", type=int, default=50_000)
    parser.add_argument(
        "--corpus-profile",
        default="smollm",
        choices=("smollm", "25b"),
        help="Stage 1 corpus profile: 'smollm' (default) or '25b' (finepdfs+finephrase+starcoderdata+finemath).",
    )
    parser.add_argument(
        "--hf-token",
        default=None,
        help="Optional HF token (or HF_TOKEN env) for gated datasets such as bigcode/starcoderdata.",
    )
    parser.add_argument(
        "--no-starcoder",
        action="store_true",
        help="Omit gated bigcode/starcoderdata from the 25b Stage 1 mix.",
    )
    parser.add_argument(
        "--stage2-source",
        default="smoltalk2",
        choices=("smoltalk2", "smoltalk"),
        help="Stage 2 conversational dataset source (default: HuggingFaceTB/smoltalk2 'Mid').",
    )
    parser.add_argument(
        "--smoltalk2-split",
        default=None,
        help="Optional explicit split name under HuggingFaceTB/smoltalk2.",
    )
    parser.add_argument(
        "--use-smoltalk2-sft",
        action="store_true",
        help="Include HuggingFaceTB/smoltalk2 'SFT' trajectories alongside Stage 3 seed trajectories.",
    )
    parser.add_argument(
        "--include-python-edu-s3",
        action="store_true",
        help="Opt-in: include smollm-corpus python-edu by fetching blob_id content from Software Heritage S3.",
    )
    parser.add_argument(
        "--include-climb-mix",
        action="store_true",
        help="Include nvidia/Nemotron-ClimbMix in Stage 1 (requires --allow-noncommercial).",
    )
    parser.add_argument(
        "--allow-noncommercial",
        action="store_true",
        help="Confirm non-commercial dataset license acceptance when including Nemotron-ClimbMix.",
    )
    parser.add_argument(
        "--sft-jsonl",
        default=None,
        help="Optional JSONL file of Stage 3 multi-turn trajectories ({'turns': [...]}).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Pack small built-in seed data locally without downloading Hugging Face datasets.",
    )
    return parser.parse_args(argv)


def _load_tokenizer(tokenizer_dir: str | Path):
    try:
        from transformers import AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("Loading tokenizer requires 'transformers'.") from exc
    from trainlm.qna.tokenizer import validate_qna_tokenizer

    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir))
    validate_qna_tokenizer(tok)
    return tok


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from trainlm.qna.data_prep import (
        build_builtin_stage2_traces,
        build_builtin_stage3_trajectories,
        format_stage2_conversation,
        load_jsonl_trajectories,
        pack_stage1_texts_to_shards,
        pack_stage3_sft_trajectories,
        stream_smoltalk2_documents,
        stream_smoltalk2_sft_trajectories,
        stream_stage1_25b_corpus,
        stream_stage1_corpus,
        stream_stage2_smoltalk_documents,
    )

    if args.include_climb_mix and not args.allow_noncommercial:
        raise ValueError(
            "nvidia/Nemotron-ClimbMix requires explicit --allow-noncommercial confirmation."
        )

    tokenizer = _load_tokenizer(args.tokenizer_dir)
    vocab_size = int(args.vocab_size if args.vocab_size is not None else len(tokenizer))

    if args.stage == "stage1":
        if args.dry_run:
            texts = [
                "Transformers use multi-head self-attention and RMSNorm for sequence modeling.",
                "Python counts characters reliably inside isolated subprocess sandboxes.",
                "Packed binary shards preserve EOS document boundaries via uint64 offsets.",
            ] * 16
        elif args.corpus_profile == "25b":
            texts = stream_stage1_25b_corpus(
                max_total_documents=args.max_docs_per_source,
                include_starcoder=not args.no_starcoder,
                include_climb_mix=args.include_climb_mix,
                allow_noncommercial=args.allow_noncommercial,
                hf_token=args.hf_token,
            )
        else:
            texts = stream_stage1_corpus(
                max_documents_per_source=args.max_docs_per_source,
                include_climb_mix=args.include_climb_mix,
                allow_noncommercial=args.allow_noncommercial,
                include_python_edu=args.include_python_edu_s3,
                fetch_python_edu_from_s3=args.include_python_edu_s3,
            )
        summary = pack_stage1_texts_to_shards(
            texts,
            tokenizer,
            args.output_dir,
            vocab_size=vocab_size,
            shard_tokens=args.shard_tokens,
            max_total_tokens=args.max_total_tokens,
        )
    elif args.stage == "stage2":
        if args.dry_run:
            traces = build_builtin_stage2_traces() * 8
            docs = [format_stage2_conversation(t, include_eos=True) for t in traces]
        elif args.stage2_source == "smoltalk2":
            docs = stream_smoltalk2_documents(
                split_group="Mid",
                split=args.smoltalk2_split,
                max_examples=args.max_conversations,
                hf_token=args.hf_token,
            )
        else:
            docs = stream_stage2_smoltalk_documents(max_conversations=args.max_conversations)
        summary = pack_stage1_texts_to_shards(
            docs,
            tokenizer,
            args.output_dir,
            vocab_size=vocab_size,
            shard_tokens=args.shard_tokens,
            max_total_tokens=args.max_total_tokens,
            shard_prefix="stage2",
            stage="stage2",
        )
    else:
        if args.sft_jsonl is not None:
            trajectories = load_jsonl_trajectories(args.sft_jsonl)
        elif args.use_smoltalk2_sft and not args.dry_run:
            trajectories = stream_smoltalk2_sft_trajectories(
                split=args.smoltalk2_split,
                max_examples=args.max_conversations,
                hf_token=args.hf_token,
            )
        else:
            seed_items = build_builtin_stage3_trajectories()
            trajectories = [item["turns"] for item in seed_items] * (8 if args.dry_run else 1)
        summary = pack_stage3_sft_trajectories(
            trajectories,
            tokenizer,
            args.output_dir,
            max_length=args.seq_len,
            vocab_size=vocab_size,
            shard_tokens=args.shard_tokens,
        )

    print(
        f"[qna-data:{summary.stage}] shards={len(summary.manifest_paths)} "
        f"tokens={summary.total_tokens:,} docs={summary.total_documents:,} "
        f"sidecars={summary.has_sidecars} -> {summary.output_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
