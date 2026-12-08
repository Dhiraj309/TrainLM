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
    parser.add_argument("--stage", default=None, choices=("stage1", "stage2", "stage3"))
    parser.add_argument("--tokenizer-dir", default=None, help="Saved Q&A tokenizer directory.")
    parser.add_argument("--output-dir", required=True, help="Directory for output packed shards.")
    parser.add_argument("--seq-len", type=int, default=2048)
    parser.add_argument("--vocab-size", type=int, default=None)
    parser.add_argument("--shard-prefix", default=None)
    parser.add_argument("--shard-tokens", type=int, default=50_000_000)
    parser.add_argument("--max-total-tokens", type=int, default=None)
    parser.add_argument(
        "--max-docs-per-source",
        type=int,
        default=None,
        help="Optional document cap (defaults to 100,000 when --max-total-tokens is unset).",
    )
    parser.add_argument("--max-conversations", type=int, default=50_000)
    parser.add_argument(
        "--corpus-profile",
        default="smollm",
        choices=("smollm", "25b"),
        help="Stage 1 corpus profile: 'smollm' or '25b' (65/15/12/8 finepdfs+finephrase+starcoderdata+finemath).",
    )
    parser.add_argument(
        "--hf-token",
        default=None,
        help="Optional HF token (or HF_TOKEN env) for gated datasets and HF Hub shard uploads.",
    )
    parser.add_argument(
        "--no-starcoder",
        action="store_true",
        help="Omit gated bigcode/starcoderdata from Stage 1 25b or Stage 2 4b mix.",
    )
    parser.add_argument(
        "--stage2-source",
        default="smoltalk2",
        choices=("4b_mix", "smoltalk2", "smoltalk"),
        help="Stage 2 source: '4b_mix' (35/25/20/20 weighted), 'smoltalk2' (Mid), or 'smoltalk'.",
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
        "--enable-quality-filters",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable inline duplicate-line, 5-gram repetition, boilerplate, and code quality filters.",
    )
    parser.add_argument(
        "--decontaminate-eval",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Scrub 13-gram overlaps against --eval-benchmark on Stage 2 and Stage 3.",
    )
    parser.add_argument(
        "--dedup-prompts",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Deduplicate normalized user prompts on Stage 3 SFT.",
    )
    parser.add_argument(
        "--eval-benchmark",
        default=str(REPO_ROOT / "benchmarks" / "qna_eval_100.json"),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--flush-every-shards",
        type=int,
        default=None,
        help="Flush, optionally upload to HF Hub, and prune local shard files every N shards (e.g. 100 = ~5B tokens).",
    )
    parser.add_argument("--start-shard-idx", type=int, default=0)
    parser.add_argument("--hf-upload-repo", default=None)
    parser.add_argument("--hf-path-prefix", default=None)
    parser.add_argument(
        "--compress",
        default="none",
        choices=("none", "zstd"),
        help="Optional shard binary compression before uploading to --hf-upload-repo.",
    )
    parser.add_argument("--cursor-file", default=None)
    parser.add_argument("--no-prune-local", action="store_true")
    parser.add_argument(
        "--pull-shards-repo",
        default=None,
        help="Download shards from an HF dataset repo into --output-dir and decompress any .zst files.",
    )
    parser.add_argument("--pull-path-prefix", default=None)
    parser.add_argument("--keep-compressed", action="store_true")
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
        deduplicate_and_decontaminate_sft,
        format_stage2_conversation,
        load_jsonl_trajectories,
        load_pack_cursor,
        pack_stage1_texts_to_shards,
        pack_stage3_sft_trajectories,
        pull_and_decompress_shards,
        stream_smoltalk2_documents,
        stream_smoltalk2_sft_trajectories,
        stream_stage1_25b_corpus,
        stream_stage1_corpus,
        stream_stage2_4b_corpus,
        stream_stage2_smoltalk_documents,
        upload_and_prune_shard_batch,
    )

    if args.pull_shards_repo is not None:
        pulled = pull_and_decompress_shards(
            args.pull_shards_repo,
            args.output_dir,
            path_prefix=args.pull_path_prefix,
            hf_token=args.hf_token,
            remove_compressed=not args.keep_compressed,
        )
        print(
            f"[qna-data:pull] repo={args.pull_shards_repo} files={pulled['downloaded_files']} "
            f"decompressed={len(pulled['decompressed_files'])} manifests={pulled['manifest_count']} "
            f"-> {pulled['output_dir']}",
            flush=True,
        )
        return 0

    if not args.stage:
        raise ValueError("--stage is required unless --pull-shards-repo is specified.")
    if not args.tokenizer_dir:
        raise ValueError("--tokenizer-dir is required unless --pull-shards-repo is specified.")

    if args.include_climb_mix and not args.allow_noncommercial:
        raise ValueError(
            "nvidia/Nemotron-ClimbMix requires explicit --allow-noncommercial confirmation."
        )

    tokenizer = _load_tokenizer(args.tokenizer_dir)
    vocab_size = int(args.vocab_size if args.vocab_size is not None else len(tokenizer))

    cursor_path = (
        Path(args.cursor_file).expanduser().resolve()
        if args.cursor_file is not None
        else (
            Path(args.output_dir).expanduser().resolve() / "pack_cursor.json"
            if args.flush_every_shards is not None
            else None
        )
    )
    cursor = load_pack_cursor(cursor_path) if cursor_path is not None else {
        "next_shard_index": 0,
        "total_tokens": 0,
        "total_documents": 0,
        "seen_documents": 0,
    }
    start_shard_idx = max(int(args.start_shard_idx), int(cursor["next_shard_index"]))
    skip_docs = int(cursor["seen_documents"])
    prev_tokens = int(cursor["total_tokens"])
    remaining_tokens = (
        max(1, int(args.max_total_tokens) - prev_tokens)
        if args.max_total_tokens is not None
        else None
    )
    seen_tracker = {"seen": skip_docs}

    def _on_seen(count: int) -> None:
        seen_tracker["seen"] = count

    def _on_batch(manifest_paths, next_idx: int, batch_tokens: int, batch_docs: int) -> None:
        upload_and_prune_shard_batch(
            manifest_paths,
            hf_upload_repo=args.hf_upload_repo,
            hf_path_prefix=args.hf_path_prefix,
            hf_token=args.hf_token,
            prune_local=(args.hf_upload_repo is not None and not args.no_prune_local),
            compress=args.compress,
            cursor_path=cursor_path,
            next_shard_index=next_idx,
            total_tokens=prev_tokens + batch_tokens,
            total_documents=int(cursor["total_documents"]) + batch_docs,
            seen_documents=seen_tracker["seen"],
        )

    effective_max_docs = (
        args.max_docs_per_source
        if args.max_docs_per_source is not None
        else (None if args.max_total_tokens is not None else 100_000)
    )

    if args.stage == "stage1":
        if args.dry_run:
            texts = [
                "Transformers use multi-head self-attention and RMSNorm for sequence modeling.",
                "Python counts characters reliably inside isolated subprocess sandboxes.",
                "Packed binary shards preserve EOS document boundaries via uint64 offsets.",
            ] * 16
        elif args.corpus_profile == "25b":
            texts = stream_stage1_25b_corpus(
                max_total_documents=effective_max_docs,
                skip_documents=skip_docs,
                include_starcoder=not args.no_starcoder,
                include_climb_mix=args.include_climb_mix,
                allow_noncommercial=args.allow_noncommercial,
                seed=args.seed,
                hf_token=args.hf_token,
                enable_quality_filters=args.enable_quality_filters,
                on_document_seen=_on_seen,
            )
        else:
            texts = stream_stage1_corpus(
                max_documents_per_source=int(effective_max_docs or 100_000),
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
            shard_prefix=args.shard_prefix or "stage1",
            shard_tokens=args.shard_tokens,
            max_total_tokens=remaining_tokens,
            start_shard_index=start_shard_idx,
            flush_every_shards=args.flush_every_shards,
            on_shard_batch=_on_batch if (args.flush_every_shards or args.hf_upload_repo) else None,
        )
    elif args.stage == "stage2":
        if args.dry_run:
            traces = build_builtin_stage2_traces() * 8
            docs = [format_stage2_conversation(t, include_eos=True) for t in traces]
        elif args.stage2_source == "4b_mix":
            docs = stream_stage2_4b_corpus(
                max_total_documents=effective_max_docs if args.max_docs_per_source is not None else args.max_conversations,
                skip_documents=skip_docs,
                include_starcoder=not args.no_starcoder,
                smoltalk2_split=args.smoltalk2_split,
                seed=args.seed,
                hf_token=args.hf_token,
                enable_quality_filters=args.enable_quality_filters,
                decontaminate_eval=args.decontaminate_eval,
                eval_path=args.eval_benchmark,
                on_document_seen=_on_seen,
            )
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
            max_total_tokens=remaining_tokens,
            shard_prefix=args.shard_prefix or "stage2",
            stage="stage2",
            start_shard_index=start_shard_idx,
            flush_every_shards=args.flush_every_shards,
            on_shard_batch=_on_batch if (args.flush_every_shards or args.hf_upload_repo) else None,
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
        if not args.dry_run:
            trajectories = deduplicate_and_decontaminate_sft(
                trajectories,
                eval_path=args.eval_benchmark,
                decontaminate=args.decontaminate_eval,
                deduplicate_prompts=args.dedup_prompts,
            )
        summary = pack_stage3_sft_trajectories(
            trajectories,
            tokenizer,
            args.output_dir,
            max_length=args.seq_len,
            vocab_size=vocab_size,
            shard_tokens=args.shard_tokens,
        )
        if args.hf_upload_repo and summary.manifest_paths:
            upload_and_prune_shard_batch(
                summary.manifest_paths,
                hf_upload_repo=args.hf_upload_repo,
                hf_path_prefix=args.hf_path_prefix,
                hf_token=args.hf_token,
                prune_local=(not args.no_prune_local),
                compress=args.compress,
                next_shard_index=summary.next_shard_index,
                total_tokens=summary.total_tokens,
                total_documents=summary.total_documents,
            )

    print(
        f"[qna-data:{summary.stage}] shards={len(summary.manifest_paths)} "
        f"tokens={summary.total_tokens:,} docs={summary.total_documents:,} "
        f"next_shard={summary.next_shard_index} sidecars={summary.has_sidecars} -> {summary.output_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
