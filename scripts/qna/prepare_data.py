"""[DEPRECATED / LEGACY: active data prep moved to Dhiraj309/DataClean; use scripts/qna/pull_assets.py for pulling shards] Prepare Stage 1-3 packed binary shards (with TokenSidecar loss_mask for Stage 3)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "[DEPRECATED / LEGACY: active data prep moved to Dhiraj309/DataClean; "
            "use scripts/qna/pull_assets.py to pull pre-packed shards] "
            "Pack Stage 1-3 shards or export decontaminated Stage 4 preference / GRPO datasets."
        )
    )
    parser.add_argument(
        "--stage",
        default=None,
        choices=("stage1", "stage2", "stage3", "stage4", "grpo"),
    )
    parser.add_argument("--tokenizer-dir", default=None, help="Saved Q&A tokenizer directory.")
    parser.add_argument("--output-dir", required=True, help="Directory for output packed shards or JSONL.")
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
        "--tool-mix-ratio",
        type=float,
        default=0.15,
        help="Target Stage 3 interleaving ratio for 4-behavior tool/abstention trajectories.",
    )
    parser.add_argument(
        "--max-grpo-prompts",
        type=int,
        default=80,
        help="Number of verifiable disjoint prompts to emit for --stage grpo.",
    )
    parser.add_argument(
        "--grpo-out",
        default=None,
        help="Optional output JSONL path for --stage grpo (defaults to <output-dir>/grpo_prompts.jsonl).",
    )
    parser.add_argument(
        "--preference-out",
        default=None,
        help="Optional output JSONL path for --stage stage4 (defaults to <output-dir>/stage4_preferences.jsonl).",
    )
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
        "--stage2-math-source",
        default="finemath4",
        choices=("finemath4", "swallow_math_v2"),
        help="Stage 2 math source for --stage2-source 4b_mix: 'finemath4' or 'swallow_math_v2' (tokyotech-llm/swallow-math-v2).",
    )
    parser.add_argument(
        "--stage2-code-source",
        default="starcoderdata",
        choices=("starcoderdata", "swallow_code_v2"),
        help="Stage 2 code source for --stage2-source 4b_mix: 'starcoderdata' or 'swallow_code_v2' (tokyotech-llm/swallow-code-v2).",
    )
    parser.add_argument(
        "--stage2-long-doc-blend",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Blend clean 2K-4K FinePDFs-Edu long documents into Stage 2 alongside capped SmolTalk2 Mid.",
    )
    parser.add_argument(
        "--smoltalk2-split",
        default=None,
        help="Optional explicit split name under HuggingFaceTB/smoltalk2.",
    )
    parser.add_argument(
        "--smoltalk2-max-chars",
        type=int,
        default=14_000,
        help="Maximum character count for Stage 2 SmolTalk2 Mid documents (prevents chopped 14K-token <think> dumps).",
    )
    parser.add_argument(
        "--smoltalk2-max-tokens",
        type=int,
        default=3_800,
        help="Maximum token count for Stage 2 SmolTalk2 Mid documents inside a 4K window.",
    )
    parser.add_argument(
        "--emit-cu-seqlens",
        action="store_true",
        default=False,
        help="Emit int32 cu_seq_q / cu_seq_k offset arrays (*.cu_seq_q.i32) alongside packed binary shards.",
    )
    parser.add_argument(
        "--smoltalk2-include-think",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt-in: allow <think> reasoning dumps / _think splits in SmolTalk2 Stage 2/3.",
    )
    parser.add_argument(
        "--smoltalk2-include-multilingual",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Opt-in: allow non-English / multilingual splits in SmolTalk2 Stage 2/3.",
    )
    parser.add_argument(
        "--use-smoltalk2-sft",
        action="store_true",
        help="Include English _no_think HuggingFaceTB/smoltalk2 'SFT' trajectories alongside Stage 3 seed trajectories.",
    )
    parser.add_argument(
        "--allow-sft-truncation",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="If set, truncate Stage 3 SFT trajectories longer than --seq-len instead of skipping them cleanly.",
    )
    parser.add_argument(
        "--stage1-custom-dataset",
        default=None,
        help="Optional DataClean pre-cleaned HF repo (optional repo::config), local JSONL/Parquet, or directory for Stage 1.",
    )
    parser.add_argument(
        "--stage2-custom-dataset",
        default=None,
        help="Optional DataClean pre-cleaned HF repo (optional repo::config), local JSONL/Parquet, or directory for Stage 2.",
    )
    parser.add_argument(
        "--stage3-custom-dataset",
        default=None,
        help="Optional DataClean pre-cleaned HF repo (optional repo::config), local JSONL/Parquet, or directory for Stage 3.",
    )
    parser.add_argument(
        "--stage4-preference-jsonl",
        "--stage4-custom-dataset",
        dest="stage4_custom_dataset",
        default=None,
        help="Optional DataClean pre-cleaned preference JSONL/Parquet or HF dataset repo for Stage 4.",
    )
    parser.add_argument("--custom-config", default=None, help="Optional dataset config for --stage*-custom-dataset.")
    parser.add_argument("--custom-split", default="train", help="Dataset split for --stage*-custom-dataset.")
    parser.add_argument("--custom-text-col", default=None, help="Preferred text column for --stage1/2-custom-dataset.")
    parser.add_argument(
        "--enable-quality-filters",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Enable inline duplicate-line, 5-gram repetition, boilerplate, code quality, and Python syntax filters.",
    )
    parser.add_argument(
        "--decontaminate-eval",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Scrub 13-gram overlaps against --eval-benchmark on Stage 2, Stage 3, Stage 4, and GRPO.",
    )
    parser.add_argument(
        "--dedup-prompts",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Deduplicate normalized user prompts on Stage 3 SFT and Stage 4 preferences.",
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
        help="Pack/export small built-in seed data locally without downloading Hugging Face datasets.",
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
    import json
    import os
    from trainlm.qna.data_prep import (
        build_builtin_stage2_traces,
        build_builtin_stage3_trajectories,
        build_grounded_tool_preference_pairs,
        deduplicate_and_decontaminate_preferences,
        deduplicate_and_decontaminate_sft,
        export_grpo_prompts_jsonl,
        format_stage2_conversation,
        iter_custom_sft_trajectories,
        iter_custom_text_dataset,
        load_custom_preference_pairs,
        load_jsonl_trajectories,
        load_pack_cursor,
        pack_stage1_texts_to_shards,
        pack_stage3_sft_trajectories,
        pull_and_decompress_shards,
        save_pack_cursor,
        stream_smoltalk2_documents,
        stream_smoltalk2_preferences,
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

    if args.stage == "grpo":
        target_path = (
            Path(args.grpo_out).expanduser().resolve()
            if args.grpo_out is not None
            else Path(args.output_dir).expanduser().resolve() / "grpo_prompts.jsonl"
        )
        written = export_grpo_prompts_jsonl(
            target_path,
            max_prompts=4 if args.dry_run else int(args.max_grpo_prompts),
            eval_path=args.eval_benchmark if args.decontaminate_eval else None,
            seed=args.seed,
        )
        line_count = sum(1 for _ in written.open("r", encoding="utf-8"))
        print(f"[qna-data:grpo] prompts={line_count} -> {written}", flush=True)
        return 0

    if args.stage == "stage4":
        target_path = (
            Path(args.preference_out).expanduser().resolve()
            if args.preference_out is not None
            else Path(args.output_dir).expanduser().resolve() / "stage4_preferences.jsonl"
        )
        target_path.parent.mkdir(parents=True, exist_ok=True)
        pairs = build_grounded_tool_preference_pairs(
            target_count=6 if args.dry_run else 40,
            eval_path=args.eval_benchmark,
            decontaminate=args.decontaminate_eval,
            seed=args.seed,
        )
        if not args.dry_run:
            if args.stage4_custom_dataset is not None:
                pairs = pairs + load_custom_preference_pairs(
                    args.stage4_custom_dataset,
                    config_name=args.custom_config,
                    split=args.custom_split,
                    max_examples=args.max_conversations,
                    hf_token=args.hf_token,
                )
            else:
                pairs = pairs + list(
                    stream_smoltalk2_preferences(
                        split=args.smoltalk2_split,
                        max_examples=args.max_conversations,
                        hf_token=args.hf_token,
                    )
                )
            pairs = deduplicate_and_decontaminate_preferences(
                pairs,
                eval_path=args.eval_benchmark,
                decontaminate=args.decontaminate_eval,
                deduplicate_prompts=args.dedup_prompts,
            )
        tmp = target_path.with_name(f".{target_path.name}.tmp.{os.getpid()}")
        with tmp.open("w", encoding="utf-8") as handle:
            for item in pairs:
                handle.write(json.dumps(item) + "\n")
        os.replace(tmp, target_path)
        print(f"[qna-data:stage4] pairs={len(pairs)} -> {target_path}", flush=True)
        return 0

    if not args.tokenizer_dir:
        raise ValueError("--tokenizer-dir is required unless --pull-shards-repo, --stage grpo, or --stage stage4 is specified.")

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
    cursor = (
        load_pack_cursor(cursor_path)
        if cursor_path is not None
        else {
            "next_shard_index": 0,
            "total_tokens": 0,
            "total_documents": 0,
            "seen_documents": 0,
            "raw_documents_consumed": 0,
        }
    )
    start_shard_idx = max(int(args.start_shard_idx), int(cursor["next_shard_index"]))
    skip_docs = int(cursor["seen_documents"])
    raw_skip = int(cursor.get("raw_documents_consumed", 0))
    prev_tokens = int(cursor["total_tokens"])
    if args.max_total_tokens is not None and prev_tokens >= int(args.max_total_tokens):
        print(
            f"[qna-data:{args.stage}] target tokens already met ({prev_tokens:,} >= {int(args.max_total_tokens):,}); nothing to pack.",
            flush=True,
        )
        return 0
    remaining_tokens = (
        int(args.max_total_tokens) - prev_tokens
        if args.max_total_tokens is not None
        else None
    )
    progress = {
        "latest_seen": skip_docs,
        "latest_raw": raw_skip,
        "committed_seen": skip_docs,
        "committed_raw": raw_skip,
    }

    def _on_seen(count: int) -> None:
        progress["latest_seen"] = (
            skip_docs + int(count) if raw_skip > 0 else int(count)
        )

    def _on_raw(count: int) -> None:
        progress["latest_raw"] = int(count)

    def _track_committed_progress(stream_iter):
        it = iter(stream_iter)
        while True:
            progress["committed_seen"] = progress["latest_seen"]
            progress["committed_raw"] = progress["latest_raw"]
            try:
                item = next(it)
            except StopIteration:
                progress["committed_seen"] = progress["latest_seen"]
                progress["committed_raw"] = progress["latest_raw"]
                return
            yield item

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
            seen_documents=progress["committed_seen"],
            raw_documents_consumed=progress["committed_raw"],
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
        elif args.stage1_custom_dataset is not None:
            text_cols = (
                (args.custom_text_col, "text", "content", "code", "phrase")
                if args.custom_text_col
                else ("text", "content", "code", "phrase")
            )
            texts = _track_committed_progress(
                iter_custom_text_dataset(
                    args.stage1_custom_dataset,
                    config_name=args.custom_config,
                    split=args.custom_split,
                    text_columns=text_cols,
                    max_examples=effective_max_docs,
                    skip_documents=0 if raw_skip > 0 else skip_docs,
                    raw_skip_documents=raw_skip,
                    enable_quality_filters=args.enable_quality_filters,
                    hf_token=args.hf_token,
                    on_document_seen=_on_seen,
                    on_raw_document_consumed=_on_raw,
                )
            )
        elif args.corpus_profile == "25b":
            texts = _track_committed_progress(
                stream_stage1_25b_corpus(
                    max_total_documents=effective_max_docs,
                    skip_documents=0 if raw_skip > 0 else skip_docs,
                    raw_skip_documents=raw_skip,
                    include_starcoder=not args.no_starcoder,
                    include_climb_mix=args.include_climb_mix,
                    allow_noncommercial=args.allow_noncommercial,
                    seed=args.seed,
                    hf_token=args.hf_token,
                    enable_quality_filters=args.enable_quality_filters,
                    on_document_seen=_on_seen,
                    on_raw_document_consumed=_on_raw,
                )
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
        if cursor_path is not None and not (args.flush_every_shards or args.hf_upload_repo):
            save_pack_cursor(
                cursor_path,
                {
                    "next_shard_index": summary.next_shard_index,
                    "total_tokens": prev_tokens + summary.total_tokens,
                    "total_documents": int(cursor["total_documents"]) + summary.total_documents,
                    "seen_documents": progress["committed_seen"],
                    "raw_documents_consumed": progress["committed_raw"],
                },
            )
    elif args.stage == "stage2":
        if args.dry_run:
            traces = build_builtin_stage2_traces() * 8
            docs = [format_stage2_conversation(t, include_eos=True) for t in traces]
        elif args.stage2_custom_dataset is not None:
            text_cols = (
                (args.custom_text_col, "text", "content", "code", "phrase")
                if args.custom_text_col
                else ("text", "content", "code", "phrase")
            )
            docs = _track_committed_progress(
                iter_custom_text_dataset(
                    args.stage2_custom_dataset,
                    config_name=args.custom_config,
                    split=args.custom_split,
                    text_columns=text_cols,
                    max_examples=(
                        effective_max_docs if args.max_docs_per_source is not None else args.max_conversations
                    ),
                    skip_documents=0 if raw_skip > 0 else skip_docs,
                    raw_skip_documents=raw_skip,
                    enable_quality_filters=args.enable_quality_filters,
                    decontaminate_eval=args.decontaminate_eval,
                    eval_path=args.eval_benchmark,
                    max_chars=args.smoltalk2_max_chars,
                    exclude_think=(not args.smoltalk2_include_think),
                    hf_token=args.hf_token,
                    on_document_seen=_on_seen,
                    on_raw_document_consumed=_on_raw,
                )
            )
        elif args.stage2_source == "4b_mix":
            docs = _track_committed_progress(
                stream_stage2_4b_corpus(
                    max_total_documents=(
                        effective_max_docs if args.max_docs_per_source is not None else args.max_conversations
                    ),
                    skip_documents=0 if raw_skip > 0 else skip_docs,
                    raw_skip_documents=raw_skip,
                    include_starcoder=not args.no_starcoder,
                    math_source=args.stage2_math_source,
                    code_source=args.stage2_code_source,
                    include_long_english_docs=args.stage2_long_doc_blend,
                    smoltalk2_split=args.smoltalk2_split,
                    smoltalk2_max_chars=args.smoltalk2_max_chars,
                    smoltalk2_max_tokens=args.smoltalk2_max_tokens,
                    include_think=args.smoltalk2_include_think,
                    tokenizer=tokenizer,
                    seed=args.seed,
                    hf_token=args.hf_token,
                    enable_quality_filters=args.enable_quality_filters,
                    decontaminate_eval=args.decontaminate_eval,
                    eval_path=args.eval_benchmark,
                    on_document_seen=_on_seen,
                    on_raw_document_consumed=_on_raw,
                )
            )
        elif args.stage2_source == "smoltalk2":
            docs = stream_smoltalk2_documents(
                split_group="Mid",
                split=args.smoltalk2_split,
                max_examples=args.max_conversations,
                max_chars=args.smoltalk2_max_chars,
                max_tokens=args.smoltalk2_max_tokens,
                tokenizer=tokenizer,
                include_think=args.smoltalk2_include_think,
                include_multilingual=args.smoltalk2_include_multilingual,
                blend_long_english_docs=args.stage2_long_doc_blend,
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
        if cursor_path is not None and not (args.flush_every_shards or args.hf_upload_repo):
            save_pack_cursor(
                cursor_path,
                {
                    "next_shard_index": summary.next_shard_index,
                    "total_tokens": prev_tokens + summary.total_tokens,
                    "total_documents": int(cursor["total_documents"]) + summary.total_documents,
                    "seen_documents": progress["committed_seen"],
                    "raw_documents_consumed": progress["committed_raw"],
                },
            )
    else:
        if args.sft_jsonl is not None:
            trajectories = load_jsonl_trajectories(args.sft_jsonl)
        elif args.stage3_custom_dataset is not None and not args.dry_run:
            trajectories = iter_custom_sft_trajectories(
                args.stage3_custom_dataset,
                config_name=args.custom_config,
                split=args.custom_split,
                max_examples=args.max_conversations,
                tokenizer=tokenizer,
                max_length=args.seq_len,
                exclude_think=(not args.smoltalk2_include_think),
                include_think=args.smoltalk2_include_think,
                hf_token=args.hf_token,
            )
        elif args.use_smoltalk2_sft and not args.dry_run:
            trajectories = stream_smoltalk2_sft_trajectories(
                split=args.smoltalk2_split,
                max_examples=args.max_conversations,
                tool_mix_ratio=args.tool_mix_ratio,
                eval_path=args.eval_benchmark,
                tokenizer=tokenizer,
                max_length=args.seq_len,
                include_think=args.smoltalk2_include_think,
                include_multilingual=args.smoltalk2_include_multilingual,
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
            skip_if_exceeds_max_length=(not args.allow_sft_truncation),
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

    if args.emit_cu_seqlens:
        emit_cu_seqlens_sidecars(summary.output_dir)

    print(
        f"[qna-data:{summary.stage}] shards={len(summary.manifest_paths)} "
        f"tokens={summary.total_tokens:,} docs={summary.total_documents:,} "
        f"next_shard={summary.next_shard_index} sidecars={summary.has_sidecars} -> {summary.output_dir}",
        flush=True,
    )
    return 0


def emit_cu_seqlens_sidecars(shard_dir: str | Path) -> list[Path]:
    """Write ``int32`` ``cu_seq_q`` / ``cu_seq_k`` offset arrays from each shard's ``*.documents.u64``."""
    from array import array

    root = Path(shard_dir).expanduser().resolve()
    emitted: list[Path] = []
    for doc_file in sorted(root.glob("*.documents.u64")):
        u64_arr = array("Q")
        u64_arr.frombytes(doc_file.read_bytes())
        i32_arr = array("i", (int(x) for x in u64_arr))
        stem = doc_file.name[: -len(".documents.u64")]
        out_q = root / f"{stem}.cu_seq_q.i32"
        out_k = root / f"{stem}.cu_seq_k.i32"
        raw = i32_arr.tobytes()
        out_q.write_bytes(raw)
        out_k.write_bytes(raw)
        emitted.append(out_q)
    return emitted


if __name__ == "__main__":
    raise SystemExit(main())
