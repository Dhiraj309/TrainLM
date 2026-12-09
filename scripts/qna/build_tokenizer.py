"""[DEPRECATED / LEGACY: active data prep moved to Dhiraj309/DataClean] Build or extend a compact Q&A BPE tokenizer with reserved single-ID tool tokens (retained for --dry-run smoke tests)."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _builtin_seed_texts() -> list[str]:
    return [
        "Language models learn statistical structure across code, science, and prose.",
        "RMSNorm stabilizes transformer activations across residual blocks.",
        "Python expressions can count characters accurately: strawberry has three r letters.",
        "Web search retrieves concise snippets when questions depend on external facts.",
        "If search snippets do not confirm an answer, abstain honestly rather than guessing.",
        "Grouped-query attention reduces KV cache footprint during long-context decoding.",
    ] * 32


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "[DEPRECATED / LEGACY: active data prep moved to Dhiraj309/DataClean] "
            "Build a 16k (8k-32k configurable) BPE tokenizer with reserved Q&A tool tokens."
        )
    )
    parser.add_argument("--output-dir", required=True, help="Output directory for tokenizer files.")
    parser.add_argument(
        "--arch-preset",
        default=None,
        choices=(
            "trainlm_qna_85m",
            "laughlm_micro_44m",
            "trainlm_small_165m",
            "trainlm_medium_385m",
            "trainlm_big_1b",
        ),
        help="Optional model preset used to choose default vocab_size (16384 vs 32768).",
    )
    parser.add_argument(
        "--vocab-size",
        type=int,
        default=None,
        help="Target BPE vocabulary size (default: preset-derived 16384 or 32768).",
    )
    parser.add_argument("--min-frequency", type=int, default=2)
    parser.add_argument(
        "--base-tokenizer",
        default=None,
        help="Optional Hugging Face tokenizer ID/path to extend instead of training fresh BPE.",
    )
    parser.add_argument(
        "--corpus-file",
        default=None,
        help="Optional UTF-8 text file (one document per line) used to train the tokenizer.",
    )
    parser.add_argument(
        "--dataset-id",
        default="HuggingFaceTB/smollm-corpus",
        help="Hugging Face dataset repo ID when streaming training text.",
    )
    parser.add_argument("--dataset-config", default="fineweb-edu-dedup")
    parser.add_argument("--max-texts", type=int, default=50_000)
    parser.add_argument("--hf-token", default=None, help="Optional HF Hub token (or HF_TOKEN env var).")
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Train on a tiny built-in seed corpus for offline verification.",
    )
    return parser.parse_args(argv)


def _iter_corpus_texts(args: argparse.Namespace) -> Any:
    if args.dry_run:
        return _builtin_seed_texts()
    if args.corpus_file is not None:
        path = Path(args.corpus_file).expanduser().resolve()
        return [line.strip() for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Streaming tokenizer training texts requires 'datasets'. "
            "Pass --corpus-file or --dry-run, or install `trainlm[pretraining]`."
        ) from exc
    ds_kwargs: dict[str, Any] = {"split": "train", "streaming": True}
    if args.hf_token is not None:
        ds_kwargs["token"] = args.hf_token
    if args.dataset_config and str(args.dataset_config).lower() != "none":
        ds = load_dataset(args.dataset_id, args.dataset_config, **ds_kwargs)
    else:
        ds = load_dataset(args.dataset_id, **ds_kwargs)
    texts: list[str] = []
    for row in ds:
        raw = str(row.get("text") or row.get("content") or "").strip()
        if raw:
            texts.append(raw)
            if len(texts) >= int(args.max_texts):
                break
    return texts


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from trainlm.qna.presets import resolve_preset_vocab_size
    from trainlm.qna.tokenizer import (
        build_qna_bpe_tokenizer,
        extend_hf_tokenizer,
        validate_qna_tokenizer,
    )

    vocab_size = (
        int(args.vocab_size)
        if args.vocab_size is not None
        else resolve_preset_vocab_size(args.arch_preset or "trainlm_qna_85m")
    )

    if args.base_tokenizer is not None:
        tok = extend_hf_tokenizer(args.base_tokenizer, output_dir=args.output_dir)
    else:
        texts = _iter_corpus_texts(args)
        tok = build_qna_bpe_tokenizer(
            texts,
            vocab_size=vocab_size,
            min_frequency=args.min_frequency,
            output_dir=args.output_dir,
        )
    token_ids = validate_qna_tokenizer(tok)
    print(
        f"[qna-tokenizer] Saved vocab_size={len(tok)} special_tokens={len(token_ids)} -> {Path(args.output_dir).resolve()}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
