#!/usr/bin/env python3
"""Train an 8K-16K BPE or two-stage SuperBPE tokenizer for TrainLM."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Iterable

from trainlm.qna.tokenizer import (
    build_qna_bpe_tokenizer,
    build_qna_superbpe_tokenizer,
)


def _iter_texts(
    *,
    input_jsonl: Path | None,
    text_file: Path | None,
    hf_dataset: str | None,
    max_docs: int | None,
    seed: int,
) -> list[str]:
    texts: list[str] = []
    if input_jsonl is not None:
        with input_jsonl.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                txt = str(row.get("text") or row.get("content") or "")
                if txt:
                    texts.append(txt)
                    if max_docs is not None and len(texts) >= max_docs:
                        break
    elif text_file is not None:
        with text_file.open("r", encoding="utf-8") as fh:
            for line in fh:
                txt = line.strip()
                if txt:
                    texts.append(txt)
                    if max_docs is not None and len(texts) >= max_docs:
                        break
    elif hf_dataset is not None:
        try:
            from datasets import load_dataset  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "Using --hf-dataset requires `datasets`. Install it or pass --input-jsonl / --text-file."
            ) from exc
        ds = load_dataset(hf_dataset, split="train", streaming=True)
        for row in ds:
            txt = str(row.get("text") or row.get("content") or "")
            if txt:
                texts.append(txt)
                if max_docs is not None and len(texts) >= max_docs:
                    break
    else:
        raise ValueError("Provide one of --input-jsonl, --text-file, or --hf-dataset.")

    if seed != 0 and len(texts) > 1:
        rng = random.Random(seed)
        rng.shuffle(texts)
    return texts


def _eval_compression(tokenizer, eval_lines: Iterable[str]) -> tuple[float, float]:
    total_bytes = 0
    total_tokens = 0
    docs = 0
    for line in eval_lines:
        txt = line.strip()
        if not txt:
            continue
        docs += 1
        total_bytes += len(txt.encode("utf-8"))
        total_tokens += len(tokenizer.encode(txt, add_special_tokens=False))
    bytes_per_tok = (total_bytes / total_tokens) if total_tokens > 0 else 0.0
    toks_per_doc = (total_tokens / docs) if docs > 0 else 0.0
    return bytes_per_tok, toks_per_doc


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train BPE or two-stage SuperBPE tokenizer.")
    p.add_argument("--mode", choices=("bpe", "superbpe"), default="superbpe")
    p.add_argument("--vocab-size", type=int, default=16384)
    p.add_argument("--stage1-ratio", type=float, default=0.8)
    p.add_argument("--min-frequency", type=int, default=2)
    p.add_argument("--input-jsonl", type=Path, default=None)
    p.add_argument("--text-file", type=Path, default=None)
    p.add_argument("--hf-dataset", type=str, default=None)
    p.add_argument("--max-docs", type=int, default=None)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-text-file", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    texts = _iter_texts(
        input_jsonl=args.input_jsonl,
        text_file=args.text_file,
        hf_dataset=args.hf_dataset,
        max_docs=args.max_docs,
        seed=args.seed,
    )
    if args.mode == "superbpe":
        tok = build_qna_superbpe_tokenizer(
            texts,
            vocab_size=args.vocab_size,
            stage1_ratio=args.stage1_ratio,
            min_frequency=args.min_frequency,
            output_dir=args.output_dir,
        )
    else:
        tok = build_qna_bpe_tokenizer(
            texts,
            vocab_size=args.vocab_size,
            min_frequency=args.min_frequency,
            output_dir=args.output_dir,
        )

    print(
        f"[train_superbpe] mode={args.mode} vocab_size={len(tok)} "
        f"uint16_compatible={len(tok) <= 65535} -> {args.output_dir}"
    )

    if args.eval_text_file is not None and args.eval_text_file.is_file():
        lines = args.eval_text_file.read_text(encoding="utf-8").splitlines()
        bpt, tpd = _eval_compression(tok, lines)
        print(f"[train_superbpe:eval] bytes/token={bpt:.4f} tokens/doc={tpd:.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
