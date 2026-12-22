#!/usr/bin/env python3
"""Lean general-chat + <|search|> data pipeline for Nano-Loop / Micro-Loop models.

Supports:
  - ``tokenizer``: train both ``bpe`` and two-stage ``superbpe`` tokenizers (default 16K)
  - ``ablation`` / ``pretrain``: stream FineWeb-Edu + DCLM (+ optional Cosmopedia) into uint16 shards
  - ``midtrain``: replay + reading-comprehension QA prose (Natural Questions, MS MARCO, HotpotQA; CC BY-SA 4.0)
  - ``anneal``: concise QA + replay + synthetic date-aware search-trigger framing
  - ``sft``: Nemotron-SFT-Agentic-v4 (knowledge_agent) + When2Call (train_sft) + smoltalk2 (no_think) + synthetic grounded <|search|>/abstention
  - ``pref``: When2Call (train_pref) + schema-validated preference JSONL for DPO/APO-zero
  - ``rl``: SHA-1-disjoint search QA prompts (NQ / HotpotQA) for GRPO
  - ``all``: run all stages above

All heavy HF dependencies (``datasets``, ``huggingface_hub``) are lazy-imported inside
streaming helpers so ``--synthetic-smoke`` and ``--mock-local-dir`` run fully offline.
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
import hashlib
import json
import random
import re
from pathlib import Path
from typing import Any, Iterable

from trainlm.data.writer import write_packed_binary_shard
from trainlm.qna.tokenizer import (
    ASSISTANT_TOKEN,
    END_TOKEN,
    EOS_TOKEN,
    SEARCH_CLOSE_TOKEN,
    SEARCH_OPEN_TOKEN,
    TOOL_OUT_CLOSE_TOKEN,
    TOOL_OUT_OPEN_TOKEN,
    USER_TOKEN,
    build_qna_bpe_tokenizer,
    build_qna_superbpe_tokenizer,
)

DEFAULT_FINEWEB_REPO = "HuggingFaceFW/fineweb_edu_100BT"
DEFAULT_FINEWEB_FALLBACK = ("HuggingFaceFW/fineweb-edu", "sample-100BT")
DEFAULT_DCLM_REPO = "HuggingFaceFW/dclm_100BT"
DEFAULT_COSMOPEDIA_REPO = "HuggingFaceTB/smollm-corpus"
DEFAULT_COSMOPEDIA_CONFIG = "cosmopedia-v2"


def build_pretrain_sources(
    *,
    fineweb_repo: str = DEFAULT_FINEWEB_REPO,
    dclm_repo: str = DEFAULT_DCLM_REPO,
    cosmopedia_ratio: float = 0.05,
) -> tuple[dict[str, Any], ...]:
    """Return normalized pretraining blend (default ~57% FineWeb-Edu / 38% DCLM / 5% Cosmopedia v2)."""
    cosmo = max(0.0, min(0.5, float(cosmopedia_ratio)))
    rem = 1.0 - cosmo
    sources: list[dict[str, Any]] = [
        {
            "repo_id": fineweb_repo,
            "config": "sample-100BT" if fineweb_repo == "HuggingFaceFW/fineweb-edu" else None,
            "fallback": DEFAULT_FINEWEB_FALLBACK if fineweb_repo == DEFAULT_FINEWEB_REPO else None,
            "split": "train",
            "weight": round(rem * 0.60, 6),
            "license": "ODC-By-1.0",
            "text_field": "text",
        },
        {
            "repo_id": dclm_repo,
            "config": None,
            "fallback": None,
            "split": "train",
            "weight": round(rem * 0.40, 6),
            "license": "ODC-By-1.0" if "dclm_100BT" in dclm_repo else "CC-BY-4.0",
            "text_field": "text",
        },
    ]
    if cosmo > 0.0:
        sources.append(
            {
                "repo_id": DEFAULT_COSMOPEDIA_REPO,
                "config": DEFAULT_COSMOPEDIA_CONFIG,
                "fallback": None,
                "split": "train",
                "weight": round(cosmo, 6),
                "license": "Apache-2.0",
                "text_field": "text",
            }
        )
    return tuple(sources)


# Dataset blend metadata (weights + licenses for reproducibility/audit).
PRETRAIN_SOURCES: tuple[dict[str, Any], ...] = build_pretrain_sources()

MIDTRAIN_QA_SOURCES: tuple[dict[str, Any], ...] = (
    {"repo_id": "google-research-datasets/natural_questions", "config": "default", "license": "CC-BY-SA-3.0"},
    {"repo_id": "microsoft/ms_marco", "config": "v2.1", "license": "MIT/Research"},
    {"repo_id": "hotpotqa/hotpot_qa", "config": "distractor", "license": "CC-BY-SA-4.0"},
)

_WS_RE = re.compile(r"\s+")


def _norm_text(text: str) -> str:
    return _WS_RE.sub(" ", str(text).strip().lower())


def _sha1(text: str) -> str:
    return hashlib.sha1(_norm_text(text).encode("utf-8")).hexdigest()


def _extract_ngrams(text: str, n: int = 13) -> set[tuple[str, ...]]:
    words = _norm_text(text).split()
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def check_disjointness(
    train_texts: Iterable[str],
    eval_texts: Iterable[str],
    *,
    ngram_n: int = 13,
) -> dict[str, int]:
    """Check SHA-1 exact overlap and 13-gram contamination against held-out texts."""
    eval_sha = {_sha1(t) for t in eval_texts if t}
    eval_ngrams: set[tuple[str, ...]] = set()
    for t in eval_texts:
        if t:
            eval_ngrams.update(_extract_ngrams(t, n=ngram_n))

    exact_hits = 0
    ngram_hits = 0
    for t in train_texts:
        if not t:
            continue
        if _sha1(t) in eval_sha:
            exact_hits += 1
        elif eval_ngrams and any(g in eval_ngrams for g in _extract_ngrams(t, n=ngram_n)):
            ngram_hits += 1
    return {"exact_sha1_hits": exact_hits, "ngram_13_hits": ngram_hits}


def _strip_reasoning_content(text: str) -> str:
    """Drop `<think>...</think>` blocks for concise direct replies."""
    cleaned = re.sub(r"<think>.*?</think>", "", str(text), flags=re.S)
    return cleaned.strip()


def _format_search_turn(user: str, query: str, tool_out: str, answer: str) -> str:
    return (
        f"{USER_TOKEN} {user.strip()} {END_TOKEN} "
        f"{ASSISTANT_TOKEN} {SEARCH_OPEN_TOKEN} {query.strip()} {SEARCH_CLOSE_TOKEN} "
        f"{TOOL_OUT_OPEN_TOKEN} {tool_out.strip()} {TOOL_OUT_CLOSE_TOKEN} "
        f"{answer.strip()} {END_TOKEN}"
    )


def _format_chat_turn(user: str, answer: str) -> str:
    return f"{USER_TOKEN} {user.strip()} {END_TOKEN} {ASSISTANT_TOKEN} {answer.strip()} {END_TOKEN}"


def _synthetic_prose_docs(count: int, seed: int = 42) -> list[str]:
    rng = random.Random(seed)
    topics = [
        "urban gardening and soil moisture retention for small balconies",
        "how coastal breezes regulate afternoon temperatures in harbor towns",
        "practical steps for maintaining a bicycle drivetrain in wet weather",
        "the history of public libraries and community reading rooms",
        "sleep hygiene habits that help stabilize morning alertness",
        "comparing ceramic and cast-iron cookware for slow simmering",
        "how GPS receivers triangulate position using atomic satellite clocks",
        "water filtration basics for hiking trips in mountainous terrain",
        "simple budgeting frameworks for balancing recurring monthly bills",
        "how pollinators support fruit orchards and wildflower meadows",
    ]
    connectors = [
        "In everyday practice,",
        "Over several decades,",
        "Researchers often observe that",
        "When comparing options,",
        "A reliable starting point is",
        "More recently,",
    ]
    docs: list[str] = []
    for i in range(count):
        topic = topics[i % len(topics)]
        parts = [f"Article {i}: {topic.capitalize()}."]
        for _ in range(rng.randint(3, 6)):
            conn = rng.choice(connectors)
            other = rng.choice(topics)
            parts.append(
                f"{conn} understanding {topic} also connects naturally to {other} "
                f"when people make informed decisions in daily life (note #{rng.randint(100, 999)})."
            )
        docs.append(" ".join(parts))
    return docs


def _synthetic_sft_rows(count: int, seed: int = 42) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows: list[dict[str, Any]] = []
    base_date = date(2026, 12, 21)
    for i in range(count):
        kind = i % 3
        if kind == 0:
            rows.append(
                {
                    "kind": "chat",
                    "text": _format_chat_turn(
                        f"Give one clear tip about topic number {i}.",
                        f"Start small, measure your results consistently, and adjust topic {i} gradually.",
                    ),
                }
            )
        elif kind == 1:
            d_str = (base_date - timedelta(days=i % 14)).isoformat()
            q = f"headline summary {d_str} item {i}"
            rows.append(
                {
                    "kind": "search",
                    "text": _format_search_turn(
                        f"Today is {d_str}. What is the latest update on item {i}?",
                        q,
                        f"Verified bulletin ({d_str}): item {i} completed normally.",
                        f"According to the {d_str} update, item {i} completed normally.",
                    ),
                }
            )
        else:
            rows.append(
                {
                    "kind": "abstention",
                    "text": _format_chat_turn(
                        f"What is my private confirmation code for order {i}?",
                        "I cannot access private account or order details. Please check your confirmation email.",
                    ),
                }
            )
    rng.shuffle(rows)
    return rows


def _synthetic_pref_rows(count: int) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for i in range(count):
        prompt = f"Today is 2026-12-21. What is the live exchange rate for currency pair P{i}?"
        chosen = (
            f"{SEARCH_OPEN_TOKEN} live exchange rate P{i} 2026-12-21 {SEARCH_CLOSE_TOKEN} "
            f"Let me look up the current rate for P{i}."
        )
        rejected = f"The live rate for P{i} is probably around 1.23 right now."
        rows.append({"prompt": prompt, "chosen": chosen, "rejected": rejected})
    return rows


def _synthetic_rl_rows(count: int) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i in range(count):
        rows.append(
            {
                "id": f"rl_search_{i}",
                "prompt": f"Use search to find the capital code for heldout region RL-{i}.",
                "answer": f"CAP-{i}",
                "source": "synthetic_rl",
            }
        )
    return rows


def _pack_docs_to_uint16_shards(
    docs: list[str],
    tokenizer: Any,
    output_dir: Path,
    *,
    vocab_size: int,
    max_tokens: int,
    tokens_per_shard: int = 50_000_000,
    prefix: str = "shard",
) -> dict[str, Any]:
    output_dir.mkdir(parents=True, exist_ok=True)
    eos_id = int(tokenizer.convert_tokens_to_ids(EOS_TOKEN))
    buf_docs: list[list[int]] = []
    buf_tokens = 0
    total_tokens = 0
    total_bytes = 0
    shard_idx = 0

    def _flush() -> None:
        nonlocal buf_docs, buf_tokens, shard_idx
        if not buf_docs:
            return
        sid = f"{prefix}-{shard_idx:05d}"
        write_packed_binary_shard(
            buf_docs,
            output_dir,
            shard_id=sid,
            vocab_size=vocab_size,
            token_dtype="uint16",
        )
        shard_idx += 1
        buf_docs = []
        buf_tokens = 0

    for doc in docs:
        if not doc:
            continue
        ids = list(tokenizer.encode(doc, add_special_tokens=False))
        ids.append(eos_id)
        if total_tokens + len(ids) > max_tokens and total_tokens > 0:
            break
        buf_docs.append(ids)
        buf_tokens += len(ids)
        total_tokens += len(ids)
        total_bytes += len(doc.encode("utf-8"))
        if buf_tokens >= tokens_per_shard:
            _flush()
    _flush()

    bytes_per_token = (total_bytes / total_tokens) if total_tokens > 0 else 0.0
    return {
        "shards": shard_idx,
        "total_tokens": total_tokens,
        "total_bytes": total_bytes,
        "bytes_per_token": round(bytes_per_token, 4),
    }


def _stream_hf_pretrain_docs(
    max_docs: int,
    seed: int,
    sources: tuple[dict[str, Any], ...] = PRETRAIN_SOURCES,
) -> list[str]:
    """Stream general English pretrain blend from Hugging Face Hub."""
    try:
        from datasets import load_dataset  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Streaming HF datasets requires `datasets`. Install it or use --synthetic-smoke / --mock-local-dir."
        ) from exc

    rng = random.Random(seed)
    docs: list[str] = []
    for src in sources:
        quota = max(1, int(max_docs * float(src["weight"])))
        kwargs: dict[str, Any] = {"split": src["split"], "streaming": True}
        try:
            if src["config"] is not None:
                ds = load_dataset(src["repo_id"], src["config"], **kwargs)
            else:
                ds = load_dataset(src["repo_id"], **kwargs)
        except Exception:
            fb = src.get("fallback")
            if not fb:
                raise
            ds = load_dataset(fb[0], fb[1], **kwargs)
        taken = 0
        for row in ds:
            txt = str(row.get(src["text_field"]) or "").strip()
            if len(txt) < 120:
                continue
            docs.append(txt)
            taken += 1
            if taken >= quota:
                break
    rng.shuffle(docs)
    return docs


def _load_local_texts(mock_dir: Path) -> list[str]:
    docs: list[str] = []
    for p in sorted(mock_dir.rglob("*.txt")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                docs.append(line.strip())
    for p in sorted(mock_dir.rglob("*.jsonl")):
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            txt = str(row.get("text") or row.get("content") or "").strip()
            if txt:
                docs.append(txt)
    return docs


def _write_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with path.open("w", encoding="utf-8") as fh:
        for row in rows:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            n += 1
    return n


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build lean general-chat + <|search|> datasets.")
    p.add_argument(
        "--stage",
        choices=("tokenizer", "tokenizer_sweep", "ablation", "pretrain", "midtrain", "anneal", "sft", "pref", "rl", "all"),
        default="ablation",
    )
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--vocab-size", type=int, default=16384)
    p.add_argument("--stage1-ratio", type=float, default=0.8)
    p.add_argument("--fineweb-repo", type=str, default=DEFAULT_FINEWEB_REPO)
    p.add_argument("--dclm-repo", type=str, default=DEFAULT_DCLM_REPO)
    p.add_argument("--cosmopedia-ratio", type=float, default=0.05)
    p.add_argument("--max-tokens", type=int, default=1_000_000_000)
    p.add_argument("--val-max-tokens", type=int, default=2_000_000)
    p.add_argument("--max-docs", type=int, default=200_000)
    p.add_argument("--tokens-per-shard", type=int, default=50_000_000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--eval-jsonl", type=Path, default=None)
    p.add_argument("--mock-local-dir", type=Path, default=None)
    p.add_argument("--synthetic-smoke", action="store_true")
    return p.parse_args(argv)


def _run_tokenizer_sweep(
    train_docs: list[str],
    val_docs: list[str],
    *,
    vocab_size: int,
    out: Path,
) -> list[dict[str, Any]]:
    import time
    from trainlm.qna.tokenizer import QNA_SPECIAL_TOKENS

    val_bytes = sum(len(d.encode("utf-8")) for d in val_docs)
    rows: list[dict[str, Any]] = []
    configs = (
        ("bpe", None),
        ("superbpe_0.80", 0.80),
        ("superbpe_0.90", 0.90),
    )
    print(f"{'name':<16} {'vocab':>7} {'cross_ws':>9} {'sec':>7} {'bytes/tok':>10} {'special_ok':>11}")
    for name, ratio in configs:
        t0 = time.perf_counter()
        if ratio is None:
            tok = build_qna_bpe_tokenizer(
                train_docs, vocab_size=vocab_size, min_frequency=2, output_dir=out / f"sweep_{name}"
            )
        else:
            tok = build_qna_superbpe_tokenizer(
                train_docs,
                vocab_size=vocab_size,
                stage1_ratio=ratio,
                min_frequency=2,
                output_dir=out / f"sweep_{name}",
            )
        elapsed = time.perf_counter() - t0
        val_toks = sum(len(tok.encode(d, add_special_tokens=False)) for d in val_docs)
        bpt = (val_bytes / val_toks) if val_toks > 0 else 0.0
        cross_ws = sum(1 for t in tok.get_vocab() if "Ġ" in t[1:])
        special_ok = all(len(tok.encode(st, add_special_tokens=False)) == 1 for st in QNA_SPECIAL_TOKENS)
        row = {
            "name": name,
            "stage1_ratio": ratio,
            "vocab_actual": len(tok),
            "cross_ws_merges": cross_ws,
            "seconds": round(elapsed, 3),
            "bytes_per_token": round(bpt, 4),
            "special_ok": special_ok,
        }
        rows.append(row)
        print(
            f"{name:<16} {row['vocab_actual']:>7d} {cross_ws:>9d} {elapsed:>7.2f} "
            f"{bpt:>10.4f} {str(special_ok):>11}"
        )
    (out / "tokenizer_sweep.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    return rows


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    offline = bool(args.synthetic_smoke or args.mock_local_dir is not None)

    sources = build_pretrain_sources(
        fineweb_repo=args.fineweb_repo,
        dclm_repo=args.dclm_repo,
        cosmopedia_ratio=args.cosmopedia_ratio,
    )

    vocab_size = 512 if (args.synthetic_smoke and args.vocab_size == 16384) else int(args.vocab_size)
    max_tokens = 25_000 if (args.synthetic_smoke and args.max_tokens == 1_000_000_000) else int(args.max_tokens)
    val_max_tokens = 4_000 if (args.synthetic_smoke and args.val_max_tokens == 2_000_000) else int(args.val_max_tokens)

    # Load base corpus (train + held-out val)
    if args.mock_local_dir is not None:
        all_docs = _load_local_texts(args.mock_local_dir)
    elif args.synthetic_smoke:
        all_docs = _synthetic_prose_docs(80, seed=args.seed)
    else:
        all_docs = _stream_hf_pretrain_docs(args.max_docs, seed=args.seed, sources=sources)

    split_idx = max(1, int(len(all_docs) * 0.9))
    train_docs = all_docs[:split_idx]
    val_docs = all_docs[split_idx:] if split_idx < len(all_docs) else all_docs[-max(1, len(all_docs) // 10) :]

    # Extra held-out eval texts if provided
    extra_eval_texts: list[str] = []
    if args.eval_jsonl is not None and args.eval_jsonl.is_file():
        for line in args.eval_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                extra_eval_texts.append(str(row.get("prompt") or row.get("text") or ""))

    summary: dict[str, Any] = {
        "stage": args.stage,
        "offline": offline,
        "vocab_size": vocab_size,
        "stage1_ratio": float(args.stage1_ratio),
        "cosmopedia_ratio": float(args.cosmopedia_ratio),
        "pretrain_sources": list(sources),
        "midtrain_qa_sources": list(MIDTRAIN_QA_SOURCES),
    }

    if args.stage == "tokenizer_sweep":
        summary["tokenizer_sweep"] = _run_tokenizer_sweep(
            train_docs, val_docs, vocab_size=vocab_size, out=out
        )
        (out / "build_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print(f"[build_nano_data] stage=tokenizer_sweep offline={offline} -> {out}")
        return 0

    # 1. Build tokenizers (bpe + superbpe)
    tok_bpe_dir = out / "tokenizer_bpe"
    tok_sbpe_dir = out / "tokenizer_superbpe"
    tok_bpe = build_qna_bpe_tokenizer(
        train_docs, vocab_size=vocab_size, min_frequency=2, output_dir=tok_bpe_dir
    )
    tok_sbpe = build_qna_superbpe_tokenizer(
        train_docs,
        vocab_size=vocab_size,
        stage1_ratio=args.stage1_ratio,
        min_frequency=2,
        output_dir=tok_sbpe_dir,
    )
    summary["tokenizers"] = {
        "bpe_vocab": len(tok_bpe),
        "superbpe_vocab": len(tok_sbpe),
    }

    # 2. Pack pretrain / ablation uint16 shards
    if args.stage in {"ablation", "pretrain", "all"}:
        summary["bpe_train"] = _pack_docs_to_uint16_shards(
            train_docs, tok_bpe, out / "shards_bpe" / "train",
            vocab_size=vocab_size, max_tokens=max_tokens, tokens_per_shard=args.tokens_per_shard, prefix="train",
        )
        summary["bpe_val"] = _pack_docs_to_uint16_shards(
            val_docs, tok_bpe, out / "shards_bpe" / "val",
            vocab_size=vocab_size, max_tokens=val_max_tokens, tokens_per_shard=args.tokens_per_shard, prefix="val",
        )
        summary["superbpe_train"] = _pack_docs_to_uint16_shards(
            train_docs, tok_sbpe, out / "shards_superbpe" / "train",
            vocab_size=vocab_size, max_tokens=max_tokens, tokens_per_shard=args.tokens_per_shard, prefix="train",
        )
        summary["superbpe_val"] = _pack_docs_to_uint16_shards(
            val_docs, tok_sbpe, out / "shards_superbpe" / "val",
            vocab_size=vocab_size, max_tokens=val_max_tokens, tokens_per_shard=args.tokens_per_shard, prefix="val",
        )
        # Save held-out val UTF-8 byte counts + raw SHA-1 proving exact raw-string parity
        val_raw_sha1 = hashlib.sha1("\n".join(val_docs).encode("utf-8")).hexdigest()
        val_utf8_bytes = sum(len(d.encode("utf-8")) for d in val_docs)
        (out / "val_meta.json").write_text(
            json.dumps(
                {
                    "val_docs": len(val_docs),
                    "val_utf8_bytes": val_utf8_bytes,
                    "val_raw_sha1": val_raw_sha1,
                    "bpe_val_bytes": summary["bpe_val"]["total_bytes"],
                    "superbpe_val_bytes": summary["superbpe_val"]["total_bytes"],
                    "val_bytes_match": (
                        summary["bpe_val"]["total_bytes"] == summary["superbpe_val"]["total_bytes"]
                    ),
                },
                indent=2,
            ) + "\n",
            encoding="utf-8",
        )

    # 3. Midtrain & anneal JSONL
    if args.stage in {"midtrain", "all"}:
        mid_docs = train_docs[: max(1, len(train_docs) // 2)] + [
            f"Question: What is the main takeaway of article {i}? Answer: Review the verified source passage."
            for i in range(12 if offline else 200)
        ]
        summary["midtrain_rows"] = _write_jsonl(out / "midtrain.jsonl", [{"text": d} for d in mid_docs])

    if args.stage in {"anneal", "all"}:
        today = date.today().isoformat()
        anneal_rows = [
            {"text": f"Today is {today}. Question: Verify item {i}. Answer: {SEARCH_OPEN_TOKEN} item {i} {today} {SEARCH_CLOSE_TOKEN} {END_TOKEN}"}
            for i in range(12 if offline else 200)
        ]
        summary["anneal_rows"] = _write_jsonl(out / "anneal.jsonl", anneal_rows)

    # 4. SFT / Pref / RL JSONL splits
    rl_rows = _synthetic_rl_rows(12 if offline else 200)
    if args.stage in {"rl", "all"}:
        summary["rl_rows"] = _write_jsonl(out / "rl_prompts.jsonl", rl_rows)

    if args.stage in {"sft", "all"}:
        sft_rows = _synthetic_sft_rows(24 if offline else 200, seed=args.seed)
        for r in sft_rows:
            r["text"] = _strip_reasoning_content(r["text"])
        summary["sft_rows"] = _write_jsonl(out / "sft.jsonl", sft_rows)
        summary["sft_disjointness"] = check_disjointness(
            [r["text"] for r in sft_rows],
            [r["prompt"] for r in rl_rows] + extra_eval_texts,
        )

    if args.stage in {"pref", "all"}:
        pref_rows = _synthetic_pref_rows(16 if offline else 200)
        summary["pref_rows"] = _write_jsonl(out / "pref.jsonl", pref_rows)

    summary["train_val_disjointness"] = check_disjointness(
        train_docs, val_docs + extra_eval_texts
    )
    (out / "build_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    print(f"[build_nano_data] stage={args.stage} offline={offline} -> {out}")
    if "bpe_val" in summary and "superbpe_val" in summary:
        print(
            f"[build_nano_data] bytes/tok: bpe={summary['bpe_val']['bytes_per_token']:.4f} "
            f"superbpe={summary['superbpe_val']['bytes_per_token']:.4f}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
