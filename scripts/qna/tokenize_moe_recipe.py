"""Tokenize and pack canonical MoE recipe JSONL splits for a target model's native tokenizer.

Converts canonical tokenizer-agnostic JSONL splits (produced by ``build_moe_recipe.py``)
into stage-ready artifacts under ``--output-dir`` without resizing vocabularies:
- ``kd_shards/``: Packed ``.bin`` + ``.documents.u64`` + ``.manifest.json`` shards
  for ``train_stage.py --data-dir`` with automatic ``uint16``/``uint32`` dtype selection
  via ``select_packed_token_dtype(..., token_dtype="auto")``.
- ``calib_set.jsonl``: Validated calibration sequences with ``input_ids`` and rendered
  ``text`` ready for ``collect_moe_stats.py --calib-jsonl``.
- ``sft_mix.jsonl``: Length- and mask-validated trajectories ready for
  ``posttrain_stage.py --mode sft --preference-jsonl --chat-format ...``.
- ``rl_prompts.jsonl``: Schema-validated prompts ready for
  ``posttrain_stage.py --mode opd|sdpo|grpo --grpo-prompts-jsonl --chat-format ...``.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
from pathlib import Path
import sys
from typing import Any, Literal

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
for _p in (str(SRC_ROOT), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from trainlm.data.writer import select_packed_token_dtype, write_packed_binary_shard
from trainlm.qna.data_prep import VALID_CHAT_FORMATS, encode_sft_trajectory


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Tokenize and pack canonical MoE recipe splits using a native HF tokenizer and --chat-format."
    )
    parser.add_argument(
        "--recipe-dir",
        default=None,
        help="Directory containing calib_set.jsonl, kd_mix.jsonl, sft_mix.jsonl, and rl_prompts.jsonl.",
    )
    parser.add_argument("--calib-jsonl", default=None, help="Explicit path to calib_set.jsonl.")
    parser.add_argument("--kd-jsonl", default=None, help="Explicit path to kd_mix.jsonl.")
    parser.add_argument("--sft-jsonl", default=None, help="Explicit path to sft_mix.jsonl.")
    parser.add_argument("--rl-jsonl", default=None, help="Explicit path to rl_prompts.jsonl.")
    parser.add_argument(
        "--tokenizer",
        required=True,
        help="Target HF tokenizer directory or repo ID (vocab is preserved unmodified).",
    )
    parser.add_argument(
        "--chat-format",
        default="trainlm",
        choices=VALID_CHAT_FORMATS,
        help="Native chat/tool template adapter (default: trainlm; use olmoe_native or qwen3_coder_xml).",
    )
    parser.add_argument("--output-dir", required=True, help="Output directory for tokenized/packed stage artifacts.")
    parser.add_argument(
        "--token-dtype",
        default="auto",
        choices=("auto", "uint16", "uint32"),
        help="Packed KD shard dtype (default: auto via select_packed_token_dtype; uint16 for <=65536, uint32 for >65536).",
    )
    parser.add_argument("--vocab-size", type=int, default=None, help="Optional explicit vocab_size override.")
    parser.add_argument("--max-length", type=int, default=2048, help="Max token length for KD/SFT rows (default: 2048).")
    parser.add_argument("--calib-seq-len", type=int, default=2048, help="Max token length per calibration row (default: 2048).")
    parser.add_argument(
        "--shard-tokens",
        type=int,
        default=50_000_000,
        help="Target maximum tokens per packed KD shard (default: 50000000).",
    )
    parser.add_argument(
        "--include-kd-sidecars",
        action="store_true",
        help="Also write target_ids.i64 and loss_mask.u8 sidecars on KD shards.",
    )
    parser.add_argument("--trust-remote-code", action="store_true", help="Pass trust_remote_code=True to AutoTokenizer.")
    return parser.parse_args(argv)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    rows: list[dict[str, Any]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            stripped = line.strip()
            if stripped:
                obj = json.loads(stripped)
                if isinstance(obj, Mapping):
                    rows.append(dict(obj))
    return rows


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _resolve_vocab_size(tokenizer: Any, override: int | None) -> int:
    if override is not None:
        return int(override)
    try:
        return int(len(tokenizer))
    except TypeError:
        pass
    vs = getattr(tokenizer, "vocab_size", None)
    if isinstance(vs, int) and vs > 0:
        return int(vs)
    vocab = tokenizer.get_vocab() if callable(getattr(tokenizer, "get_vocab", None)) else None
    if isinstance(vocab, Mapping) and vocab:
        return int(max(vocab.values()) + 1)
    raise ValueError("Could not determine tokenizer vocab_size; pass --vocab-size explicitly.")


def _canonical_messages_to_turns(row: Mapping[str, Any]) -> list[dict[str, str]]:
    """Map canonical ``messages`` (including structured ``tool_calls``) into turn dicts."""
    raw_msgs = row.get("messages")
    if not isinstance(raw_msgs, list) or not raw_msgs:
        prompt = str(row.get("prompt") or row.get("input") or "").strip()
        resp = str(row.get("response") or row.get("output") or "").strip()
        if prompt and resp:
            return [{"role": "user", "content": prompt}, {"role": "assistant", "content": resp}]
        return []

    turns: list[dict[str, str]] = []
    for msg in raw_msgs:
        if not isinstance(msg, Mapping):
            continue
        role = str(msg.get("role", "user")).strip().lower()
        content = str(msg.get("content") or "")
        tool_calls = msg.get("tool_calls")
        if role == "assistant" and isinstance(tool_calls, list) and tool_calls and "<tool_call>" not in content:
            rendered_calls: list[str] = []
            for tc in tool_calls:
                if not isinstance(tc, Mapping):
                    continue
                fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
                name = str(fn.get("name") or "tool")
                raw_args = fn.get("arguments", {})
                if isinstance(raw_args, str):
                    try:
                        parsed_args = json.loads(raw_args)
                    except json.JSONDecodeError:
                        parsed_args = {"raw": raw_args}
                elif isinstance(raw_args, Mapping):
                    parsed_args = dict(raw_args)
                else:
                    parsed_args = {"value": raw_args}
                params_xml = "\n".join(
                    f"<parameter={k}>{v}</parameter>" for k, v in parsed_args.items()
                )
                rendered_calls.append(
                    f"<tool_call>\n<function={name}>\n{params_xml}\n</function>\n</tool_call>"
                )
            if rendered_calls:
                content = (content + "\n" + "\n".join(rendered_calls)).strip()
        if role in {"tool", "tool_out", "tool_response"}:
            turns.append({"role": "tool_out", "content": content})
        elif role in {"system", "user", "assistant"}:
            turns.append({"role": role, "content": content})
    return turns


def tokenize_recipe_splits(
    *,
    tokenizer: Any,
    output_dir: str | Path,
    chat_format: Literal["trainlm", "olmoe_native", "qwen3_coder_xml"] = "trainlm",
    recipe_dir: str | Path | None = None,
    calib_jsonl: str | Path | None = None,
    kd_jsonl: str | Path | None = None,
    sft_jsonl: str | Path | None = None,
    rl_jsonl: str | Path | None = None,
    token_dtype: Literal["auto", "uint16", "uint32"] = "auto",
    vocab_size: int | None = None,
    max_length: int = 2048,
    calib_seq_len: int = 2048,
    shard_tokens: int = 50_000_000,
    include_kd_sidecars: bool = False,
) -> dict[str, Any]:
    """Tokenize/pack canonical splits into stage-ready artifacts and return summary metadata."""
    out_root = Path(output_dir).expanduser().resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    rec_root = Path(recipe_dir).expanduser().resolve() if recipe_dir is not None else None

    def _pick(explicit: str | Path | None, default_name: str) -> Path | None:
        if explicit is not None:
            return Path(explicit).expanduser().resolve()
        if rec_root is not None:
            cand = rec_root / default_name
            return cand if cand.is_file() else None
        return None

    calib_path = _pick(calib_jsonl, "calib_set.jsonl")
    kd_path = _pick(kd_jsonl, "kd_mix.jsonl")
    sft_path = _pick(sft_jsonl, "sft_mix.jsonl")
    rl_path = _pick(rl_jsonl, "rl_prompts.jsonl")

    resolved_vocab = _resolve_vocab_size(tokenizer, vocab_size)

    # 1. KD mix -> packed binary shards (.bin + .documents.u64 + .manifest.json)
    kd_docs: list[list[int]] = []
    kd_targets: list[list[int]] = []
    kd_masks: list[list[int]] = []
    kd_dropped = 0
    max_observed_token_id = 0

    if kd_path is not None:
        for row in _read_jsonl(kd_path):
            turns = _canonical_messages_to_turns(row)
            if not turns:
                kd_dropped += 1
                continue
            enc = encode_sft_trajectory(
                turns,
                tokenizer,
                max_length=int(max_length),
                include_document_eos=True,
                skip_if_exceeds_max_length=True,
                chat_format=chat_format,
            )
            if enc is None or not enc["input_ids"]:
                kd_dropped += 1
                continue
            ids = [int(t) for t in enc["input_ids"]]
            max_observed_token_id = max(max_observed_token_id, max(ids))
            kd_docs.append(ids)
            if include_kd_sidecars:
                kd_targets.append([int(t) for t in enc["target_ids"]])
                kd_masks.append([int(m) for m in enc["loss_mask"]])

    resolved_dtype = select_packed_token_dtype(
        resolved_vocab,
        max_token_id=max_observed_token_id if kd_docs else None,
        token_dtype=token_dtype,
    )

    kd_shards_dir = out_root / "kd_shards"
    manifest_paths: list[str] = []
    total_kd_tokens = 0
    if kd_docs:
        kd_shards_dir.mkdir(parents=True, exist_ok=True)
        shard_idx = 0
        cur_docs: list[list[int]] = []
        cur_targets: list[list[int]] = []
        cur_masks: list[list[int]] = []
        cur_tok_count = 0

        def _flush_shard() -> None:
            nonlocal shard_idx, cur_tok_count
            if not cur_docs:
                return
            m_path = write_packed_binary_shard(
                cur_docs,
                kd_shards_dir,
                shard_id=f"kd_{shard_idx:05d}",
                vocab_size=resolved_vocab,
                token_dtype=resolved_dtype,
                target_id_documents=cur_targets if include_kd_sidecars else None,
                loss_mask_documents=cur_masks if include_kd_sidecars else None,
            )
            manifest_paths.append(str(m_path))
            shard_idx += 1
            cur_docs.clear()
            cur_targets.clear()
            cur_masks.clear()
            cur_tok_count = 0

        for idx, doc in enumerate(kd_docs):
            if cur_docs and (cur_tok_count + len(doc)) > int(shard_tokens):
                _flush_shard()
            cur_docs.append(doc)
            if include_kd_sidecars:
                cur_targets.append(kd_targets[idx])
                cur_masks.append(kd_masks[idx])
            cur_tok_count += len(doc)
            total_kd_tokens += len(doc)
        _flush_shard()

    # 2. Calibration set -> calib_set.jsonl with pre-tokenized input_ids + rendered text
    calib_out_rows: list[dict[str, Any]] = []
    if calib_path is not None:
        for row in _read_jsonl(calib_path):
            turns = _canonical_messages_to_turns(row)
            if not turns:
                continue
            enc = encode_sft_trajectory(
                turns,
                tokenizer,
                max_length=int(calib_seq_len),
                include_document_eos=True,
                skip_if_exceeds_max_length=False,
                chat_format=chat_format,
            )
            if enc is None or not enc["input_ids"]:
                continue
            ids = [int(t) for t in enc["input_ids"][: int(calib_seq_len)]]
            rendered_text = tokenizer.decode(ids, skip_special_tokens=False)
            calib_out_rows.append(
                {
                    "source": row.get("source", "unknown"),
                    "domain": row.get("domain", "code_exec"),
                    "chat_format": chat_format,
                    "input_ids": ids,
                    "text": rendered_text,
                }
            )
    calib_out_path = out_root / "calib_set.jsonl"
    if calib_out_rows or calib_path is not None:
        _write_jsonl(calib_out_path, calib_out_rows)

    # 3. SFT mix -> validated sft_mix.jsonl for posttrain_stage.py --mode sft --preference-jsonl
    sft_out_rows: list[dict[str, Any]] = []
    sft_dropped = 0
    if sft_path is not None:
        for row in _read_jsonl(sft_path):
            turns = _canonical_messages_to_turns(row)
            if not turns:
                sft_dropped += 1
                continue
            enc = encode_sft_trajectory(
                turns,
                tokenizer,
                max_length=int(max_length),
                include_document_eos=False,
                skip_if_exceeds_max_length=True,
                chat_format=chat_format,
            )
            if enc is None or sum(enc["loss_mask"]) == 0:
                sft_dropped += 1
                continue
            cleaned_row = dict(row)
            cleaned_row["messages"] = turns
            cleaned_row["chat_format"] = chat_format
            cleaned_row["num_tokens"] = len(enc["input_ids"])
            cleaned_row["supervised_tokens"] = int(sum(enc["loss_mask"]))
            sft_out_rows.append(cleaned_row)
    sft_out_path = out_root / "sft_mix.jsonl"
    if sft_out_rows or sft_path is not None:
        _write_jsonl(sft_out_path, sft_out_rows)

    # 4. RL prompts -> validated rl_prompts.jsonl for posttrain_stage.py --grpo-prompts-jsonl
    rl_out_rows: list[dict[str, Any]] = []
    if rl_path is not None:
        for idx, row in enumerate(_read_jsonl(rl_path)):
            prompt = str(row.get("prompt") or "").strip()
            if not prompt:
                turns = _canonical_messages_to_turns(row)
                for t in turns:
                    if t["role"] == "user" and t["content"].strip():
                        prompt = t["content"].strip()
                        break
            if not prompt:
                continue
            validated = dict(row)
            validated["id"] = str(row.get("id") or f"rl_{idx:06d}")
            validated["category"] = str(row.get("category") or "chat")
            validated["prompt"] = prompt
            validated["expected_answer"] = str(
                row.get("expected_answer")
                if row.get("expected_answer") is not None
                else (row.get("reference_output") or "")
            )
            validated["chat_format"] = chat_format
            rl_out_rows.append(validated)
    rl_out_path = out_root / "rl_prompts.jsonl"
    if rl_out_rows or rl_path is not None:
        _write_jsonl(rl_out_path, rl_out_rows)

    summary = {
        "chat_format": chat_format,
        "vocab_size": resolved_vocab,
        "token_dtype": resolved_dtype,
        "max_observed_token_id": max_observed_token_id,
        "kd_shards_dir": str(kd_shards_dir),
        "kd_manifests": manifest_paths,
        "kd_documents": len(kd_docs),
        "kd_tokens": total_kd_tokens,
        "kd_dropped": kd_dropped,
        "calib_rows": len(calib_out_rows),
        "sft_rows": len(sft_out_rows),
        "sft_dropped": sft_dropped,
        "rl_rows": len(rl_out_rows),
        "artifacts": {
            "calib_set": str(calib_out_path),
            "kd_shards": str(kd_shards_dir),
            "sft_mix": str(sft_out_path),
            "rl_prompts": str(rl_out_path),
        },
    }
    (out_root / "tokenize_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    from transformers import AutoTokenizer

    args = parse_args(argv)
    tokenizer = AutoTokenizer.from_pretrained(
        str(args.tokenizer),
        trust_remote_code=bool(args.trust_remote_code),
    )
    summary = tokenize_recipe_splits(
        tokenizer=tokenizer,
        output_dir=args.output_dir,
        chat_format=args.chat_format,
        recipe_dir=args.recipe_dir,
        calib_jsonl=args.calib_jsonl,
        kd_jsonl=args.kd_jsonl,
        sft_jsonl=args.sft_jsonl,
        rl_jsonl=args.rl_jsonl,
        token_dtype=args.token_dtype,
        vocab_size=args.vocab_size,
        max_length=args.max_length,
        calib_seq_len=args.calib_seq_len,
        shard_tokens=args.shard_tokens,
        include_kd_sidecars=args.include_kd_sidecars,
    )
    print(
        f"[tokenize_moe_recipe] chat_format={summary['chat_format']} vocab={summary['vocab_size']} "
        f"dtype={summary['token_dtype']} kd_docs={summary['kd_documents']} kd_toks={summary['kd_tokens']} "
        f"calib={summary['calib_rows']} sft={summary['sft_rows']} rl={summary['rl_rows']} -> {args.output_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
