"""Offline Top-K fp16 teacher logit cache builder (top_k_ids, top_k_logprobs, tail_mass)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Cache Top-K teacher logprobs and scalar tail_mass offline.")
    parser.add_argument("--teacher-model", default="Qwen/Qwen3-32B")
    parser.add_argument("--input-jsonl", default=None, help="Input JSONL with {'text': ...} rows.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--top-k", type=int, default=64)
    parser.add_argument("--max-seq-len", type=int, default=2048)
    parser.add_argument("--max-records", type=int, default=1000)
    parser.add_argument("--dry-run", action="store_true", help="Generate synthetic Top-K cache offline.")
    return parser.parse_args(argv)


def cache_topk_from_logits(logits: Any, *, top_k: int) -> dict[str, Any]:
    """Extract ``int32`` ``top_k_ids``, ``fp16`` ``top_k_logprobs``, and ``fp16`` ``tail_mass``."""
    import torch
    import torch.nn.functional as F

    log_probs = F.log_softmax(logits.float(), dim=-1)
    k = min(int(top_k), int(logits.shape[-1]))
    top_lp, top_ids = torch.topk(log_probs, k=k, dim=-1)
    top_prob_sum = top_lp.exp().sum(dim=-1).clamp(max=1.0)
    tail_mass = (1.0 - top_prob_sum).clamp(min=0.0)
    return {
        "top_k_ids": top_ids.to(torch.int32).cpu(),
        "top_k_logprobs": top_lp.to(torch.float16).cpu(),
        "tail_mass": tail_mass.to(torch.float16).cpu(),
    }


def main(argv: list[str] | None = None) -> int:
    import torch

    args = parse_args(argv)
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        torch.manual_seed(0)
        vocab = 151_936
        fake_logits = torch.randn(2, 16, vocab)
        cached = cache_topk_from_logits(fake_logits, top_k=args.top_k)
        cached["input_ids"] = torch.randint(0, vocab, (2, 16), dtype=torch.int32)
        torch.save(cached, out_dir / "topk_shard_00000.pt")
        print(f"[cache_topk_logits] dry-run wrote {out_dir / 'topk_shard_00000.pt'}", flush=True)
        return 0

    from transformers import AutoModelForCausalLM, AutoTokenizer

    if not args.input_jsonl:
        raise ValueError("--input-jsonl is required unless --dry-run is set.")
    tok = AutoTokenizer.from_pretrained(args.teacher_model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.teacher_model, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    model.eval()

    rows = []
    for line in Path(args.input_jsonl).expanduser().read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
            if len(rows) >= args.max_records:
                break

    for idx, row in enumerate(rows):
        enc = tok(str(row["text"]), return_tensors="pt", truncation=True, max_length=args.max_seq_len)
        enc.pop("token_type_ids", None)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        with torch.no_grad():
            logits = model(**enc, use_cache=False).logits
        cached = cache_topk_from_logits(logits, top_k=args.top_k)
        cached["input_ids"] = enc["input_ids"].to(torch.int32).cpu()
        torch.save(cached, out_dir / f"topk_shard_{idx:05d}.pt")
    print(f"[cache_topk_logits] cached {len(rows)} sequences -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
