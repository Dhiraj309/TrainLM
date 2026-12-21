"""CLI for reuse-first MoE-to-Dense conversion (DO-ACP gld_reap, REAP, Gram log-det, AIMER)."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
for _p in (str(SRC_ROOT), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert Qwen3-MoE or OLMoE checkpoint to dense format via safetensors shard streaming."
    )
    parser.add_argument("--model", required=True, help="Local MoE checkpoint directory (with safetensors shards).")
    parser.add_argument("--output-dir", required=True, help="Output directory for converted dense checkpoint.")
    parser.add_argument(
        "--scoring",
        default="gld_reap",
        choices=("gld_reap", "reap", "gram_logdet", "aimer"),
        help="Expert scoring method (default: gld_reap; 'aimer' is calibration-free and prunes highest AIMER).",
    )
    parser.add_argument(
        "--top-k-keep",
        type=int,
        default=None,
        help="Number of experts to keep per layer (K=k pure pruning; defaults to source num_experts_per_tok).",
    )
    parser.add_argument(
        "--layer-stats-pt",
        default=None,
        help="Optional torch .pt dict mapping layer_idx -> {'reap_scores', 'gram_matrix', 'mean_routing_weight_sum'}.",
    )
    parser.add_argument(
        "--reap-weight",
        type=float,
        default=1.0,
        help="Weighting exponent for REAP importance in gld_reap (DO-ACP; 1.0 matches upstream sqrt(I)).",
    )
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    parser.add_argument(
        "--eval-wikitext",
        action="store_true",
        help="Compute optional pre-distill WikiText-2 perplexity on the converted checkpoint.",
    )
    parser.add_argument("--tokenizer-dir", default=None, help="Optional tokenizer dir to copy alongside output.")
    return parser.parse_args(argv)


def _eval_wikitext_ppl(model_dir: Path, tokenizer_dir: str | None) -> float | None:
    import torch
    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(str(tokenizer_dir or model_dir))
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), dtype=torch.bfloat16, low_cpu_mem_usage=True
    )
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = model.to(dev)
    model.eval()
    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    text = "\n\n".join(row["text"] for row in ds if row.get("text"))
    enc = tok(text, return_tensors="pt", truncation=True, max_length=2048)
    input_ids = enc["input_ids"].to(dev)
    with torch.no_grad():
        loss = model(input_ids=input_ids, labels=input_ids, use_cache=False).loss
    return float(math.exp(min(float(loss.item()), 20.0)))


def main(argv: list[str] | None = None) -> int:
    import torch
    from trainlm.qna.moe_convert import convert_moe_checkpoint

    args = parse_args(argv)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    layer_stats: dict[int, dict[str, Any]] | None = None
    if args.layer_stats_pt is not None:
        layer_stats = torch.load(
            Path(args.layer_stats_pt).expanduser().resolve(),
            map_location="cpu",
            weights_only=True,
        )

    manifest = convert_moe_checkpoint(
        args.model,
        args.output_dir,
        scoring=args.scoring,
        keep_k=args.top_k_keep,
        layer_stats=layer_stats,
        reap_weight=args.reap_weight,
        dtype=dtype,
    )
    out_dir = Path(args.output_dir).expanduser().resolve()
    if args.tokenizer_dir is not None:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(str(args.tokenizer_dir))
        tok.save_pretrained(out_dir)

    if args.eval_wikitext:
        ppl = _eval_wikitext_ppl(out_dir, args.tokenizer_dir or args.model)
        manifest["pre_distill_ppl"] = ppl
        (out_dir / "conversion_manifest.json").write_text(
            json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
        )

    print(
        f"[convert_moe_to_dense] adapter={manifest['adapter']} scoring={manifest['scoring']} "
        f"keep_k={manifest['keep_k']} -> {out_dir}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
