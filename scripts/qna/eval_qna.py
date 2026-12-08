"""Evaluate a trained Q&A checkpoint on the 100-question benchmark harness."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


from trainlm.qna.presets import QNA_ARCH_PRESETS


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run TrainLM 100-question Q&A eval harness.")
    parser.add_argument("--checkpoint", required=True, help="Trained model directory.")
    parser.add_argument("--tokenizer-dir", default=None)
    parser.add_argument("--arch-preset", default="trainlm_qna_85m", choices=QNA_ARCH_PRESETS)
    parser.add_argument("--dataset-path", default=str(REPO_ROOT / "benchmarks" / "qna_eval_100.json"))
    parser.add_argument("--max-items", type=int, default=None)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-tool-hops", type=int, default=4)
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "tpu", "cpu"))
    parser.add_argument("--dtype", default="auto", choices=("auto", "bf16", "fp16", "fp32"))
    parser.add_argument("--compile-decode", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--output-json", default=None)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from transformers import AutoTokenizer

    from trainlm.qna.eval_harness import evaluate_qna_suite
    from trainlm.qna.presets import build_qna_model, prepare_qna_model_for_device
    from trainlm.qna.tool_loop import ToolLoopRunner

    tok_dir = args.tokenizer_dir or args.checkpoint
    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir))
    model = build_qna_model(args.arch_preset, init_checkpoint=args.checkpoint)
    model, _, _ = prepare_qna_model_for_device(model, device=args.device, dtype=args.dtype)
    runner = ToolLoopRunner(
        model,
        tokenizer,
        max_new_tokens=args.max_new_tokens,
        max_tool_hops=args.max_tool_hops,
        temperature=0.0,
        compile_decode=args.compile_decode,
    )
    report = evaluate_qna_suite(
        runner,
        dataset_path=args.dataset_path,
        max_items=args.max_items,
    )
    formatted = json.dumps(report, indent=2)
    if args.output_json is not None:
        out_path = Path(args.output_json).expanduser().resolve()
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(formatted + "\n", encoding="utf-8")
    print(formatted)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
