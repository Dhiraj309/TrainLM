"""Run interactive or single-prompt live stop-token tool-loop inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run KV-cached stop-token tool loop (<|search|> + <|python|>)."
    )
    parser.add_argument("--checkpoint", required=True, help="Trained model directory.")
    parser.add_argument("--tokenizer-dir", default=None, help="Optional tokenizer directory (defaults to --checkpoint).")
    parser.add_argument("--arch-preset", default="trainlm_qna_85m", choices=("trainlm_qna_85m", "laughlm_micro_44m"))
    parser.add_argument("--prompt", required=True, help="User prompt.")
    parser.add_argument(
        "--search-backend",
        default="duckduckgo",
        choices=("duckduckgo", "searxng", "mock"),
    )
    parser.add_argument("--searxng-url", default="http://localhost:8080")
    parser.add_argument("--mock-fixtures-json", default=None)
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--max-tool-hops", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.0)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    from transformers import AutoTokenizer

    from trainlm.qna.presets import build_qna_model
    from trainlm.qna.tool_loop import ToolLoopRunner
    from trainlm.qna.tools import (
        DuckDuckGoSearchBackend,
        MockSearchBackend,
        SearXNGSearchBackend,
    )

    tok_dir = args.tokenizer_dir or args.checkpoint
    tokenizer = AutoTokenizer.from_pretrained(str(tok_dir))
    model = build_qna_model(args.arch_preset, init_checkpoint=args.checkpoint)

    if args.search_backend == "searxng":
        backend = SearXNGSearchBackend(args.searxng_url)
    elif args.search_backend == "mock":
        fixtures = (
            json.loads(Path(args.mock_fixtures_json).read_text(encoding="utf-8"))
            if args.mock_fixtures_json
            else {}
        )
        backend = MockSearchBackend(fixtures)
    else:
        backend = DuckDuckGoSearchBackend()

    runner = ToolLoopRunner(
        model,
        tokenizer,
        search_backend=backend,
        max_new_tokens=args.max_new_tokens,
        max_tool_hops=args.max_tool_hops,
        temperature=args.temperature,
    )
    trace = runner.run(args.prompt)
    print(json.dumps(
        {
            "prompt": trace.prompt,
            "answer": trace.answer,
            "tool_hops": trace.tool_hops,
            "stopped_reason": trace.stopped_reason,
            "events": [
                {"hop": e.hop, "tool": e.tool, "query": e.query, "output": e.output, "ok": e.ok}
                for e in trace.events
            ],
        },
        indent=2,
    ))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
