"""Benchmark candidate teacher models on fixed coding/math prompts with verifier pass rate and tok/s/$."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

DEFAULT_TEACHERS: tuple[str, ...] = (
    "Qwen/Qwen3-8B",
    "Qwen/Qwen3-32B",
    "Qwen/Qwen3.8-27B",
    "Qwen/Qwen4-35B-A3B",
)

TEACHER_PRESETS: dict[str, dict[str, Any]] = {
    "Qwen/Qwen3-8B": {
        "architecture": "pure_dense",
        "vocab_size": 151_936,
        "license": "apache-2.0",
    },
    "Qwen/Qwen3-32B": {
        "architecture": "pure_dense",
        "vocab_size": 151_936,
        "license": "apache-2.0",
    },
    "Qwen/Qwen3.8-27B": {
        "architecture": "hybrid_dense",
        "vocab_size": 248_320,
        "license": "apache-2.0",
        "supports_reasoning_effort": True,
    },
    "Qwen/Qwen4-35B-A3B": {
        "architecture": "moe_3b_active_mtp",
        "vocab_size": 248_320,
        "license": "apache-2.0",
    },
}

BENCHMARK_PROMPTS: tuple[dict[str, str], ...] = (
    {
        "kind": "code",
        "prompt": "Write Python function `fib(n: int) -> int` returning the n-th Fibonacci number (fib(0)=0, fib(1)=1).",
        "test": "assert fib(0) == 0 and fib(1) == 1 and fib(7) == 13",
    },
    {
        "kind": "code",
        "prompt": "Write Python function `merge_sorted(a: list[int], b: list[int]) -> list[int]` merging two sorted lists.",
        "test": "assert merge_sorted([1, 3, 5], [2, 4]) == [1, 2, 3, 4, 5]",
    },
    {
        "kind": "math",
        "prompt": "Compute (18 * 14) - 27. End with `Answer: <number>`.",
        "answer": "225",
    },
    {
        "kind": "math",
        "prompt": "If 3x + 7 = 31, what is x? End with `Answer: <number>`.",
        "answer": "8",
    },
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark candidate teacher models.")
    parser.add_argument("--teachers", nargs="+", default=list(DEFAULT_TEACHERS))
    parser.add_argument("--hourly-cost", type=float, default=2.0, help="GPU node $/hr for tok/s/$ calculation.")
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument(
        "--reasoning-effort",
        choices=("low", "medium", "xhigh"),
        default="medium",
        help="Reasoning effort for hybrid thinking teachers (e.g. Qwen/Qwen3.8-27B).",
    )
    parser.add_argument(
        "--thinking",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Use thinking sampling (temp=1.0, top_p=0.95, top_k=20) vs non-thinking (temp=0.7, top_p=0.80, top_k=20, presence_penalty=1.5).",
    )
    parser.add_argument("--output-json", default="runs/teacher_benchmark.json")
    parser.add_argument("--dry-run", action="store_true", help="Run deterministic mock benchmark without GPU.")
    return parser.parse_args(argv)


def resolve_teacher_sampling_params(*, thinking: bool, reasoning_effort: str = "medium") -> dict[str, Any]:
    if thinking:
        return {
            "do_sample": True,
            "temperature": 1.0,
            "top_p": 0.95,
            "top_k": 20,
            "reasoning_effort": reasoning_effort,
        }
    return {
        "do_sample": True,
        "temperature": 0.7,
        "top_p": 0.80,
        "top_k": 20,
        "presence_penalty": 1.5,
        "reasoning_effort": reasoning_effort,
    }


def _verify_code(response: str, assertion: str) -> bool:
    code = response.split("```python", 1)[1].split("```", 1)[0] if "```python" in response else response
    try:
        proc = subprocess.run(
            [sys.executable, "-c", f"{code}\n\n{assertion}\n"],
            capture_output=True,
            text=True,
            timeout=3.0,
            check=False,
        )
        return proc.returncode == 0
    except subprocess.TimeoutExpired:
        return False


def _verify_math(response: str, expected: str) -> bool:
    nums = re.findall(r"-?\d+(?:\.\d+)?", response)
    return bool(nums) and nums[-1] == expected


def _fetch_hf_metadata(repo_id: str) -> tuple[str, str]:
    try:
        from huggingface_hub import HfApi

        info = HfApi().model_info(repo_id)
        rev = str(getattr(info, "sha", "unknown"))
        card = getattr(info, "card_data", None)
        lic = str(getattr(card, "license", "unknown")) if card else "unknown"
        return rev, lic
    except Exception:
        return "unknown", "unknown"


def benchmark_teacher(repo_id: str, args: argparse.Namespace) -> dict[str, Any]:
    preset = TEACHER_PRESETS.get(repo_id, {})
    sampling = resolve_teacher_sampling_params(
        thinking=bool(getattr(args, "thinking", False)),
        reasoning_effort=str(getattr(args, "reasoning_effort", "medium")),
    )
    if args.dry_run:
        revision = "mock-rev"
        license_name = str(preset.get("license", "apache-2.0"))
        tok_s = 120.0
        pass_rate = 1.0
    else:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        revision, fetched_lic = _fetch_hf_metadata(repo_id)
        license_name = fetched_lic if fetched_lic != "unknown" else str(preset.get("license", "unknown"))
        tok = AutoTokenizer.from_pretrained(repo_id, trust_remote_code=True)
        model = AutoModelForCausalLM.from_pretrained(
            repo_id, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
        )
        model.eval()
        passed = 0
        total_tok = 0
        total_t = 0.0
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": args.max_new_tokens,
            "do_sample": sampling["do_sample"],
            "temperature": sampling["temperature"],
            "top_p": sampling["top_p"],
            "top_k": sampling["top_k"],
        }
        for item in BENCHMARK_PROMPTS:
            enc = tok(item["prompt"], return_tensors="pt")
            enc.pop("token_type_ids", None)
            enc = {k: v.to(model.device) for k, v in enc.items()}
            t0 = time.perf_counter()
            with torch.no_grad():
                out = model.generate(**enc, **gen_kwargs)
            dt = max(1e-6, time.perf_counter() - t0)
            new_ids = out[0, enc["input_ids"].shape[-1] :]
            total_tok += int(new_ids.shape[-1])
            total_t += dt
            text = tok.decode(new_ids, skip_special_tokens=True)
            ok = _verify_code(text, item["test"]) if item["kind"] == "code" else _verify_math(text, item["answer"])
            if ok:
                passed += 1
        tok_s = total_tok / max(1e-6, total_t)
        pass_rate = passed / len(BENCHMARK_PROMPTS)

    cost_per_sec = max(1e-6, float(args.hourly_cost) / 3600.0)
    return {
        "repo_id": repo_id,
        "revision": revision,
        "license": license_name,
        "architecture": preset.get("architecture", "unknown"),
        "vocab_size": preset.get("vocab_size"),
        "sampling": sampling,
        "verifier_pass_rate": round(pass_rate, 4),
        "tokens_per_sec": round(tok_s, 2),
        "tokens_per_dollar": round(tok_s / cost_per_sec, 1),
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    results = [benchmark_teacher(t, args) for t in args.teachers]
    out_path = Path(args.output_json).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
