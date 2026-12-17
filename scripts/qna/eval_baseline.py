"""Controlled baseline & POC evaluation benchmark for TrainLM checkpoints.

Reports metrics strictly separated into:
  (a) Held-out validation loss & perplexity by domain (prose, code, math, qna)
  (b) Standalone model accuracy (Python execution pass@1 + exact-match arithmetic)
  (c) System accuracy (Model + ToolLoopRunner with Python sandbox enabled)
  (d) End-to-end wall-clock generation throughput (tok/s)
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

DEFAULT_DOMAIN_SAMPLES: dict[str, list[str]] = {
    "prose": [
        "Photosynthesis converts light energy into chemical energy inside chloroplasts, producing glucose and oxygen from carbon dioxide and water.",
        "Plate tectonics explains how Earth's lithosphere is divided into rigid plates that slowly drift over the asthenosphere.",
    ],
    "code": [
        "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n",
        "def flatten(nested):\n    out = []\n    for item in nested:\n        if isinstance(item, list):\n            out.extend(flatten(item))\n        else:\n            out.append(item)\n    return out\n",
    ],
    "math": [
        "To find the sum of the first 10 positive integers, compute n * (n + 1) / 2 = 10 * 11 / 2 = 55.",
        "If a rectangle has width 7 cm and height 12 cm, its area is 84 square cm and its perimeter is 38 cm.",
    ],
    "qna": [
        "<|user|>What is the capital of Japan?<|end|>\n<|assistant|>The capital of Japan is Tokyo.<|end|>",
        "<|user|>Why does TCP perform a three-way handshake?<|end|>\n<|assistant|>TCP uses SYN, SYN-ACK, and ACK to synchronize sequence numbers and establish a reliable connection.<|end|>",
    ],
}

DEFAULT_PYTHON_TASKS: tuple[dict[str, str], ...] = (
    {
        "name": "is_palindrome",
        "prompt": "Write a Python function `is_palindrome(s: str) -> bool` that returns True if s reads the same forwards and backwards.\n```python\n",
        "test": "assert is_palindrome('racecar') is True\nassert is_palindrome('hello') is False\n",
    },
    {
        "name": "sum_evens",
        "prompt": "Write a Python function `sum_evens(nums: list[int]) -> int` that returns the sum of even integers in nums.\n```python\n",
        "test": "assert sum_evens([1, 2, 3, 4, 5, 6]) == 12\nassert sum_evens([1, 3]) == 0\n",
    },
)

DEFAULT_MATH_TASKS: tuple[dict[str, str], ...] = (
    {"prompt": "What is 17 * 23? Answer with just the number:", "answer": "391"},
    {"prompt": "How many times does the letter 'r' appear in 'strawberry'? Answer with just the number:", "answer": "3"},
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate TrainLM checkpoints across domains and execution tasks.")
    parser.add_argument("--checkpoints", nargs="+", required=True, help="Local dirs or HF repo IDs.")
    parser.add_argument("--revision", default=None, help="Pinned HF revision/commit SHA.")
    parser.add_argument("--tokenizer-dir", default=None, help="Optional tokenizer override.")
    parser.add_argument("--eval-jsonl", default=None, help="Optional held-out JSONL ({domain, text}).")
    parser.add_argument("--max-new-tokens", type=int, default=96)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top-p", type=float, default=0.92)
    parser.add_argument("--repetition-penalty", type=float, default=1.15)
    parser.add_argument("--no-repeat-ngram-size", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default=None)
    parser.add_argument(
        "--dtype",
        choices=("auto", "float32", "float16", "bfloat16"),
        default="auto",
        help="Model dtype override (use --dtype float16 on T4 sm_75).",
    )
    parser.add_argument("--python-timeout", type=float, default=3.0)
    parser.add_argument("--output-json", default=None)
    parser.add_argument("--output-md", default=None)
    return parser.parse_args(argv)


def _resolve_tokenizer_source(checkpoint: str, tokenizer_dir: str | None) -> str:
    if tokenizer_dir is not None:
        return str(tokenizer_dir)
    p = Path(checkpoint).expanduser()
    if p.is_dir():
        if (p / "tokenizer.json").is_file() or (p / "tokenizer_config.json").is_file():
            return str(p)
        if (p.parent / "tokenizer.json").is_file() or (p.parent / "tokenizer_config.json").is_file():
            return str(p.parent)
    return checkpoint


def _load_model_and_tokenizer(
    checkpoint: str,
    *,
    revision: str | None,
    tokenizer_dir: str | None,
    device: str,
    dtype_name: str = "auto",
):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok_src = _resolve_tokenizer_source(checkpoint, tokenizer_dir)
    tok_kwargs: dict[str, Any] = {}
    if revision is not None and not Path(tok_src).expanduser().is_dir():
        tok_kwargs["revision"] = revision
    tokenizer = AutoTokenizer.from_pretrained(tok_src, **tok_kwargs)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token

    if dtype_name == "float32":
        dtype = torch.float32
    elif dtype_name == "float16":
        dtype = torch.float16
    elif dtype_name == "bfloat16":
        dtype = torch.bfloat16
    else:
        dtype = torch.bfloat16 if device.startswith("cuda") and torch.cuda.is_bf16_supported() else torch.float32
    model_kwargs: dict[str, Any] = {"trust_remote_code": True, "torch_dtype": dtype}
    if revision is not None and not Path(checkpoint).expanduser().is_dir():
        model_kwargs["revision"] = revision
    try:
        model = AutoModelForCausalLM.from_pretrained(checkpoint, **model_kwargs)
    except Exception:
        from trainlm.model.trainlm.modeling_trainlm import TrainLMForCausalLM

        model = TrainLMForCausalLM.from_pretrained(checkpoint, torch_dtype=dtype)
    model = model.to(device)
    model.eval()
    return model, tokenizer


def _extract_python_code(text: str) -> str:
    if "```python" in text:
        body = text.split("```python", 1)[1]
        return body.split("```", 1)[0].strip()
    if "```" in text:
        return text.split("```", 1)[0].strip()
    return text.strip()


def run_python_assertion(code: str, assertion_code: str, *, timeout: float = 3.0) -> bool:
    script = f"{code}\n\n{assertion_code}\n"
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode == 0
    except subprocess.TimeoutExpired:
        return False


def _extract_last_number(text: str) -> str | None:
    matches = re.findall(r"-?\d+(?:\.\d+)?", text)
    return matches[-1] if matches else None


def _generate_text(model: Any, tokenizer: Any, prompt: str, args: argparse.Namespace, device: str) -> tuple[str, int, float]:
    import torch

    torch.manual_seed(int(args.seed))
    encoded = tokenizer(prompt, return_tensors="pt")
    encoded.pop("token_type_ids", None)
    encoded = {k: v.to(device) for k, v in encoded.items()}
    prompt_len = int(encoded["input_ids"].shape[-1])
    do_sample = float(args.temperature) > 0.0
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": int(args.max_new_tokens),
        "do_sample": do_sample,
        "repetition_penalty": float(args.repetition_penalty),
        "no_repeat_ngram_size": int(args.no_repeat_ngram_size),
        "use_cache": True,
        "pad_token_id": tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0,
        "eos_token_id": tokenizer.eos_token_id if tokenizer.eos_token_id is not None else 1,
    }
    if do_sample:
        gen_kwargs["temperature"] = float(args.temperature)
        gen_kwargs["top_p"] = float(args.top_p)

    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(**encoded, **gen_kwargs)
    if device.startswith("cuda") and torch.cuda.is_available():
        torch.cuda.synchronize()
    elapsed = max(1e-6, time.perf_counter() - t0)
    new_ids = out[0, prompt_len:]
    return tokenizer.decode(new_ids, skip_special_tokens=True), int(new_ids.shape[-1]), elapsed


def _eval_domain_loss(model: Any, tokenizer: Any, samples_by_domain: dict[str, list[str]], device: str) -> dict[str, dict[str, float]]:
    import torch

    metrics: dict[str, dict[str, float]] = {}
    for domain, texts in samples_by_domain.items():
        losses: list[float] = []
        for text in texts:
            enc = tokenizer(text, return_tensors="pt", truncation=True, max_length=2048)
            enc.pop("token_type_ids", None)
            input_ids = enc["input_ids"].to(device)
            if input_ids.shape[-1] < 2:
                continue
            with torch.no_grad():
                out = model(input_ids=input_ids, labels=input_ids, use_cache=False)
            if out.loss is not None and torch.isfinite(out.loss):
                losses.append(float(out.loss.detach().item()))
        mean_loss = sum(losses) / len(losses) if losses else float("nan")
        ppl = math.exp(min(mean_loss, 20.0)) if math.isfinite(mean_loss) else float("nan")
        metrics[domain] = {"loss": round(mean_loss, 4), "ppl": round(ppl, 2), "n": len(losses)}
    return metrics


def _load_domain_samples(eval_jsonl: str | None) -> dict[str, list[str]]:
    if eval_jsonl is None:
        return DEFAULT_DOMAIN_SAMPLES
    grouped: dict[str, list[str]] = defaultdict(list)
    for line in Path(eval_jsonl).expanduser().read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        grouped[str(row["domain"])].append(str(row["text"]))
    return dict(grouped)


def evaluate_checkpoint(checkpoint: str, args: argparse.Namespace, device: str) -> dict[str, Any]:
    from trainlm.qna.tool_loop import ToolLoopRunner

    model, tokenizer = _load_model_and_tokenizer(
        checkpoint,
        revision=args.revision,
        tokenizer_dir=args.tokenizer_dir,
        device=device,
        dtype_name=str(getattr(args, "dtype", "auto")),
    )
    samples_by_domain = _load_domain_samples(args.eval_jsonl)
    domain_metrics = _eval_domain_loss(model, tokenizer, samples_by_domain, device)

    total_tokens = 0
    total_time = 0.0

    # (b) Standalone Python pass@1
    py_passed = 0
    for task in DEFAULT_PYTHON_TASKS:
        gen, n_tok, dt = _generate_text(model, tokenizer, task["prompt"], args, device)
        total_tokens += n_tok
        total_time += dt
        if run_python_assertion(_extract_python_code(gen), task["test"], timeout=args.python_timeout):
            py_passed += 1

    # (b) Standalone arithmetic exact-match
    math_passed = 0
    for task in DEFAULT_MATH_TASKS:
        gen, n_tok, dt = _generate_text(model, tokenizer, task["prompt"], args, device)
        total_tokens += n_tok
        total_time += dt
        if _extract_last_number(gen) == task["answer"]:
            math_passed += 1

    # (c) System accuracy: Model + ToolLoopRunner
    runner = ToolLoopRunner(model, tokenizer, max_new_tokens=args.max_new_tokens, device=device)
    tool_math_passed = 0
    for task in DEFAULT_MATH_TASKS:
        t0 = time.perf_counter()
        res = runner.run(task["prompt"])
        total_time += max(1e-6, time.perf_counter() - t0)
        if _extract_last_number(res.text) == task["answer"]:
            tool_math_passed += 1

    return {
        "checkpoint": checkpoint,
        "revision": args.revision,
        "decoding": {
            "temperature": args.temperature,
            "top_p": args.top_p,
            "repetition_penalty": args.repetition_penalty,
            "no_repeat_ngram_size": args.no_repeat_ngram_size,
            "seed": args.seed,
        },
        "domain_validation": domain_metrics,
        "standalone": {
            "python_pass_at_1": round(py_passed / max(1, len(DEFAULT_PYTHON_TASKS)), 4),
            "math_exact_match": round(math_passed / max(1, len(DEFAULT_MATH_TASKS)), 4),
        },
        "system_tool_loop": {
            "math_exact_match": round(tool_math_passed / max(1, len(DEFAULT_MATH_TASKS)), 4),
        },
        "throughput_tok_per_s": round(total_tokens / max(1e-6, total_time), 2),
    }


def format_markdown_report(results: list[dict[str, Any]]) -> str:
    lines = ["# TrainLM Controlled Baseline Report", ""]
    for r in results:
        lines.append(f"## `{r['checkpoint']}`")
        lines.append(f"- **Throughput:** `{r['throughput_tok_per_s']} tok/s`")
        lines.append(f"- **Standalone:** Python pass@1=`{r['standalone']['python_pass_at_1']}`, Math EM=`{r['standalone']['math_exact_match']}`")
        lines.append(f"- **System (Model + ToolLoopRunner):** Math EM=`{r['system_tool_loop']['math_exact_match']}`")
        lines.append("- **Domain Validation:** " + ", ".join(f"{k}: loss={v['loss']} (ppl={v['ppl']})" for k, v in r["domain_validation"].items()))
        lines.append("")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    import torch

    args = parse_args(argv)
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    results = [evaluate_checkpoint(ckpt, args, device) for ckpt in args.checkpoints]
    md = format_markdown_report(results)
    print(md, flush=True)
    if args.output_json:
        out_j = Path(args.output_json).expanduser().resolve()
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    if args.output_md:
        out_m = Path(args.output_md).expanduser().resolve()
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(md, encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
