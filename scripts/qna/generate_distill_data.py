"""Fetch raw coding/math/doc corpora and generate teacher distillation traces for DataClean."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
from typing import Any
import urllib.request

ALLOWED_CODE_LANGS = {"python", "typescript", "rust", "bash", "sql"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build raw multi-domain JSONL and teacher distillation traces for dataclean_pipeline.py."
    )
    parser.add_argument("--output-jsonl", required=True, help="Output raw JSONL path.")
    parser.add_argument("--max-code", type=int, default=1000)
    parser.add_argument("--max-reasoning-code", type=int, default=500)
    parser.add_argument("--max-math", type=int, default=500)
    parser.add_argument("--max-docs", type=int, default=500)
    parser.add_argument("--api-base", default=None, help="OpenAI-compatible vLLM/SGLang base URL (e.g. http://localhost:8000/v1).")
    parser.add_argument("--teacher-model", default="Qwen/Qwen3-32B")
    parser.add_argument("--api-key", default="EMPTY")
    parser.add_argument("--concurrency", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=512)
    parser.add_argument("--hf-token", default=None)
    parser.add_argument("--dry-run", action="store_true", help="Generate synthetic multi-domain JSONL offline (with intentional malformed/contaminated rows).")
    return parser.parse_args(argv)


def _call_openai_chat(
    api_base: str,
    model: str,
    prompt: str,
    *,
    api_key: str = "EMPTY",
    max_tokens: int = 512,
    timeout: float = 60.0,
) -> str:
    url = api_base.rstrip("/") + "/chat/completions"
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": int(max_tokens),
            "temperature": 0.7,
            "top_p": 0.80,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    return str(body["choices"][0]["message"]["content"])


def generate_teacher_batch(
    prompts: list[dict[str, Any]],
    *,
    api_base: str | None,
    teacher_model: str,
    api_key: str = "EMPTY",
    concurrency: int = 8,
    max_new_tokens: int = 512,
) -> list[dict[str, Any]]:
    """Generate teacher completions via vLLM/SGLang HTTP endpoint or local HF fallback."""
    if not prompts:
        return []
    results: list[dict[str, Any]] = []
    if api_base:
        with ThreadPoolExecutor(max_workers=max(1, int(concurrency))) as pool:
            futs = {
                pool.submit(
                    _call_openai_chat,
                    api_base,
                    teacher_model,
                    p["prompt"],
                    api_key=api_key,
                    max_tokens=max_new_tokens,
                ): p
                for p in prompts
            }
            for fut in as_completed(futs):
                item = dict(futs[fut])
                item["text"] = fut.result().rstrip() + "</s>"
                results.append(item)
        return results

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(teacher_model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        teacher_model, torch_dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
    )
    model.eval()
    for p in prompts:
        enc = tok(p["prompt"], return_tensors="pt")
        enc.pop("token_type_ids", None)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        with torch.no_grad():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.7, top_p=0.80)
        new_ids = out[0, enc["input_ids"].shape[-1] :]
        item = dict(p)
        item["text"] = tok.decode(new_ids, skip_special_tokens=True).rstrip() + "</s>"
        results.append(item)
    return results


def fetch_hf_domain_records(args: argparse.Namespace) -> list[dict[str, Any]]:
    """Stream raw records from Stack-Edu, OpenCodeReasoning, FineMath/OpenMathReasoning, and FineWeb-Edu."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError("Streaming HF datasets requires 'datasets' (pip install datasets).") from exc

    records: list[dict[str, Any]] = []
    kw = {"streaming": True, "token": args.hf_token} if args.hf_token else {"streaming": True}

    # 1. Core code: HuggingFaceTB/stack-edu
    if args.max_code > 0:
        count = 0
        for row in load_dataset("HuggingFaceTB/stack-edu", split="train", **kw):
            lang = str(row.get("language") or row.get("lang") or "python").lower()
            if lang not in ALLOWED_CODE_LANGS:
                continue
            text = str(row.get("content") or row.get("text") or "").strip()
            if not text:
                continue
            records.append({"domain": "core_code", "language": lang, "text": text})
            count += 1
            if count >= args.max_code:
                break

    # 2. Reasoning code & diffs: nvidia/OpenCodeReasoning (split_0)
    if args.max_reasoning_code > 0:
        count = 0
        for row in load_dataset("nvidia/OpenCodeReasoning", split="split_0", **kw):
            inp = str(row.get("input") or "").strip()
            sol = str(row.get("output") or row.get("solution") or "").strip()
            if not (inp and sol):
                continue
            records.append(
                {
                    "domain": "teacher_code",
                    "language": "python",
                    "text": f"# {inp}\n{sol}",
                    "code": sol,
                }
            )
            count += 1
            if count >= args.max_reasoning_code:
                break

    # 3. Math & derivations: HuggingFaceTB/finemath + nvidia/OpenMathReasoning
    if args.max_math > 0:
        half = max(1, args.max_math // 2)
        count = 0
        for row in load_dataset("HuggingFaceTB/finemath", "finemath-4plus", split="train", **kw):
            text = str(row.get("text") or "").strip()
            if text:
                records.append({"domain": "math_reasoning", "text": text})
                count += 1
                if count >= half:
                    break
        count2 = 0
        for row in load_dataset("nvidia/OpenMathReasoning", split="cot", **kw):
            prob = str(row.get("problem") or "").strip()
            sol = str(row.get("generated_solution") or row.get("solution") or "").strip()
            ans = row.get("expected_answer")
            if prob and sol:
                rec: dict[str, Any] = {"domain": "math_reasoning", "text": f"{prob}\n{sol}"}
                if ans is not None:
                    rec["expected_answer"] = str(ans)
                records.append(rec)
                count2 += 1
                if count2 >= (args.max_math - half):
                    break

    # 4. Technical docs: HuggingFaceFW/fineweb-edu (score >= 4)
    if args.max_docs > 0:
        count = 0
        for row in load_dataset("HuggingFaceFW/fineweb-edu", split="train", **kw):
            score = row.get("score") or row.get("int_score") or 0
            if float(score) < 4.0:
                continue
            text = str(row.get("text") or "").strip()
            if text:
                records.append({"domain": "tech_docs_and_tools", "text": text, "edu_score": float(score)})
                count += 1
                if count >= args.max_docs:
                    break

    return records


def build_dry_run_records() -> list[dict[str, Any]]:
    """Build deterministic synthetic multi-domain JSONL (including invalid/contaminated rows for filtering)."""
    rows: list[dict[str, Any]] = []
    # Valid core_code (>= 6 lines so FIM transform exercises cleanly)
    for i in range(6):
        rows.append(
            {
                "domain": "core_code",
                "language": "python",
                "text": (
                    f"def compute_sum_{i}(items: list[int]) -> int:\n"
                    f"    total = 0\n"
                    f"    for val in items:\n"
                    f"        if val > 0:\n"
                    f"            total += val\n"
                    f"    return total\n"
                ),
            }
        )
    # Valid teacher_code with unit test
    for i in range(4):
        rows.append(
            {
                "domain": "teacher_code",
                "language": "python",
                "text": f"def double_{i}(x: int) -> int:\n    return x * 2\n",
                "test": f"assert double_{i}(5) == 10",
            }
        )
    # Valid math_reasoning
    for i in range(4):
        ans = 10 + i
        rows.append(
            {
                "domain": "math_reasoning",
                "text": f"Compute 5 + {5 + i}. Step 1: 5 + {5 + i} = {ans}.",
                "expected_answer": str(ans),
            }
        )
    # Valid tech_docs_and_tools (docs + ToolLoopRunner traces with </s>)
    rows.append(
        {
            "domain": "tech_docs_and_tools",
            "text": "FlashAttention tiles Q, K, V in SRAM to avoid materializing the full attention matrix in HBM.",
            "edu_score": 4.5,
        }
    )
    rows.append(
        {
            "domain": "tech_docs_and_tools",
            "is_tool_trace": True,
            "text": (
                "<|user|>How many r's in strawberry?<|end|>\n"
                "<|assistant|><|tool_call|>print('strawberry'.count('r'))</|tool_call|>"
                "<|tool_obs|>3</|tool_obs|>There are 3 r's in strawberry.</s>"
            ),
        }
    )
    # Intentional bad / contaminated rows to exercise dataclean_pipeline.py
    rows.append({"domain": "core_code", "language": "python", "text": "def bad_syntax(:"})
    rows.append({"domain": "core_code", "language": "python", "text": "   "})
    rows.append(
        {
            "domain": "tech_docs_and_tools",
            "is_tool_trace": True,
            "text": "<|user|>Hi<|assistant|>Missing stop token",
        }
    )
    return rows


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.dry_run:
        records = build_dry_run_records()
    else:
        records = fetch_hf_domain_records(args)
        if args.api_base:
            tool_prompts = [
                {
                    "domain": "tech_docs_and_tools",
                    "is_tool_trace": True,
                    "prompt": "Solve 37 * 43 using <|tool_call|>python and end with </s>.",
                }
            ]
            records.extend(
                generate_teacher_batch(
                    tool_prompts,
                    api_base=args.api_base,
                    teacher_model=args.teacher_model,
                    api_key=args.api_key,
                    concurrency=args.concurrency,
                    max_new_tokens=args.max_new_tokens,
                )
            )

    out_path = Path(args.output_jsonl).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        "\n".join(json.dumps(r) for r in records) + ("\n" if records else ""),
        encoding="utf-8",
    )
    print(f"[generate_distill_data] wrote {len(records)} raw records -> {out_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
