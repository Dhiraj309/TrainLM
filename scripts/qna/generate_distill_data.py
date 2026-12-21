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

_CHAT_FORMAT_TAG_DEFAULTS: dict[str, dict[str, str]] = {
    "trainlm": {
        "tool_call_open": "<|tool_call|>",
        "tool_call_close": "</|tool_call|>",
        "tool_obs_open": "<|tool_obs|>",
        "tool_obs_close": "</|tool_obs|>",
        "stop_token": "</s>",
    },
    "olmoe_native": {
        "tool_call_open": "<|python|>",
        "tool_call_close": "</|python|>",
        "tool_obs_open": "<tool_output>\n",
        "tool_obs_close": "\n</tool_output>",
        "stop_token": "<|endoftext|>",
    },
    "qwen3_coder_xml": {
        "tool_call_open": "<tool_call>\n<function=python>\n<parameter=code>",
        "tool_call_close": "</parameter>\n</function>\n</tool_call>",
        "tool_obs_open": "<|im_end|>\n<|im_start|>user\n<tool_response>\n",
        "tool_obs_close": "\n</tool_response><|im_end|>\n<|im_start|>assistant\n",
        "stop_token": "<|im_end|>",
    },
}


def resolve_tool_tags(
    *,
    chat_format: str = "trainlm",
    tool_call_open: str | None = None,
    tool_call_close: str | None = None,
    tool_obs_open: str | None = None,
    tool_obs_close: str | None = None,
    stop_token: str | None = None,
) -> dict[str, str]:
    """Resolve configurable tool-call, tool-observation, and stop tags."""
    if chat_format not in _CHAT_FORMAT_TAG_DEFAULTS:
        raise ValueError(
            f"Unsupported chat_format={chat_format!r}; expected one of {tuple(_CHAT_FORMAT_TAG_DEFAULTS)}."
        )
    base = dict(_CHAT_FORMAT_TAG_DEFAULTS[chat_format])
    if tool_call_open is not None:
        base["tool_call_open"] = tool_call_open
    if tool_call_close is not None:
        base["tool_call_close"] = tool_call_close
    if tool_obs_open is not None:
        base["tool_obs_open"] = tool_obs_open
    if tool_obs_close is not None:
        base["tool_obs_close"] = tool_obs_close
    if stop_token is not None:
        base["stop_token"] = stop_token
    return base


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
    parser.add_argument(
        "--chat-format",
        default="trainlm",
        choices=("trainlm", "olmoe_native", "qwen3_coder_xml"),
        help="Tool-trace chat/tag format preset (default: trainlm).",
    )
    parser.add_argument("--tool-call-open", default=None, help="Override opening tool-call tag.")
    parser.add_argument("--tool-call-close", default=None, help="Override closing tool-call tag.")
    parser.add_argument("--tool-obs-open", default=None, help="Override opening tool-observation tag.")
    parser.add_argument("--tool-obs-close", default=None, help="Override closing tool-observation tag.")
    parser.add_argument("--stop-token", default=None, help="Override trailing turn stop token.")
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
    stop_token: str = "</s>",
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
                text = fut.result().rstrip()
                item["text"] = text if text.endswith(stop_token) else text + stop_token
                results.append(item)
        return results

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(teacher_model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        teacher_model, dtype=torch.bfloat16, device_map="auto", trust_remote_code=True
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
        text = tok.decode(new_ids, skip_special_tokens=True).rstrip()
        item["text"] = text if text.endswith(stop_token) else text + stop_token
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


def build_dry_run_records(
    *,
    chat_format: str = "trainlm",
    tool_call_open: str | None = None,
    tool_call_close: str | None = None,
    tool_obs_open: str | None = None,
    tool_obs_close: str | None = None,
    stop_token: str | None = None,
) -> list[dict[str, Any]]:
    """Build deterministic synthetic multi-domain JSONL (including invalid/contaminated rows for filtering)."""
    tags = resolve_tool_tags(
        chat_format=chat_format,
        tool_call_open=tool_call_open,
        tool_call_close=tool_call_close,
        tool_obs_open=tool_obs_open,
        tool_obs_close=tool_obs_close,
        stop_token=stop_token,
    )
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
    # Valid tech_docs_and_tools (docs + ToolLoopRunner traces in selected format)
    rows.append(
        {
            "domain": "tech_docs_and_tools",
            "text": "FlashAttention tiles Q, K, V in SRAM to avoid materializing the full attention matrix in HBM.",
            "edu_score": 4.5,
        }
    )
    tool_body = (
        f"{tags['tool_call_open']}print('strawberry'.count('r')){tags['tool_call_close']}"
        f"{tags['tool_obs_open']}3{tags['tool_obs_close']}"
        f"There are 3 r's in strawberry.{tags['stop_token']}"
    )
    if chat_format == "qwen3_coder_xml":
        trace_text = (
            "<|im_start|>user\nHow many r's in strawberry?<|im_end|>\n"
            f"<|im_start|>assistant\n{tool_body}"
        )
    elif chat_format == "olmoe_native":
        trace_text = (
            "<|endoftext|><|user|>\nHow many r's in strawberry?\n"
            f"<|assistant|>\n{tool_body}"
        )
    else:
        trace_text = f"<|user|>How many r's in strawberry?<|end|>\n<|assistant|>{tool_body}"
    rows.append(
        {
            "domain": "tech_docs_and_tools",
            "is_tool_trace": True,
            "text": trace_text,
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
    tags = resolve_tool_tags(
        chat_format=args.chat_format,
        tool_call_open=args.tool_call_open,
        tool_call_close=args.tool_call_close,
        tool_obs_open=args.tool_obs_open,
        tool_obs_close=args.tool_obs_close,
        stop_token=args.stop_token,
    )
    if args.dry_run:
        records = build_dry_run_records(
            chat_format=args.chat_format,
            tool_call_open=args.tool_call_open,
            tool_call_close=args.tool_call_close,
            tool_obs_open=args.tool_obs_open,
            tool_obs_close=args.tool_obs_close,
            stop_token=args.stop_token,
        )
    else:
        records = fetch_hf_domain_records(args)
        if args.api_base:
            tool_prompts = [
                {
                    "domain": "tech_docs_and_tools",
                    "is_tool_trace": True,
                    "prompt": (
                        f"Solve 37 * 43 using {tags['tool_call_open']}...{tags['tool_call_close']} "
                        f"and end with {tags['stop_token']}."
                    ),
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
                    stop_token=tags["stop_token"],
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
