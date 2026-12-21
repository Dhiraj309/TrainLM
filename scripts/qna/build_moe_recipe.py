"""Canonical tokenizer-agnostic MoE distillation/SFT/RL recipe builder.

Builds four disjoint, schema-validated JSONL splits under ``--out-dir``:
- ``calib_set.jsonl``: MoE calibration sequences for ``collect_moe_stats.py``
- ``kd_mix.jsonl``: Online Forward-KL / KD training corpus
- ``sft_mix.jsonl``: Clean multi-turn SFT / tool-use / restraint corpus
- ``rl_prompts.jsonl``: Strictly prompt-disjoint RL / ExOPD / SDPO / GRPO prompts

Optional HF dependencies (``datasets``, ``huggingface_hub``) are lazy-imported only
when streaming live Hugging Face datasets. Use ``--mock-local-dir`` or
``--synthetic-smoke`` for offline CPU execution.
"""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
import hashlib
import json
from pathlib import Path
import random
import re
import sys
from typing import Any

PROFILE_WEIGHTS: dict[str, dict[str, float]] = {
    "balanced": {
        "code_exec": 0.40,
        "swe_smith": 0.15,
        "math_cot": 0.15,
        "tool_agentic": 0.15,
        "if_nothink": 0.15,
    },
    "reasoning": {
        "code_exec": 0.30,
        "swe_smith": 0.15,
        "math_cot": 0.35,
        "tool_agentic": 0.10,
        "if_nothink": 0.10,
    },
    "agentic": {
        "code_exec": 0.25,
        "swe_smith": 0.25,
        "math_cot": 0.10,
        "tool_agentic": 0.30,
        "if_nothink": 0.10,
    },
}

SOURCE_METADATA: dict[str, dict[str, str]] = {
    "opencodeinstruct": {
        "repo_id": "nvidia/OpenCodeInstruct",
        "domain": "code_exec",
        "license": "cc-by-4.0",
    },
    "swe_smith_py": {
        "repo_id": "SWE-bench/SWE-smith-py",
        "domain": "swe_smith",
        "license": "mit",
    },
    "openmathinstruct2": {
        "repo_id": "nvidia/OpenMathInstruct-2",
        "domain": "math_cot",
        "license": "cc-by-4.0",
    },
    "swallow_nemotron": {
        "repo_id": "tokyotech-llm/Swallow-Nemotron-Post-Training-Dataset-v1",
        "domain": "math_cot",
        "license": "cc-by-4.0",
    },
    "nemotron_agentic": {
        "repo_id": "nvidia/Nemotron-SFT-Agentic-v4",
        "domain": "tool_agentic",
        "license": "cc-by-4.0",
    },
    "when2call": {
        "repo_id": "nvidia/When2Call",
        "domain": "tool_agentic",
        "license": "cc-by-4.0",
    },
    "smoltalk2": {
        "repo_id": "HuggingFaceTB/smoltalk2",
        "domain": "if_nothink",
        "license": "apache-2.0",
    },
    "puzzle_kd": {
        "repo_id": "nvidia/Puzzle-KD-Nemotron-Post-Training-Dataset-v2",
        "domain": "code_exec",
        "license": "cc-by-4.0",
    },
}

IRRELEVANT_DISTRACTOR_TOOLS: tuple[dict[str, Any], ...] = (
    {
        "type": "function",
        "function": {
            "name": "get_local_weather",
            "description": "Retrieve current weather conditions for a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "lookup_stock_quote",
            "description": "Fetch the latest delayed stock ticker quote.",
            "parameters": {
                "type": "object",
                "properties": {"ticker": {"type": "string"}},
                "required": ["ticker"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "list_calendar_events",
            "description": "List upcoming calendar events for a given ISO date.",
            "parameters": {
                "type": "object",
                "properties": {"date": {"type": "string"}},
                "required": ["date"],
            },
        },
    },
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL | re.IGNORECASE)
_XML_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_LEGACY_TOOL_CALL_RE = re.compile(r"<\|(?:python|search|tool_call)\|>(.*?)</\|(?:python|search|tool_call)\|>", re.DOTALL)
_PASSING_STATUS_TOKENS = {"pass", "passed", "passing", "success", "succeeded", "ok", "true", "1", "all_passed"}
_FAILING_STATUS_TOKENS = {"fail", "failed", "error", "timeout", "syntax_error", "runtime_error", "false", "0"}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build canonical tokenizer-agnostic calib/kd/sft/rl_prompts JSONL recipe splits."
    )
    parser.add_argument(
        "--profile",
        default="balanced",
        choices=tuple(PROFILE_WEIGHTS.keys()),
        help="Domain mix profile (default: balanced = 40%% code / 15%% SWE-smith / 15%% math / 15%% tool / 15%% IF).",
    )
    parser.add_argument("--out-dir", required=True, help="Output directory for canonical JSONL splits.")
    parser.add_argument(
        "--mock-local-dir",
        default=None,
        help="Optional local directory containing mock *.jsonl source files (offline CPU mode).",
    )
    parser.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Generate deterministic synthetic multi-source corpus offline (no HF downloads).",
    )
    parser.add_argument("--max-calib", type=int, default=512, help="Max calibration rows (default: 512).")
    parser.add_argument("--max-kd", type=int, default=20000, help="Max KD mix rows (default: 20000).")
    parser.add_argument("--max-sft", type=int, default=10000, help="Max SFT mix rows (default: 10000).")
    parser.add_argument("--max-rl", type=int, default=2000, help="Max disjoint RL prompt rows (default: 2000).")
    parser.add_argument(
        "--max-tokens-approx",
        type=int,
        default=3000,
        help="Drop rows whose approx token count (chars/4) exceeds this cap (default: 3000; never truncates mid-code).",
    )
    parser.add_argument(
        "--max-chars",
        type=int,
        default=12000,
        help="Hard character ceiling per row; oversized rows are dropped instead of truncated (default: 12000).",
    )
    parser.add_argument(
        "--irrelevant-tool-rate",
        type=float,
        default=0.12,
        help="Fraction of non-tool SFT/tool rows injected with irrelevant distractor tools for restraint (default: 0.12).",
    )
    parser.add_argument(
        "--keep-reasoning",
        action="store_true",
        help="Keep reasoning_content / <think> traces (default: stripped for non-reasoning profiles).",
    )
    parser.add_argument(
        "--use-swallow-nemotron",
        action="store_true",
        help="Include optional tokyotech-llm/Swallow-Nemotron-Post-Training-Dataset-v1 (medium effort, length-capped).",
    )
    parser.add_argument(
        "--use-puzzle-kd",
        action="store_true",
        help="Include optional nvidia/Puzzle-KD-Nemotron-Post-Training-Dataset-v2 in KD mix.",
    )
    parser.add_argument(
        "--eval-jsonl",
        default=None,
        help="Optional held-out eval JSONL whose prompt SHA-1 hashes are excluded from all splits.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed (default: 42).")
    parser.add_argument("--hf-token", default=None, help="Optional HF Hub token for live streaming.")
    return parser.parse_args(argv)


def prompt_sha1(prompt_text: str) -> str:
    """Compute canonical normalized SHA-1 digest of a prompt for strict disjointness checks."""
    normalized = " ".join(str(prompt_text).strip().lower().split())
    return hashlib.sha1(normalized.encode("utf-8")).hexdigest()


def extract_primary_prompt(row: Mapping[str, Any]) -> str:
    """Extract the first user prompt from canonical ``messages`` or direct ``prompt``/``text``."""
    messages = row.get("messages")
    if isinstance(messages, list):
        for msg in messages:
            if isinstance(msg, Mapping) and str(msg.get("role", "")).lower() == "user":
                content = str(msg.get("content", "")).strip()
                if content:
                    return content
    for key in ("prompt", "input", "problem", "question", "text"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return ""


def strip_reasoning_content(text: str) -> tuple[str, bool]:
    """Strip ``<think>...</think>`` blocks and report whether reasoning markers were present."""
    raw = str(text)
    if "<think>" in raw.lower():
        cleaned = _THINK_BLOCK_RE.sub("", raw).strip()
        if "</think>" in cleaned.lower():
            cleaned = cleaned.split("</think>", 1)[-1].strip()
        return cleaned, True
    return raw.strip(), False


def is_passing_opencode_row(row: Mapping[str, Any]) -> bool:
    """Verify ``nvidia/OpenCodeInstruct`` row satisfies ``average_test_score == 1.0`` and passing status."""
    score = row.get("average_test_score")
    if score is None:
        return False
    try:
        if abs(float(score) - 1.0) > 1e-6:
            return False
    except (TypeError, ValueError):
        return False

    status = row.get("tests_execution_status")
    if status is None:
        return True
    if isinstance(status, bool):
        return status
    if isinstance(status, (list, tuple)):
        if not status:
            return False
        return all(str(s).strip().lower() in _PASSING_STATUS_TOKENS for s in status)
    if isinstance(status, Mapping):
        if not status:
            return False
        vals = [str(v).strip().lower() for v in status.values()]
        return all(v in _PASSING_STATUS_TOKENS for v in vals)
    st_str = str(status).strip().lower()
    if any(tok in st_str for tok in _FAILING_STATUS_TOKENS):
        return False
    return st_str in _PASSING_STATUS_TOKENS or "pass" in st_str


def _validate_json_arguments(raw_args: Any) -> bool:
    if isinstance(raw_args, Mapping):
        return True
    if not isinstance(raw_args, str):
        return False
    s = raw_args.strip()
    if not s:
        return False
    try:
        parsed = json.loads(s)
        return isinstance(parsed, (dict, list))
    except json.JSONDecodeError:
        return False


def _validate_inline_tool_calls(content: str) -> tuple[bool, str | None, bool]:
    """Inspect assistant content for XML/JSON/TrainLM tool calls and validate arguments.

    Returns ``(ok, error_reason, has_tool_call)``.
    """
    has_open = "<tool_call>" in content
    has_close = "</tool_call>" in content
    if has_open != has_close:
        return False, "unbalanced_tool_call_tags", True

    found_any = False
    for match in _XML_TOOL_CALL_RE.finditer(content):
        found_any = True
        payload = match.group(1).strip()
        if not payload:
            return False, "empty_tool_call_payload", True
        if payload.startswith("{"):
            try:
                parsed = json.loads(payload)
            except json.JSONDecodeError:
                return False, "malformed_json_tool_call", True
            if not isinstance(parsed, dict) or not (parsed.get("name") or parsed.get("function")):
                return False, "missing_tool_name_in_json", True
            if "arguments" in parsed and isinstance(parsed["arguments"], str):
                if not _validate_json_arguments(parsed["arguments"]):
                    return False, "malformed_json_tool_arguments", True
        elif "<function=" in payload:
            if "</function>" not in payload:
                return False, "unclosed_xml_function_tag", True
        else:
            return False, "unrecognized_tool_call_payload", True

    if _LEGACY_TOOL_CALL_RE.search(content):
        found_any = True
    return True, None, found_any


def validate_canonical_messages(messages: Sequence[Mapping[str, Any]]) -> tuple[bool, str | None]:
    """Validate multi-turn message structure; reject unresolved tool calls or malformed JSON args."""
    if not isinstance(messages, Sequence) or len(messages) < 2:
        return False, "too_few_turns"

    roles = [str(m.get("role", "")).strip().lower() for m in messages if isinstance(m, Mapping)]
    if "user" not in roles or "assistant" not in roles:
        return False, "missing_user_or_assistant"

    pending_tool_call = False
    for idx, msg in enumerate(messages):
        if not isinstance(msg, Mapping):
            return False, "non_mapping_message"
        role = str(msg.get("role", "")).strip().lower()
        content = str(msg.get("content") or "")
        tool_calls = msg.get("tool_calls")

        if role == "assistant":
            has_structured_call = isinstance(tool_calls, list) and len(tool_calls) > 0
            if has_structured_call:
                for tc in tool_calls:
                    if not isinstance(tc, Mapping):
                        return False, "malformed_tool_call_entry"
                    fn = tc.get("function") if isinstance(tc.get("function"), Mapping) else tc
                    name = fn.get("name")
                    if not isinstance(name, str) or not name.strip():
                        return False, "missing_tool_call_name"
                    if "arguments" in fn and not _validate_json_arguments(fn["arguments"]):
                        return False, "malformed_json_tool_arguments"
            ok_inline, err_inline, has_inline_call = _validate_inline_tool_calls(content)
            if not ok_inline:
                return False, err_inline
            if has_structured_call or has_inline_call:
                pending_tool_call = True
            else:
                if not content.strip():
                    return False, "empty_assistant_turn"
                pending_tool_call = False
        elif role in {"tool", "tool_out", "tool_response"}:
            if idx == len(messages) - 1:
                return False, "ends_on_tool_response_without_assistant"
            pending_tool_call = False
        elif role in {"user", "system"}:
            if idx == len(messages) - 1:
                return False, "ends_on_non_assistant_turn"

    if pending_tool_call:
        return False, "unresolved_trailing_tool_call"
    if roles[-1] != "assistant":
        return False, "last_turn_not_assistant"
    return True, None


def row_approx_tokens_and_chars(messages: Sequence[Mapping[str, Any]], tools: Sequence[Any] = ()) -> tuple[int, int]:
    """Estimate character and approximate token count (``chars // 4``) without a model tokenizer."""
    total_chars = 0
    for msg in messages:
        total_chars += len(str(msg.get("content") or ""))
        if msg.get("tool_calls"):
            total_chars += len(json.dumps(msg["tool_calls"], ensure_ascii=False))
    if tools:
        total_chars += len(json.dumps(tools, ensure_ascii=False))
    approx_tokens = (total_chars + 3) // 4
    return approx_tokens, total_chars


def _normalize_single_record(
    raw: Mapping[str, Any],
    *,
    source_key: str,
    keep_reasoning: bool,
) -> dict[str, Any] | None:
    meta = SOURCE_METADATA.get(
        source_key,
        {"repo_id": str(raw.get("source") or source_key), "domain": str(raw.get("domain") or "code_exec"), "license": str(raw.get("license") or "unknown")},
    )
    domain = str(raw.get("domain") or meta["domain"])
    source_name = str(raw.get("source") or meta["repo_id"])
    license_name = str(raw.get("license") or meta["license"])

    if source_key == "opencodeinstruct" and ("average_test_score" in raw or "tests_execution_status" in raw):
        if not is_passing_opencode_row(raw):
            return None

    tools = list(raw.get("tools") or []) if isinstance(raw.get("tools"), list) else []
    has_reasoning = bool(raw.get("has_reasoning", False))

    messages: list[dict[str, Any]] = []
    if isinstance(raw.get("messages"), list) and raw["messages"]:
        for m in raw["messages"]:
            if not isinstance(m, Mapping):
                continue
            role = str(m.get("role", "user")).strip().lower()
            if role == "tool_out":
                role = "tool"
            content = str(m.get("content") or "")
            if m.get("reasoning_content"):
                has_reasoning = True
                if keep_reasoning and role == "assistant" and "<think>" not in content.lower():
                    content = f"<think>\n{str(m['reasoning_content']).strip()}\n</think>\n{content}".strip()
            if not keep_reasoning and role == "assistant":
                content, had_think = strip_reasoning_content(content)
                has_reasoning = has_reasoning or had_think
            entry: dict[str, Any] = {"role": role, "content": content}
            if isinstance(m.get("tool_calls"), list) and m["tool_calls"]:
                entry["tool_calls"] = list(m["tool_calls"])
            messages.append(entry)
    else:
        user_text = (
            raw.get("input")
            or raw.get("prompt")
            or raw.get("problem")
            or raw.get("question")
            or raw.get("problem_statement")
            or ""
        )
        asst_text = (
            raw.get("output")
            or raw.get("solution")
            or raw.get("generated_solution")
            or raw.get("response")
            or raw.get("patch")
            or ""
        )
        user_s = str(user_text).strip()
        asst_s = str(asst_text).strip()
        if not (user_s and asst_s):
            return None
        if not keep_reasoning:
            asst_s, had_think = strip_reasoning_content(asst_s)
            has_reasoning = has_reasoning or had_think
        messages = [
            {"role": "user", "content": user_s},
            {"role": "assistant", "content": asst_s},
        ]

    if not keep_reasoning:
        has_reasoning = False

    row_out: dict[str, Any] = {
        "source": source_name,
        "domain": domain,
        "license": license_name,
        "tools": tools,
        "messages": messages,
        "has_reasoning": has_reasoning,
    }
    for opt_key in ("unit_tests", "reference_output", "expected_answer", "expected_tool", "should_call_tool"):
        if raw.get(opt_key) is not None:
            row_out[opt_key] = raw[opt_key]
    return row_out


def build_synthetic_smoke_sources(seed: int = 42) -> dict[str, list[dict[str, Any]]]:
    """Generate deterministic multi-source offline rows including malformed/oversized edge cases."""
    del seed
    sources: dict[str, list[dict[str, Any]]] = {k: [] for k in SOURCE_METADATA}

    # 1. OpenCodeInstruct (valid passing + failing row to verify filter + oversized row)
    for i in range(18):
        sources["opencodeinstruct"].append(
            {
                "source": "nvidia/OpenCodeInstruct",
                "domain": "code_exec",
                "license": "cc-by-4.0",
                "average_test_score": 1.0,
                "tests_execution_status": "passed",
                "input": f"Write a Python function add_k_{i}(x) that returns x + {i + 1}.",
                "output": f"def add_k_{i}(x: int) -> int:\n    return x + {i + 1}\n",
                "unit_tests": f"assert add_k_{i}(10) == {10 + i + 1}",
                "reference_output": str(10 + i + 1),
            }
        )
    sources["opencodeinstruct"].append(
        {
            "source": "nvidia/OpenCodeInstruct",
            "domain": "code_exec",
            "average_test_score": 0.5,
            "tests_execution_status": "failed",
            "input": "Broken code task that should be filtered out.",
            "output": "def broken(): pass",
        }
    )
    sources["opencodeinstruct"].append(
        {
            "source": "nvidia/OpenCodeInstruct",
            "domain": "code_exec",
            "average_test_score": 1.0,
            "tests_execution_status": "passed",
            "input": "Oversized code task that must be dropped rather than truncated.",
            "output": "x = 1\n" * 4000,
        }
    )

    # 2. SWE-smith-py
    for i in range(8):
        sources["swe_smith_py"].append(
            {
                "source": "SWE-bench/SWE-smith-py",
                "domain": "swe_smith",
                "license": "mit",
                "problem_statement": f"Fix off-by-one bug in slice_window_{i}(items, n).",
                "patch": f"def slice_window_{i}(items, n):\n    return items[:n]\n",
                "unit_tests": f"assert slice_window_{i}([1, 2, 3], 2) == [1, 2]",
                "reference_output": "[1, 2]",
            }
        )

    # 3. OpenMathInstruct-2
    for i in range(10):
        a, b = 12 + i, 3 + i
        ans = a * b
        sources["openmathinstruct2"].append(
            {
                "source": "nvidia/OpenMathInstruct-2",
                "domain": "math_cot",
                "license": "cc-by-4.0",
                "problem": f"Compute {a} * {b} concisely.",
                "generated_solution": f"{a} * {b} = {ans}.",
                "expected_answer": str(ans),
                "reference_output": str(ans),
            }
        )

    # 4. Nemotron-SFT-Agentic-v4 (clean tool call + reasoning_content stripping + 2 malformed rows)
    py_tool = {
        "type": "function",
        "function": {
            "name": "python",
            "description": "Execute Python code.",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
            },
        },
    }
    for i in range(8):
        val = (i + 2) * 7
        sources["nemotron_agentic"].append(
            {
                "source": "nvidia/Nemotron-SFT-Agentic-v4",
                "domain": "tool_agentic",
                "license": "cc-by-4.0",
                "tools": [py_tool],
                "should_call_tool": True,
                "expected_tool": "python",
                "expected_answer": str(val),
                "reference_output": str(val),
                "messages": [
                    {"role": "user", "content": f"Use Python to compute {i + 2} * 7."},
                    {
                        "role": "assistant",
                        "reasoning_content": "I should call python to multiply accurately.",
                        "content": f"<tool_call>\n<function=python>\n<parameter=code>print({i + 2} * 7)</parameter>\n</function>\n</tool_call>",
                    },
                    {"role": "tool", "content": str(val)},
                    {"role": "assistant", "content": f"The result is {val}."},
                ],
            }
        )
    # Quarantine case 1: unresolved trailing tool call
    sources["nemotron_agentic"].append(
        {
            "source": "nvidia/Nemotron-SFT-Agentic-v4",
            "domain": "tool_agentic",
            "tools": [py_tool],
            "messages": [
                {"role": "user", "content": "Unresolved call example."},
                {
                    "role": "assistant",
                    "content": "<tool_call>\n<function=python>\n<parameter=code>print(1)</parameter>\n</function>\n</tool_call>",
                },
            ],
        }
    )
    # Quarantine case 2: malformed JSON tool arguments
    sources["nemotron_agentic"].append(
        {
            "source": "nvidia/Nemotron-SFT-Agentic-v4",
            "domain": "tool_agentic",
            "tools": [py_tool],
            "messages": [
                {"role": "user", "content": "Malformed JSON arguments example."},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"function": {"name": "python", "arguments": "{bad json"}}],
                },
                {"role": "tool", "content": "error"},
                {"role": "assistant", "content": "Failed."},
            ],
        }
    )

    # 5. When2Call (direct-answer restraint examples)
    for i in range(6):
        sources["when2call"].append(
            {
                "source": "nvidia/When2Call",
                "domain": "tool_agentic",
                "license": "cc-by-4.0",
                "tools": [IRRELEVANT_DISTRACTOR_TOOLS[i % len(IRRELEVANT_DISTRACTOR_TOOLS)]],
                "should_call_tool": False,
                "messages": [
                    {"role": "user", "content": f"What is the time complexity of binary search on {2 ** (i + 4)} sorted elements?"},
                    {"role": "assistant", "content": f"Binary search runs in O(log n) time, taking at most {i + 5} comparisons."},
                ],
            }
        )

    # 6. SmolTalk2 no_think (IF / JSONSchema)
    for i in range(10):
        sources["smoltalk2"].append(
            {
                "source": "HuggingFaceTB/smoltalk2",
                "domain": "if_nothink",
                "license": "apache-2.0",
                "messages": [
                    {"role": "user", "content": f"Return valid JSON with keys id={i} and status='ok'."},
                    {"role": "assistant", "content": json.dumps({"id": i, "status": "ok"})},
                ],
            }
        )

    return sources


def load_mock_local_sources(mock_dir: str | Path) -> dict[str, list[dict[str, Any]]]:
    """Load offline JSONL files from ``mock_dir`` keyed by source name."""
    root = Path(mock_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"--mock-local-dir does not exist: {root}")
    sources: dict[str, list[dict[str, Any]]] = {k: [] for k in SOURCE_METADATA}
    for path in sorted(root.glob("*.jsonl")):
        stem = path.stem.lower()
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                if not isinstance(row, Mapping):
                    continue
                key = stem if stem in sources else str(row.get("source_key") or "opencodeinstruct")
                if key not in sources:
                    sources[key] = []
                sources[key].append(dict(row))
    return sources


def stream_hf_sources(args: argparse.Namespace) -> dict[str, list[dict[str, Any]]]:
    """Lazy-import ``datasets`` and stream bounded raw rows from configured HF datasets."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "Live Hugging Face streaming requires 'datasets' (pip install datasets). "
            "Use --mock-local-dir or --synthetic-smoke for offline runs."
        ) from exc

    total_budget = max(100, int(args.max_calib) + int(args.max_kd) + int(args.max_sft) + int(args.max_rl))
    weights = PROFILE_WEIGHTS[args.profile]
    kw: dict[str, Any] = {"streaming": True}
    if args.hf_token:
        kw["token"] = args.hf_token

    def _take(repo_id: str, *, config: str | None = None, split: str = "train", limit: int) -> list[dict[str, Any]]:
        if limit <= 0:
            return []
        ds = load_dataset(repo_id, config, split=split, **kw) if config else load_dataset(repo_id, split=split, **kw)
        out: list[dict[str, Any]] = []
        for row in ds:
            out.append(dict(row))
            if len(out) >= limit:
                break
        return out

    oversample = 2
    sources: dict[str, list[dict[str, Any]]] = {k: [] for k in SOURCE_METADATA}
    sources["opencodeinstruct"] = _take(
        "nvidia/OpenCodeInstruct", limit=int(total_budget * weights["code_exec"] * oversample)
    )
    sources["swe_smith_py"] = _take(
        "SWE-bench/SWE-smith-py", limit=int(total_budget * weights["swe_smith"] * oversample)
    )
    math_cap = int(total_budget * weights["math_cot"] * oversample)
    sources["openmathinstruct2"] = _take("nvidia/OpenMathInstruct-2", limit=math_cap)
    if args.use_swallow_nemotron:
        sources["swallow_nemotron"] = _take(
            "tokyotech-llm/Swallow-Nemotron-Post-Training-Dataset-v1",
            limit=max(100, math_cap // 2),
        )
    tool_cap = int(total_budget * weights["tool_agentic"] * oversample)
    sources["nemotron_agentic"] = _take("nvidia/Nemotron-SFT-Agentic-v4", limit=max(50, int(tool_cap * 0.7)))
    sources["when2call"] = _take("nvidia/When2Call", limit=max(50, int(tool_cap * 0.3)))
    sources["smoltalk2"] = _take(
        "HuggingFaceTB/smoltalk2",
        config="SFT",
        split="smoltalk_smollm3_everyday_conversations_no_think",
        limit=int(total_budget * weights["if_nothink"] * oversample),
    )
    if args.use_puzzle_kd:
        sources["puzzle_kd"] = _take(
            "nvidia/Puzzle-KD-Nemotron-Post-Training-Dataset-v2",
            limit=max(200, int(args.max_kd * 0.5)),
        )
    return sources


def _inject_irrelevant_tool_restraint(
    rows: list[dict[str, Any]],
    *,
    rate: float,
    rng: random.Random,
) -> int:
    """Inject distractor tools into ``rate`` fraction of non-tool rows for tool-restraint training."""
    if rate <= 0.0:
        return 0
    eligible_idx = [
        i
        for i, r in enumerate(rows)
        if not r.get("tools")
        and not any(
            m.get("tool_calls") or "<tool_call>" in str(m.get("content", ""))
            for m in r.get("messages", [])
        )
    ]
    if not eligible_idx:
        return 0
    target = max(1, int(round(len(eligible_idx) * min(1.0, float(rate)))))
    chosen = rng.sample(eligible_idx, k=min(target, len(eligible_idx)))
    for idx in chosen:
        distractor = IRRELEVANT_DISTRACTOR_TOOLS[rng.randrange(len(IRRELEVANT_DISTRACTOR_TOOLS))]
        rows[idx]["tools"] = [distractor]
        rows[idx]["restraint_injected"] = True
        rows[idx]["should_call_tool"] = False
    return len(chosen)


def _to_rl_prompt_row(row: Mapping[str, Any], idx: int) -> dict[str, Any]:
    prompt = extract_primary_prompt(row)
    domain = str(row.get("domain") or "code_exec")
    has_tool = bool(row.get("expected_tool")) or any(
        m.get("tool_calls") or "<tool_call>" in str(m.get("content", ""))
        for m in row.get("messages", [])
    )
    if domain in {"code_exec", "swe_smith"} or row.get("expected_tool") == "python":
        category = "python" if has_tool or row.get("unit_tests") else "chat"
    elif row.get("expected_tool") == "search":
        category = "search"
    else:
        category = "chat"

    expected = row.get("expected_answer") or row.get("reference_output")
    if expected is None:
        # Derive fallback reference from final assistant turn
        for msg in reversed(row.get("messages", [])):
            if str(msg.get("role", "")).lower() == "assistant":
                expected = str(msg.get("content", "")).strip()
                break

    return {
        "id": f"rl_{idx:06d}",
        "category": category,
        "source": row["source"],
        "domain": domain,
        "license": row["license"],
        "tools": list(row.get("tools") or []),
        "messages": list(row["messages"]),
        "has_reasoning": bool(row.get("has_reasoning", False)),
        "prompt": prompt,
        "expected_answer": str(expected or ""),
        "expected_tool": row.get("expected_tool"),
        "unit_tests": row.get("unit_tests"),
        "reference_output": row.get("reference_output") or str(expected or ""),
    }


def _write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _load_eval_prompt_hashes(eval_jsonl: str | None) -> set[str]:
    if not eval_jsonl:
        return set()
    path = Path(eval_jsonl).expanduser().resolve()
    if not path.is_file():
        return set()
    hashes: set[str] = set()
    raw_text = path.read_text(encoding="utf-8").strip()
    if not raw_text:
        return hashes
    if path.suffix.lower() == ".json":
        data = json.loads(raw_text)
        items = data if isinstance(data, list) else data.get("items", [])
        for row in items:
            if isinstance(row, Mapping):
                p = extract_primary_prompt(row)
                if p:
                    hashes.add(prompt_sha1(p))
        return hashes
    for line in raw_text.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if isinstance(row, Mapping):
            p = extract_primary_prompt(row)
            if p:
                hashes.add(prompt_sha1(p))
    return hashes


def build_recipe_splits(
    raw_sources: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    profile: str = "balanced",
    max_calib: int = 512,
    max_kd: int = 20000,
    max_sft: int = 10000,
    max_rl: int = 2000,
    max_tokens_approx: int = 3000,
    max_chars: int = 12000,
    irrelevant_tool_rate: float = 0.12,
    keep_reasoning: bool = False,
    eval_prompt_hashes: set[str] | None = None,
    seed: int = 42,
) -> dict[str, Any]:
    """Normalize, filter, quarantine, weight-balance, and split into strictly disjoint datasets."""
    if profile not in PROFILE_WEIGHTS:
        raise ValueError(f"Unsupported profile={profile!r}; expected one of {tuple(PROFILE_WEIGHTS)}.")

    rng = random.Random(seed)
    blocked_hashes = set(eval_prompt_hashes or set())
    weights = PROFILE_WEIGHTS[profile]

    by_domain: dict[str, list[dict[str, Any]]] = {d: [] for d in weights}
    quarantined: list[dict[str, Any]] = []
    dropped_counts: Counter[str] = Counter()
    seen_prompt_hashes: set[str] = set(blocked_hashes)

    for src_key, raw_rows in raw_sources.items():
        for raw in raw_rows:
            norm = _normalize_single_record(raw, source_key=src_key, keep_reasoning=keep_reasoning)
            if norm is None:
                dropped_counts["source_filter"] += 1
                continue

            ok, reason = validate_canonical_messages(norm["messages"])
            if not ok:
                q_row = dict(norm)
                q_row["quarantine_reason"] = str(reason)
                quarantined.append(q_row)
                dropped_counts[f"quarantine:{reason}"] += 1
                continue

            approx_tok, total_chars = row_approx_tokens_and_chars(norm["messages"], norm["tools"])
            if approx_tok > int(max_tokens_approx) or total_chars > int(max_chars):
                dropped_counts["oversized_dropped"] += 1
                continue

            prompt = extract_primary_prompt(norm)
            if not prompt:
                dropped_counts["empty_prompt"] += 1
                continue
            p_hash = prompt_sha1(prompt)
            if p_hash in seen_prompt_hashes:
                dropped_counts["duplicate_or_eval_overlap"] += 1
                continue
            seen_prompt_hashes.add(p_hash)
            norm["_prompt_sha1"] = p_hash
            domain = norm["domain"]
            by_domain.setdefault(domain, []).append(norm)

    for rows in by_domain.values():
        rng.shuffle(rows)

    def _sample_weighted(pool_by_dom: dict[str, list[dict[str, Any]]], target_n: int) -> list[dict[str, Any]]:
        if target_n <= 0:
            return []
        avail = {d: r for d, r in pool_by_dom.items() if r}
        if not avail:
            return []
        total_w = sum(weights.get(d, 0.1) for d in avail)
        selected: list[dict[str, Any]] = []
        for d, rows in avail.items():
            share = max(1, int(round(target_n * (weights.get(d, 0.1) / total_w))))
            take = min(share, len(rows))
            selected.extend(rows[:take])
            pool_by_dom[d] = rows[take:]
        # Top up from remaining pool if rounding left room
        if len(selected) < target_n:
            leftovers = [r for rows in pool_by_dom.values() for r in rows]
            rng.shuffle(leftovers)
            need = min(target_n - len(selected), len(leftovers))
            taken_hashes = {r["_prompt_sha1"] for r in leftovers[:need]}
            selected.extend(leftovers[:need])
            for d in list(pool_by_dom.keys()):
                pool_by_dom[d] = [r for r in pool_by_dom[d] if r["_prompt_sha1"] not in taken_hashes]
        rng.shuffle(selected)
        return selected[:target_n]

    # Reserve strictly disjoint rl_prompts FIRST (preferring verifiable code/math/tool rows).
    rl_candidates: list[dict[str, Any]] = []
    non_rl_by_dom: dict[str, list[dict[str, Any]]] = {d: [] for d in by_domain}
    total_available = sum(len(v) for v in by_domain.values())
    rl_cap = min(int(max_rl), max(1, total_available // 5)) if total_available >= 5 else min(int(max_rl), max(0, total_available - 3))
    for d, rows in by_domain.items():
        verifiable = [
            r for r in rows if r.get("unit_tests") or r.get("expected_answer") or r.get("reference_output")
        ]
        other = [r for r in rows if r not in verifiable]
        ordered = verifiable + other
        want_d = max(1, int(round(rl_cap * weights.get(d, 0.1)))) if rl_cap > 0 and ordered else 0
        want_d = min(want_d, max(0, len(ordered) - 1)) if len(ordered) > 1 else 0
        rl_candidates.extend(ordered[:want_d])
        non_rl_by_dom[d] = ordered[want_d:]
    rng.shuffle(rl_candidates)
    rl_selected_raw = rl_candidates[:rl_cap] if rl_cap > 0 else []
    # Return any unused rl_candidates back to non_rl_by_dom
    for unused in rl_candidates[len(rl_selected_raw) :]:
        non_rl_by_dom.setdefault(unused["domain"], []).append(unused)

    rl_hashes = {r["_prompt_sha1"] for r in rl_selected_raw}

    # Partition remaining rows across calib_set, sft_mix, and kd_mix (all disjoint from rl_prompts).
    rem_total = sum(len(v) for v in non_rl_by_dom.values())
    # Keep sft_mix and kd_mix populated even on small synthetic corpora while staying disjoint from rl_prompts.
    sft_target = min(int(max_sft), max(1, rem_total // 2)) if rem_total >= 2 else rem_total
    sft_rows = _sample_weighted(non_rl_by_dom, sft_target)
    kd_rows = _sample_weighted(non_rl_by_dom, int(max_kd))
    if not kd_rows and sft_rows:
        kd_rows = [dict(r) for r in sft_rows]
    # Calib set samples from kd_mix + sft_mix (still strictly disjoint from rl_prompts).
    calib_pool = [dict(r) for r in (kd_rows + sft_rows)]
    rng.shuffle(calib_pool)
    calib_rows = calib_pool[: int(max_calib)]

    restraint_injected = _inject_irrelevant_tool_restraint(
        sft_rows, rate=float(irrelevant_tool_rate), rng=rng
    )

    def _strip_internal(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
        cleaned: list[dict[str, Any]] = []
        for r in rows:
            copy = {k: v for k, v in r.items() if not k.startswith("_")}
            cleaned.append(copy)
        return cleaned

    calib_out = _strip_internal(calib_rows)
    kd_out = _strip_internal(kd_rows)
    sft_out = _strip_internal(sft_rows)
    rl_out = [_to_rl_prompt_row(r, idx) for idx, r in enumerate(_strip_internal(rl_selected_raw))]

    # Hard invariant assertion: strict SHA-1 prompt disjointness between rl_prompts and sft/kd/eval.
    sft_kd_hashes = {prompt_sha1(extract_primary_prompt(r)) for r in (sft_out + kd_out)}
    rl_final_hashes = {prompt_sha1(extract_primary_prompt(r)) for r in rl_out}
    overlap_train = rl_final_hashes & sft_kd_hashes
    overlap_eval = (rl_final_hashes | sft_kd_hashes) & blocked_hashes
    if overlap_train:
        raise RuntimeError(f"Disjointness violation: {len(overlap_train)} prompts overlapped rl_prompts and sft/kd.")
    if overlap_eval:
        raise RuntimeError(f"Eval contamination violation: {len(overlap_eval)} prompts overlapped --eval-jsonl.")

    return {
        "calib_set": calib_out,
        "kd_mix": kd_out,
        "sft_mix": sft_out,
        "rl_prompts": rl_out,
        "quarantine": quarantined,
        "summary": {
            "profile": profile,
            "weights": weights,
            "counts": {
                "calib_set": len(calib_out),
                "kd_mix": len(kd_out),
                "sft_mix": len(sft_out),
                "rl_prompts": len(rl_out),
                "quarantined": len(quarantined),
            },
            "restraint_injected_sft": restraint_injected,
            "dropped": dict(dropped_counts),
            "disjoint_verified": True,
            "rl_unique_sha1": len(rl_final_hashes),
            "sft_kd_unique_sha1": len(sft_kd_hashes),
        },
    }


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.synthetic_smoke:
        raw_sources = build_synthetic_smoke_sources(seed=args.seed)
    elif args.mock_local_dir is not None:
        raw_sources = load_mock_local_sources(args.mock_local_dir)
    else:
        raw_sources = stream_hf_sources(args)

    eval_hashes = _load_eval_prompt_hashes(args.eval_jsonl)
    keep_reasoning = bool(args.keep_reasoning or args.profile == "reasoning")
    built = build_recipe_splits(
        raw_sources,
        profile=args.profile,
        max_calib=args.max_calib,
        max_kd=args.max_kd,
        max_sft=args.max_sft,
        max_rl=args.max_rl,
        max_tokens_approx=args.max_tokens_approx,
        max_chars=args.max_chars,
        irrelevant_tool_rate=args.irrelevant_tool_rate,
        keep_reasoning=keep_reasoning,
        eval_prompt_hashes=eval_hashes,
        seed=args.seed,
    )

    out_dir = Path(args.out_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out_dir / "calib_set.jsonl", built["calib_set"])
    _write_jsonl(out_dir / "kd_mix.jsonl", built["kd_mix"])
    _write_jsonl(out_dir / "sft_mix.jsonl", built["sft_mix"])
    _write_jsonl(out_dir / "rl_prompts.jsonl", built["rl_prompts"])
    if built["quarantine"]:
        _write_jsonl(out_dir / "quarantine.jsonl", built["quarantine"])
    (out_dir / "recipe_summary.json").write_text(
        json.dumps(built["summary"], indent=2) + "\n", encoding="utf-8"
    )
    print(f"[build_moe_recipe] {json.dumps(built['summary']['counts'])} -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
