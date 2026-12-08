"""Deterministic 100-question evaluation harness and grader for tool-using Q&A."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any

from .tool_loop import ToolLoopRunner, ToolLoopTrace
from .tools import MockSearchBackend, SearchBackend

DEFAULT_ABSTENTION_PHRASES: tuple[str, ...] = (
    "cannot verify",
    "cannot determine",
    "cannot confirm",
    "not provided",
    "not mentioned",
    "does not mention",
    "does not contain",
    "no information",
    "unable to confirm",
    "unable to determine",
    "insufficient information",
    "not specified",
    "unknown from the retrieved",
)

VALID_EVAL_CATEGORIES: tuple[str, ...] = (
    "live_fact",
    "python_trap",
    "distractor_abstention",
    "direct_chat",
)


@dataclass(frozen=True, slots=True)
class QnAItemGrade:
    item_id: str
    category: str
    passed: bool
    tool_matched: bool
    syntax_valid: bool
    abstention_ok: bool
    forbidden_hit: bool
    expected_matched: bool
    reason: str | None = None


def load_qna_eval_suite(
    path: str | Path = Path("benchmarks/qna_eval_100.json"),
) -> list[dict[str, Any]]:
    """Load and validate a TrainLM Q&A JSON evaluation suite."""
    target = Path(path).expanduser().resolve()
    payload = json.loads(target.read_text(encoding="utf-8"))
    items = payload.get("items") if isinstance(payload, dict) else payload
    if not isinstance(items, list) or not items:
        raise ValueError(f"Evaluation suite {target} must contain a non-empty 'items' list.")
    seen_ids: set[str] = set()
    for item in items:
        if not isinstance(item, Mapping):
            raise ValueError("Every Q&A eval item must be a JSON object.")
        item_id = str(item.get("id", ""))
        category = str(item.get("category", ""))
        if not item_id or item_id in seen_ids:
            raise ValueError(f"Duplicate or empty eval item id: {item_id!r}.")
        seen_ids.add(item_id)
        if category not in VALID_EVAL_CATEGORIES:
            raise ValueError(f"Unsupported category {category!r} in {item_id}.")
    return [dict(item) for item in items]


def build_mock_search_backend_for_item(item: Mapping[str, Any]) -> MockSearchBackend:
    """Build a deterministic MockSearchBackend scoped to a single eval item."""
    fixtures: dict[str, Sequence[Mapping[str, str]]] = {}
    results = list(item.get("mock_search_results") or [])
    if results:
        fixtures[str(item["prompt"])] = results
        query_hint = item.get("search_query")
        if query_hint:
            fixtures[str(query_hint)] = results
    return MockSearchBackend(fixtures, default_results=results)


def grade_qna_prediction(
    item: Mapping[str, Any],
    trace: ToolLoopTrace,
) -> QnAItemGrade:
    """Grade one ToolLoopTrace against the item's expected tool & grounding invariants."""
    item_id = str(item["id"])
    category = str(item["category"])
    required_tool = item.get("required_tool")
    used_tools = [ev.tool for ev in trace.events]

    if required_tool is None:
        tool_matched = len(used_tools) == 0
    else:
        tool_matched = required_tool in used_tools

    syntax_valid = (
        bool(trace.answer.strip())
        and "<|search|>" not in trace.answer
        and "</|search|>" not in trace.answer
        and "<|python|>" not in trace.answer
        and "</|python|>" not in trace.answer
        and "<|tool_out|>" not in trace.answer
        and all(bool(ev.query.strip()) and ev.ok for ev in trace.events)
    )

    answer_lower = trace.answer.lower()
    forbidden = [str(s).lower() for s in (item.get("forbidden_substrings") or [])]
    forbidden_hit = any(tok in answer_lower for tok in forbidden if tok)

    abstention_required = bool(item.get("abstention_required", False))
    if abstention_required:
        phrases = tuple(
            str(p).lower()
            for p in (item.get("abstention_phrases") or DEFAULT_ABSTENTION_PHRASES)
        )
        abstention_ok = any(p in answer_lower for p in phrases)
        expected_matched = abstention_ok and not forbidden_hit
    else:
        abstention_ok = True
        expected_all = [str(s).lower() for s in (item.get("expected_substrings") or [])]
        expected_any = [str(s).lower() for s in (item.get("expected_any_of") or [])]
        all_ok = all(s in answer_lower for s in expected_all if s)
        any_ok = True if not expected_any else any(s in answer_lower for s in expected_any if s)
        expected_matched = all_ok and any_ok and not forbidden_hit

    passed = tool_matched and syntax_valid and abstention_ok and not forbidden_hit and expected_matched
    reason = None
    if not passed:
        failures = []
        if not tool_matched:
            failures.append(f"tool_mismatch(expected={required_tool}, got={used_tools})")
        if not syntax_valid:
            failures.append("invalid_syntax_or_empty_answer")
        if forbidden_hit:
            failures.append("forbidden_distractor_hit")
        if not abstention_ok:
            failures.append("missing_abstention")
        if not expected_matched:
            failures.append("missing_expected_content")
        reason = ",".join(failures)

    return QnAItemGrade(
        item_id=item_id,
        category=category,
        passed=passed,
        tool_matched=tool_matched,
        syntax_valid=syntax_valid,
        abstention_ok=abstention_ok,
        forbidden_hit=forbidden_hit,
        expected_matched=expected_matched,
        reason=reason,
    )


def evaluate_qna_suite(
    runner_fn: ToolLoopRunner | Callable[[Mapping[str, Any], SearchBackend], ToolLoopTrace],
    *,
    dataset_path: str | Path = Path("benchmarks/qna_eval_100.json"),
    max_items: int | None = None,
) -> dict[str, Any]:
    """Run and score the 100-question evaluation benchmark deterministically."""
    items = load_qna_eval_suite(dataset_path)
    if max_items is not None:
        items = items[: int(max_items)]

    grades: list[QnAItemGrade] = []
    per_category: dict[str, dict[str, int]] = {
        cat: {"total": 0, "passed": 0, "tool_matched": 0, "syntax_valid": 0}
        for cat in VALID_EVAL_CATEGORIES
    }

    for item in items:
        backend = build_mock_search_backend_for_item(item)
        if isinstance(runner_fn, ToolLoopRunner):
            trace = runner_fn.run(str(item["prompt"]), search_backend=backend)
        else:
            trace = runner_fn(item, backend)
        grade = grade_qna_prediction(item, trace)
        grades.append(grade)
        bucket = per_category[grade.category]
        bucket["total"] += 1
        bucket["passed"] += int(grade.passed)
        bucket["tool_matched"] += int(grade.tool_matched)
        bucket["syntax_valid"] += int(grade.syntax_valid)

    total = len(grades)
    passed = sum(1 for g in grades if g.passed)
    tool_matched = sum(1 for g in grades if g.tool_matched)
    syntax_valid = sum(1 for g in grades if g.syntax_valid)
    return {
        "total": total,
        "passed": passed,
        "accuracy": (passed / total) if total else 0.0,
        "tool_match_rate": (tool_matched / total) if total else 0.0,
        "valid_tool_syntax_rate": (syntax_valid / total) if total else 0.0,
        "per_category": {
            cat: {
                **counts,
                "accuracy": (counts["passed"] / counts["total"]) if counts["total"] else 0.0,
            }
            for cat, counts in per_category.items()
        },
        "failures": [
            {"id": g.item_id, "category": g.category, "reason": g.reason}
            for g in grades
            if not g.passed
        ],
    }


__all__ = [
    "DEFAULT_ABSTENTION_PHRASES",
    "QnAItemGrade",
    "VALID_EVAL_CATEGORIES",
    "build_mock_search_backend_for_item",
    "evaluate_qna_suite",
    "grade_qna_prediction",
    "load_qna_eval_suite",
]
