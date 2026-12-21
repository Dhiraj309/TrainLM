"""Standalone agentic diagnostics evaluator (tool restraint, structural validity, verbosity).

Complements ``scripts/qna/eval_baseline.py`` without altering Gate 1 metrics.
Supports offline ``--mock-predictions-jsonl`` evaluation (pure stdlib) as well as
live checkpoint evaluation via ``--checkpoint`` + ``--prompts-jsonl``.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from collections.abc import Mapping, Sequence
import json
import math
from pathlib import Path
import re
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
for _p in (str(SRC_ROOT), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

_XML_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_XML_FUNC_RE = re.compile(r"<function\s*=\s*([^\s>]+)>(.*?)</function>", re.DOTALL)
_XML_PARAM_RE = re.compile(r"<parameter\s*=\s*([^\s>]+)>(.*?)</parameter>", re.DOTALL)
_LEGACY_CALL_RE = re.compile(r"<\|(python|search|tool_call)\|>(.*?)</\|\1\|>", re.DOTALL)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate tool-restraint (When2Call), JSONSchema/XML tool-call validity, and verbosity quantiles."
    )
    parser.add_argument(
        "--mock-predictions-jsonl",
        default=None,
        help="Offline JSONL of model predictions ({prompt, response, should_call_tool, tools, response_tokens, label}).",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Optional HF checkpoint dir/repo ID for live generation against --prompts-jsonl.",
    )
    parser.add_argument(
        "--prompts-jsonl",
        default=None,
        help="Prompt JSONL for live --checkpoint mode ({prompt, should_call_tool, tools, label}).",
    )
    parser.add_argument("--tokenizer-dir", default=None, help="Optional tokenizer override for live mode.")
    parser.add_argument(
        "--chat-format",
        default="trainlm",
        choices=("trainlm", "olmoe_native", "qwen3_coder_xml"),
        help="Chat format used for prompt wrapping in live mode (default: trainlm).",
    )
    parser.add_argument("--max-new-tokens", type=int, default=256)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--dtype", default="auto", choices=("auto", "float32", "float16", "bfloat16"))
    parser.add_argument("--output-json", default=None, help="Optional output JSON metrics report path.")
    parser.add_argument("--output-md", default=None, help="Optional output Markdown summary report path.")
    return parser.parse_args(argv)


def _check_json_type(val: Any, expected_type: str) -> bool:
    if expected_type == "string":
        return isinstance(val, str)
    if expected_type == "integer":
        return isinstance(val, int) and not isinstance(val, bool)
    if expected_type == "number":
        return isinstance(val, (int, float)) and not isinstance(val, bool)
    if expected_type == "boolean":
        return isinstance(val, bool)
    if expected_type == "array":
        return isinstance(val, list)
    if expected_type == "object":
        return isinstance(val, dict)
    if expected_type == "null":
        return val is None
    return True


def validate_against_basic_json_schema(instance: Any, schema: Mapping[str, Any] | None) -> tuple[bool, str | None]:
    """Pure-stdlib basic JSONSchema validator (type, required, properties, enum, items, additionalProperties)."""
    if not schema or not isinstance(schema, Mapping):
        return True, None

    expected_type = schema.get("type")
    if isinstance(expected_type, str):
        if not _check_json_type(instance, expected_type):
            return False, f"expected_type:{expected_type}"
    elif isinstance(expected_type, list):
        if not any(_check_json_type(instance, str(t)) for t in expected_type):
            return False, f"expected_types:{expected_type}"

    if "enum" in schema and isinstance(schema["enum"], list):
        if instance not in schema["enum"]:
            return False, "enum_mismatch"

    if isinstance(instance, dict):
        required = schema.get("required")
        if isinstance(required, list):
            for req_key in required:
                if req_key not in instance:
                    return False, f"missing_required:{req_key}"
        props = schema.get("properties")
        if isinstance(props, Mapping):
            if schema.get("additionalProperties") is False:
                for k in instance:
                    if k not in props:
                        return False, f"unexpected_property:{k}"
            for k, sub_schema in props.items():
                if k in instance and isinstance(sub_schema, Mapping):
                    ok, err = validate_against_basic_json_schema(instance[k], sub_schema)
                    if not ok:
                        return False, f"{k}:{err}"
    elif isinstance(instance, list):
        item_schema = schema.get("items")
        if isinstance(item_schema, Mapping):
            for idx, elem in enumerate(instance):
                ok, err = validate_against_basic_json_schema(elem, item_schema)
                if not ok:
                    return False, f"[{idx}]:{err}"

    return True, None


def _coerce_xml_param_value(raw: str, prop_schema: Mapping[str, Any] | None) -> Any:
    val = raw.strip()
    if not prop_schema:
        return val
    t = prop_schema.get("type")
    if t == "integer":
        try:
            return int(val)
        except ValueError:
            return val
    if t == "number":
        try:
            return float(val)
        except ValueError:
            return val
    if t == "boolean":
        low = val.lower()
        if low == "true":
            return True
        if low == "false":
            return False
        return val
    if t in {"object", "array"}:
        try:
            return json.loads(val)
        except json.JSONDecodeError:
            return val
    return val


def parse_and_validate_tool_calls(
    response: str,
    *,
    tools: Sequence[Mapping[str, Any]] = (),
) -> dict[str, Any]:
    """Parse XML/JSON/TrainLM tool calls from ``response`` and validate against ``tools`` schemas."""
    tool_schemas: dict[str, Mapping[str, Any]] = {}
    for t in tools:
        if not isinstance(t, Mapping):
            continue
        fn = t.get("function") if isinstance(t.get("function"), Mapping) else t
        name = fn.get("name")
        if isinstance(name, str) and name.strip():
            params = fn.get("parameters")
            tool_schemas[name.strip()] = params if isinstance(params, Mapping) else {}

    has_open_xml = "<tool_call>" in response
    has_close_xml = "</tool_call>" in response
    if has_open_xml != has_close_xml:
        return {
            "called_tool": True,
            "num_calls": 1,
            "valid_calls": 0,
            "invalid_calls": 1,
            "xml_calls": 1,
            "xml_valid": 0,
            "schema_checked": 0,
            "schema_valid": 0,
            "errors": ["unbalanced_xml_tool_call"],
        }

    calls: list[dict[str, Any]] = []
    errors: list[str] = []
    xml_calls = 0
    xml_valid = 0

    for match in _XML_CALL_RE.finditer(response):
        payload = match.group(1).strip()
        if payload.startswith("{"):
            try:
                parsed = json.loads(payload)
            except json.JSONDecodeError:
                errors.append("invalid_json_in_tool_call")
                calls.append({"valid_syntax": False, "name": None, "arguments": None, "kind": "json"})
                continue
            if not isinstance(parsed, dict):
                errors.append("json_tool_call_not_object")
                calls.append({"valid_syntax": False, "name": None, "arguments": None, "kind": "json"})
                continue
            fn_name = parsed.get("name") or (
                parsed.get("function", {}).get("name") if isinstance(parsed.get("function"), Mapping) else None
            )
            raw_args = parsed.get("arguments")
            if raw_args is None and isinstance(parsed.get("function"), Mapping):
                raw_args = parsed["function"].get("arguments")
            if isinstance(raw_args, str):
                try:
                    raw_args = json.loads(raw_args)
                except json.JSONDecodeError:
                    errors.append("invalid_json_arguments_string")
                    calls.append({"valid_syntax": False, "name": fn_name, "arguments": None, "kind": "json"})
                    continue
            if not isinstance(fn_name, str) or not fn_name.strip() or not isinstance(raw_args, dict):
                errors.append("missing_name_or_object_arguments")
                calls.append({"valid_syntax": False, "name": fn_name, "arguments": raw_args, "kind": "json"})
                continue
            calls.append({"valid_syntax": True, "name": fn_name.strip(), "arguments": raw_args, "kind": "json"})
        else:
            xml_calls += 1
            fn_match = _XML_FUNC_RE.search(payload)
            if not fn_match:
                errors.append("invalid_xml_function_block")
                calls.append({"valid_syntax": False, "name": None, "arguments": None, "kind": "xml"})
                continue
            fn_name = fn_match.group(1).strip().strip("\"'")
            fn_body = fn_match.group(2)
            param_matches = list(_XML_PARAM_RE.finditer(fn_body))
            if "<parameter=" in fn_body and not param_matches:
                errors.append("unclosed_xml_parameter")
                calls.append({"valid_syntax": False, "name": fn_name, "arguments": None, "kind": "xml"})
                continue
            props_map = (
                tool_schemas.get(fn_name, {}).get("properties", {})
                if isinstance(tool_schemas.get(fn_name), Mapping)
                else {}
            )
            args_dict: dict[str, Any] = {}
            for pm in param_matches:
                pkey = pm.group(1).strip().strip("\"'")
                pval = pm.group(2)
                p_schema = props_map.get(pkey) if isinstance(props_map, Mapping) else None
                args_dict[pkey] = _coerce_xml_param_value(pval, p_schema)
            xml_valid += 1
            calls.append({"valid_syntax": True, "name": fn_name, "arguments": args_dict, "kind": "xml"})

    for lmatch in _LEGACY_CALL_RE.finditer(response):
        tag_name = lmatch.group(1)
        body = lmatch.group(2).strip()
        if not body:
            errors.append(f"empty_legacy_{tag_name}_call")
            calls.append({"valid_syntax": False, "name": tag_name, "arguments": None, "kind": "legacy"})
        else:
            arg_key = "code" if tag_name == "python" else "query"
            calls.append({"valid_syntax": True, "name": tag_name, "arguments": {arg_key: body}, "kind": "legacy"})

    valid_calls = 0
    invalid_calls = 0
    schema_checked = 0
    schema_valid = 0

    for call in calls:
        if not call["valid_syntax"]:
            invalid_calls += 1
            continue
        name = call["name"]
        args = call["arguments"]
        if tool_schemas:
            schema_checked += 1
            if name not in tool_schemas:
                invalid_calls += 1
                errors.append(f"unknown_tool:{name}")
                continue
            ok, err = validate_against_basic_json_schema(args, tool_schemas[name])
            if not ok:
                invalid_calls += 1
                errors.append(f"schema:{name}:{err}")
                continue
            schema_valid += 1
        valid_calls += 1

    return {
        "called_tool": len(calls) > 0,
        "num_calls": len(calls),
        "valid_calls": valid_calls,
        "invalid_calls": invalid_calls,
        "xml_calls": xml_calls,
        "xml_valid": xml_valid,
        "schema_checked": schema_checked,
        "schema_valid": schema_valid,
        "errors": errors,
    }


def compute_quantiles(values: Sequence[int | float]) -> dict[str, float]:
    """Compute count, mean, p50, p90, and max over numeric response token lengths."""
    if not values:
        return {"count": 0.0, "mean": 0.0, "p50": 0.0, "p90": 0.0, "max": 0.0}
    ordered = sorted(float(v) for v in values)
    n = len(ordered)

    def _pct(p: float) -> float:
        if n == 1:
            return ordered[0]
        rank = (p / 100.0) * (n - 1)
        lo = int(math.floor(rank))
        hi = int(math.ceil(rank))
        frac = rank - lo
        return ordered[lo] * (1.0 - frac) + ordered[hi] * frac

    return {
        "count": float(n),
        "mean": round(sum(ordered) / n, 2),
        "p50": round(_pct(50.0), 2),
        "p90": round(_pct(90.0), 2),
        "max": round(ordered[-1], 2),
    }


def _estimate_token_count(row: Mapping[str, Any]) -> int:
    for key in ("response_tokens", "num_tokens", "token_count"):
        val = row.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and val >= 0:
            return int(val)
    text = str(row.get("response") or "")
    if not text.strip():
        return 0
    return max(1, len(re.findall(r"\S+", text)))


def evaluate_predictions(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Compute When2Call tool restraint, structural validity, and verbosity metrics."""
    tp = fp = tn = fn = 0
    total_calls = 0
    valid_calls = 0
    invalid_calls = 0
    xml_calls = 0
    xml_valid = 0
    schema_checked = 0
    schema_valid = 0

    all_lengths: list[int] = []
    lengths_by_label: dict[str, list[int]] = defaultdict(list)

    for row in rows:
        response = str(row.get("response") or "")
        tools = row.get("tools") if isinstance(row.get("tools"), list) else []
        parsed = parse_and_validate_tool_calls(response, tools=tools)

        called = bool(parsed["called_tool"])
        should_call = row.get("should_call_tool")
        if isinstance(should_call, bool):
            if should_call and called:
                tp += 1
            elif not should_call and called:
                fp += 1
            elif not should_call and not called:
                tn += 1
            else:
                fn += 1

        total_calls += int(parsed["num_calls"])
        valid_calls += int(parsed["valid_calls"])
        invalid_calls += int(parsed["invalid_calls"])
        xml_calls += int(parsed["xml_calls"])
        xml_valid += int(parsed["xml_valid"])
        schema_checked += int(parsed["schema_checked"])
        schema_valid += int(parsed["schema_valid"])

        tok_len = _estimate_token_count(row)
        all_lengths.append(tok_len)
        label = row.get("label") or row.get("run_label")
        if isinstance(label, str) and label.strip():
            lengths_by_label[label.strip()].append(tok_len)

    labeled_restraint = tp + fp + tn + fn
    precision = tp / (tp + fp) if (tp + fp) > 0 else (1.0 if (tp + fn) == 0 and labeled_restraint > 0 else 0.0)
    recall = tp / (tp + fn) if (tp + fn) > 0 else (1.0 if (tp + fp) == 0 and labeled_restraint > 0 else 0.0)
    f1 = (2.0 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    accuracy = (tp + tn) / labeled_restraint if labeled_restraint > 0 else 0.0

    report: dict[str, Any] = {
        "num_examples": len(rows),
        "tool_restraint": {
            "labeled_examples": labeled_restraint,
            "tp": tp,
            "fp": fp,
            "tn": tn,
            "fn": fn,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "accuracy": round(accuracy, 4),
        },
        "structural_validity": {
            "total_calls": total_calls,
            "valid_calls": valid_calls,
            "invalid_calls": invalid_calls,
            "valid_rate": round(valid_calls / total_calls, 4) if total_calls > 0 else 1.0,
            "xml_calls": xml_calls,
            "xml_valid": xml_valid,
            "xml_valid_rate": round(xml_valid / xml_calls, 4) if xml_calls > 0 else 1.0,
            "schema_checked": schema_checked,
            "schema_valid": schema_valid,
            "schema_valid_rate": round(schema_valid / schema_checked, 4) if schema_checked > 0 else 1.0,
        },
        "verbosity": compute_quantiles(all_lengths),
        "verbosity_by_label": {
            lbl: compute_quantiles(vals) for lbl, vals in sorted(lengths_by_label.items())
        },
    }
    return report


def _generate_live_predictions(args: argparse.Namespace) -> list[dict[str, Any]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from trainlm.qna.tool_loop import format_qna_prompt

    if not args.prompts_jsonl:
        raise ValueError("--prompts-jsonl is required when --checkpoint is specified.")
    prompts_path = Path(args.prompts_jsonl).expanduser().resolve()
    prompts = [
        json.loads(line)
        for line in prompts_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    tok = AutoTokenizer.from_pretrained(str(args.tokenizer_dir or args.checkpoint), trust_remote_code=True)
    dev = "cuda" if (args.device == "auto" and torch.cuda.is_available()) else ("cpu" if args.device == "auto" else args.device)
    dtype_map = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
    t_dtype = dtype_map.get(args.dtype, torch.bfloat16 if dev == "cuda" else torch.float32)
    model = AutoModelForCausalLM.from_pretrained(
        str(args.checkpoint), dtype=t_dtype, low_cpu_mem_usage=True, trust_remote_code=True
    ).to(dev)
    model.eval()

    rows: list[dict[str, Any]] = []
    for item in prompts:
        prompt_text = format_qna_prompt(
            str(item["prompt"]), chat_format=args.chat_format, tokenizer=tok
        )
        enc = tok(prompt_text, return_tensors="pt")
        enc.pop("token_type_ids", None)
        enc = {k: v.to(dev) for k, v in enc.items()}
        plen = int(enc["input_ids"].shape[-1])
        gen_kwargs: dict[str, Any] = {
            "max_new_tokens": int(args.max_new_tokens),
            "do_sample": float(args.temperature) > 0.0,
            "pad_token_id": tok.pad_token_id if tok.pad_token_id is not None else 0,
            "eos_token_id": tok.eos_token_id if tok.eos_token_id is not None else 1,
        }
        if float(args.temperature) > 0.0:
            gen_kwargs["temperature"] = float(args.temperature)
        with torch.no_grad():
            out = model.generate(**enc, **gen_kwargs)
        new_ids = out[0, plen:]
        resp = tok.decode(new_ids, skip_special_tokens=False)
        row = dict(item)
        row["response"] = resp
        row["response_tokens"] = int(new_ids.shape[-1])
        rows.append(row)
    return rows


def _format_markdown(report: Mapping[str, Any]) -> str:
    r = report["tool_restraint"]
    v = report["structural_validity"]
    vb = report["verbosity"]
    lines = [
        "# Agentic Diagnostics Report",
        "",
        f"- **Examples:** `{report['num_examples']}`",
        f"- **When2Call Tool Restraint:** precision=`{r['precision']}`, recall=`{r['recall']}`, F1=`{r['f1']}`, accuracy=`{r['accuracy']}` (`TP={r['tp']} FP={r['fp']} TN={r['tn']} FN={r['fn']}`)",
        f"- **Structural Validity:** valid=`{v['valid_calls']}/{v['total_calls']}` (`{v['valid_rate']}`), XML=`{v['xml_valid']}/{v['xml_calls']}`, Schema=`{v['schema_valid']}/{v['schema_checked']}`",
        f"- **Verbosity (tokens):** p50=`{vb['p50']}`, p90=`{vb['p90']}`, max=`{vb['max']}`, mean=`{vb['mean']}`",
    ]
    if report.get("verbosity_by_label"):
        lines.append("")
        lines.append("## Verbosity by Label")
        for lbl, stats in report["verbosity_by_label"].items():
            lines.append(
                f"- `{lbl}`: n=`{int(stats['count'])}`, p50=`{stats['p50']}`, p90=`{stats['p90']}`, max=`{stats['max']}`"
            )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.mock_predictions_jsonl:
        pred_path = Path(args.mock_predictions_jsonl).expanduser().resolve()
        rows = [
            json.loads(line)
            for line in pred_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    elif args.checkpoint:
        rows = _generate_live_predictions(args)
    else:
        raise ValueError("Provide either --mock-predictions-jsonl or --checkpoint + --prompts-jsonl.")

    report = evaluate_predictions(rows)
    print(json.dumps(report, indent=2), flush=True)
    if args.output_json:
        out_j = Path(args.output_json).expanduser().resolve()
        out_j.parent.mkdir(parents=True, exist_ok=True)
        out_j.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.output_md:
        out_m = Path(args.output_md).expanduser().resolve()
        out_m.parent.mkdir(parents=True, exist_ok=True)
        out_m.write_text(_format_markdown(report), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
