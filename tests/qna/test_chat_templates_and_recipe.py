"""Offline CPU tests for OLMoE/Qwen3-Coder chat templates, recipe builder, tokenizer bridge, and diagnostics."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import pytest
import torch
import torch.nn as nn
from types import SimpleNamespace

from trainlm.data import PackedBinDataset
from trainlm.qna.data_prep import encode_sft_trajectory
from trainlm.qna.tool_loop import ToolLoopRunner, format_qna_prompt

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPTS_QNA = REPO_ROOT / "scripts" / "qna"
SCRIPTS_RUNS = SCRIPTS_QNA / "runs"
for _p in (str(SCRIPTS_QNA), str(SCRIPTS_RUNS)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_moe_recipe  # noqa: E402
import dataclean_pipeline  # noqa: E402
import eval_agentic_diagnostics  # noqa: E402
import generate_distill_data  # noqa: E402
import kaggle_build_moe_data  # noqa: E402
import tokenize_moe_recipe  # noqa: E402


class _MockVocabTokenizer:
    """Offline mock tokenizer with configurable nominal vocab_size and high-ID sentinel mapping."""

    def __init__(
        self,
        *,
        special_tokens: list[str],
        eos_token: str,
        vocab_size: int,
        high_id_tokens: dict[str, int] | None = None,
        enable_chat_template: bool = False,
    ) -> None:
        self._vocab: dict[str, int] = {chr(i): i for i in range(128)}
        next_id = 128
        for sp in special_tokens:
            if sp not in self._vocab:
                self._vocab[sp] = next_id
                next_id += 1
        if high_id_tokens:
            for tok, tid in high_id_tokens.items():
                self._vocab[tok] = int(tid)
        self._id_to_tok = {v: k for k, v in self._vocab.items()}
        self._specials = sorted(
            list(special_tokens) + list((high_id_tokens or {}).keys()),
            key=len,
            reverse=True,
        )
        self._vocab_size = int(vocab_size)
        self.eos_token = eos_token
        self.eos_token_id = self._vocab[eos_token]
        self.pad_token = eos_token
        self.pad_token_id = self.eos_token_id
        self.chat_template = "mock_qwen3_xml" if enable_chat_template else None

    @property
    def vocab_size(self) -> int:
        return self._vocab_size

    def __len__(self) -> int:
        return self._vocab_size

    def get_vocab(self) -> dict[str, int]:
        return dict(self._vocab)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        ids: list[int] = []
        i = 0
        n = len(text)
        while i < n:
            matched = False
            for sp in self._specials:
                if text.startswith(sp, i):
                    ids.append(self._vocab[sp])
                    i += len(sp)
                    matched = True
                    break
            if not matched:
                ids.append(self._vocab.get(text[i], ord("?")))
                i += 1
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        skip_set = set(self._specials) if skip_special_tokens else set()
        return "".join(
            self._id_to_tok.get(int(t), "")
            for t in ids
            if self._id_to_tok.get(int(t), "") not in skip_set
        )

    def apply_chat_template(
        self,
        messages: list[dict[str, Any]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = False,
    ) -> str:
        assert not tokenize
        out: list[str] = []
        for m in messages:
            role = str(m["role"])
            content = str(m.get("content", ""))
            if role == "tool":
                out.append(f"<|im_start|>user\n<tool_response>\n{content}\n</tool_response><|im_end|>\n")
            else:
                out.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
        if add_generation_prompt:
            out.append("<|im_start|>assistant\n")
        return "".join(out)


class _ScriptedModel(nn.Module):
    def __init__(self, vocab_size: int, segments: list[list[int]]) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, 8)
        self.head = nn.Linear(8, vocab_size, bias=False)
        self.config = SimpleNamespace(vocab_size=vocab_size, max_position_embeddings=512)
        self._segments = [list(s) for s in segments]
        self._seg_idx = -1
        self._tok_idx = 0

    def forward(self, input_ids: torch.Tensor, **kwargs: Any) -> Any:
        del kwargs
        logits = self.head(self.emb(input_ids))
        if not self.training and self._segments:
            if input_ids.shape[1] > 1:
                self._seg_idx = (self._seg_idx + 1) % len(self._segments)
                self._tok_idx = 0
            seg = self._segments[self._seg_idx]
            target = seg[min(self._tok_idx, len(seg) - 1)]
            self._tok_idx += 1
            logits = torch.full_like(logits, -10.0)
            logits[:, -1, target] = 20.0
        return SimpleNamespace(logits=logits, past_key_values=None)


def test_olmoe_and_qwen3_masking_tool_loop_and_distill_tags() -> None:
    olmoe_tok = _MockVocabTokenizer(
        special_tokens=["<|endoftext|>", "<|user|>", "<|assistant|>", "<|system|>"],
        eos_token="<|endoftext|>",
        vocab_size=50304,
    )
    qwen_tok = _MockVocabTokenizer(
        special_tokens=["<|im_start|>", "<|im_end|>", "<|endoftext|>"],
        eos_token="<|im_end|>",
        vocab_size=151936,
        high_id_tokens={"<HIGH_QWEN_TOK>": 151935},
        enable_chat_template=True,
    )

    turns = [
        {"role": "system", "content": "Be concise."},
        {"role": "user", "content": "Evaluate 3*4"},
        {"role": "assistant", "content": "<tool_call>\n<function=python>\n<parameter=code>print(3*4)</parameter>\n</function>\n</tool_call>"},
        {"role": "tool_out", "content": "12"},
        {"role": "assistant", "content": "Result is 12."},
    ]
    for tok, fmt in ((olmoe_tok, "olmoe_native"), (qwen_tok, "qwen3_coder_xml")):
        enc = encode_sft_trajectory(turns, tok, max_length=512, chat_format=fmt)  # type: ignore[arg-type]
        assert enc is not None
        sup = tok.decode([t for t, m in zip(enc["input_ids"], enc["loss_mask"], strict=True) if m == 1])
        msk = tok.decode([t for t, m in zip(enc["input_ids"], enc["loss_mask"], strict=True) if m == 0])
        assert "Be concise." not in sup
        assert "Evaluate 3*4" not in sup
        assert "<tool_response>" not in sup and "<tool_output>" not in sup
        assert "Result is 12." in sup
        assert "Evaluate 3*4" in msk
        for inp, tgt, m in zip(enc["input_ids"], enc["target_ids"], enc["loss_mask"], strict=True):
            assert tgt == (inp if m == 1 else -100)

    # ToolLoopRunner prompt + XML stop parsing with Qwen3-Coder mock tokenizer
    assert format_qna_prompt("hi", chat_format="qwen3_coder_xml", tokenizer=qwen_tok).endswith("<|im_start|>assistant\n")
    small_qwen_tok = _MockVocabTokenizer(
        special_tokens=["<|im_start|>", "<|im_end|>", "<|endoftext|>"],
        eos_token="<|im_end|>",
        vocab_size=256,
        enable_chat_template=True,
    )
    m = _ScriptedModel(
        256,
        [
            small_qwen_tok.encode("<tool_call><function=python><parameter=code>print(2+5)</parameter></function></tool_call>"),
            small_qwen_tok.encode("7<|im_end|>"),
        ],
    )
    tr = ToolLoopRunner(m, small_qwen_tok, max_new_tokens=160, max_tool_hops=2, temperature=0.0, chat_format="qwen3_coder_xml").run("2+5?")
    assert tr.stopped_reason == "end_token"
    assert tr.answer == "7"
    assert len(tr.events) == 1 and tr.events[0].tool == "python"

    # dataclean_pipeline native stop acceptance + generate_distill_data configurable tags
    assert dataclean_pipeline.has_clean_stop_turn("ok<|endoftext|>")
    assert dataclean_pipeline.has_clean_stop_turn("ok<|im_end|>")
    default_rows = generate_distill_data.build_dry_run_records()
    qwen_rows = generate_distill_data.build_dry_run_records(chat_format="qwen3_coder_xml")
    assert any("<|tool_call|>" in r["text"] and r["text"].endswith("</s>") for r in default_rows)
    assert any("<tool_call>" in r["text"] and r["text"].endswith("<|im_end|>") for r in qwen_rows)


def test_build_moe_recipe_quarantine_restraint_disjointness_and_kaggle_smoke(tmp_path: Path) -> None:
    eval_file = tmp_path / "heldout_eval.jsonl"
    eval_file.write_text(
        json.dumps({"prompt": "Write a Python function add_k_0(x) that returns x + 1."}) + "\n",
        encoding="utf-8",
    )

    out_dir = tmp_path / "recipe"
    rc = build_moe_recipe.main(
        [
            "--synthetic-smoke",
            "--profile",
            "balanced",
            "--out-dir",
            str(out_dir),
            "--eval-jsonl",
            str(eval_file),
            "--irrelevant-tool-rate",
            "0.25",
            "--seed",
            "7",
        ]
    )
    assert rc == 0

    summary = json.loads((out_dir / "recipe_summary.json").read_text(encoding="utf-8"))
    assert summary["disjoint_verified"] is True
    assert summary["counts"]["quarantined"] >= 2
    assert summary["restraint_injected_sft"] >= 1
    assert summary["dropped"].get("oversized_dropped", 0) >= 1
    assert summary["dropped"].get("source_filter", 0) >= 1

    quarantine_rows = [json.loads(x) for x in (out_dir / "quarantine.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    reasons = {r["quarantine_reason"] for r in quarantine_rows}
    assert "unresolved_trailing_tool_call" in reasons
    assert "malformed_json_tool_arguments" in reasons

    # Verify strict prompt SHA-1 disjointness between rl_prompts, sft_mix/kd_mix, and heldout eval
    sft_rows = [json.loads(x) for x in (out_dir / "sft_mix.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    kd_rows = [json.loads(x) for x in (out_dir / "kd_mix.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    rl_rows = [json.loads(x) for x in (out_dir / "rl_prompts.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    assert sft_rows and kd_rows and rl_rows

    rl_hashes = {build_moe_recipe.prompt_sha1(build_moe_recipe.extract_primary_prompt(r)) for r in rl_rows}
    train_hashes = {build_moe_recipe.prompt_sha1(build_moe_recipe.extract_primary_prompt(r)) for r in (sft_rows + kd_rows)}
    eval_hash = build_moe_recipe.prompt_sha1("Write a Python function add_k_0(x) that returns x + 1.")
    assert rl_hashes.isdisjoint(train_hashes)
    assert eval_hash not in (rl_hashes | train_hashes)
    assert any(r.get("restraint_injected") is True and r.get("tools") for r in sft_rows)
    # Non-reasoning profile strips reasoning_content from Nemotron agentic rows
    assert all(not r["has_reasoning"] for r in sft_rows + kd_rows)
    assert all("unit_tests" in r and "reference_output" in r for r in rl_rows)

    # Verify --mock-local-dir offline loading path
    mock_dir = tmp_path / "mock_local_sources"
    mock_dir.mkdir()
    (mock_dir / "opencodeinstruct.jsonl").write_text(
        "\n".join(
            json.dumps(
                {
                    "average_test_score": 1.0,
                    "tests_execution_status": "passed",
                    "input": f"Local task {i}",
                    "output": f"def f_{i}(): return {i}",
                    "unit_tests": f"assert f_{i}() == {i}",
                }
            )
            for i in range(6)
        )
        + "\n",
        encoding="utf-8",
    )
    mock_out = tmp_path / "recipe_from_mock"
    assert build_moe_recipe.main(["--mock-local-dir", str(mock_dir), "--out-dir", str(mock_out)]) == 0
    mock_sum = json.loads((mock_out / "recipe_summary.json").read_text(encoding="utf-8"))
    assert mock_sum["disjoint_verified"] is True
    assert mock_sum["counts"]["sft_mix"] >= 1

    # Headless Kaggle wrapper offline smoke
    kaggle_work = tmp_path / "kaggle_work"
    assert (
        kaggle_build_moe_data.main(
            [
                "--synthetic-smoke",
                "--skip-upload",
                "--work-dir",
                str(kaggle_work),
                "--chat-format",
                "olmoe_native",
            ]
        )
        == 0
    )
    assert (kaggle_work / "canonical" / "rl_prompts.jsonl").is_file()


def test_tokenize_moe_recipe_uint16_and_uint32_high_id_roundtrip(tmp_path: Path) -> None:
    recipe_dir = tmp_path / "recipe"
    recipe_dir.mkdir()

    # Include <HIGH_QWEN_TOK> (ID 151,935) to verify uint32 packed shard round-trip
    kd_rows = [
        {
            "source": "synthetic",
            "domain": "code_exec",
            "license": "mit",
            "tools": [],
            "has_reasoning": False,
            "messages": [
                {"role": "user", "content": "Echo sentinel <HIGH_QWEN_TOK>"},
                {"role": "assistant", "content": "Sentinel <HIGH_QWEN_TOK> received."},
            ],
        }
        for _ in range(4)
    ]
    for name in ("calib_set.jsonl", "kd_mix.jsonl", "sft_mix.jsonl"):
        (recipe_dir / name).write_text("\n".join(json.dumps(r) for r in kd_rows) + "\n", encoding="utf-8")
    (recipe_dir / "rl_prompts.jsonl").write_text(
        json.dumps({"id": "rl_0", "category": "chat", "prompt": "Say hi", "expected_answer": "hi"}) + "\n",
        encoding="utf-8",
    )

    # 1. OLMoE 50,304 -> auto selects uint16
    olmoe_tok = _MockVocabTokenizer(
        special_tokens=["<|endoftext|>", "<|user|>", "<|assistant|>", "<|system|>"],
        eos_token="<|endoftext|>",
        vocab_size=50304,
    )
    olmoe_out = tmp_path / "tok_olmoe"
    olmoe_sum = tokenize_moe_recipe.tokenize_recipe_splits(
        tokenizer=olmoe_tok,
        output_dir=olmoe_out,
        chat_format="olmoe_native",
        recipe_dir=recipe_dir,
        token_dtype="auto",
        max_length=256,
    )
    assert olmoe_sum["token_dtype"] == "uint16"
    assert olmoe_sum["vocab_size"] == 50304
    assert olmoe_sum["kd_documents"] == 4

    # 2. Qwen3-Coder 151,936 -> auto selects uint32 and round-trips ID 151,935 cleanly
    qwen_tok = _MockVocabTokenizer(
        special_tokens=["<|im_start|>", "<|im_end|>", "<|endoftext|>"],
        eos_token="<|im_end|>",
        vocab_size=151936,
        high_id_tokens={"<HIGH_QWEN_TOK>": 151935},
        enable_chat_template=True,
    )
    qwen_out = tmp_path / "tok_qwen3"
    qwen_sum = tokenize_moe_recipe.tokenize_recipe_splits(
        tokenizer=qwen_tok,
        output_dir=qwen_out,
        chat_format="qwen3_coder_xml",
        recipe_dir=recipe_dir,
        token_dtype="auto",
        max_length=256,
    )
    assert qwen_sum["token_dtype"] == "uint32"
    assert qwen_sum["max_observed_token_id"] == 151935

    ds = PackedBinDataset.from_directory(qwen_out / "kd_shards", sequence_length=32)
    all_ids: list[int] = []
    for sample in ds:
        row_ids = sample["input_ids"]
        all_ids.extend(row_ids.tolist() if hasattr(row_ids, "tolist") else list(row_ids))
    assert all_ids and 151935 in all_ids


def test_eval_agentic_diagnostics_metrics_schema_xml_and_verbosity(tmp_path: Path) -> None:
    py_tool = {
        "type": "function",
        "function": {
            "name": "python",
            "parameters": {
                "type": "object",
                "properties": {"code": {"type": "string"}},
                "required": ["code"],
                "additionalProperties": False,
            },
        },
    }
    preds = [
        # TP + valid XML + valid schema (SDPO)
        {
            "prompt": "Compute 2+2",
            "should_call_tool": True,
            "tools": [py_tool],
            "response": "<tool_call><function=python><parameter=code>print(2+2)</parameter></function></tool_call>",
            "response_tokens": 20,
            "label": "sdpo",
        },
        # TN (direct answer, restraint preserved) (SDPO)
        {
            "prompt": "What is O(log n)?",
            "should_call_tool": False,
            "tools": [py_tool],
            "response": "Logarithmic time complexity.",
            "response_tokens": 10,
            "label": "sdpo",
        },
        # FP + invalid schema (missing required 'code') (GRPO)
        {
            "prompt": "Say hello",
            "should_call_tool": False,
            "tools": [py_tool],
            "response": '<tool_call>{"name": "python", "arguments": {"wrong": 1}}</tool_call>',
            "response_tokens": 50,
            "label": "grpo",
        },
        # FN (should have called tool, did not) (GRPO)
        {
            "prompt": "Compute 99*99",
            "should_call_tool": True,
            "tools": [py_tool],
            "response": "Probably around 9800.",
            "response_tokens": 80,
            "label": "grpo",
        },
        # Unlabeled malformed XML tool call
        {
            "prompt": "Broken XML",
            "tools": [py_tool],
            "response": "<tool_call><function=python>missing_close_tag",
            "response_tokens": 40,
            "label": "grpo",
        },
    ]
    pred_path = tmp_path / "preds.jsonl"
    pred_path.write_text("\n".join(json.dumps(p) for p in preds) + "\n", encoding="utf-8")
    out_json = tmp_path / "diag.json"
    out_md = tmp_path / "diag.md"

    rc = eval_agentic_diagnostics.main(
        [
            "--mock-predictions-jsonl",
            str(pred_path),
            "--output-json",
            str(out_json),
            "--output-md",
            str(out_md),
        ]
    )
    assert rc == 0
    rep = json.loads(out_json.read_text(encoding="utf-8"))
    tr = rep["tool_restraint"]
    assert (tr["tp"], tr["fp"], tr["tn"], tr["fn"]) == (1, 1, 1, 1)
    assert tr["precision"] == pytest.approx(0.5)
    assert tr["recall"] == pytest.approx(0.5)
    assert tr["f1"] == pytest.approx(0.5)
    assert tr["accuracy"] == pytest.approx(0.5)

    sv = rep["structural_validity"]
    assert sv["total_calls"] == 3
    assert sv["valid_calls"] == 1
    assert sv["invalid_calls"] == 2
    assert sv["xml_calls"] == 2 and sv["xml_valid"] == 1

    # Lengths: [10, 20, 40, 50, 80] -> p50=40, p90=68, max=80
    assert rep["verbosity"]["p50"] == pytest.approx(40.0)
    assert rep["verbosity"]["p90"] == pytest.approx(68.0)
    assert rep["verbosity"]["max"] == pytest.approx(80.0)
    assert rep["verbosity_by_label"]["sdpo"]["p50"] < rep["verbosity_by_label"]["grpo"]["p50"]
    assert "Agentic Diagnostics Report" in out_md.read_text(encoding="utf-8")
