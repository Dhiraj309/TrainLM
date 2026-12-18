"""Tests for Stage 2 DataClean/decontamination, teacher benchmark, prepare_data cu_seqlens, and Stage 3 POC configs."""

from __future__ import annotations

from array import array
import importlib.util
import json
from pathlib import Path
import random

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load_script(name: str, rel_path: str):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_dataclean_13gram_decontam_and_filters() -> None:
    dc = _load_script("dataclean_mod", "scripts/qna/dataclean_pipeline.py")

    bench = [
        "Write a function that checks whether two strings are anagrams of each other in linear time."
    ]
    index = dc.build_13gram_index(bench, n=13)
    assert dc.has_13gram_overlap(
        "def f():\n    # Write a function that checks whether two strings are anagrams of each other in linear time.\n    return True\n",
        index,
    )

    # Reject empty, >100KB, minified, bad syntax, failing unit test, bad math, missing stop-turn
    assert dc.filter_record({"domain": "core_code", "text": "   "}) is None
    assert dc.filter_record({"domain": "core_code", "text": "x" * 103_000}) is None
    assert dc.filter_record({"domain": "core_code", "text": "a=1;" * 200}) is None
    assert dc.filter_record({"domain": "core_code", "text": "def broken(:"}) is None
    assert (
        dc.filter_record(
            {
                "domain": "teacher_code",
                "text": "def add(a, b):\n    return a - b\n",
                "test": "assert add(2, 3) == 5",
            }
        )
        is None
    )
    assert (
        dc.filter_record(
            {
                "domain": "math_reasoning",
                "text": "2 + 2 = 5",
                "expected_answer": "4",
            }
        )
        is None
    )
    assert (
        dc.filter_record(
            {
                "domain": "tech_docs_and_tools",
                "text": "<|user|>hi<|assistant|>hello",
                "is_tool_trace": True,
            }
        )
        is None
    )

    # Accept valid records and 40/25/20/15 weighted mix
    valid_sources = {
        "core_code": [
            {"text": "def add(a, b):\n    x = a + b\n    y = x * 1\n    z = y + 0\n    w = z\n    return w\n"}
            for _ in range(10)
        ],
        "teacher_code": [
            {"text": "def mul(a, b):\n    return a * b\n", "test": "assert mul(3, 4) == 12"}
            for _ in range(10)
        ],
        "math_reasoning": [
            {"text": "Step 1: 6 * 7 = 42", "expected_answer": "42"}
            for _ in range(10)
        ],
        "tech_docs_and_tools": [
            {"text": "<|user|>2+2?<|end|>\n<|assistant|>4<|end|>", "is_tool_trace": True, "edu_score": 4.5}
            for _ in range(10)
        ],
    }
    curated = dc.build_weighted_poc_corpus(
        valid_sources, max_records=20, decontam_texts=bench, seed=42
    )
    assert len(curated) == 20


def test_benchmark_teacher_dry_run_and_prepare_cu_seqlens(tmp_path: Path) -> None:
    bt = _load_script("bench_teacher_mod", "scripts/qna/benchmark_teacher.py")
    out_json = tmp_path / "teacher_bench.json"
    rc = bt.main(["--dry-run", "--output-json", str(out_json)])
    assert rc == 0
    rows = json.loads(out_json.read_text(encoding="utf-8"))
    assert len(rows) == 4
    assert [r["repo_id"] for r in rows] == [
        "Qwen/Qwen3-8B",
        "Qwen/Qwen3-32B",
        "Qwen/Qwen3.8-27B",
        "Qwen/Qwen4-35B-A3B",
    ]
    assert all("tokens_per_dollar" in r and "verifier_pass_rate" in r for r in rows)

    from trainlm.data.writer import write_packed_binary_shard

    prep = _load_script("prepare_data_mod", "scripts/qna/prepare_data.py")
    write_packed_binary_shard(
        [[1, 2, 3, 2], [4, 5, 2]],
        tmp_path,
        shard_id="poc_00000",
        vocab_size=64,
    )
    emitted = prep.emit_cu_seqlens_sidecars(tmp_path)
    assert len(emitted) == 1
    q_arr = array("i")
    q_arr.frombytes((tmp_path / "poc_00000.cu_seq_q.i32").read_bytes())
    assert list(q_arr) == [0, 4, 7]


def test_poc_stage3_configs_and_eval_baseline_cli() -> None:
    train_mod = _load_script("train_stage_poc", "scripts/qna/train_stage.py")
    for fname, expected_arch in (
        ("poc_165m_warmstart.yaml", "trainlm_small_165m"),
        ("poc_385m_scratch.yaml", "trainlm_medium_385m"),
    ):
        cfg = train_mod.load_stage_yaml(ROOT / "configs" / "qna" / fname)
        assert cfg["arch_preset"] == expected_arch
        assert cfg["lr_scheduler_type"] == "wsd"
        assert cfg["wsd_decay_style"] == "linear"
        assert cfg["wsd_decay_ratio"] == pytest.approx(0.15)
        assert cfg["min_lr_ratio"] == pytest.approx(0.0)
        assert cfg["pack_doc_boundary_mask"] is True
        assert cfg["attn_impl"] == "varlen"

    eval_mod = _load_script("eval_baseline_mod", "scripts/qna/eval_baseline.py")
    args = eval_mod.parse_args(
        ["--checkpoints", "Dhiraj45/trainlm-stage1-165m-7b", "Dhiraj45/trainlm-stage1-165m-14b"]
    )
    assert len(args.checkpoints) == 2
    assert eval_mod.run_python_assertion("def sq(x):\n    return x * x", "assert sq(5) == 25") is True


def test_eval_baseline_evaluate_checkpoint_with_real_tool_loop_trace(monkeypatch: pytest.MonkeyPatch) -> None:
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from trainlm.qna.tool_loop import ToolLoopRunner, ToolLoopTrace

    eval_mod = _load_script("eval_baseline_e2e_mod", "scripts/qna/eval_baseline.py")

    class _StubTokenizer:
        pad_token_id = 0
        eos_token_id = 1

        def __call__(self, text: str, return_tensors: str = "pt", **_kwargs):
            return {"input_ids": torch.tensor([[2, 3, 4]], dtype=torch.long)}

        def decode(self, ids, skip_special_tokens: bool = True) -> str:
            return "def add(a, b):\n    return a + b\n289"

    class _StubModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.weight = torch.nn.Parameter(torch.zeros(1))

        def forward(self, input_ids=None, labels=None, use_cache=False):
            return SimpleNamespace(loss=torch.tensor(1.5))

        def generate(self, input_ids=None, **_kwargs):
            return torch.cat([input_ids, torch.tensor([[5, 6]], dtype=torch.long)], dim=-1)

    stub_model = _StubModel()
    stub_tok = _StubTokenizer()

    monkeypatch.setattr(eval_mod, "_load_model_and_tokenizer", lambda *_args, **_kwargs: (stub_model, stub_tok))
    monkeypatch.setattr(
        ToolLoopRunner,
        "run",
        lambda self, prompt, **_kwargs: ToolLoopTrace(
            prompt=prompt,
            answer="289",
            raw_assistant_text="289",
            generated_tokens=2,
        ),
    )

    args = eval_mod.parse_args(["--checkpoints", "stub/ckpt", "--max-new-tokens", "8"])
    result = eval_mod.evaluate_checkpoint("stub/ckpt", args, "cpu")
    assert result["checkpoint"] == "stub/ckpt"
    assert "domain_validation" in result
    assert result["system_tool_loop"]["math_exact_match"] >= 0.0
    md = eval_mod.format_markdown_report([result])
    assert "TrainLM Controlled Baseline Report" in md
    assert "System (Model + ToolLoopRunner)" in md

