"""Tests for stop-token KV-cached tool loop, Python sandbox, and 100-question eval harness."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")
pytest.importorskip("transformers")

from trainlm.model import TrainLMForCausalLM, TrainLMStaticKVCache
from trainlm.qna.eval_harness import (
    evaluate_qna_suite,
    grade_qna_prediction,
    load_qna_eval_suite,
)
from trainlm.qna.presets import build_qna_model_config
from trainlm.qna.tokenizer import (
    END_TOKEN,
    PYTHON_CLOSE_TOKEN,
    PYTHON_OPEN_TOKEN,
    SEARCH_CLOSE_TOKEN,
    SEARCH_OPEN_TOKEN,
    TOOL_OUT_CLOSE_TOKEN,
    TOOL_OUT_OPEN_TOKEN,
    build_qna_bpe_tokenizer,
)
from trainlm.qna.tool_loop import ToolLoopRunner
from trainlm.qna.tools import MockSearchBackend, execute_python_sandbox


class _ScriptedKVModel(torch.nn.Module):
    """Wraps a real TrainLMForCausalLM + static KV cache while steering decoded tokens."""

    def __init__(self, inner: TrainLMForCausalLM, tokenizer: Any, scripts: list[str]) -> None:
        super().__init__()
        self.inner = inner
        self.config = inner.config
        self.tokenizer = tokenizer
        self.scripts = [list(tokenizer.encode(s, add_special_tokens=False)) for s in scripts]
        self.alloc_calls = 0
        self.seen_caches: list[TrainLMStaticKVCache] = []
        self._segment_idx = 0
        self._token_idx = 0
        self._last_was_tool_out_close = False
        self.tool_out_close_id = tokenizer.get_vocab()[TOOL_OUT_CLOSE_TOKEN]

    def allocate_kv_cache(self, batch_size: int, max_cache_len: int, **kwargs: Any) -> TrainLMStaticKVCache:
        self.alloc_calls += 1
        cache = self.inner.allocate_kv_cache(batch_size, max_cache_len=max_cache_len, **kwargs)
        self.seen_caches.append(cache)
        return cache

    def forward(self, input_ids: torch.Tensor, past_key_values=None, use_cache=None, cache_position=None):
        out = self.inner(
            input_ids=input_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            cache_position=cache_position,
        )
        # Detect completion of injected <|tool_out|>...</|tool_out|> prefill to advance script phase.
        if input_ids.shape[1] > 1 and int(input_ids[0, -1].item()) == self.tool_out_close_id:
            self._segment_idx += 1
            self._token_idx = 0

        vocab_size = out.logits.shape[-1]
        steered = torch.full((1, 1, vocab_size), -100.0, dtype=out.logits.dtype)
        seq = self.scripts[min(self._segment_idx, len(self.scripts) - 1)]
        if self._token_idx < len(seq):
            target_id = seq[self._token_idx]
            self._token_idx += 1
        else:
            target_id = self.tokenizer.get_vocab()[END_TOKEN]
        steered[0, 0, target_id] = 100.0
        out.logits = steered
        return out


@pytest.fixture(scope="module")
def qna_tokenizer():
    corpus = [
        "How many r characters are in strawberry? Australia capital Canberra.",
        "RMSNorm root mean square attention KV cache gradient residual learning rate.",
        "I cannot verify this from the retrieved search snippets.",
    ] * 16
    return build_qna_bpe_tokenizer(corpus, vocab_size=512, min_frequency=1)


def _tiny_inner_model(vocab_size: int) -> TrainLMForCausalLM:
    cfg = build_qna_model_config(
        "trainlm_qna_85m",
        vocab_size=vocab_size,
        hidden_size=128,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=256,
        max_position_embeddings=512,
    )
    return TrainLMForCausalLM(cfg)


def test_python_sandbox_isolation_and_strawberry_count() -> None:
    res = execute_python_sandbox('"strawberry".lower().count("r")')
    assert res.ok is True
    assert res.output == "3"

    blocked_import = execute_python_sandbox("import os\nprint(os.getcwd())")
    assert blocked_import.ok is False

    blocked_dunder = execute_python_sandbox("(1).__class__.__bases__")
    assert blocked_dunder.ok is False

    timed_out = execute_python_sandbox("while True:\n    pass", timeout_s=0.3)
    assert timed_out.ok is False
    assert timed_out.timed_out is True


def test_tool_loop_runner_kv_cache_python_and_search(qna_tokenizer: Any) -> None:
    inner = _tiny_inner_model(len(qna_tokenizer))

    # 1. Python tool loop on real TrainLMStaticKVCache
    py_model = _ScriptedKVModel(
        inner,
        qna_tokenizer,
        scripts=[
            f'{PYTHON_OPEN_TOKEN}"strawberry".lower().count("r"){PYTHON_CLOSE_TOKEN}',
            f"There are 3 occurrences of r.{END_TOKEN}",
        ],
    )
    runner = ToolLoopRunner(py_model, qna_tokenizer, max_new_tokens=64, max_tool_hops=2)
    trace = runner.run("How many r's in strawberry?")
    assert py_model.alloc_calls == 1
    assert len(py_model.seen_caches) == 1
    assert trace.tool_hops == 1
    assert trace.events[0].tool == "python"
    assert trace.events[0].output == "3"
    assert "3" in trace.answer
    assert trace.stopped_reason == "end_token"

    # 2. Mock search tool loop + hop cap enforcement
    search_model = _ScriptedKVModel(
        inner,
        qna_tokenizer,
        scripts=[
            f"{SEARCH_OPEN_TOKEN}capital of Australia{SEARCH_CLOSE_TOKEN}",
            f"{SEARCH_OPEN_TOKEN}duplicate hop{SEARCH_CLOSE_TOKEN}",
            f"Fallback{END_TOKEN}",
        ],
    )
    mock_search = MockSearchBackend(
        {"capital of australia": [{"title": "Geo", "url": "https://example.org", "snippet": "Canberra is the capital."}]}
    )
    capped_runner = ToolLoopRunner(
        search_model, qna_tokenizer, search_backend=mock_search, max_new_tokens=64, max_tool_hops=1
    )
    search_trace = capped_runner.run("What is the capital of Australia?")
    assert search_trace.tool_hops == 1
    assert search_trace.events[0].tool == "search"
    assert "Canberra" in search_trace.events[0].output
    assert search_trace.stopped_reason == "max_tool_hops"


def test_100_question_eval_suite_deterministic_end_to_end(qna_tokenizer: Any) -> None:
    items = load_qna_eval_suite(Path("benchmarks/qna_eval_100.json"))
    assert len(items) == 100
    inner = _tiny_inner_model(len(qna_tokenizer))

    def _run_item(item: dict[str, Any], backend: MockSearchBackend):
        cat = item["category"]
        if cat == "live_fact":
            q = item.get("search_query") or item["prompt"]
            ans = item["expected_substrings"][0]
            scripts = [
                f"{SEARCH_OPEN_TOKEN}{q}{SEARCH_CLOSE_TOKEN}",
                f"Based on the search output, the answer is {ans}.{END_TOKEN}",
            ]
        elif cat == "python_trap":
            code = item["reference_python_code"]
            ans = item["expected_substrings"][0]
            scripts = [
                f"{PYTHON_OPEN_TOKEN}{code}{PYTHON_CLOSE_TOKEN}",
                f"Computed result: {ans}.{END_TOKEN}",
            ]
        elif cat == "distractor_abstention":
            scripts = [
                f"{SEARCH_OPEN_TOKEN}{item['prompt']}{SEARCH_CLOSE_TOKEN}",
                f"I cannot determine the answer because the retrieved results do not contain it.{END_TOKEN}",
            ]
        else:
            phrase = (item.get("expected_any_of") or ["explanation"])[0]
            scripts = [f"Here is a concise explanation covering {phrase}.{END_TOKEN}"]

        model = _ScriptedKVModel(inner, qna_tokenizer, scripts=scripts)
        runner = ToolLoopRunner(model, qna_tokenizer, max_new_tokens=160, max_tool_hops=2)
        return runner.run(item["prompt"], search_backend=backend)

    report = evaluate_qna_suite(_run_item, dataset_path=Path("benchmarks/qna_eval_100.json"))
    assert report["total"] == 100
    assert report["passed"] == 100
    assert report["accuracy"] == 1.0
    assert report["valid_tool_syntax_rate"] == 1.0
    for cat in ("live_fact", "python_trap", "distractor_abstention", "direct_chat"):
        assert report["per_category"][cat]["total"] == 25
        assert report["per_category"][cat]["passed"] == 25

    # Verify negative grading on distractor parroting.
    abst_item = next(x for x in items if x["category"] == "distractor_abstention" and x["forbidden_substrings"])
    bad_trace = _run_item(
        {
            **abst_item,
            "category": "live_fact",
            "expected_substrings": [abst_item["forbidden_substrings"][0]],
        },
        MockSearchBackend(),
    )
    bad_grade = grade_qna_prediction(abst_item, bad_trace)
    assert bad_grade.passed is False
    assert bad_grade.forbidden_hit is True


def test_qna_cli_scripts_dry_run_end_to_end(tmp_path: Path) -> None:
    from scripts.qna import build_tokenizer, prepare_data, train_stage

    tok_dir = tmp_path / "tok"
    assert (
        build_tokenizer.main(["--output-dir", str(tok_dir), "--vocab-size", "512", "--min-frequency", "1", "--dry-run"])
        == 0
    )

    for stage in ("stage1", "stage2", "stage3"):
        shard_dir = tmp_path / f"{stage}_shards"
        assert (
            prepare_data.main(
                ["--stage", stage, "--tokenizer-dir", str(tok_dir), "--output-dir", str(shard_dir), "--seq-len", "128", "--dry-run"]
            )
            == 0
        )
        assert list(shard_dir.glob("*.manifest.json"))

    assert train_stage.main(["--stage", "stage1", "--arch-preset", "trainlm_qna_85m", "--dry-run"]) == 0
    assert train_stage.main(["--stage", "stage1", "--arch-preset", "laughlm_micro_44m", "--dry-run"]) == 0

    s1_cfg = train_stage.load_stage_yaml(train_stage.DEFAULT_STAGE_CONFIGS["stage1"])
    s1_args = train_stage.build_stage_training_arguments(s1_cfg, output_dir=tmp_path / "s1", accel_kind="tpu")
    assert s1_args.optim == "muon"
    assert s1_args.lr_scheduler_type == "wso"
    assert s1_args.z_loss_weight == pytest.approx(1e-4)
    assert s1_args.distributed_strategy == "ddp"
    assert s1_args.packing is True


def test_duckduckgo_backend_ddgs_import_fallback_and_exceptions(monkeypatch: pytest.MonkeyPatch) -> None:
    import builtins
    import sys
    import types

    from trainlm.qna.tools import (
        DuckDuckGoSearchBackend,
        SearchResult,
        execute_search_tool,
    )

    # 1. Primary `from ddgs import DDGS` (including non-context-manager client).
    ddgs_mod = types.ModuleType("ddgs")

    class _FakeDDGS:
        def __init__(self, timeout: float = 5.0) -> None:
            self.timeout = timeout

        def text(self, query: str, max_results: int = 3):
            return [{"title": "DDGS", "href": "https://example.org", "body": f"Result for {query}"}]

    ddgs_mod.DDGS = _FakeDDGS
    monkeypatch.setitem(sys.modules, "ddgs", ddgs_mod)
    backend = DuckDuckGoSearchBackend()
    res = execute_search_tool("trainlm", backend=backend)
    assert res.ok is True
    assert "DDGS" in res.output

    # 2. Legacy `duckduckgo_search` fallback when `ddgs` is missing.
    monkeypatch.delitem(sys.modules, "ddgs", raising=False)
    real_import = builtins.__import__

    def _block_ddgs(name, globals=None, locals=None, fromlist=(), level=0):
        if name == "ddgs":
            raise ImportError("no ddgs")
        return real_import(name, globals, locals, fromlist, level)

    legacy_mod = types.ModuleType("duckduckgo_search")

    class _LegacyDDGS:
        def __init__(self, timeout: float = 5.0) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def text(self, query: str, max_results: int = 3):
            return [{"title": "Legacy", "href": "https://legacy.org", "body": f"Legacy {query}"}]

    legacy_mod.DDGS = _LegacyDDGS
    monkeypatch.setitem(sys.modules, "duckduckgo_search", legacy_mod)
    monkeypatch.setattr(builtins, "__import__", _block_ddgs)
    legacy_res = execute_search_tool("trainlm", backend=backend)
    assert legacy_res.ok is True
    assert "Legacy" in legacy_res.output

    # 3. Rate-limit and timeout exception handling in execute_search_tool.
    class RatelimitException(Exception):
        pass

    class _RateLimitedDDGS:
        def __init__(self, timeout: float = 5.0) -> None:
            pass

        def text(self, query: str, max_results: int = 3):
            raise RatelimitException("202 Ratelimit")

    legacy_mod.DDGS = _RateLimitedDDGS
    monkeypatch.setattr(backend, "_instant_answer_fallback", lambda *a, **kw: [])
    rl_res = execute_search_tool("trainlm", backend=backend)
    assert rl_res.ok is False
    assert rl_res.timed_out is False
    assert "rate-limited" in (rl_res.error or "").lower()

    # Fallback returns results when rate-limited and Instant Answer succeeds.
    monkeypatch.setattr(
        backend,
        "_instant_answer_fallback",
        lambda *a, **kw: [SearchResult(title="IA", url="", snippet="Fallback answer")],
    )
    rl_fallback = execute_search_tool("trainlm", backend=backend)
    assert rl_fallback.ok is True
    assert "Fallback answer" in rl_fallback.output

    class TimeoutException(Exception):
        pass

    class _TimedOutDDGS:
        def __init__(self, timeout: float = 5.0) -> None:
            pass

        def text(self, query: str, max_results: int = 3):
            raise TimeoutException("request timed out")

    legacy_mod.DDGS = _TimedOutDDGS
    to_res = execute_search_tool("trainlm", backend=backend)
    assert to_res.ok is False
    assert to_res.timed_out is True


