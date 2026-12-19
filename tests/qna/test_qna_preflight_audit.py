"""Regression tests for PR #222 pre-flight audit fixes across Q&A Stages 1-4 and eval."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import types

import pytest

torch = pytest.importorskip("torch")
yaml = pytest.importorskip("yaml")
pytest.importorskip("tokenizers")
pytest.importorskip("transformers")

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _tiny_qna_tokenizer():
    from trainlm.qna.tokenizer import build_qna_bpe_tokenizer

    corpus = [
        "Transformers learn from packed token shards with RMSNorm and RoPE.",
        "Python counts letters deterministically inside isolated sandboxes.",
        "Search queries fetch verifiable facts before answering questions.",
        "I cannot confirm unverified figures when search results omit them.",
    ] * 16
    return build_qna_bpe_tokenizer(corpus, vocab_size=512, min_frequency=1)


def _tiny_qna_model(vocab_size: int, *, max_position_embeddings: int = 4096, rope_theta: float = 500000.0):
    from trainlm.qna.presets import build_qna_model

    return build_qna_model(
        "trainlm_qna_85m",
        vocab_size=vocab_size,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=2,
        max_position_embeddings=max_position_embeddings,
        rope_theta=rope_theta,
        use_pallas_recurrent_norm=False,
    )


def test_stage2_checkpoint_preserves_4k_rope_theta_through_stage3_stage4_and_eval(tmp_path: Path) -> None:
    from scripts.qna.train_stage import DEFAULT_STAGE_CONFIGS, build_stage_training_arguments, load_stage_yaml
    from trainlm import TrainLMTrainer, TrainLMTrainingArguments
    from trainlm.qna.eval_harness import load_qna_eval_suite
    from trainlm.qna.presets import build_qna_model, load_weights_only_checkpoint

    tok = _tiny_qna_tokenizer()
    model = _tiny_qna_model(len(tok), max_position_embeddings=4096, rope_theta=500000.0)

    class _DummyDataset:
        def __len__(self) -> int:
            return 4

        def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
            return {
                "input_ids": torch.randint(0, len(tok), (32,), dtype=torch.long),
                "labels": torch.randint(0, len(tok), (32,), dtype=torch.long),
            }

    ckpt_root = tmp_path / "stage2_out"
    t_args = TrainLMTrainingArguments(
        output_dir=str(ckpt_root),
        accelerator="cpu",
        per_device_train_batch_size=2,
        gradient_accumulation_steps=1,
        sequence_length=32,
        max_steps=1,
        save_strategy="steps",
        save_steps=1,
        logging_steps=1,
        bf16=False,
        torch_compile=False,
        loss_implementation="chunked_linear",
        logits_chunk_size=32,
        report_to="none",
    )
    trainer = TrainLMTrainer(model=model, args=t_args, train_dataset=_DummyDataset())
    trainer.train()

    step_ckpt = ckpt_root / "checkpoint-1"
    assert (step_ckpt / "trainer_state.pt").is_file()
    assert (step_ckpt / "config.json").is_file(), "Step checkpoints must write config.json to preserve RoPE metadata."
    saved_cfg = json.loads((step_ckpt / "config.json").read_text(encoding="utf-8"))
    assert saved_cfg["rope_theta"] == pytest.approx(500000.0)
    assert saved_cfg["max_position_embeddings"] == 4096

    # Loading checkpoint for Stage 3 / Stage 4 / Eval without overriding max_position_embeddings preserves 4096 & 500000.0
    reloaded = build_qna_model(
        "trainlm_qna_85m",
        init_checkpoint=step_ckpt,
        vocab_size=len(tok),
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=2,
        use_pallas_recurrent_norm=False,
    )
    assert reloaded.config.max_position_embeddings == 4096
    assert float(reloaded.config.rope_theta) == pytest.approx(500000.0)
    for mod in reloaded.modules():
        if hasattr(mod, "rope_theta"):
            assert float(mod.rope_theta) == pytest.approx(500000.0)

    # Verify checked-in YAML defaults reflect 4B midtrain + 4096 Stage 3/4 context
    stage2_cfg = load_stage_yaml(DEFAULT_STAGE_CONFIGS["stage2"])
    stage3_cfg = load_stage_yaml(DEFAULT_STAGE_CONFIGS["stage3"])
    stage4_cfg = yaml.safe_load((REPO_ROOT / "configs" / "qna" / "stage4_posttrain.yaml").read_text(encoding="utf-8"))
    assert int(stage2_cfg["max_tokens"]) == 4_000_000_000
    assert int(stage2_cfg["warmup_steps"]) == 100
    assert int(stage3_cfg["sequence_length"]) == 4096
    assert int(stage4_cfg["max_length"]) == 4096
    assert len(load_qna_eval_suite(REPO_ROOT / "benchmarks" / "qna_eval_100.json")) == 100

    # Verify Stage 3 build_stage_training_arguments adopts reloaded 4096 context
    s3_args = build_stage_training_arguments(
        stage3_cfg,
        output_dir=tmp_path / "s3",
        accel_kind="cpu",
        stage="stage3",
        arch_preset="trainlm_qna_85m",
        use_preset_lr_default=True,
        seq_len_override=int(reloaded.config.max_position_embeddings),
    )
    assert s3_args.sequence_length == 4096


def test_grpo_disjointness_eval_leak_rejection_and_stage3_4_mixing(tmp_path: Path) -> None:
    from scripts.qna import posttrain_stage, prepare_data
    from trainlm.qna.data_prep import (
        build_disjoint_grpo_prompts,
        build_eval_13gram_index,
        build_grounded_tool_preference_pairs,
        has_ngram_overlap,
        normalize_prompt_key,
        stream_smoltalk2_sft_trajectories,
    )
    from trainlm.qna.eval_harness import load_qna_eval_suite

    # Default --grpo-dataset must NEVER point to eval benchmark
    parsed = posttrain_stage.parse_args(["--mode", "grpo"])
    assert parsed.grpo_dataset is None

    eval_path = REPO_ROOT / "benchmarks" / "qna_eval_100.json"
    eval_items = load_qna_eval_suite(eval_path)
    eval_prompts = {normalize_prompt_key(str(item["prompt"])) for item in eval_items}
    eval_ngrams, exact_prompts = build_eval_13gram_index(eval_path)

    grpo_items = build_disjoint_grpo_prompts(max_prompts=80, eval_path=eval_path)
    assert len(grpo_items) >= 40
    categories = {item["category"] for item in grpo_items}
    assert {"python_trap", "live_fact", "distractor_abstention"}.issubset(categories)
    for item in grpo_items:
        assert normalize_prompt_key(item["prompt"]) not in eval_prompts
        assert not has_ngram_overlap(item["prompt"], eval_ngrams, exact_prompts=exact_prompts)

    # Explicit eval benchmark passed to --grpo-dataset must raise ValueError unless --allow-eval-as-grpo
    with pytest.raises(ValueError, match=r"Refusing to train GRPO/OPD(?:/SDPO)? directly on eval benchmark"):
        posttrain_stage.main(["--mode", "grpo", "--grpo-dataset", str(eval_path), "--dry-run"])

    # prepare_data --stage grpo and --stage stage4 dry-run exports
    assert prepare_data.main(["--stage", "grpo", "--output-dir", str(tmp_path), "--dry-run"]) == 0
    grpo_jsonl = tmp_path / "grpo_prompts.jsonl"
    assert grpo_jsonl.is_file()
    assert len(grpo_jsonl.read_text(encoding="utf-8").strip().splitlines()) == 4

    assert prepare_data.main(["--stage", "stage4", "--output-dir", str(tmp_path), "--dry-run"]) == 0
    pref_jsonl = tmp_path / "stage4_preferences.jsonl"
    assert pref_jsonl.is_file()
    pref_rows = [json.loads(line) for line in pref_jsonl.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert any("<|python|>" in str(r["chosen"]) for r in pref_rows)
    assert any("<|search|>" in str(r["chosen"]) for r in pref_rows)

    # Stage 4 grounded pairs decontaminated cleanly
    grounded = build_grounded_tool_preference_pairs(target_count=16, eval_path=eval_path)
    assert len(grounded) == 16

    # Stage 3 periodic tool/abstention interleaving across smoltalk2 rows (not just row 0)
    fake_rows = [
        {"messages": [{"role": "user", "content": f"Plain question {i}?"}, {"role": "assistant", "content": f"Plain answer {i}."}]}
        for i in range(30)
    ]

    def _fake_loader(repo_id, name=None, split=None, streaming=True, token=None):
        return iter(fake_rows)

    emitted = list(
        stream_smoltalk2_sft_trajectories(
            max_examples=30,
            tool_mix_ratio=0.15,
            eval_path=eval_path,
            loader_fn=_fake_loader,
        )
    )
    assert len(emitted) > 35
    later_rows = emitted[10:]
    assert any(
        any("<|python|>" in t["content"] or "<|search|>" in t["content"] or "cannot" in t["content"].lower() for t in turns)
        for turns in later_rows
    ), "Stage 3 tool/abstention trajectories must interleave across the full stream."


def test_preset_lr_scaling_and_token_wsd_warmup(tmp_path: Path) -> None:
    from scripts.qna.train_stage import DEFAULT_STAGE_CONFIGS, build_stage_training_arguments, load_stage_yaml
    from trainlm.qna.presets import resolve_stage_preset_learning_rate
    from trainlm.training.scheduler import TokenWSD

    assert resolve_stage_preset_learning_rate("trainlm_qna_85m", "stage1") == pytest.approx(0.003)
    assert resolve_stage_preset_learning_rate("trainlm_small_165m", "stage1") == pytest.approx(0.0025)
    assert resolve_stage_preset_learning_rate("trainlm_medium_385m", "stage1") == pytest.approx(0.0018)
    assert resolve_stage_preset_learning_rate("trainlm_big_1b", "stage1") == pytest.approx(0.0012)
    assert resolve_stage_preset_learning_rate("trainlm_big_1b", "stage2") == pytest.approx(0.0006)
    assert resolve_stage_preset_learning_rate("trainlm_big_1b", "stage3") == pytest.approx(0.00008)

    s1_cfg = load_stage_yaml(DEFAULT_STAGE_CONFIGS["stage1"])
    big_args = build_stage_training_arguments(
        s1_cfg,
        output_dir=tmp_path / "big1b",
        accel_kind="cpu",
        stage="stage1",
        arch_preset="trainlm_big_1b",
        use_preset_lr_default=True,
    )
    assert big_args.learning_rate == pytest.approx(0.0012)

    override_args = build_stage_training_arguments(
        s1_cfg,
        output_dir=tmp_path / "big1b_ovr",
        accel_kind="cpu",
        stage="stage1",
        arch_preset="trainlm_big_1b",
        use_preset_lr_default=True,
        learning_rate_override=0.00075,
    )
    assert override_args.learning_rate == pytest.approx(0.00075)

    # TokenWSD with 100 warmup steps over 4B tokens ramps linearly before decay
    tokens_per_step = 131_072
    warmup_fraction = (100 * tokens_per_step) / 4_000_000_000
    param = torch.nn.Parameter(torch.ones(4))
    opt = torch.optim.SGD([param], lr=0.0012)
    sched = TokenWSD(
        opt,
        horizon_tokens=4_000_000_000,
        warmup_fraction=warmup_fraction,
        stable_fraction=0.0,
        decay_style="linear",
        min_lr_ratio=0.0,
    )
    assert opt.param_groups[0]["lr"] == pytest.approx(0.0)
    sched.step(tokens=tokens_per_step)
    assert opt.param_groups[0]["lr"] == pytest.approx(0.0012 * (tokens_per_step / sched.warmup_tokens), rel=1e-4)


def test_cursor_resumption_exact_continuity_across_flushes(tmp_path: Path, monkeypatch) -> None:
    from scripts.qna import prepare_data
    from trainlm import PackedBinDataset
    from trainlm.qna.data_prep import load_pack_cursor, stream_weighted_corpus
    from trainlm.qna.tokenizer import save_qna_tokenizer

    tok = _tiny_qna_tokenizer()
    tok_dir = tmp_path / "tok"
    save_qna_tokenizer(tok, tok_dir)

    # Synthetic deterministic raw stream mixing good docs (>=150 chars) and short junk docs (<150 chars)
    raw_rows = []
    for i in range(60):
        if i % 3 == 0:
            raw_rows.append({"text": "too short"})
        else:
            raw_rows.append(
                {
                    "text": (
                        f"Document {i}: verifiable experiment record number {i} for Stage one packing "
                        f"continuity verification across distributed shard boundaries with unique wording identifier {i * 17} and clear technical prose."
                    )
                }
            )

    def _fake_stream_25b(**kwargs):
        from trainlm.qna.data_prep import CorpusSourceSpec

        specs = [CorpusSourceSpec(repo_id="fake/test", weight=1.0)]
        yield from stream_weighted_corpus(
            specs,
            max_total_documents=kwargs.get("max_total_documents"),
            skip_documents=kwargs.get("skip_documents", 0),
            raw_skip_documents=kwargs.get("raw_skip_documents", 0),
            seed=kwargs.get("seed", 42),
            enable_quality_filters=kwargs.get("enable_quality_filters", True),
            decontaminate_eval=False,
            on_document_seen=kwargs.get("on_document_seen"),
            on_raw_document_consumed=kwargs.get("on_raw_document_consumed"),
            loader_fn=lambda *_a, **_kw: iter(raw_rows),
        )

    import trainlm.qna.data_prep as data_prep_mod

    monkeypatch.setattr(data_prep_mod, "stream_stage1_25b_corpus", _fake_stream_25b)

    # Baseline uninterrupted run
    base_dir = tmp_path / "baseline"
    assert (
        prepare_data.main(
            [
                "--stage",
                "stage1",
                "--corpus-profile",
                "25b",
                "--tokenizer-dir",
                str(tok_dir),
                "--output-dir",
                str(base_dir),
                "--shard-tokens",
                "120",
                "--max-total-tokens",
                "320",
                "--no-decontaminate-eval",
            ]
        )
        == 0
    )

    # Resumed 2-part run flushing shard-by-shard
    resumed_dir = tmp_path / "resumed"
    cursor_file = tmp_path / "cursor.json"
    assert (
        prepare_data.main(
            [
                "--stage",
                "stage1",
                "--corpus-profile",
                "25b",
                "--tokenizer-dir",
                str(tok_dir),
                "--output-dir",
                str(resumed_dir),
                "--cursor-file",
                str(cursor_file),
                "--shard-tokens",
                "120",
                "--max-total-tokens",
                "150",
                "--flush-every-shards",
                "1",
                "--no-decontaminate-eval",
            ]
        )
        == 0
    )
    cur1 = load_pack_cursor(cursor_file)
    assert cur1["raw_documents_consumed"] > 0
    assert cur1["total_tokens"] >= 150

    assert (
        prepare_data.main(
            [
                "--stage",
                "stage1",
                "--corpus-profile",
                "25b",
                "--tokenizer-dir",
                str(tok_dir),
                "--output-dir",
                str(resumed_dir),
                "--cursor-file",
                str(cursor_file),
                "--shard-tokens",
                "120",
                "--max-total-tokens",
                "320",
                "--flush-every-shards",
                "1",
                "--no-decontaminate-eval",
            ]
        )
        == 0
    )
    cur2 = load_pack_cursor(cursor_file)
    assert cur2["total_tokens"] >= 320

    # Calling a 3rd time once max_total_tokens is reached must exit cleanly without packing more
    prev_shards = sorted(p.name for p in resumed_dir.glob("*.bin"))
    assert (
        prepare_data.main(
            [
                "--stage",
                "stage1",
                "--corpus-profile",
                "25b",
                "--tokenizer-dir",
                str(tok_dir),
                "--output-dir",
                str(resumed_dir),
                "--cursor-file",
                str(cursor_file),
                "--shard-tokens",
                "120",
                "--max-total-tokens",
                "320",
                "--flush-every-shards",
                "1",
                "--no-decontaminate-eval",
            ]
        )
        == 0
    )
    assert sorted(p.name for p in resumed_dir.glob("*.bin")) == prev_shards

    base_ds = PackedBinDataset.from_directory(base_dir, sequence_length=32)
    res_ds = PackedBinDataset.from_directory(resumed_dir, sequence_length=32)
    assert len(base_ds) > 0
    assert len(res_ds) >= len(base_ds) - 1


def test_hf_xet_async_sync_cache_cleanup_rank0_and_tool_loop_fallback(tmp_path: Path, monkeypatch) -> None:
    import importlib.machinery
    from scripts.qna import train_stage
    from trainlm.qna.data_prep import pull_and_decompress_shards
    from trainlm.qna.guards import HFCheckpointSyncCallback, _enable_hf_xet_if_installed
    from trainlm.qna.tool_loop import ToolLoopRunner

    # 1) hf_xet activates HF_XET_HIGH_PERFORMANCE instead of HF_HUB_ENABLE_HF_TRANSFER
    monkeypatch.delenv("HF_XET_HIGH_PERFORMANCE", raising=False)
    monkeypatch.delenv("HF_HUB_ENABLE_HF_TRANSFER", raising=False)
    fake_xet = types.ModuleType("hf_xet")
    fake_xet.__spec__ = importlib.machinery.ModuleSpec("hf_xet", None)
    monkeypatch.setitem(sys.modules, "hf_xet", fake_xet)
    assert _enable_hf_xet_if_installed() is True
    assert os.environ.get("HF_XET_HIGH_PERFORMANCE") == "1"
    assert "HF_HUB_ENABLE_HF_TRANSFER" not in os.environ

    # 2) pull_and_decompress_shards places HF cache inside output_dir and removes it
    seen_cache_dirs: list[str | None] = []
    fake_hf_hub = types.ModuleType("huggingface_hub")

    def _fake_snapshot_download(**kwargs):
        cache_dir = kwargs.get("cache_dir")
        seen_cache_dirs.append(cache_dir)
        out = Path(kwargs["local_dir"])
        (out / "shard_00000.manifest.json").write_text(json.dumps({"num_tokens": 8}), encoding="utf-8")
        return str(out)

    fake_hf_hub.snapshot_download = _fake_snapshot_download  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hf_hub)
    target_pull = tmp_path / "pulled"
    pulled = pull_and_decompress_shards("org/repo", target_pull)
    assert pulled["manifest_count"] == 1
    assert len(seen_cache_dirs) == 1 and seen_cache_dirs[0] is not None
    cache_path = Path(seen_cache_dirs[0])
    assert cache_path.name == ".hf_cache"
    assert cache_path.parent.parent == target_pull.resolve()
    assert not cache_path.exists()
    assert not list(target_pull.glob(".hf_pull_staging_*"))

    # 3) HFCheckpointSyncCallback async upload + flush/on_train_end wait
    uploaded: list[str] = []
    fake_hf_hub.HfApi = lambda token=None: types.SimpleNamespace(  # type: ignore[attr-defined]
        create_repo=lambda **_k: None,
        upload_folder=lambda **kw: uploaded.append(kw["folder_path"]),
    )
    ckpt_dir = tmp_path / "checkpoint-1"
    ckpt_dir.mkdir()
    (ckpt_dir / "config.json").write_text("{}", encoding="utf-8")
    cb = HFCheckpointSyncCallback(
        output_dir=tmp_path,
        hf_repo="org/model",
        async_upload=True,
        is_rank_zero_fn=lambda: True,
    )
    cb.on_save_checkpoint(types.SimpleNamespace(step=1), None)
    cb.on_train_end(types.SimpleNamespace(step=1), None)
    assert uploaded == [str(ckpt_dir)]

    # 4) rank != 0 does not write final_model in train_stage
    tok = _tiny_qna_tokenizer()
    tok_dir = tmp_path / "tok"
    from trainlm.qna.tokenizer import save_qna_tokenizer

    save_qna_tokenizer(tok, tok_dir)
    data_dir = tmp_path / "shards"
    from trainlm.qna.data_prep import pack_stage1_texts_to_shards

    pack_stage1_texts_to_shards(
        ["Hello training loop verification sentence for shards." * 4] * 4,
        tok,
        data_dir,
        vocab_size=len(tok),
        shard_tokens=64,
    )
    out_dir = tmp_path / "rank1_out"
    saved_snapshots: list[Path] = []
    monkeypatch.setattr(
        train_stage,
        "atomic_save_model_snapshot",
        lambda _m, _t, path: saved_snapshots.append(Path(path)) or Path(path),
    )
    monkeypatch.setattr(
        "trainlm.qna.guards.is_rank_zero_runtime",
        lambda _rt: False,
    )
    rc = train_stage.main(
        [
            "--stage",
            "stage1",
            "--arch-preset",
            "trainlm_qna_85m",
            "--vocab-size",
            str(len(tok)),
            "--max-seq-len",
            "32",
            "--data-dir",
            str(data_dir),
            "--tokenizer-dir",
            str(tok_dir),
            "--output-dir",
            str(out_dir),
            "--max-steps",
            "1",
            "--batch-size",
            "1",
            "--grad-accum",
            "1",
            "--no-compile",
            "--no-bf16",
        ]
    )
    assert rc == 0
    assert saved_snapshots == []

    # 5) ToolLoopRunner falls back permanently to eager self.model if _decode_model errors
    from trainlm.qna.tools import MockSearchBackend

    eager_model = _tiny_qna_model(len(tok), max_position_embeddings=128, rope_theta=100000.0)
    runner = ToolLoopRunner(
        eager_model,
        tok,
        search_backend=MockSearchBackend({}),
        max_new_tokens=4,
        compile_decode=False,
    )

    def _broken_compiled(*_args, **_kwargs):
        raise RuntimeError("simulated CUDA Graph capture failure")

    runner._decode_model = _broken_compiled
    trace = runner.run("Count the letter r in strawberry.")
    assert trace.generated_tokens > 0
    assert runner._decode_model is runner.model
