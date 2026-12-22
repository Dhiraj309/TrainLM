from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time
from types import SimpleNamespace
import warnings

import pytest
import yaml

from trainlm.data import PackedBinDataset
from trainlm.data.writer import write_packed_binary_shard
from trainlm.qna.tokenizer import (
    QNA_SPECIAL_TOKENS,
    build_qna_bpe_tokenizer,
    build_qna_superbpe_tokenizer,
    validate_qna_tokenizer,
)


def test_fast_rust_pua_superbpe_merges_and_roundtrip() -> None:
    docs = [
        "In everyday practice, urban gardening and soil moisture retention matter greatly. " * 4,
        "Coastal breezes regulate afternoon temperatures in small harbor towns during summer. " * 4,
        "<|user|> What is the weather today? <|end|> <|assistant|> <|search|> weather today </|search|> <|tool_out|> sunny 25C </|tool_out|> It is sunny and 25C. <|end|>",
    ] * 8

    bpe = build_qna_bpe_tokenizer(docs, vocab_size=512, min_frequency=2)
    t0 = time.perf_counter()
    sbpe = build_qna_superbpe_tokenizer(docs, vocab_size=512, stage1_ratio=0.75, min_frequency=2)
    elapsed = time.perf_counter() - t0
    assert elapsed < 10.0, f"Rust PUA SuperBPE should be fast, took {elapsed:.2f}s"

    validate_qna_tokenizer(sbpe)
    for tok in QNA_SPECIAL_TOKENS:
        assert len(sbpe.encode(tok, add_special_tokens=False)) == 1

    cross_ws = [t for t in sbpe.get_vocab() if "Ġ" in t[1:]]
    assert len(cross_ws) > 0, "Stage 2 SuperBPE must learn cross-whitespace merges"

    sample = "In everyday practice, urban gardening and soil moisture retention matter greatly."
    ids = sbpe.encode(sample, add_special_tokens=False)
    assert sbpe.decode(ids) == sample
    assert len(ids) <= len(bpe.encode(sample, add_special_tokens=False))


def test_set_overrides_resolved_config_and_val_meta_guard(tmp_path: Path) -> None:
    from scripts.qna.train_stage import (
        apply_set_overrides,
        check_adjacent_val_meta,
        load_stage_yaml,
        validate_stage_yaml_keys,
        write_resolved_config,
    )

    # All existing stage/ablation YAMLs must validate with zero warnings
    for yp in sorted(Path("configs/qna").rglob("*.yaml")):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            data = load_stage_yaml(yp)
            unknown = validate_stage_yaml_keys(data)
        assert unknown == [], f"Unexpected unknown keys in {yp}: {unknown}"
        assert caught == []

    # Unknown typo key emits warning
    with pytest.warns(UserWarning, match="bogus_typo_key"):
        validate_stage_yaml_keys({"stage": "stage1", "bogus_typo_key": 123})

    # Dotted --set overrides parse cleanly via yaml.safe_load
    base = {"learning_rate": 0.003, "max_tokens": 1000}
    updated = apply_set_overrides(
        base,
        ["learning_rate=0.0015", "nested.flag=true", "hf_token=secret_value_should_redact"],
    )
    assert updated["learning_rate"] == pytest.approx(0.0015)
    assert updated["nested"] == {"flag": True}

    # run_config.resolved.yaml redacts secrets/tokens
    resolved_path = write_resolved_config(updated, tmp_path / "run_out")
    assert resolved_path.is_file()
    raw_text = resolved_path.read_text(encoding="utf-8")
    assert "secret_value_should_redact" not in raw_text
    loaded = yaml.safe_load(raw_text)
    assert loaded["hf_token"] == "<redacted>"

    # Synthetic explicit_v1 uint16 shard + val_meta.json positive & negative guards
    data_root = tmp_path / "nano_data"
    shard_dir = data_root / "shards_superbpe" / "train"
    shard_dir.mkdir(parents=True)
    docs = [[1, 2, 3, 4, 5, 6, 7, 8] * 12 for _ in range(8)]
    write_packed_binary_shard(docs, shard_dir, shard_id="train-00000", vocab_size=512, token_dtype="uint16")
    ds = PackedBinDataset.from_directory(shard_dir, sequence_length=32)
    assert len(ds) > 0
    row = next(iter(ds))
    assert "input_ids" in row and len(row["input_ids"]) == 32

    meta_ok = {
        "val_docs": 8,
        "val_utf8_bytes": 1024,
        "bpe_val_bytes": 1024,
        "superbpe_val_bytes": 1024,
        "val_bytes_match": True,
    }
    (data_root / "val_meta.json").write_text(json.dumps(meta_ok), encoding="utf-8")
    checked = check_adjacent_val_meta(shard_dir, tmp_path / "run_ok")
    assert checked is not None and checked["val_bytes_match"] is True
    assert (tmp_path / "run_ok" / "val_meta.json").is_file()

    # Negative case: val_bytes_match=False must fail loudly
    meta_bad = dict(meta_ok, superbpe_val_bytes=999, val_bytes_match=False)
    (data_root / "val_meta.json").write_text(json.dumps(meta_bad), encoding="utf-8")
    with pytest.raises(ValueError, match="val_bytes_match=False"):
        check_adjacent_val_meta(shard_dir, tmp_path / "run_bad")

    # 1-step train_stage.py CPU dry-run smoke with --set writes run_config.resolved.yaml
    dry_out = tmp_path / "train_smoke"
    subprocess.run(
        [
            sys.executable,
            "scripts/qna/train_stage.py",
            "--config",
            "configs/qna/ablations/ablation_c_loop_plain.yaml",
            "--set",
            "learning_rate=0.002",
            "--dry-run",
            "--max-steps",
            "1",
            "--batch-size",
            "1",
            "--grad-accum",
            "1",
            "--max-seq-len",
            "32",
            "--output-dir",
            str(dry_out),
        ],
        check=True,
    )
    dry_resolved = yaml.safe_load((dry_out / "run_config.resolved.yaml").read_text(encoding="utf-8"))
    assert dry_resolved["learning_rate"] == pytest.approx(0.002)


def test_launchers_syntax_and_dry_run() -> None:
    subprocess.run(["bash", "-n", "scripts/qna/runs/run_nano_ablation_5090.sh"], check=True)
    subprocess.run(
        ["bash", "scripts/qna/runs/run_nano_ablation_5090.sh", "--dry-run"],
        check=True,
    )
    subprocess.run(["bash", "-n", "scripts/qna/runs/run_nano_ablation_pro6000.sh"], check=True)
    subprocess.run(
        ["bash", "scripts/qna/runs/run_nano_ablation_pro6000.sh", "--mode", "bench", "--dry-run"],
        check=True,
    )
    subprocess.run(
        [
            "bash",
            "scripts/qna/runs/run_nano_ablation_pro6000.sh",
            "--mode",
            "ablation",
            "--mps-parallel",
            "--dry-run",
        ],
        check=True,
    )


def test_cudagraph_mark_step_begin_hook_under_reduce_overhead(monkeypatch) -> None:
    import torch
    from trainlm.training.trainer import Trainer

    calls: list[int] = []
    monkeypatch.setattr(
        torch.compiler,
        "cudagraph_mark_step_begin",
        lambda: calls.append(1),
    )

    dummy = SimpleNamespace(
        _sigterm_event=SimpleNamespace(clear=lambda: None),
        prepare=lambda: None,
        state=SimpleNamespace(
            transition=lambda *_: None,
            is_training=False,
            epoch=0,
            mark_failed=lambda *_: None,
        ),
        _install_sigterm_handler=lambda: None,
        _restore_sigterm_handler=lambda: None,
        _initialize_global_token_budget=lambda: None,
        model=SimpleNamespace(train=lambda: None),
        runtime=SimpleNamespace(on_train_begin=lambda: None),
        callback_handler=SimpleNamespace(
            on_train_begin=lambda *_: None,
            on_step_begin=lambda *_: None,
            on_step_end=lambda *_: None,
        ),
        _start_performance_measurement=lambda: None,
        control=SimpleNamespace(reset=lambda: None),
        _train_step=lambda: None,
        _epoch_end_pending=False,
        _emit_step_metrics=lambda: None,
        _run_scheduled_actions=lambda: None,
        _finish_training=lambda: None,
        config=SimpleNamespace(compile_mode="reduce-overhead"),
    )
    step_iter = iter([False, True])
    dummy._should_stop = lambda: next(step_iter)

    Trainer.train(dummy)  # type: ignore[arg-type]
    assert calls == [1]

    calls.clear()
    dummy.config = SimpleNamespace(compile_mode="default")
    step_iter2 = iter([False, True])
    dummy._should_stop = lambda: next(step_iter2)
    Trainer.train(dummy)  # type: ignore[arg-type]
    assert calls == []
