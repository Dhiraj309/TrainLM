from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys
import time

from trainlm.data import PackedBinDataset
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


def test_build_nano_data_synthetic_smoke_and_train_stage_1step(tmp_path: Path) -> None:
    out_dir = tmp_path / "nano_smoke"
    subprocess.run(
        [
            sys.executable,
            "scripts/qna/build_nano_data.py",
            "--stage",
            "all",
            "--synthetic-smoke",
            "--output-dir",
            str(out_dir),
        ],
        check=True,
    )

    summary = json.loads((out_dir / "build_summary.json").read_text(encoding="utf-8"))
    assert summary["train_val_disjointness"]["exact_sha1_hits"] == 0
    assert summary["sft_disjointness"]["exact_sha1_hits"] == 0
    assert (out_dir / "sft.jsonl").is_file()
    assert (out_dir / "pref.jsonl").is_file()
    assert (out_dir / "rl_prompts.jsonl").is_file()
    assert (out_dir / "val_meta.json").is_file()

    # Verify PackedBinDataset reads uint16 shards produced by build_nano_data.py
    ds = PackedBinDataset.from_directory(out_dir / "shards_superbpe" / "train", sequence_length=32)
    assert len(ds) > 0
    row = next(iter(ds))
    assert "input_ids" in row and len(row["input_ids"]) == 32

    # 1-step train_stage.py CPU dry-run smoke on ablation_c
    subprocess.run(
        [
            sys.executable,
            "scripts/qna/train_stage.py",
            "--config",
            "configs/qna/ablations/ablation_c_loop_plain.yaml",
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
            str(tmp_path / "train_smoke"),
        ],
        check=True,
    )


def test_kaggle_and_launchers_syntax() -> None:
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
    subprocess.run(
        [sys.executable, "-m", "py_compile", "scripts/qna/runs/kaggle_build_nano_data.py"],
        check=True,
    )


def test_tokenizer_sweep_cosmopedia_ratio_and_val_parity(tmp_path: Path) -> None:
    from scripts.qna.build_nano_data import build_pretrain_sources

    s_default = build_pretrain_sources(cosmopedia_ratio=0.05)
    assert len(s_default) == 3
    assert abs(sum(float(x["weight"]) for x in s_default) - 1.0) < 1e-4

    s_zero = build_pretrain_sources(cosmopedia_ratio=0.0)
    assert len(s_zero) == 2
    assert abs(float(s_zero[0]["weight"]) - 0.60) < 1e-6
    assert abs(float(s_zero[1]["weight"]) - 0.40) < 1e-6

    out_sweep = tmp_path / "sweep"
    subprocess.run(
        [
            sys.executable,
            "scripts/qna/build_nano_data.py",
            "--stage",
            "tokenizer_sweep",
            "--synthetic-smoke",
            "--cosmopedia-ratio",
            "0.05",
            "--output-dir",
            str(out_sweep),
        ],
        check=True,
    )
    sweep_rows = json.loads((out_sweep / "tokenizer_sweep.json").read_text(encoding="utf-8"))
    assert [r["name"] for r in sweep_rows] == ["bpe", "superbpe_0.80", "superbpe_0.90"]
    assert all(r["special_ok"] for r in sweep_rows)

    out_abl = tmp_path / "abl"
    subprocess.run(
        [
            sys.executable,
            "scripts/qna/build_nano_data.py",
            "--stage",
            "ablation",
            "--synthetic-smoke",
            "--output-dir",
            str(out_abl),
        ],
        check=True,
    )
    val_meta = json.loads((out_abl / "val_meta.json").read_text(encoding="utf-8"))
    assert val_meta["val_bytes_match"] is True
    assert val_meta["bpe_val_bytes"] == val_meta["superbpe_val_bytes"] == val_meta["val_utf8_bytes"]
    assert len(val_meta["val_raw_sha1"]) == 40


def test_cudagraph_mark_step_begin_hook_under_reduce_overhead(monkeypatch) -> None:
    import torch
    from types import SimpleNamespace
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

    # When compile_mode != "reduce-overhead", hook must not be called.
    calls.clear()
    dummy.config = SimpleNamespace(compile_mode="default")
    step_iter2 = iter([False, True])
    dummy._should_stop = lambda: next(step_iter2)
    Trainer.train(dummy)  # type: ignore[arg-type]
    assert calls == []
