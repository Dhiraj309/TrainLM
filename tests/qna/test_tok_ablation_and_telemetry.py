from __future__ import annotations

import json
import math
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import yaml

from trainlm.qna.ablation_eval import (
    compute_exact_val_bpb,
    select_and_rebuild_shard_manifests,
)
from trainlm.training.telemetry import TelemetryLogger


class _TinyLM(nn.Module):
    def __init__(self, vocab_size: int = 64, d: int = 16) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab_size, d)
        self.head = nn.Linear(d, vocab_size, bias=False)

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.head(self.emb(input_ids))


def test_exact_val_bpb_drop_last_false_no_dropped_tail(tmp_path: Path) -> None:
    torch.manual_seed(0)
    vocab = 64
    model = _TinyLM(vocab_size=vocab).eval()
    # Odd token count so seq_len=8 produces a partial tail window (37 tokens -> 36 targets: 4*8 + 4)
    tokens = np.arange(37, dtype=np.uint16) % vocab
    val_bin = tmp_path / "val_00000.bin"
    tokens.tofile(val_bin)
    val_utf8_bytes = 123

    res = compute_exact_val_bpb(
        model,
        val_bin,
        val_utf8_bytes=val_utf8_bytes,
        seq_len=8,
        dtype="uint16",
        device="cpu",
        batch_size=2,
    )
    assert res["drop_last"] is False
    assert res["dropped_tokens"] == 0
    assert res["val_tokens_total"] == 37
    assert res["val_tokens_scored"] == 36
    assert res["val_utf8_bytes"] == val_utf8_bytes

    # Hand-computed reference over all 36 transitions
    with torch.no_grad():
        x = torch.from_numpy(tokens[:-1].astype(np.int64)).unsqueeze(0)
        y = torch.from_numpy(tokens[1:].astype(np.int64)).unsqueeze(0)
        ref_nats = float(
            F.cross_entropy(model(x).reshape(-1, vocab), y.reshape(-1), reduction="sum").item()
        )
    expected_bpb = ref_nats / (math.log(2.0) * val_utf8_bytes)
    assert math.isclose(res["total_val_nats"], ref_nats, rel_tol=1e-5, abs_tol=1e-4)
    assert math.isclose(res["val_bpb"], expected_bpb, rel_tol=1e-5, abs_tol=1e-4)


def test_select_shard_manifests_ignores_truncated_aggregate_and_selects_4_to_23(
    tmp_path: Path,
) -> None:
    train_dir = tmp_path / "shards_superbpe" / "train"
    train_dir.mkdir(parents=True)

    # Truncated remote aggregate manifest.json listing only 4 entries (must be ignored)
    (train_dir / "manifest.json").write_text(
        json.dumps({"shards": ["train_00000.bin"] * 4}),
        encoding="utf-8",
    )

    # Simulate [0, 1, 4..23] with 02-03 missing; 04..23 sum to 1,000,001,926 tokens
    present = [0, 1] + list(range(4, 24))
    per_shard = 50_000_000
    for idx in present:
        tok_count = per_shard + (1926 if idx == 23 else 0)
        (train_dir / f"train_{idx:05d}.manifest.json").write_text(
            json.dumps({"data_file": f"train_{idx:05d}.bin", "token_count": tok_count}),
            encoding="utf-8",
        )

    out_summary = tmp_path / "rebuilt_manifest.json"
    summary = select_and_rebuild_shard_manifests(
        train_dir,
        shard_indices=range(4, 24),
        expected_shard_count=20,
        min_total_tokens=999_000_000,
        max_total_tokens=1_001_000_000,
        write_summary_path=out_summary,
    )
    assert summary["shard_count"] == 20
    assert summary["shard_indices"] == list(range(4, 24))
    assert summary["total_tokens"] == 1_000_001_926
    assert out_summary.is_file()


def test_telemetry_logger_writes_structured_jsonl_without_nvml(tmp_path: Path) -> None:
    log_path = tmp_path / "metrics_telemetry.jsonl"
    logger = TelemetryLogger(log_path, bytes_per_token=4.9265)
    rec = logger.log_step(
        step=10,
        tokens_per_sec=120_000.0,
        mfu_bf16_pct=48.2,
        step_ms=1092.3,
        data_ms=2.1,
        fwd_bwd_ms=1050.0,
        opt_ms=40.2,
        train_loss=4.12,
        grad_norm=0.73,
        lr_groups={"muon": 0.003, "adamw": 0.0003},
        nan_inf_count=0,
        logit_max=18.4,
        act_max=6.2,
        recompile_count=0,
        query_nvml=True,
    )
    lines = log_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 1
    parsed = json.loads(lines[0])
    for key in (
        "tokens_per_sec",
        "utf8_bytes_per_sec",
        "mfu_bf16_pct",
        "sm_util_pct",
        "mem_bw_util_pct",
        "power_w",
        "power_limit_w",
        "sm_clock_mhz",
        "temp_c",
        "throttle_reasons",
        "vram_alloc_gb",
        "vram_reserved_gb",
        "vram_peak_gb",
        "step_ms_p50",
        "step_ms_p95",
        "data_ms",
        "fwd_bwd_ms",
        "opt_ms",
        "eval_ms",
        "ckpt_ms",
        "train_loss",
        "train_bpb",
        "grad_norm",
        "lr_groups",
        "nan_inf_count",
        "logit_max",
        "act_max",
        "recompile_count",
    ):
        assert key in parsed
    assert rec["train_bpb"] is not None and rec["utf8_bytes_per_sec"] is not None


def test_matched_1b_tok_ablation_yamls_and_bench_dry_run() -> None:
    bpe = yaml.safe_load(Path("configs/qna/ablations/ablation_tok_bpe_1b.yaml").read_text())
    sbpe = yaml.safe_load(Path("configs/qna/ablations/ablation_tok_superbpe_1b.yaml").read_text())
    for k in set(bpe) | set(sbpe):
        if k in {"data_dir", "val_dir", "tokenizer_mode"}:
            assert bpe[k] != sbpe[k]
        else:
            assert bpe[k] == sbpe[k], f"Hyperparameter mismatch on {k}: {bpe[k]} vs {sbpe[k]}"

    subprocess.run(
        [
            sys.executable,
            "scripts/qna/runs/bench_saturation_pro6000.py",
            "--dry-run",
            "--check-recompiles",
        ],
        check=True,
    )


def test_train_stage_shard_indices_telemetry_and_val_bpb_smoke(tmp_path: Path) -> None:
    from trainlm.data.writer import write_packed_binary_shard
    from trainlm.data import PackedBinDataset
    from scripts.qna.train_stage import parse_shard_indices

    assert parse_shard_indices("4..6") == [4, 5, 6]
    assert parse_shard_indices("0,1,4-6") == [0, 1, 4, 5, 6]

    data_root = tmp_path / "nano_data"
    train_dir = data_root / "shards_superbpe" / "train"
    val_dir = data_root / "shards_superbpe" / "val"
    train_dir.mkdir(parents=True)
    val_dir.mkdir(parents=True)

    # Create shards 0, 1, 4, 5 (simulating gap at 2-3); filter to 4..5
    for idx in (0, 1, 4, 5):
        docs = [[1, 2, 3, 4, 5, 6, 7, 8] * 12 for _ in range(4)]
        write_packed_binary_shard(
            docs, train_dir, shard_id=f"train_{idx:05d}", vocab_size=256, token_dtype="uint16"
        )
    # Verify PackedBinDataset.from_directory filters cleanly to [4, 5]
    ds = PackedBinDataset.from_directory(train_dir, sequence_length=32, shard_indices=[4, 5])
    assert len(ds.shards) == 2

    val_tokens = np.arange(50, dtype=np.uint16) % 256
    val_tokens.tofile(val_dir / "val_00000.bin")
    (data_root / "val_meta.json").write_text(
        json.dumps(
            {
                "val_docs": 1,
                "val_utf8_bytes": 200,
                "bpe_val_bytes": 200,
                "superbpe_val_bytes": 200,
                "superbpe_bytes_per_token": 4.9265,
                "val_bytes_match": True,
            }
        ),
        encoding="utf-8",
    )

    out_dir = tmp_path / "smoke_out"
    telemetry_path = out_dir / "telemetry.jsonl"
    subprocess.run(
        [
            sys.executable,
            "scripts/qna/train_stage.py",
            "--config",
            "configs/qna/ablations/ablation_tok_superbpe_1b.yaml",
            "--data-dir",
            str(train_dir),
            "--val-dir",
            str(val_dir),
            "--output-dir",
            str(out_dir),
            "--shard-indices",
            "4..5",
            "--expected-shard-count",
            "2",
            "--telemetry-jsonl",
            str(telemetry_path),
            "--eval-bpb-every-steps",
            "1",
            "--set",
            "vocab_size=256",
            "--set",
            "batch_size=1",
            "--set",
            "gradient_accumulation_steps=1",
            "--max-seq-len",
            "32",
            "--max-steps",
            "1",
            "--logging-steps",
            "1",
            "--no-compile",
            "--no-bf16",
        ],
        check=True,
    )
    assert (out_dir / "rebuilt_manifest.json").is_file()
    rebuilt = json.loads((out_dir / "rebuilt_manifest.json").read_text(encoding="utf-8"))
    assert rebuilt["shard_indices"] == [4, 5]
    assert rebuilt["shard_count"] == 2
    assert telemetry_path.is_file()
    tel_lines = [json.loads(l) for l in telemetry_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(tel_lines) >= 1 and "utf8_bytes_per_sec" in tel_lines[0]
    assert (out_dir / "val_bpb.json").is_file()
    bpb = json.loads((out_dir / "val_bpb.json").read_text(encoding="utf-8"))
    assert bpb["dropped_tokens"] == 0 and bpb["val_utf8_bytes"] == 200
