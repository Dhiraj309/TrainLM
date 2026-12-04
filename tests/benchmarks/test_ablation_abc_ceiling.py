"""Functional and schema smoke tests for benchmarks/ablation_abc_ceiling.py."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import pytest

REPOSITORY_ROOT = Path(__file__).parents[2]
SCRIPT_PATH = REPOSITORY_ROOT / "benchmarks" / "ablation_abc_ceiling.py"
SCHEMA_PATH = REPOSITORY_ROOT / "benchmarks" / "schemas" / "benchmark_result_v1.schema.json"


def test_ablation_abc_ceiling_cli_help() -> None:
    proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--help"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert "--device" in proc.stdout
    assert "--include-shard-validation-mb" in proc.stdout
    assert "--check-checkpoint-pause" in proc.stdout


def test_ablation_abc_ceiling_cpu_smoke_and_schema_contract(tmp_path: Path) -> None:
    pytest.importorskip("torch")
    from trainlm.benchmark import BenchmarkResult

    out_json = tmp_path / "abc_smoke.json"
    trace_dir = tmp_path / "traces"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--device",
            "cpu",
            "--smoke",
            "--sync-each-step",
            "--check-checkpoint-pause",
            "--include-shard-validation-mb",
            "4",
            "--trace-dir",
            str(trace_dir),
            "--trace-start",
            "3",
            "--trace-end",
            "6",
            "--output-json",
            str(out_json),
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        pytest.fail(
            f"ablation_abc_ceiling.py failed with exit code {proc.returncode}\n"
            f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        )
    assert out_json.is_file()
    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert report["schema_version"] == 1
    assert report["config"]["device_mode"] == "cpu"
    assert report["config"]["smoke"] is True

    schema = json.loads(SCHEMA_PATH.read_text(encoding="utf-8"))
    required_keys = set(schema["required"])

    for arm_name in ("A", "B", "C"):
        arm = report["arms"][arm_name]
        assert arm["measured_steps"] == 6
        assert arm["measurement_wall_seconds"] > 0.0
        assert arm["p50_step_seconds"] > 0.0
        assert arm["p95_step_seconds"] >= arm["p50_step_seconds"]
        assert 0.0 <= arm["dataloader_wait_fraction"] <= 1.0
        assert arm["global_tokens_per_second"] > 0.0
        assert arm["peak_flops_measured"] is False
        assert arm["non_embedding_mfu"] is None
        bench_dict = arm["benchmark_result"]
        assert set(bench_dict) == required_keys
        restored = BenchmarkResult.from_dict(bench_dict)
        assert restored.device_synchronized is True

    assert (
        report["arms"]["A"]["logging_steps"]
        == report["arms"]["B"]["logging_steps"]
        == report["arms"]["C"]["logging_steps"]
        == report["arms"]["A"]["steps"]
    )
    assert (
        report["arms"]["A"]["materialize_loss_every_steps"]
        == report["arms"]["B"]["materialize_loss_every_steps"]
        == report["arms"]["C"]["materialize_loss_every_steps"]
        == report["arms"]["A"]["steps"]
    )

    assert report["arms"]["A"]["checkpoint_pause_seconds"] is not None
    assert report["arms"]["A"]["checkpoint_pause_seconds"] > 0.0
    assert (trace_dir / "arm_A_steps_3_6.json").is_file()
    assert (trace_dir / "arm_C_steps_3_6.json").is_file()

    cmp_block = report["comparison"]
    assert cmp_block["ratio_run_a_over_run_c"] > 0.0
    assert cmp_block["total_unhidden_input_ceiling_fraction"] >= 0.0
    assert cmp_block["accelerator_hardware_run"] is False
    assert cmp_block["rust_gate_exceeded"] is False

    shard_bench = report["shard_validation_benchmark"]
    assert shard_bench is not None
    assert shard_bench["throughput_mib_per_second"] > 0.0
    assert proc.stdout.strip()
