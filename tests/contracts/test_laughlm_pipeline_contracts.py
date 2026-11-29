"""Contract tests for LaughLM subfolder discovery, 6 stage CLIs, and DPO math."""

from __future__ import annotations

import importlib
from pathlib import Path
import struct

import pytest


def test_discover_hub_subfolder_bins_sorted_1_indexed_and_max_shards():
    torch = pytest.importorskip("torch")
    del torch
    from trainlm.data.public import discover_hub_subfolder_bins

    fake_files = [
        "README.md",
        "stage2/stream_stage2_w00_shard_00001.bin",
        "stage1/stream_stage1_w00_shard_00002.bin",
        "stage1/stream_stage1_w00_shard_00001.bin",
        "stage1/notes.txt",
    ]
    found = discover_hub_subfolder_bins(
        "Dhiraj45/laughlm-135m-shards-v2",
        subfolder="stage1",
        max_shards=1,
        list_files_fn=lambda **_: fake_files,
    )
    assert found == ("stage1/stream_stage1_w00_shard_00001.bin",)

    all_stage1 = discover_hub_subfolder_bins(
        "Dhiraj45/laughlm-135m-shards-v2",
        subfolder="stage1",
        list_files_fn=lambda **_: fake_files,
    )
    assert all_stage1 == (
        "stage1/stream_stage1_w00_shard_00001.bin",
        "stage1/stream_stage1_w00_shard_00002.bin",
    )


def test_headerless_u2_token_count_from_file_size(tmp_path: Path):
    torch = pytest.importorskip("torch")
    del torch
    from trainlm.data.public import _inspect_legacy_uint16_bin

    tokens = [0, 42, 49151, 100, 7]
    shard = tmp_path / "stream_stage1_w00_shard_00001.bin"
    shard.write_bytes(struct.pack("<" + "H" * len(tokens), *tokens))
    manifest, validation = _inspect_legacy_uint16_bin(
        shard,
        shard_id="stream_stage1_w00_shard_00001",
        data_path="stage1/stream_stage1_w00_shard_00001.bin",
        header_bytes=0,
        vocab_size=49152,
    )
    assert manifest.header_bytes == 0
    assert manifest.token_dtype == "uint16"
    assert manifest.byte_order == "little"
    assert manifest.token_count == len(tokens)
    assert validation.token_count == len(tokens)
    assert manifest.token_id_max == 49151


def test_laughlm_stage_cli_parsers_and_defaults():
    mods = (
        ("scripts.laughlm.stage0_benchmark", ["--max-shards", "1", "--no-compile", "--dry-run"]),
        ("scripts.laughlm.stage1_base_30b", ["--resume", "latest", "--dry-run"]),
        ("scripts.laughlm.stage2_anneal_5b", ["--init-checkpoint", "synthetic", "--dry-run"]),
        ("scripts.laughlm.stage3_sft", ["--init-checkpoint", "synthetic", "--dry-run"]),
        ("scripts.laughlm.stage4_dpo", ["--init-checkpoint", "synthetic", "--dry-run"]),
        ("scripts.laughlm.watch_and_upload", ["--checkpoint-dir", "runs/s1", "--once"]),
    )
    for mod_name, argv in mods:
        mod = importlib.import_module(mod_name)
        ns = mod.parse_args(argv)
        assert ns is not None

    from scripts.laughlm.common import (
        DEFAULT_OUTPUT_REPO,
        DEFAULT_SHARD_REPO,
        resolve_logits_chunk_size,
        resolve_loss_rematerialization,
        resolve_optim,
    )
    from scripts.laughlm.stage0_benchmark import (
        parse_args as parse_s0,
        recommended_stage1_grad_accum,
        recommended_stage2_grad_accum,
    )
    from scripts.laughlm.stage1_base_30b import resolve_grad_accum as s1_ga
    from scripts.laughlm.stage2_anneal_5b import resolve_grad_accum as s2_ga
    from scripts.laughlm.watch_and_upload import DEFAULT_HF_REPO

    s0_defaults = parse_s0([])
    assert s0_defaults.micro_batch_sizes == "32,64,96,128"
    assert s0_defaults.torch_compile_mode == "default"
    assert resolve_optim("tpu") == "adamw_bf16"
    assert resolve_optim("cuda") == "adamw_torch"
    assert resolve_logits_chunk_size(16384, accel_kind="tpu") == 2048
    assert resolve_logits_chunk_size(16384, accel_kind="cuda") == 16384
    assert resolve_loss_rematerialization("auto", accel_kind="tpu") == "per_chunk"
    assert resolve_loss_rematerialization("auto", accel_kind="cuda") == "disabled"
    assert recommended_stage1_grad_accum(128) == 2
    assert recommended_stage1_grad_accum(64) == 4
    assert recommended_stage2_grad_accum(64) == 2
    assert recommended_stage2_grad_accum(32) == 4
    assert s1_ga(128, None) == 2
    assert s1_ga(64, None) == 4
    assert s2_ga(64, None) == 2
    assert s2_ga(128, None) == 1

    assert DEFAULT_SHARD_REPO == "Dhiraj45/laughlm-135m-shards-v2"
    assert DEFAULT_OUTPUT_REPO == "Dhiraj45/laughlm-135m-v2"
    assert DEFAULT_HF_REPO == "Dhiraj45/laughlm-135m-v2"


    scripts_dir = Path(__file__).resolve().parents[2] / "scripts" / "laughlm"
    for py_file in scripts_dir.glob("*.py"):
        text = py_file.read_text(encoding="utf-8")
        assert "adamw_torch_fused" not in text, py_file
        assert "Dhiraj309/laughlm" not in text, py_file
        assert "result.performance" not in text, py_file


def test_discover_tpu_exported_and_dict_handled_in_detect_accelerator_kind(monkeypatch):
    import sys
    import types

    torch = pytest.importorskip("torch")
    from trainlm.runtime import discover_tpu
    import trainlm.runtime as runtime_pkg
    from scripts.laughlm.common import detect_accelerator_kind

    assert callable(discover_tpu)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setitem(sys.modules, "torch_tpu", types.ModuleType("torch_tpu"))
    monkeypatch.setattr(
        runtime_pkg,
        "discover_tpu",
        lambda *_a, **_k: {
            "status": "available_unverified",
            "device_type": "tpu",
            "device_name": "TPU v5e",
            "hbm_bytes_per_device": 16 * (1024**3),
        },
    )
    assert detect_accelerator_kind() == "tpu"


def test_watch_and_upload_skips_tmp_and_incomplete_dirs(tmp_path: Path):
    from scripts.laughlm.watch_and_upload import scan_completed_checkpoints

    (tmp_path / ".checkpoint-001.tmp.123").mkdir()
    (tmp_path / "checkpoint-001.tmp").mkdir()
    (tmp_path / "checkpoint-002-empty").mkdir()
    partial = tmp_path / "checkpoint-003-saving"
    partial.mkdir()
    (partial / "trainer_state.pt").write_bytes(b"old")
    (partial / "trainer_state.pt.tmp").write_bytes(b"in-flight")

    ready = tmp_path / "checkpoint-004"
    ready.mkdir()
    (ready / "trainer_state.pt").write_bytes(b"final")

    found = scan_completed_checkpoints(tmp_path)
    assert [p.name for p in found] == ["checkpoint-004"]


def test_laughlm_dry_runs_end_to_end_cpu():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from scripts.laughlm import (
        stage0_benchmark,
        stage1_base_30b,
        stage2_anneal_5b,
        stage3_sft,
        stage4_dpo,
    )

    assert stage0_benchmark.main(["--dry-run"]) == 0
    assert stage1_base_30b.main(["--dry-run"]) == 0
    assert stage2_anneal_5b.main(["--init-checkpoint", "synthetic", "--dry-run"]) == 0
    assert stage3_sft.main(["--init-checkpoint", "synthetic", "--dry-run"]) == 0
    assert stage4_dpo.main(["--init-checkpoint", "synthetic", "--dry-run"]) == 0


def test_dpo_loss_and_sequence_logps():
    torch = pytest.importorskip("torch")
    from trainlm.dpo import compute_dpo_loss, compute_sequence_logps

    logits = torch.randn(2, 5, 16)
    labels = torch.tensor([[-100, -100, 3, 4, 0], [-100, 2, 5, 6, -100]])
    logps = compute_sequence_logps(logits, labels, label_pad_token_id=-100)
    assert logps.shape == (2,)
    assert torch.all(logps <= 0)

    loss, c_rew, r_rew = compute_dpo_loss(
        torch.tensor([-1.0, -2.0]),
        torch.tensor([-3.0, -4.0]),
        torch.tensor([-2.0, -2.5]),
        torch.tensor([-2.5, -3.5]),
        beta=0.1,
    )
    assert loss.ndim == 0 and float(loss) > 0.0
    assert c_rew.shape == (2,) and r_rew.shape == (2,)


def test_laughlm_loop_stage1_presets_and_eval_scaling_contracts():
    from scripts.laughlm import eval_loop_scaling, stage1_base_30b

    s1_default = stage1_base_30b.parse_args([])
    assert s1_default.arch == "dense"
    assert s1_default.max_tokens == 30_000_000_000
    assert s1_default.save_steps == 2000

    s1_pilot = stage1_base_30b.parse_args(["--loop-preset", "pilot-1b"])
    assert s1_pilot.arch == "laughlm_loop"
    assert s1_pilot.seq_len == 2048
    assert s1_pilot.max_tokens == 1_000_000_000
    assert s1_pilot.save_steps == 250
    assert s1_pilot.use_pallas_recurrent_norm is True

    s1_trc = stage1_base_30b.parse_args(
        ["--loop-preset", "trc-35b-v6e8", "--gcs-shard-dir", "gs://my-bucket/stage1"]
    )
    assert s1_trc.arch == "laughlm_loop"
    assert s1_trc.max_tokens == 35_000_000_000
    assert s1_trc.gcs_shard_dir == "gs://my-bucket/stage1"

    eval_ns = eval_loop_scaling.parse_args(
        [
            "--checkpoint",
            "runs/pilot",
            "--dataset-repo",
            "Dhiraj45/laughlm-135m-shards-v2",
            "--gcs-shard-dir",
            "gs://my-bucket/val",
            "--loops",
            "1,2,4,6,8",
        ]
    )
    assert eval_ns.repo_id == "Dhiraj45/laughlm-135m-shards-v2"
    assert eval_ns.gcs_shard_dir == "gs://my-bucket/val"
    assert eval_ns.loops == "1,2,4,6,8"

    import importlib.util

    if importlib.util.find_spec("torch") is not None and importlib.util.find_spec("transformers") is not None:
        assert stage1_base_30b.main(["--loop-preset", "pilot-1b", "--dry-run"]) == 0
        assert eval_loop_scaling.main(["--dry-run", "--loops", "1,2,4"]) == 0

    assert stage1_base_30b.resolve_grad_accum(8, None, world_size=8) == 4
    assert stage1_base_30b.resolve_global_batch_sequences(
        micro_batch_size=8, grad_accum=4, world_size=8
    ) == 256

    from scripts.laughlm import launch_tpu_slice

    slice_args = launch_tpu_slice.parse_args(
        ["--gcs-shard-dir", "gs://bucket/shards"]
    )
    assert slice_args.nproc_per_node == 8
    assert slice_args.arch == "laughlm_loop"
    assert slice_args.loop_preset == "trc-35b-v6e8"
    assert slice_args.gcs_shard_dir == "gs://bucket/shards"
    assert launch_tpu_slice.main(["--gcs-shard-dir", "gs://bucket/shards", "--dry-run"]) == 0


def test_watch_and_upload_preserves_hf_model_card_readme():
    import inspect
    from scripts.laughlm import watch_and_upload

    src = inspect.getsource(watch_and_upload.upload_new_checkpoints)
    assert "path_in_repo=ckpt.name" in src
    assert '"README.md"' in src
    assert '"README.*"' in src


def test_stage1_stage2_max_steps_shard_range_and_schedule_contracts():
    from scripts.laughlm import eval_loop_scaling, launch_tpu_slice, stage1_base_30b, stage2_anneal_5b
    from scripts.laughlm.common import parse_loop_depth_schedule, resolve_shard_range

    s1_pilot = stage1_base_30b.parse_args(
        [
            "--loop-preset",
            "pilot-1b",
            "--max-tokens",
            "250000000",
            "--shard-start",
            "0",
            "--shard-stop",
            "3",
            "--deep-init-scale",
            "--loop-depth-schedule",
            "2,4,4,6",
        ]
    )
    assert s1_pilot.max_tokens == 250_000_000
    assert s1_pilot.max_steps is None
    assert s1_pilot.shard_range == (0, 3)
    assert s1_pilot.deep_init_scale is True
    assert s1_pilot.loop_depth_schedule == (2, 4, 4, 6)

    s1_explicit_steps = stage1_base_30b.parse_args(["--loop-preset", "pilot-1b", "--max-steps", "42"])
    assert s1_explicit_steps.max_steps == 42

    s2_default = stage2_anneal_5b.parse_args(
        ["--init-checkpoint", "runs/s1/final_model", "--shard-start", "3", "--max-shards", "2"]
    )
    assert s2_default.max_steps is None
    assert s2_default.shard_range == (3, 5)
    assert stage2_anneal_5b.parse_args(
        ["--init-checkpoint", "runs/s1/final_model", "--max-steps", "10"]
    ).max_steps == 10

    eval_heldout = eval_loop_scaling.parse_args(
        [
            "--checkpoint",
            "runs/s1/final_model",
            "--eval-shard-start",
            "29",
            "--eval-shard-stop",
            "30",
        ]
    )
    assert eval_heldout.shard_range == (29, 30)

    assert resolve_shard_range(0, None, 2) is None
    assert resolve_shard_range(1, None, 2) == (1, 3)
    assert resolve_shard_range(2, 5, 1) == (2, 5)

    assert parse_loop_depth_schedule("2,4,4,6") == (2, 4, 4, 6)
    with pytest.raises(ValueError, match="at most 6 unique depths"):
        parse_loop_depth_schedule("1,2,3,4,5,6,7")

    slice_args = launch_tpu_slice.parse_args(
        [
            "--gcs-shard-dir",
            "gs://bucket/shards",
            "--compile-cache-dir",
            "gs://bucket/xla_cache",
            "--shard-start",
            "0",
            "--shard-stop",
            "10",
            "--deep-init-scale",
            "--loop-depth-schedule",
            "2,4,4,6",
        ]
    )
    cmd = launch_tpu_slice.build_launch_command(slice_args)
    assert "--compile-cache-dir" in cmd and "gs://bucket/xla_cache" in cmd
    assert "--shard-stop" in cmd and "10" in cmd
    assert "--deep-init-scale" in cmd
    assert "--loop-depth-schedule" in cmd and "2,4,4,6" in cmd


def test_preimport_tpu_cache_and_eval_accelerator_sync(tmp_path: Path):
    import inspect
    from scripts.laughlm import eval_loop_scaling
    from scripts.laughlm.common import configure_preimport_tpu_compile_cache

    cache_dir = tmp_path / "xla_cache"
    env = configure_preimport_tpu_compile_cache(cache_dir, base_env={})
    assert cache_dir.is_dir()
    assert env["TORCH_TPU_CACHE_DIR"] == str(cache_dir)
    assert env["TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT"] == str(cache_dir)
    assert env["XLA_COMPILATION_CACHE_PATH"] == str(cache_dir)

    # Explicit user overrides are never clobbered.
    preserved = configure_preimport_tpu_compile_cache(
        cache_dir,
        base_env={
            "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT": "gs://user-bucket/tier3",
            "XLA_COMPILATION_CACHE_PATH": "/custom/xla",
        },
    )
    assert preserved["TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT"] == "gs://user-bucket/tier3"
    assert preserved["XLA_COMPILATION_CACHE_PATH"] == "/custom/xla"
    assert preserved["TORCH_TPU_CACHE_DIR"] == str(cache_dir)

    # GCS URIs do not try to create local directories.
    gcs_env = configure_preimport_tpu_compile_cache("gs://my-bucket/cache", base_env={})
    assert gcs_env["TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT"] == "gs://my-bucket/cache"

    sync_src = inspect.getsource(eval_loop_scaling._synchronize_device)
    eval_src = inspect.getsource(eval_loop_scaling._evaluate_loop_depths)
    assert "torch.tpu" not in sync_src and "torch.tpu" not in eval_src
    assert "accelerator" in sync_src and "synchronize" in sync_src


def test_optin_arch_and_doc_boundary_cli_flags():
    import importlib.util
    from scripts.laughlm import stage1_base_30b, stage2_anneal_5b

    s1_off = stage1_base_30b.parse_args(["--loop-preset", "pilot-1b"])
    assert s1_off.pack_doc_boundary_mask is False
    assert s1_off.use_value_residual is False
    assert s1_off.use_qk_norm is False
    assert s1_off.use_attn_output_gate is False

    s1_on = stage1_base_30b.parse_args(
        [
            "--loop-preset",
            "pilot-1b",
            "--doc-boundary-mask",
            "--use-value-residual",
            "--use-qk-norm",
            "--use-attn-output-gate",
        ]
    )
    assert s1_on.pack_doc_boundary_mask is True
    assert s1_on.use_value_residual is True
    assert s1_on.use_qk_norm is True
    assert s1_on.use_attn_output_gate is True

    s2_off = stage2_anneal_5b.parse_args(["--init-checkpoint", "runs/s1/final_model"])
    assert s2_off.pack_doc_boundary_mask is False
    assert s2_off.use_value_residual is False
    assert s2_off.use_qk_norm is False
    assert s2_off.use_attn_output_gate is False

    s2_on = stage2_anneal_5b.parse_args(
        [
            "--init-checkpoint",
            "runs/s1/final_model",
            "--doc-boundary-mask",
            "--use-value-residual",
            "--use-qk-norm",
            "--use-attn-output-gate",
        ]
    )
    assert s2_on.pack_doc_boundary_mask is True
    assert s2_on.use_value_residual is True
    assert s2_on.use_qk_norm is True
    assert s2_on.use_attn_output_gate is True

    from scripts.laughlm import eval_loop_scaling

    ev_ns = eval_loop_scaling.parse_args(
        [
            "--checkpoint",
            "runs/stage1_pilot-1b/final_model",
            "--eval-shard-start",
            "29",
            "--eval-shard-stop",
            "30",
            "--output-json",
            "eval_loop_scaling.json",
        ]
    )
    assert ev_ns.shard_range == (29, 30)
    assert ev_ns.output_json == "eval_loop_scaling.json"

    if (
        importlib.util.find_spec("torch") is not None
        and importlib.util.find_spec("transformers") is not None
    ):
        assert (
            stage1_base_30b.main(
                [
                    "--loop-preset",
                    "pilot-1b",
                    "--doc-boundary-mask",
                    "--use-value-residual",
                    "--use-qk-norm",
                    "--use-attn-output-gate",
                    "--dry-run",
                ]
            )
            == 0
        )
        assert (
            stage2_anneal_5b.main(
                [
                    "--init-checkpoint",
                    "synthetic",
                    "--doc-boundary-mask",
                    "--use-value-residual",
                    "--use-qk-norm",
                    "--use-attn-output-gate",
                    "--dry-run",
                ]
            )
            == 0
        )


def test_laughlm_scripts_v6e_tiny_and_bpb_cli_contracts(tmp_path: Path) -> None:
    import json
    import sys

    scripts_dir = str(Path(__file__).resolve().parents[2])
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)

    from scripts.laughlm import eval_loop_scaling, stage1_base_30b, stage2_anneal_5b

    s1_nano = stage1_base_30b.parse_args(
        ["--nano-31m", "--head-dim", "256", "--fused-projections", "--mtp-num-heads", "1", "--mtp-loss-weight", "0.25"]
    )
    assert s1_nano.loop_preset == "nano-31m"
    assert s1_nano.head_dim == 256
    assert s1_nano.use_fused_projections is True
    assert s1_nano.mtp_num_heads == 1
    assert s1_nano.mtp_loss_weight == pytest.approx(0.25)

    s1_micro = stage1_base_30b.parse_args(["--micro-44m", "--vocab-size", "8192"])
    assert s1_micro.loop_preset == "micro-44m"
    assert s1_micro.vocab_size == 8192

    s2 = stage2_anneal_5b.parse_args(
        [
            "--init-checkpoint",
            "runs/s1/final_model",
            "--vocab-size",
            "8192",
            "--fused-projections",
            "--mtp-num-heads",
            "1",
            "--mtp-loss-weight",
            "0.15",
        ]
    )
    assert s2.vocab_size == 8192
    assert s2.use_fused_projections is True
    assert s2.mtp_num_heads == 1
    assert s2.mtp_loss_weight == pytest.approx(0.15)

    manifest_path = tmp_path / "val_manifest.json"
    manifest_path.write_text(json.dumps({"utf8_bytes": 4096, "tokens": 1024}), encoding="utf-8")
    ev_args = eval_loop_scaling.parse_args(
        ["--checkpoint", "ckpt", "--eval-manifest", str(manifest_path), "--max-eval-batches", "-1"]
    )
    assert ev_args.eval_manifest == str(manifest_path)
    assert ev_args.max_eval_batches == -1
    assert eval_loop_scaling._load_eval_manifest(str(manifest_path)) == (4096, 1024)


def test_eval_loop_scaling_exact_bpb_and_full_shard_json(tmp_path: Path) -> None:
    import json
    import math
    import sys

    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")

    scripts_dir = str(Path(__file__).resolve().parents[2])
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)

    from trainlm.config import LaughLMLoopConfig
    from trainlm.model import LaughLMLoopForCausalLM
    from scripts.laughlm import eval_loop_scaling

    cfg = LaughLMLoopConfig.laughlm_nano_31m(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        use_pallas_recurrent_norm=False,
        max_position_embeddings=32,
    )
    model = LaughLMLoopForCausalLM(cfg)
    gen = torch.Generator().manual_seed(7)
    ids = torch.randint(0, 64, (2, 16), generator=gen)
    batches = [{"input_ids": ids[:1], "labels": ids[:1]}, {"input_ids": ids[1:], "labels": ids[1:]}]
    rows = eval_loop_scaling._evaluate_loop_depths(
        model,
        batches,
        loops_list=[2, 4],
        device=torch.device("cpu"),
        utf8_bytes=120,
        manifest_token_count=30,
    )
    assert len(rows) == 2
    for row in rows:
        expected_bpb = (row["loss"] * 30.0) / (math.log(2.0) * 120.0)
        assert row["bpb"] == pytest.approx(expected_bpb, rel=1e-5, abs=1e-5)

    ckpt_dir = tmp_path / "ckpt"
    model.save_pretrained(ckpt_dir)
    manifest_path = tmp_path / "eval_manifest.json"
    manifest_path.write_text(json.dumps({"utf8_bytes": 120, "tokens": 30}), encoding="utf-8")
    out_json = tmp_path / "eval_loop_scaling.json"
    rc = eval_loop_scaling.main(
        [
            "--checkpoint",
            str(ckpt_dir),
            "--seq-len",
            "16",
            "--batch-size",
            "1",
            "--max-eval-batches",
            "-1",
            "--eval-manifest",
            str(manifest_path),
            "--loops",
            "2,4",
            "--output-json",
            str(out_json),
        ]
    )
    assert rc == 0
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert payload["utf8_bytes"] == 120
    assert all("bpb" in r for r in payload["results"])


def test_resolve_save_strategy_and_steps_contract() -> None:
    import sys

    scripts_dir = str(Path(__file__).resolve().parents[2])
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)

    from scripts.laughlm.common import resolve_save_strategy_and_steps

    assert resolve_save_strategy_and_steps(500, is_primary=True) == ("steps", 500)
    assert resolve_save_strategy_and_steps(500, is_primary=False) == ("no", None)
    assert resolve_save_strategy_and_steps(0, is_primary=True) == ("no", None)
    assert resolve_save_strategy_and_steps(None, is_primary=True) == ("no", None)


def test_stage1_save_steps_500_and_non_primary_rank_contract(tmp_path: Path) -> None:
    import sys

    pytest.importorskip("torch")

    scripts_dir = str(Path(__file__).resolve().parents[2])
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)

    from scripts.laughlm import stage1_base_30b, stage2_anneal_5b

    s1_args = stage1_base_30b.parse_args(
        ["--nano-31m", "--save-steps", "500", "--no-compile", "--output-dir", str(tmp_path / "s1")]
    )
    t_rank0 = stage1_base_30b.build_training_arguments(
        s1_args,
        accel_kind="cpu",
        rank=0,
        grad_accum=4,
        remat="auto",
        optim_name="adamw_torch",
        chunk_size=128,
    )
    assert t_rank0.save_strategy == "steps"
    assert t_rank0.save_steps == 500

    # Non-primary ranks disable saving and must omit save_steps (None) rather than crashing.
    t_rank1 = stage1_base_30b.build_training_arguments(
        stage1_base_30b.parse_args(
            ["--nano-31m", "--save-steps", "500", "--output-dir", str(tmp_path / "s1_tpu")]
        ),
        accel_kind="tpu",
        rank=1,
        grad_accum=4,
        remat="per_chunk",
        optim_name="adamw_bf16",
        chunk_size=2048,
    )
    assert t_rank1.save_strategy == "no"
    assert t_rank1.save_steps is None

    s1_nosave = stage1_base_30b.parse_args(
        ["--nano-31m", "--save-steps", "0", "--no-compile", "--output-dir", str(tmp_path / "s1_nosave")]
    )
    t_nosave = stage1_base_30b.build_training_arguments(
        s1_nosave,
        accel_kind="cpu",
        rank=0,
        grad_accum=4,
        remat="auto",
        optim_name="adamw_torch",
        chunk_size=128,
    )
    assert t_nosave.save_strategy == "no"
    assert t_nosave.save_steps is None

    s2_args = stage2_anneal_5b.parse_args(
        ["--init-checkpoint", "runs/s1", "--save-steps", "500", "--no-compile", "--output-dir", str(tmp_path / "s2")]
    )
    t2 = stage2_anneal_5b.build_training_arguments(
        s2_args,
        accel_kind="cpu",
        grad_accum=2,
        remat="auto",
        optim_name="adamw_torch",
        chunk_size=128,
    )
    assert t2.save_strategy == "steps"
    assert t2.save_steps == 500




