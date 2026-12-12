"""Pure-Python/stdlib contracts for Q&A stage configs, scripts, sandbox, and 100-Q suite."""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
import sys

REPO_ROOT = Path(__file__).parents[2]


def _parse_yaml_or_flat(path: Path) -> dict[str, object]:
    text = path.read_text(encoding="utf-8")
    try:
        import yaml

        return yaml.safe_load(text)
    except ModuleNotFoundError:
        parsed: dict[str, object] = {}
        for line in text.splitlines():
            stripped = line.split("#", 1)[0].strip()
            if not stripped or ":" not in stripped:
                continue
            key, raw_val = [part.strip() for part in stripped.split(":", 1)]
            if raw_val == "true":
                parsed[key] = True
            elif raw_val == "false":
                parsed[key] = False
            else:
                try:
                    parsed[key] = int(raw_val)
                except ValueError:
                    try:
                        parsed[key] = float(raw_val)
                    except ValueError:
                        parsed[key] = raw_val
        return parsed


def _load_tools_module():
    path = REPO_ROOT / "src" / "trainlm" / "qna" / "tools.py"
    spec = importlib.util.spec_from_file_location("trainlm_qna_tools_contract", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["trainlm_qna_tools_contract"] = mod
    spec.loader.exec_module(mod)
    return mod


def test_qna_scripts_parse_and_do_not_expose_tpu_internals() -> None:
    scripts_dir = REPO_ROOT / "scripts" / "qna"
    expected = {
        "__init__.py",
        "build_tokenizer.py",
        "eval_qna.py",
        "posttrain_stage.py",
        "prepare_data.py",
        "pull_assets.py",
        "run_tool_loop.py",
        "train_stage.py",
    }
    actual = {p.name for p in scripts_dir.glob("*.py")}
    assert expected.issubset(actual)
    for py_file in sorted(scripts_dir.glob("*.py")):
        ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))

    presets_text = (REPO_ROOT / "src" / "trainlm" / "qna" / "presets.py").read_text(encoding="utf-8")
    for preset in (
        "trainlm_qna_85m",
        "laughlm_micro_44m",
        "trainlm_small_165m",
        "trainlm_medium_385m",
        "trainlm_big_1b",
    ):
        assert preset in presets_text

    for cli_name in ("eval_qna.py", "run_tool_loop.py"):
        cli_text = (scripts_dir / cli_name).read_text(encoding="utf-8")
        assert "QNA_ARCH_PRESETS" in cli_text
        assert "--compile-decode" in cli_text


def test_qna_stage_yaml_configs_preserve_engine_defaults() -> None:
    s1 = _parse_yaml_or_flat(REPO_ROOT / "configs" / "qna" / "stage1_pretrain.yaml")
    s2 = _parse_yaml_or_flat(REPO_ROOT / "configs" / "qna" / "stage2_midtrain.yaml")
    s3 = _parse_yaml_or_flat(REPO_ROOT / "configs" / "qna" / "stage3_sft.yaml")
    s4 = _parse_yaml_or_flat(REPO_ROOT / "configs" / "qna" / "stage4_posttrain.yaml")

    assert s1["arch_preset"] == "trainlm_qna_85m"
    assert s1["optim"] == "muon"
    assert s1["lr_scheduler_type"] == "wso"
    assert s1["z_loss_weight"] == 1e-4
    assert s1["distributed_strategy"] == "ddp"
    assert s1["pack_doc_boundary_mask"] is True
    assert s1["save_total_limit"] == 2

    assert s2["lr_scheduler_type"] == "wsd"
    assert s2["sequence_length"] == 4096
    assert s2["rope_theta"] == 500000.0
    assert s2["distributed_strategy"] == "ddp"
    assert s2["save_total_limit"] == 2

    assert s3["loss_implementation"] == "chunked_linear"
    assert s3["distributed_strategy"] == "ddp"
    assert s3["ema_decay"] == 0.999
    assert s3["save_total_limit"] == 2

    assert s4["mode"] == "simpo"
    assert s4["ref_offload_to_cpu"] is True
    assert s4["clip_low"] == 0.20
    assert s4["clip_high"] == 0.28
    assert s4["dynamic_sampling"] is True


def test_qna_eval_100_json_structure_and_python_traps() -> None:
    payload = json.loads((REPO_ROOT / "benchmarks" / "qna_eval_100.json").read_text(encoding="utf-8"))
    items = payload["items"]
    assert len(items) == 100
    counts = {}
    for item in items:
        cat = item["category"]
        counts[cat] = counts.get(cat, 0) + 1
    assert counts == {
        "live_fact": 25,
        "python_trap": 25,
        "distractor_abstention": 25,
        "direct_chat": 25,
    }

    tools = _load_tools_module()
    res = tools.execute_python_sandbox('"strawberry".lower().count("r")')
    assert res.ok is True
    assert res.output == "3"


def test_qna_credit_burn_guard_cli_contracts() -> None:
    prep_path = REPO_ROOT / "scripts" / "qna" / "prepare_data.py"
    spec = importlib.util.spec_from_file_location("trainlm_qna_prepare_contract", prep_path)
    assert spec is not None and spec.loader is not None
    prep_mod = importlib.util.module_from_spec(spec)
    sys.modules["trainlm_qna_prepare_contract"] = prep_mod
    spec.loader.exec_module(prep_mod)

    pull_args = prep_mod.parse_args(
        [
            "--pull-shards-repo",
            "user/qna-shards",
            "--pull-path-prefix",
            "shards/stage1_25b",
            "--output-dir",
            "/tmp/shards",
        ]
    )
    assert pull_args.pull_shards_repo == "user/qna-shards"
    assert pull_args.pull_path_prefix == "shards/stage1_25b"
    assert pull_args.compress == "none"

    zstd_args = prep_mod.parse_args(
        [
            "--stage",
            "stage1",
            "--tokenizer-dir",
            "/tmp/tok",
            "--output-dir",
            "/tmp/out",
            "--compress",
            "zstd",
        ]
    )
    assert zstd_args.compress == "zstd"

    train_stage_text = (REPO_ROOT / "scripts" / "qna" / "train_stage.py").read_text(encoding="utf-8")
    for flag in (
        "--hf-checkpoint-repo",
        "--hf-checkpoint-prefix",
        "--hf-private",
        "--resume-from-checkpoint",
        "--abort-on-nan-steps",
        "--notify-url",
    ):
        assert flag in train_stage_text

    guards_path = REPO_ROOT / "src" / "trainlm" / "qna" / "guards.py"
    gspec = importlib.util.spec_from_file_location("trainlm_qna_guards_contract", guards_path)
    assert gspec is not None and gspec.loader is not None
    gmod = importlib.util.module_from_spec(gspec)
    sys.modules["trainlm_qna_guards_contract"] = gmod
    gspec.loader.exec_module(gmod)

    assert callable(gmod.NanAbortCallback)
    assert callable(gmod.send_notify_webhook)
    assert gmod.send_notify_webhook(None, title="noop", message="noop") is False


def test_qna_preflight_audit_pure_python_contracts() -> None:
    import importlib.util

    s2_yaml = (REPO_ROOT / "configs" / "qna" / "stage2_midtrain.yaml").read_text(encoding="utf-8")
    s3_yaml = (REPO_ROOT / "configs" / "qna" / "stage3_sft.yaml").read_text(encoding="utf-8")
    s4_yaml = (REPO_ROOT / "configs" / "qna" / "stage4_posttrain.yaml").read_text(encoding="utf-8")
    assert "max_tokens: 4000000000" in s2_yaml
    assert "warmup_steps: 100" in s2_yaml
    assert "sequence_length: 4096" in s3_yaml
    assert "max_length: 4096" in s4_yaml

    posttrain_path = REPO_ROOT / "scripts" / "qna" / "posttrain_stage.py"
    posttrain_src = posttrain_path.read_text(encoding="utf-8")
    assert '"--grpo-prompts-jsonl"' in posttrain_src
    assert "--allow-eval-as-grpo" in posttrain_src
    assert 'default=str(REPO_ROOT / "benchmarks" / "qna_eval_100.json")' in posttrain_src
    # Only --eval-benchmark should default to qna_eval_100.json, never --grpo-dataset
    for line in posttrain_src.splitlines():
        if "grpo_dataset" in line or "--grpo-dataset" in line or "--grpo-prompts-jsonl" in line:
            assert "qna_eval_100.json" not in line

    prepare_src = (REPO_ROOT / "scripts" / "qna" / "prepare_data.py").read_text(encoding="utf-8")
    for flag in ('"stage4"', '"grpo"', "--tool-mix-ratio", "raw_documents_consumed"):
        assert flag in prepare_src

    train_stage_src = (REPO_ROOT / "scripts" / "qna" / "train_stage.py").read_text(encoding="utf-8")
    assert "resolve_stage_preset_learning_rate" in train_stage_src
    assert "async_upload=True" in train_stage_src

    guards_src = (REPO_ROOT / "src" / "trainlm" / "qna" / "guards.py").read_text(encoding="utf-8")
    data_prep_src = (REPO_ROOT / "src" / "trainlm" / "qna" / "data_prep.py").read_text(encoding="utf-8")
    assert "HF_XET_HIGH_PERFORMANCE" in guards_src
    assert "HF_XET_HIGH_PERFORMANCE" in data_prep_src
    assert "HF_HUB_ENABLE_HF_TRANSFER" not in guards_src
    assert "HF_HUB_ENABLE_HF_TRANSFER" not in data_prep_src

    # Verify _enable_hf_xet_if_installed and async HFCheckpointSyncCallback in guards module
    guards_path = REPO_ROOT / "src" / "trainlm" / "qna" / "guards.py"
    gspec = importlib.util.spec_from_file_location("trainlm_qna_guards_preflight", guards_path)
    assert gspec is not None and gspec.loader is not None
    gmod = importlib.util.module_from_spec(gspec)
    gspec.loader.exec_module(gmod)
    assert callable(gmod._enable_hf_xet_if_installed)
    cb = gmod.HFCheckpointSyncCallback(output_dir=REPO_ROOT, hf_repo="org/test", async_upload=True)
    assert cb.async_upload is True


def test_qna_smoltalk2_and_code_filter_contracts() -> None:
    prepare_src = (REPO_ROOT / "scripts" / "qna" / "prepare_data.py").read_text(encoding="utf-8")
    for flag in (
        "--stage2-math-source",
        "--stage2-code-source",
        "--stage2-long-doc-blend",
        "--smoltalk2-max-chars",
        "--smoltalk2-max-tokens",
        "--smoltalk2-include-think",
        "--smoltalk2-include-multilingual",
        "--allow-sft-truncation",
        "--stage1-custom-dataset",
        "--stage2-custom-dataset",
        "--stage3-custom-dataset",
        "--stage4-preference-jsonl",
        "--custom-config",
        "--custom-split",
        "--custom-text-col",
    ):
        assert flag in prepare_src

    posttrain_src = (REPO_ROOT / "scripts" / "qna" / "posttrain_stage.py").read_text(encoding="utf-8")
    assert "load_custom_preference_pairs" in posttrain_src
    assert "--custom-config" in posttrain_src
    assert "--custom-split" in posttrain_src

    data_prep_src = (REPO_ROOT / "src" / "trainlm" / "qna" / "data_prep.py").read_text(encoding="utf-8")
    for symbol in (
        "SWALLOW_MATH_V2_REPO",
        "SWALLOW_CODE_V2_REPO",
        "SMOLTALK2_SFT_ENGLISH_ALLOWLIST",
        "SMOLTALK2_MID_EXCLUDED_TOKENS",
        "passes_python_syntax_filter",
        "skip_if_exceeds_max_length",
        "iter_custom_text_dataset",
        "iter_custom_sft_trajectories",
        "load_custom_preference_pairs",
    ):
        assert symbol in data_prep_src
    assert "multilingual" in data_prep_src
    assert "smoltalk-smollm3_everyday-conversations_no_think" in data_prep_src
    assert "OpenHermes-2.5_no_think" in data_prep_src

    # Verify prepare_data parser accepts new PR #223 CLI flags cleanly without torch.
    spec = importlib.util.spec_from_file_location(
        "trainlm_qna_prepare_data_smoltalk2_contract",
        REPO_ROOT / "scripts" / "qna" / "prepare_data.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    parsed = mod.parse_args(
        [
            "--stage",
            "stage2",
            "--stage2-source",
            "4b_mix",
            "--stage2-math-source",
            "swallow_math_v2",
            "--stage2-code-source",
            "swallow_code_v2",
            "--smoltalk2-max-chars",
            "12000",
            "--smoltalk2-max-tokens",
            "3600",
            "--output-dir",
            "/tmp/out",
        ]
    )
    assert parsed.stage2_math_source == "swallow_math_v2"
    assert parsed.stage2_code_source == "swallow_code_v2"
    assert parsed.stage2_long_doc_blend is True
    assert parsed.smoltalk2_max_chars == 12000
    assert parsed.smoltalk2_max_tokens == 3600
    assert parsed.smoltalk2_include_think is False
    assert parsed.smoltalk2_include_multilingual is False
    assert parsed.allow_sft_truncation is False


def test_trainlm_gradient_checkpointing_v5_signature_contract() -> None:
    modeling_path = REPO_ROOT / "src" / "trainlm" / "model" / "trainlm" / "modeling_trainlm.py"
    src = modeling_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(modeling_path))
    found = False
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name == "_set_gradient_checkpointing":
            arg_names = [a.arg for a in node.args.args] + [a.arg for a in node.args.kwonlyargs]
            assert "enable" in arg_names
            assert "gradient_checkpointing_func" in arg_names
            assert "every_n_layers" in arg_names
            assert node.args.kwarg is not None
            found = True
    assert found
    assert "_gradient_checkpointing_func" in src


def test_flex_attention_compile_and_qna_notebooks_contracts() -> None:
    import re

    attn_src = (REPO_ROOT / "src" / "trainlm" / "model" / "trainlm" / "attention.py").read_text(encoding="utf-8")
    assert "def _supports_fused_flex_attention" in attn_src
    assert "def _resolve_compiled_flex_attention" in attn_src
    assert "_COMPILED_FLEX_ATTENTION_FN" in attn_src

    removed_nbs = (
        "01_qna_tokenizer_32k.ipynb",
        "02_qna_sft_stage3_and_stage4_prep.ipynb",
        "03_qna_stage2_midtrain_4b_prep.ipynb",
        "04_qna_stage1_pretrain_21b_prep.ipynb",
    )
    nb_dir = REPO_ROOT / "notebooks" / "qna"
    for removed in removed_nbs:
        assert not (nb_dir / removed).exists(), f"Data-prep notebook should live in DataClean, not {removed}"

    expected_nbs = ("00_qna_gpu_smoke_test.ipynb",)
    script_texts = {
        p.name: p.read_text(encoding="utf-8")
        for p in (REPO_ROOT / "scripts" / "qna").glob("*.py")
    }

    for nb_name in expected_nbs:
        nb_path = nb_dir / nb_name
        assert nb_path.is_file(), f"Missing notebook {nb_path}"
        payload = json.loads(nb_path.read_text(encoding="utf-8"))
        assert payload.get("nbformat") == 4
        assert isinstance(payload.get("cells"), list) and len(payload["cells"]) >= 2
        full_src = "\n".join("".join(cell.get("source", [])) for cell in payload["cells"])
        assert f"https://colab.research.google.com/github/Dhiraj309/TrainLM/blob/main/notebooks/qna/{nb_name}" in full_src
        assert "colab-badge.svg" in full_src
        assert "hf_" + "secret" not in full_src.lower()
        assert "runtime.unassign()" in full_src

        # Verify every CLI flag passed to scripts/qna/<script>.py actually exists in that script.
        for line in full_src.splitlines():
            m = re.search(r"scripts/qna/([a-zA-Z0-9_]+\.py)(.*)", line)
            if not m:
                continue
            script_name, tail = m.group(1), m.group(2)
            assert script_name in script_texts
            for raw_flag in re.findall(r"--[a-z0-9-]+", tail):
                base_flag = raw_flag[5:] if raw_flag.startswith("--no-") else raw_flag[2:]
                assert (f"--{base_flag}" in script_texts[script_name]) or (raw_flag in script_texts[script_name]), (
                    f"Unknown flag {raw_flag} for {script_name} in {nb_name}"
                )


def test_pull_assets_cli_and_explicit_v1_contracts(tmp_path: Path) -> None:
    spec = importlib.util.spec_from_file_location(
        "trainlm_qna_pull_assets_contract",
        REPO_ROOT / "scripts" / "qna" / "pull_assets.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    args = mod.parse_args(
        [
            "--repo",
            "owner/trainlm-qna-shards",
            "--asset",
            "all",
            "--output-dir",
            str(tmp_path / "assets"),
        ]
    )
    assert args.repo == "owner/trainlm-qna-shards"
    assert args.asset == "all"
    assert args.verify_manifests is True

    # Verify explicit_v1 shard + sidecar files check passes when complete and fails if missing a sidecar.
    s3_dir = tmp_path / "s3"
    s3_dir.mkdir(parents=True)
    for fname in (
        "stage3_sft_00000.bin",
        "stage3_sft_00000.documents.u64",
        "stage3_sft_00000.target_ids.i64",
        "stage3_sft_00000.loss_mask.u8",
    ):
        (s3_dir / fname).write_bytes(b"\x00")
    manifest = {
        "payload_format": "explicit_v1",
        "files": {
            "tokens": "stage3_sft_00000.bin",
            "documents": "stage3_sft_00000.documents.u64",
            "target_ids": "stage3_sft_00000.target_ids.i64",
            "loss_mask": "stage3_sft_00000.loss_mask.u8",
        },
    }
    (s3_dir / "stage3_sft_00000.manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    res = mod.verify_pulled_asset_dir("stage3", s3_dir)
    assert res["manifest_count"] == 1
    assert res["verified_files"] == 4

    (s3_dir / "stage3_sft_00000.loss_mask.u8").unlink()
    try:
        mod.verify_pulled_asset_dir("stage3", s3_dir)
        raise AssertionError("Expected FileNotFoundError for missing sidecar")
    except FileNotFoundError:
        pass

    # Verify legacy scripts carry DataClean deprecation notices.
    for script_name in ("build_tokenizer.py", "prepare_data.py"):
        assert "Dhiraj309/DataClean" in (REPO_ROOT / "scripts" / "qna" / script_name).read_text(encoding="utf-8")


def test_ephemeral_hf_checkpoint_resume_and_retention_contracts(tmp_path: Path) -> None:
    guards_src = (REPO_ROOT / "src" / "trainlm" / "qna" / "guards.py").read_text(encoding="utf-8")
    for symbol in (
        "HF_CHECKPOINT_COMPLETE_MARKER",
        "prune_old_hf_checkpoints",
        "hf_save_total_limit",
        "write_completion_marker",
        "require_completion_marker",
    ):
        assert symbol in guards_src

    train_src = (REPO_ROOT / "scripts" / "qna" / "train_stage.py").read_text(encoding="utf-8")
    for token in (
        "--hf-save-total-limit",
        "--hf-sync-strict",
        "effective_resume",
        '"auto"',
        "write_completion_marker=True",
    ):
        assert token in train_src

    posttrain_src = (REPO_ROOT / "scripts" / "qna" / "posttrain_stage.py").read_text(encoding="utf-8")
    for token in ("--hf-checkpoint-repo", "--hf-checkpoint-prefix", "--hf-private"):
        assert token in posttrain_src

    data_prep_src = (REPO_ROOT / "src" / "trainlm" / "qna" / "data_prep.py").read_text(encoding="utf-8")
    assert "_state" in data_prep_src
    assert "ignore_patterns" in data_prep_src

    spec = importlib.util.spec_from_file_location(
        "trainlm_qna_pull_assets_uint16_contract",
        REPO_ROOT / "scripts" / "qna" / "pull_assets.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    s1_dir = tmp_path / "s1_uint16"
    s1_dir.mkdir(parents=True)
    (s1_dir / "stage1_00000.bin").write_bytes(b"\x00\x00")
    (s1_dir / "stage1_00000.documents.u64").write_bytes(b"\x00" * 8)
    manifest = {
        "schema_version": 1,
        "compatibility_profile": "explicit_v1",
        "token_dtype": "uint16",
        "data_path": "stage1_00000.bin",
        "documents": {"path": "stage1_00000.documents.u64"},
    }
    (s1_dir / "stage1_00000.manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    res = mod.verify_pulled_asset_dir("stage1", s1_dir)
    assert res["manifest_count"] == 1
    assert res["verified_files"] == 2

    trainer_cfg_src = (REPO_ROOT / "src" / "trainlm" / "config" / "trainer.py").read_text(encoding="utf-8")
    assert "stop_at_tokens" in trainer_cfg_src
    engine_src = (REPO_ROOT / "src" / "trainlm" / "training" / "trainer.py").read_text(encoding="utf-8")
    assert "_active_token_budget" in engine_src
    assert "_reached_milestone_stop" in engine_src
    api_src = (REPO_ROOT / "src" / "trainlm" / "api.py").read_text(encoding="utf-8")
    assert "build_console_step_record" in api_src
    assert "metrics.jsonl" in api_src
    train_stage_src = (REPO_ROOT / "scripts" / "qna" / "train_stage.py").read_text(encoding="utf-8")
    assert "--stop-at-tokens" in train_stage_src
    guards_src = (REPO_ROOT / "src" / "trainlm" / "qna" / "guards.py").read_text(encoding="utf-8")
    assert "metrics.jsonl" in guards_src


def test_rocm_multi_backend_and_attn_impl_contracts() -> None:
    train_stage_src = (REPO_ROOT / "scripts" / "qna" / "train_stage.py").read_text(encoding="utf-8")
    assert "--attn-impl" in train_stage_src
    assert '"auto", "flex", "sdpa", "varlen"' in train_stage_src

    docker_script = REPO_ROOT / "scripts" / "rocm" / "run_docker.sh"
    assert docker_script.is_file()
    docker_text = docker_script.read_text(encoding="utf-8")
    assert "rocm/pytorch:latest" in docker_text
    assert "--device=/dev/kfd" in docker_text
    assert "--device=/dev/dri" in docker_text
    assert "--shm-size 16G" in docker_text


