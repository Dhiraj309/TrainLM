"""Contract tests for the LaughLM-Nano-31M (V=8192) TPU v5e-1 training notebook."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = REPO_ROOT / "notebooks" / "TrainLM_LaughLM_Nano_31M_v5e1.ipynb"


def test_nano31m_v5e1_training_notebook_structure_and_ast() -> None:
    assert NOTEBOOK.is_file(), f"Missing notebook: {NOTEBOOK}"
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4

    cells = notebook["cells"]
    assert len(cells) == 7
    assert cells[0]["cell_type"] == "markdown"
    code_cells = [cell for cell in cells if cell["cell_type"] == "code"]
    assert len(code_cells) == 6

    cell_ids = [cell.get("id", "") for cell in cells]
    assert all(re.fullmatch(r"[a-zA-Z0-9-_]+", cid) for cid in cell_ids)
    assert len(set(cell_ids)) == len(cell_ids), "Cell IDs must be unique."
    assert all(cell.get("execution_count") is None for cell in code_cells)
    assert all(not cell.get("outputs") for cell in code_cells)

    for index, cell in enumerate(code_cells):
        ast.parse("".join(cell["source"]), filename=f"{NOTEBOOK}:code-{index}")

    config_src = "".join(cells[1]["source"])
    for knob in ("MODE", "DATASET_REPO", "OUTPUT_DIR", "COMPILE_CACHE_DIR", "HF_UPLOAD_REPO"):
        assert knob in config_src

    setup_src = "".join(cells[2]["source"])
    assert "subprocess.Popen" in setup_src
    assert "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT" in setup_src
    assert "XLA_COMPILATION_CACHE_PATH" in setup_src
    assert setup_src.index("TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT") < setup_src.index("import torch")

    full_source = "\n".join("".join(c["source"]) for c in cells)
    for required in (
        "Dhiraj45/laughlm-ablation-8k-vs-49k",
        "heldout_val_8k.bin",
        "eval_manifest.json",
        "eval_loop_scaling_bpb.json",
        "scripts/laughlm/stage1_base_30b.py",
        "scripts/laughlm/eval_loop_scaling.py",
        "HfApi",
    ):
        assert required in full_source


def test_nano31m_v5e1_notebook_cli_flags_match_scripts(tmp_path: Path) -> None:
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))

    from scripts.laughlm import eval_loop_scaling, stage1_base_30b

    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    train_src = "".join(notebook["cells"][4]["source"])
    eval_src = "".join(notebook["cells"][5]["source"])

    for flag in (
        "--nano-31m",
        "--vocab-size",
        "--repo-id",
        "--subfolder",
        "--shard-start",
        "--shard-stop",
        "--tokenizer-id",
        "--micro-batch-size",
        "--grad-accum",
        "--max-steps",
        "--warmup-steps",
        "--logging-steps",
        "--save-steps",
        "--fused-projections",
        "--deep-init-scale",
        "--loop-depth-schedule",
        "--doc-boundary-mask",
        "--use-value-residual",
        "--mtp-num-heads",
        "--compile-cache-dir",
        "--output-dir",
    ):
        assert flag in train_src, f"Missing training flag {flag!r} in notebook"

    s1_args = stage1_base_30b.parse_args(
        [
            "--nano-31m",
            "--vocab-size",
            "8192",
            "--repo-id",
            "Dhiraj45/laughlm-ablation-8k-vs-49k",
            "--subfolder",
            "stage1_8k",
            "--shard-start",
            "0",
            "--shard-stop",
            "5",
            "--tokenizer-id",
            "/tmp/laughlm_ablation_8k/tokenizer",
            "--micro-batch-size",
            "16",
            "--grad-accum",
            "4",
            "--max-steps",
            "2300",
            "--warmup-steps",
            "230",
            "--logging-steps",
            "25",
            "--save-steps",
            "500",
            "--fused-projections",
            "--deep-init-scale",
            "--loop-depth-schedule",
            "4,8,8,8",
            "--doc-boundary-mask",
            "--use-value-residual",
            "--mtp-num-heads",
            "1",
            "--compile-cache-dir",
            "/tmp/tpu_compile_cache",
            "--output-dir",
            str(tmp_path / "out"),
        ]
    )
    assert s1_args.loop_preset == "nano-31m"
    assert s1_args.vocab_size == 8192
    assert s1_args.micro_batch_size == 16
    assert s1_args.grad_accum == 4
    assert s1_args.max_steps == 2300
    assert s1_args.use_fused_projections is True
    assert s1_args.deep_init_scale is True
    assert s1_args.loop_depth_schedule == (4, 8, 8, 8)
    assert s1_args.pack_doc_boundary_mask is True
    assert s1_args.use_value_residual is True
    assert s1_args.mtp_num_heads == 1

    for flag in (
        "--checkpoint",
        "--repo-id",
        "--subfolder",
        "--eval-shard-start",
        "--eval-shard-stop",
        "--seq-len",
        "--batch-size",
        "--max-eval-batches",
        "--eval-manifest",
        "--loops",
        "--compile-cache-dir",
        "--output-json",
    ):
        assert flag in eval_src, f"Missing eval flag {flag!r} in notebook"

    ev_args = eval_loop_scaling.parse_args(
        [
            "--checkpoint",
            str(tmp_path / "out" / "final_model"),
            "--repo-id",
            "Dhiraj45/laughlm-ablation-8k-vs-49k",
            "--subfolder",
            "eval",
            "--eval-shard-start",
            "0",
            "--eval-shard-stop",
            "1",
            "--seq-len",
            "2048",
            "--batch-size",
            "16",
            "--max-eval-batches",
            "-1",
            "--eval-manifest",
            "/tmp/laughlm_ablation_8k/eval/eval_manifest.json",
            "--loops",
            "1,2,4,6,8",
            "--compile-cache-dir",
            "/tmp/tpu_compile_cache",
            "--output-json",
            str(tmp_path / "eval_loop_scaling_bpb.json"),
        ]
    )
    assert ev_args.max_eval_batches == -1
    assert ev_args.eval_manifest == "/tmp/laughlm_ablation_8k/eval/eval_manifest.json"
    assert ev_args.loops == "1,2,4,6,8"
