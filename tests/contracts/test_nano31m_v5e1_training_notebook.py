"""Contract tests for the LaughLM-Nano-31M (V=8192) TPU v5e-1 notebook and Colab badges."""

from __future__ import annotations

import ast
import json
from pathlib import Path
import re

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK = REPO_ROOT / "notebooks" / "TrainLM_LaughLM_Nano_31M_v5e1.ipynb"


def test_nano31m_v5e1_training_notebook_uses_hf_trainer_ux() -> None:
    assert NOTEBOOK.is_file(), f"Missing notebook: {NOTEBOOK}"
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4

    cells = notebook["cells"]
    assert len(cells) == 5
    assert cells[0]["cell_type"] == "markdown"
    code_cells = [cell for cell in cells if cell["cell_type"] == "code"]
    assert len(code_cells) == 4

    cell_ids = [cell.get("id", "") for cell in cells]
    assert all(re.fullmatch(r"[a-zA-Z0-9-_]+", cid) for cid in cell_ids)
    assert len(set(cell_ids)) == len(cell_ids), "Cell IDs must be unique."
    assert all(cell.get("execution_count") is None for cell in code_cells)
    assert all(not cell.get("outputs") for cell in code_cells)

    for index, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        ast.parse(src, filename=f"{NOTEBOOK}:code-{index}")
        assert len(src.splitlines()) <= 35, f"Code cell {index} should stay concise ({len(src.splitlines())} lines)."

    full_source = "\n".join("".join(c["source"]) for c in cells)
    for required in (
        "colab-badge.svg",
        "TrainLMTrainer(",
        "TrainLMTrainingArguments(",
        "LaughLMLoopConfig.laughlm_nano_31m(",
        "PackedBinDataset.from_hub(",
        'accelerator="native_tpu"',
        "torch_compile=True",
        'loss_implementation="chunked_linear"',
        "trainer.train()",
        "trainer.save_model(",
        'save_steps=500 if MODE == "full" else None',
        "Dhiraj45/laughlm-ablation-8k-vs-49k",
        "heldout_val_8k.bin",
        "eval_manifest.json",
        "eval_loop_scaling_bpb.json",
    ):
        assert required in full_source, f"Missing {required!r} in {NOTEBOOK}"

    for forbidden in (
        "scripts/laughlm/",
        "subprocess.Popen",
        "TORCH_TPU_CACHE_DIR",
        "XLA_COMPILATION_CACHE_PATH",
        "git clone",
    ):
        assert forbidden not in full_source, f"Internal plumbing {forbidden!r} should stay hidden from end-user notebook"


def test_every_notebook_has_colab_button() -> None:
    notebooks_dir = REPO_ROOT / "notebooks"
    for nb_path in sorted(notebooks_dir.glob("*.ipynb")):
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        head_src = "".join("".join(c["source"]) for c in nb["cells"][:2])
        expected_url = f"https://colab.research.google.com/github/Dhiraj309/TrainLM/blob/main/notebooks/{nb_path.name}"
        assert "colab-badge.svg" in head_src, f"Missing Colab badge in {nb_path.name}"
        assert expected_url in head_src, f"Missing main Colab URL {expected_url!r} in {nb_path.name}"
