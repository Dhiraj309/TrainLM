import ast
import json
import re
from pathlib import Path


NOTEBOOK = Path("notebooks/TrainLM_v5e1_MFU_Benchmark.ipynb")


def test_v5e1_mfu_benchmark_notebook_is_runnable_and_focused():
    notebook = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    assert all(
        re.fullmatch(r"[a-zA-Z0-9-_]+", cell.get("id", ""))
        for cell in notebook["cells"]
    )
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert len(code_cells) == 9
    assert all(cell.get("execution_count") is None for cell in code_cells)
    assert all(not cell.get("outputs") for cell in code_cells)

    for index, cell in enumerate(code_cells):
        ast.parse("".join(cell["source"]), filename=f"{NOTEBOOK}:cell-{index}")

    source = "\n".join("".join(cell["source"]) for cell in notebook["cells"])
    for required in (
        "TrainLM_v5e1_MFU_Benchmark.ipynb",
        "--no-deps",
        "MODELS_TO_RUN",
        "HuggingFaceTB/SmolLM2-135M",
        "HuggingFaceTB/SmolLM2-360M",
        "Qwen/Qwen2.5-0.5B",
        "Qwen/Qwen3-0.6B",
        "RUN_EAGER",
        "RUN_COMPILED",
        "RUN_PROFILER",
        "RUN_OPTIN_MFU_GATE",
        "OPTIN_GATE_KEYS",
        "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT",
        "XLA_COMPILATION_CACHE_PATH",
        "pack_doc_boundary_mask",
        "use_value_residual",
        "use_qk_norm",
        "use_attn_output_gate",
        "USE_SYNTHETIC_DATA",
        "chunked_linear",
        "torch.profiler.profile",
        "trainlm_v5e1_mfu_benchmark.json",
        "--force-reinstall",
        'BRANCH = "main"',
        "remote_revision",
        "laughlm-loop-135m-pallas-on",
        "laughlm-loop-135m-pallas-on-bs8",
        "laughlm-loop-135m-gate-full",
        "is_pallas_recurrent_norm_available()",
        "is_pallas_splash_available()",
    ):
        assert required in source, f"Missing {required!r} in {NOTEBOOK}"
    config_cell = next(c for c in notebook["cells"] if c.get("id") == "config")
    config_src = "".join(config_cell["source"])
    assert 'MODELS_TO_RUN = (\n    "laughlm-loop-135m-pallas-on",\n    "laughlm-loop-135m-pallas-on-bs8",\n)' in config_src
    assert "RUN_EAGER = False" in config_src
    assert "RUN_COMPILED = True" in config_src
    assert "RUN_PROFILER = False" in config_src
    assert "RUN_OPTIN_MFU_GATE = True" in config_src
    assert "LinearCausalLMTrainingView" not in source
    assert 'accelerator="auto"' not in source
    assert "native_tpu" in source


def test_laughlm_loop_tpu_pilot_notebook_contracts():
    pilot_path = Path("notebooks/LaughLM_Loop_TPU_Pilot.ipynb")
    notebook = json.loads(pilot_path.read_text(encoding="utf-8"))
    assert notebook["nbformat"] == 4
    assert all(
        re.fullmatch(r"[a-zA-Z0-9-_]+", cell.get("id", ""))
        for cell in notebook["cells"]
    )
    code_cells = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
    assert len(code_cells) == 4
    assert all(cell.get("execution_count") is None for cell in code_cells)
    assert all(not cell.get("outputs") for cell in code_cells)
    for index, cell in enumerate(code_cells):
        ast.parse("".join(cell["source"]), filename=f"{pilot_path}:cell-{index}")

    source = "\n".join("".join(cell["source"]) for cell in notebook["cells"])
    for required in (
        "TORCH_TPU_TIER3_COMPILATION_CACHE_ROOT",
        "XLA_COMPILATION_CACHE_PATH",
        "/tmp/tpu_compile_cache",
        "discover_tpu",
        "scripts/laughlm/stage1_base_30b.py",
        "scripts/laughlm/eval_loop_scaling.py",
        "--loop-preset",
        "--shard-start",
        "--shard-stop",
        "--max-tokens",
        "--deep-init-scale",
        "--loop-depth-schedule",
        "--doc-boundary-mask",
        "--use-value-residual",
        "--use-qk-norm",
        "--use-attn-output-gate",
        "--eval-shard-start",
        "--eval-shard-stop",
        "--output-json",
        "eval_loop_scaling.json",
        "Once upon a time",
        "The key difference between",
        "def fibonacci(n):",
        "In 1969, engineers",
    ):
        assert required in source, f"Missing {required!r} in {pilot_path}"


def test_v5e1_mfu_benchmark_notebook_has_v6e_tiny_presets() -> None:
    notebook_path = Path(__file__).resolve().parents[2] / "notebooks" / "TrainLM_v5e1_MFU_Benchmark.ipynb"
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    source = "\n".join("".join(cell["source"]) for cell in notebook["cells"])
    for required in (
        "RUN_V6E_TINY_GATE = True",
        "V6E_TINY_GATE_KEYS",
        "laughlm-nano-31m-bs16",
        "laughlm-nano-31m-bs32",
        "laughlm-nano-31m-hd256-fused-bs32",
        "laughlm-nano-31m-hd256-fused-mtp-bs32",
        "laughlm-micro-44m-bs16",
        "laughlm-micro-44m-bs32",
        "laughlm-micro-44m-hd256-fused-bs32",
        "LaughLMLoopConfig.laughlm_nano_31m",
        "LaughLMLoopConfig.laughlm_micro_44m",
        "use_fused_projections",
        "mtp_num_heads",
    ):
        assert required in source, f"Missing {required!r} in {notebook_path}"



