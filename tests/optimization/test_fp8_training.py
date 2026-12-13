"""FP8 recipe CLI, module filter, MFU peak, and mocked torchao integration."""

from __future__ import annotations

import importlib.util
import sys
import types
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from torch import nn

from trainlm.optimization.quantized_training import (
    _default_module_filter,
    apply_quantized_training,
)
from trainlm.training.performance import _resolve_fp8_peak

ROOT = Path(__file__).resolve().parents[2]


def _load_train_stage():
    spec = importlib.util.spec_from_file_location(
        "qna_train_stage_fp8", ROOT / "scripts" / "qna" / "train_stage.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_cli_parses_fp8_recipe() -> None:
    mod = _load_train_stage()
    assert mod.parse_args([]).fp8_recipe == "none"
    for recipe in ("tensorwise", "rowwise", "mxfp8"):
        assert mod.parse_args(["--fp8-recipe", recipe]).fp8_recipe == recipe
    with pytest.raises(SystemExit):
        mod.parse_args(["--fp8-recipe", "bogus"])


def test_module_filter_exclusions() -> None:
    excl = ("lm_head", "embed_tokens")
    assert _default_module_filter(nn.Linear(64, 64), "layers.0.q_proj", excl)
    assert not _default_module_filter(nn.Linear(64, 64), "lm_head", excl)
    assert not _default_module_filter(nn.Linear(64, 64), "model.embed_tokens", excl)
    assert not _default_module_filter(nn.Linear(64, 60), "layers.0.o_proj", excl)
    assert not _default_module_filter(nn.Linear(24, 64), "layers.0.k_proj", excl)
    # mxfp8 needs 32-divisible dims
    assert not _default_module_filter(nn.Linear(48, 64), "x", excl, 32)
    assert _default_module_filter(nn.Linear(64, 96), "x", excl, 32)


def test_fp8_peak_rtx5090_and_fallback() -> None:
    peak, _ = _resolve_fp8_peak(device_type="cuda", device_name="NVIDIA GeForce RTX 5090")
    assert peak == 419_000_000_000_000.0
    peak, _ = _resolve_fp8_peak(device_type="cuda", device_name="NVIDIA L40S")
    assert peak == 2 * 362_050_000_000_000.0
    assert _resolve_fp8_peak(device_type="cuda", device_name="Unknown GPU") == (None, None)


def _install_fake_torchao(monkeypatch, calls):
    float8 = types.ModuleType("torchao.float8")

    class Float8LinearConfig:
        enable_fsdp_float8_all_gather = False

        @classmethod
        def from_recipe_name(cls, name):
            calls["recipe"] = name
            return cls()

    def convert_to_float8_training(model, config=None, module_filter_fn=None):
        calls["config"] = config
        calls["converted"] = [
            n for n, m in model.named_modules() if module_filter_fn(m, n)
        ]

    float8.Float8LinearConfig = Float8LinearConfig
    float8.convert_to_float8_training = convert_to_float8_training
    monkeypatch.setitem(sys.modules, "torchao", types.ModuleType("torchao"))
    monkeypatch.setitem(sys.modules, "torchao.float8", float8)


def test_apply_fp8_recipe_with_mocked_torchao(monkeypatch) -> None:
    calls: dict = {}
    _install_fake_torchao(monkeypatch, calls)

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.embed_tokens = nn.Linear(64, 64)
            self.proj = nn.Linear(64, 64)
            self.odd = nn.Linear(64, 50)
            self.lm_head = nn.Linear(64, 64)

    result = apply_quantized_training(
        Tiny(), mode="fp8", fp8_recipe="rowwise", enable_fsdp_float8_all_gather=True
    )
    assert calls["recipe"] == "rowwise"
    assert calls["converted"] == ["proj"]
    assert calls["config"].enable_fsdp_float8_all_gather is True
    assert result.recipe == "rowwise" and result.backend == "torchao.float8"


def test_missing_torchao_raises_clear_error(monkeypatch) -> None:
    for name in ("torchao", "torchao.float8"):
        monkeypatch.setitem(sys.modules, name, None)
    with pytest.raises(RuntimeError, match="torchao"):
        apply_quantized_training(nn.Linear(16, 16), mode="fp8", fp8_recipe="tensorwise")


def test_training_arguments_fp8_recipe_enables_fp8() -> None:
    from trainlm import TrainLMTrainingArguments

    args = TrainLMTrainingArguments(output_dir="x", fp8_recipe="tensorwise")
    assert args.quantized_training == "fp8"
    with pytest.raises(ValueError):
        TrainLMTrainingArguments(output_dir="x", fp8_recipe="bad")
