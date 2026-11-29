"""CPU/mocked-ROCm unit tests for AMD Instinct MI300X (gfx942) MFU fast paths."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest


def _load_stage1_module():
    script_path = Path(__file__).resolve().parents[2] / "scripts" / "laughlm" / "stage1_base_30b.py"
    spec = importlib.util.spec_from_file_location("stage1_base_30b_test", script_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_resolve_hardware_peak_mi300x_and_gfx942() -> None:
    pytest.importorskip("torch")
    from trainlm.training.performance import _resolve_hardware_peak
    expected_peak = 1_307_400_000_000_000.0
    for name in ("AMD Instinct MI300X", "AMD Instinct MI300X OAM", "gfx942"):
        for precision in ("bf16", "fp16"):
            peak, source = _resolve_hardware_peak(
                device_type="cuda",
                device_name=name,
                precision=precision,
            )
            assert peak == pytest.approx(expected_peak)
            assert source is not None and "mi300x" in source.lower()

    fp32_peak, fp32_source = _resolve_hardware_peak(
        device_type="cuda",
        device_name="AMD Instinct MI300X",
        precision="fp32",
    )
    assert fp32_peak is None
    assert fp32_source is None


def test_attention_uses_native_enable_gqa_without_repeat_kv(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    from trainlm.config import TrainLMConfig
    import trainlm.model.trainlm.attention as attn_mod

    config = TrainLMConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=32,
        tie_word_embeddings=True,
    )
    attn = attn_mod.TrainLMAttention(config, is_first_layer=True)

    captured: dict[str, Any] = {}

    def _forbid_repeat_kv(*args, **kwargs):
        raise AssertionError("_repeat_kv should not be called when enable_gqa is supported")

    def _fake_sdpa(q, k, v, **kwargs):
        captured["q_shape"] = tuple(q.shape)
        captured["k_shape"] = tuple(k.shape)
        captured["v_shape"] = tuple(v.shape)
        captured["kwargs"] = kwargs
        return torch.zeros_like(q)

    monkeypatch.setattr(attn_mod, "_sdpa_supports_enable_gqa", lambda: True)
    monkeypatch.setattr(attn_mod, "_repeat_kv", _forbid_repeat_kv)
    monkeypatch.setattr(F, "scaled_dot_product_attention", _fake_sdpa)

    x = torch.randn(2, 16, 128)
    pos = torch.arange(16).unsqueeze(0).expand(2, 16)
    out = attn(x, pos, attention_mask=None, segment_ids=None)
    assert out.shape == (2, 16, 128)
    assert captured["q_shape"] == (2, 4, 16, 32)
    assert captured["k_shape"] == (2, 1, 16, 32)
    assert captured["v_shape"] == (2, 1, 16, 32)
    assert captured["kwargs"]["is_causal"] is True
    assert captured["kwargs"]["enable_gqa"] is True
    assert captured["kwargs"]["attn_mask"] is None


def test_attention_falls_back_to_repeat_kv_when_enable_gqa_unsupported(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    from trainlm.config import TrainLMConfig
    import trainlm.model.trainlm.attention as attn_mod

    config = TrainLMConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=32,
        tie_word_embeddings=True,
    )
    attn = attn_mod.TrainLMAttention(config, is_first_layer=True)

    captured: dict[str, Any] = {}

    def _fake_sdpa(q, k, v, **kwargs):
        captured["k_shape"] = tuple(k.shape)
        captured["v_shape"] = tuple(v.shape)
        captured["kwargs"] = kwargs
        return torch.zeros_like(q)

    monkeypatch.setattr(attn_mod, "_sdpa_supports_enable_gqa", lambda: False)
    monkeypatch.setattr(F, "scaled_dot_product_attention", _fake_sdpa)

    x = torch.randn(2, 16, 128)
    pos = torch.arange(16).unsqueeze(0).expand(2, 16)
    attn(x, pos, attention_mask=None, segment_ids=None)
    assert captured["k_shape"] == (2, 4, 16, 32)
    assert captured["v_shape"] == (2, 4, 16, 32)
    assert "enable_gqa" not in captured["kwargs"]


def test_compute_segment_cu_seqlens_and_flash_varlen_dispatch(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    from trainlm.config import TrainLMConfig
    import trainlm.model.trainlm.attention as attn_mod

    segment_ids = torch.tensor(
        [
            [0, 0, 1, 1, 1, 2],
            [0, 0, 0, 1, 1, 1],
        ],
        dtype=torch.long,
    )
    cu_seqlens, max_seqlen = attn_mod.compute_segment_cu_seqlens(segment_ids)
    assert cu_seqlens.dtype == torch.int32
    assert cu_seqlens.tolist() == [0, 2, 5, 6, 9, 12]
    assert max_seqlen == 3

    varlen_calls: list[dict[str, Any]] = []

    def _fake_flash_varlen(q, k, v, **kwargs):
        varlen_calls.append(
            {
                "q_shape": tuple(q.shape),
                "k_shape": tuple(k.shape),
                "v_shape": tuple(v.shape),
                **kwargs,
            }
        )
        return torch.zeros_like(q)

    def _forbid_sdpa(*args, **kwargs):
        raise AssertionError("dense SDPA should not be invoked when flash_varlen handles segment_ids")

    monkeypatch.setattr(attn_mod, "_is_cuda_device", lambda tensor: True)
    monkeypatch.setattr(attn_mod, "_resolve_flash_attn_varlen_func", lambda: _fake_flash_varlen)
    monkeypatch.setattr(F, "scaled_dot_product_attention", _forbid_sdpa)

    config = TrainLMConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=1,
        head_dim=32,
        tie_word_embeddings=True,
    )
    attn = attn_mod.TrainLMAttention(config, is_first_layer=True)
    x = torch.randn(2, 6, 128)
    pos = torch.arange(6).unsqueeze(0).expand(2, 6)
    out = attn(x, pos, attention_mask=None, segment_ids=segment_ids)
    assert out.shape == (2, 6, 128)
    assert len(varlen_calls) == 1
    assert varlen_calls[0]["q_shape"] == (12, 4, 32)
    assert varlen_calls[0]["k_shape"] == (12, 1, 32)
    assert varlen_calls[0]["v_shape"] == (12, 1, 32)
    assert varlen_calls[0]["cu_seqlens_q"].tolist() == [0, 2, 5, 6, 9, 12]
    assert varlen_calls[0]["max_seqlen_q"] == 3
    assert varlen_calls[0]["causal"] is True


def test_loop_model_reuses_flex_attention_block_mask_across_layers(monkeypatch) -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F

    from trainlm.config.configuration_trainlm import LaughLMLoopConfig
    import trainlm.model.trainlm.attention as attn_mod
    from trainlm.model.trainlm.loop import LaughLMLoopForCausalLM

    mask_creations: list[dict[str, Any]] = []
    flex_calls: list[dict[str, Any]] = []
    sentinel_mask = object()

    def _fake_create_block_mask(mask_mod, B, H, Q_LEN, KV_LEN, device=None, BLOCK_SIZE=128, _compile=True):
        mask_creations.append(
            {
                "B": B,
                "H": H,
                "Q_LEN": Q_LEN,
                "KV_LEN": KV_LEN,
                "BLOCK_SIZE": BLOCK_SIZE,
                "_compile": _compile,
            }
        )
        return sentinel_mask

    def _fake_flex_attention(q, k, v, *, block_mask=None, enable_gqa=False):
        flex_calls.append(
            {
                "q_shape": tuple(q.shape),
                "k_shape": tuple(k.shape),
                "block_mask": block_mask,
                "enable_gqa": enable_gqa,
            }
        )
        return torch.zeros_like(q)

    def _forbid_sdpa(*args, **kwargs):
        raise AssertionError("dense SDPA should not run when flex_attention handles segment_ids")

    monkeypatch.setattr(attn_mod, "_is_cuda_device", lambda tensor: True)
    monkeypatch.setattr(attn_mod, "_resolve_flash_attn_varlen_func", lambda: None)
    monkeypatch.setattr(
        attn_mod,
        "_resolve_flex_attention",
        lambda: (_fake_flex_attention, _fake_create_block_mask),
    )
    monkeypatch.setattr(F, "scaled_dot_product_attention", _forbid_sdpa)

    config = LaughLMLoopConfig(
        vocab_size=256,
        hidden_size=128,
        intermediate_size=256,
        num_prelude_layers=1,
        num_core_layers=1,
        num_coda_layers=1,
        num_loop_iterations=3,
        truncated_bptt_steps=3,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=64,
        pack_doc_boundary_mask=True,
        eos_token_id=0,
        tie_word_embeddings=True,
    )
    model = LaughLMLoopForCausalLM(config)
    model.eval()

    input_ids = torch.randint(1, 256, (1, 128), dtype=torch.long)
    input_ids[0, 63] = 0
    outputs = model(input_ids=input_ids)
    assert outputs.logits.shape == (1, 128, 256)

    # One BlockMask created per forward pass and reused across all 1 + 3*1 + 1 = 5 layers.
    assert len(mask_creations) == 1
    assert mask_creations[0]["BLOCK_SIZE"] == 128
    assert mask_creations[0]["_compile"] is True
    assert len(flex_calls) == 5
    assert all(call["block_mask"] is sentinel_mask for call in flex_calls)
    assert all(call["enable_gqa"] is True for call in flex_calls)
    assert all(call["k_shape"] == (1, 1, 128, 64) for call in flex_calls)


def test_stage1_cli_mi300x_compile_dataloader_and_save_steps_flags() -> None:
    pytest.importorskip("torch")
    stage1 = _load_stage1_module()

    args = stage1.parse_args(
        [
            "--nano-31m",
            "--vocab-size",
            "8192",
            "--torch-compile-mode",
            "max-autotune-no-cudagraphs",
            "--dataloader-num-workers",
            "6",
            "--save-steps",
            "0",
        ]
    )
    assert args.torch_compile_mode == "max-autotune-no-cudagraphs"
    assert args.dataloader_num_workers == 6

    common_kwargs = {
        "rank": 0,
        "grad_accum": 4,
        "remat": "disabled",
        "optim_name": "adamw_torch",
        "chunk_size": 2048,
    }

    cuda_ta = stage1.build_training_arguments(args, accel_kind="cuda", **common_kwargs)
    assert cuda_ta.torch_compile is True
    assert cuda_ta.torch_compile_mode == "max-autotune-no-cudagraphs"
    assert cuda_ta.dataloader_num_workers == 6
    assert cuda_ta.dataloader_pin_memory is True
    assert cuda_ta.save_strategy == "no"
    assert cuda_ta.save_steps is None

    default_args = stage1.parse_args(["--nano-31m", "--save-steps", "500"])
    cuda_default_ta = stage1.build_training_arguments(
        default_args, accel_kind="cuda", **common_kwargs
    )
    assert cuda_default_ta.dataloader_num_workers == 4
    assert cuda_default_ta.dataloader_pin_memory is True
    assert cuda_default_ta.save_strategy == "steps"
    assert cuda_default_ta.save_steps == 500

    tpu_default_ta = stage1.build_training_arguments(
        default_args, accel_kind="tpu", **common_kwargs
    )
    assert tpu_default_ta.dataloader_num_workers == 0
    assert tpu_default_ta.dataloader_pin_memory is False
