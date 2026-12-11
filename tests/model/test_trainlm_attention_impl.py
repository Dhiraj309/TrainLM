from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from trainlm.config import TrainLMConfig
from trainlm.model.trainlm import attention as attention_mod


def _fake_cuda_tensor(shape: tuple[int, ...], *, dtype: torch.dtype = torch.bfloat16) -> torch.Tensor:
    tensor = torch.zeros(shape, dtype=dtype)
    return tensor


def test_supports_fused_flex_attention_respects_torch_compile_disable_env(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(attention_mod.torch.cuda, "is_available", lambda: False)
    fake_device = SimpleNamespace(type="cuda")

    monkeypatch.delenv("TORCH_COMPILE_DISABLE", raising=False)
    monkeypatch.setattr(attention_mod.torch._dynamo, "config", SimpleNamespace(disable=False))
    assert attention_mod._supports_fused_flex_attention(fake_device) is True

    monkeypatch.setenv("TORCH_COMPILE_DISABLE", "1")
    assert attention_mod._supports_fused_flex_attention(fake_device) is False

    monkeypatch.delenv("TORCH_COMPILE_DISABLE", raising=False)
    monkeypatch.setattr(attention_mod.torch._dynamo, "config", SimpleNamespace(disable=True))
    assert attention_mod._supports_fused_flex_attention(fake_device) is False


def test_attn_impl_sdpa_bypasses_flex_attention(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TORCH_COMPILE_DISABLE", raising=False)
    monkeypatch.setattr(attention_mod.torch._dynamo, "config", SimpleNamespace(disable=False))
    monkeypatch.setattr(attention_mod.torch.cuda, "is_available", lambda: False)

    flex_called = False

    def _forbid_flex(*args, **kwargs):
        nonlocal flex_called
        flex_called = True
        raise AssertionError("flex_attention must be bypassed when attn_impl='sdpa'")

    def _forbid_create_mask(*args, **kwargs):
        nonlocal flex_called
        flex_called = True
        raise AssertionError("create_block_mask must be bypassed when attn_impl='sdpa'")

    monkeypatch.setattr(attention_mod, "_FLEX_ATTENTION_FN", _forbid_flex)
    monkeypatch.setattr(attention_mod, "_FLEX_CREATE_BLOCK_MASK", _forbid_create_mask)
    monkeypatch.setattr(attention_mod, "_is_cuda_device", lambda tensor: True)

    seg_ids = torch.zeros((1, 128), dtype=torch.long)
    assert (
        attention_mod.build_gpu_doc_mask(
            seg_ids,
            head_dim=64,
            attn_impl="sdpa",
        )
        is None
    )

    cfg = TrainLMConfig(
        vocab_size=256,
        hidden_size=128,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=256,
        max_position_embeddings=128,
        attn_impl="sdpa",
    )
    attn = attention_mod.TrainLMAttention(cfg, is_first_layer=True)
    hidden = torch.randn(1, 16, 128)
    pos_ids = torch.arange(16).unsqueeze(0)
    out, _ = attn(
        hidden,
        position_ids=pos_ids,
        gpu_doc_mask=("flex_attention", object()),
        segment_ids=torch.zeros((1, 16), dtype=torch.long),
    )
    assert out.shape == (1, 16, 128)
    assert flex_called is False


def test_attn_impl_flex_raises_when_compile_disabled(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("TORCH_COMPILE_DISABLE", "1")

    with pytest.raises(RuntimeError, match="attn_impl='flex' requires torch.compile"):
        attention_mod.build_gpu_doc_mask(
            torch.zeros((1, 128), dtype=torch.long),
            head_dim=64,
            attn_impl="flex",
        )

    cfg = TrainLMConfig(
        vocab_size=256,
        hidden_size=128,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=256,
        max_position_embeddings=128,
        attn_impl="flex",
    )
    attn = attention_mod.TrainLMAttention(cfg, is_first_layer=True)
    hidden = torch.randn(1, 8, 128)
    pos_ids = torch.arange(8).unsqueeze(0)
    with pytest.raises(RuntimeError, match="attn_impl='flex' requires torch.compile"):
        attn(hidden, position_ids=pos_ids)
