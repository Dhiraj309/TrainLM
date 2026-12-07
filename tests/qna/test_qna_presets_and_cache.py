"""Tests for trainlm_qna_85m dense preset, deep_init_scale, and KV-cache parity."""

from __future__ import annotations

import math

import pytest

torch = pytest.importorskip("torch")

from trainlm.config import LaughLMLoopConfig, TrainLMConfig, trainlm_qna_85m
from trainlm.model import TrainLMForCausalLM, TrainLMStaticKVCache
from trainlm.qna.presets import (
    build_qna_model,
    build_qna_model_config,
    count_unique_parameters,
)


def test_trainlm_qna_85m_dimensions_and_param_count() -> None:
    cfg = trainlm_qna_85m()
    assert isinstance(cfg, TrainLMConfig)
    assert cfg.hidden_size == 768
    assert cfg.num_hidden_layers == 12
    assert cfg.num_attention_heads == 6
    assert cfg.num_key_value_heads == 2
    assert cfg.head_dim == 128
    assert cfg.intermediate_size == 2048
    assert cfg.vocab_size == 16384
    assert cfg.tie_word_embeddings is True
    assert cfg.use_qk_norm is True
    assert cfg.use_value_residual is True
    assert cfg.deep_init_scale is True
    for dim in (
        cfg.hidden_size,
        cfg.head_dim,
        cfg.intermediate_size,
        cfg.vocab_size,
    ):
        assert dim % 128 == 0

    model = TrainLMForCausalLM(cfg)
    unique_params = count_unique_parameters(model)
    assert 85_000_000 <= unique_params <= 90_000_000

    cfg_32k = trainlm_qna_85m(vocab_size=32768, qk_norm=True)
    assert cfg_32k.vocab_size == 32768
    assert cfg_32k.use_qk_norm is True

    loop_cfg = build_qna_model_config("laughlm_micro_44m", vocab_size=16384, use_pallas_recurrent_norm=False)
    assert isinstance(loop_cfg, LaughLMLoopConfig)
    assert loop_cfg.vocab_size == 16384


def test_dense_deep_init_scale_only_scales_output_projections() -> None:
    kwargs = dict(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        max_position_embeddings=64,
        use_qk_norm=True,
        use_value_residual=True,
    )
    torch.manual_seed(11)
    m_base = TrainLMForCausalLM(TrainLMConfig(**kwargs, deep_init_scale=False))
    torch.manual_seed(11)
    m_scaled = TrainLMForCausalLM(TrainLMConfig(**kwargs, deep_init_scale=True))

    expected_scale = 1.0 / math.sqrt(2.0 * 4)
    assert torch.equal(m_base.model.embed_tokens.weight, m_scaled.model.embed_tokens.weight)
    for lb, ls in zip(m_base.model.layers, m_scaled.model.layers):
        assert torch.equal(lb.self_attn.q_proj.weight, ls.self_attn.q_proj.weight)
        assert torch.equal(lb.mlp.gate_proj.weight, ls.mlp.gate_proj.weight)
        assert torch.allclose(lb.self_attn.o_proj.weight * expected_scale, ls.self_attn.o_proj.weight)
        assert torch.allclose(lb.mlp.down_proj.weight * expected_scale, ls.mlp.down_proj.weight)


def test_trainlm_qna_preset_static_kv_cache_prefill_decode_parity() -> None:
    torch.manual_seed(5)
    model = build_qna_model(
        "trainlm_qna_85m",
        vocab_size=256,
        hidden_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=512,
        max_position_embeddings=64,
    )
    model.eval()

    input_ids = torch.randint(0, 256, (1, 10), dtype=torch.long)
    with torch.no_grad():
        full_logits = model(input_ids=input_ids, use_cache=False).logits

    cache = model.allocate_kv_cache(batch_size=1, max_cache_len=16)
    assert isinstance(cache, TrainLMStaticKVCache)
    with torch.no_grad():
        prefill = model(
            input_ids=input_ids[:, :6],
            past_key_values=cache,
            use_cache=True,
            cache_position=torch.arange(6, dtype=torch.long),
        )
        torch.testing.assert_close(prefill.logits, full_logits[:, :6, :], atol=1e-4, rtol=1e-4)
        for pos in range(6, 10):
            step = model(
                input_ids=input_ids[:, pos : pos + 1],
                past_key_values=cache,
                use_cache=True,
                cache_position=torch.tensor([pos], dtype=torch.long),
            )
            torch.testing.assert_close(step.logits[:, 0, :], full_logits[:, pos, :], atol=1e-4, rtol=1e-4)
