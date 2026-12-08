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


@pytest.mark.parametrize(
    ("preset_name", "expected_min", "expected_max", "hidden", "layers", "heads", "kv_heads", "ff"),
    [
        ("trainlm_small_165m", 155_000_000, 175_000_000, 768, 22, 6, 2, 2048),
        ("trainlm_medium_385m", 375_000_000, 395_000_000, 1024, 28, 8, 4, 3072),
        ("trainlm_big_1b", 980_000_000, 1_050_000_000, 1536, 35, 12, 4, 4608),
    ],
)
def test_multi_size_32k_presets_alignment_and_param_counts(
    preset_name: str,
    expected_min: int,
    expected_max: int,
    hidden: int,
    layers: int,
    heads: int,
    kv_heads: int,
    ff: int,
) -> None:
    cfg = build_qna_model_config(preset_name)
    assert cfg.vocab_size == 32768
    assert cfg.hidden_size == hidden
    assert cfg.num_hidden_layers == layers
    assert cfg.num_attention_heads == heads
    assert cfg.num_key_value_heads == kv_heads
    assert cfg.head_dim == 128
    assert cfg.intermediate_size == ff
    assert cfg.tie_word_embeddings is True
    assert cfg.use_qk_norm is True
    assert cfg.use_value_residual is True
    assert cfg.deep_init_scale is True
    for dim in (cfg.vocab_size, cfg.hidden_size, cfg.head_dim, cfg.intermediate_size):
        assert dim % 128 == 0

    with torch.device("meta"):
        model = TrainLMForCausalLM(cfg)
    unique_params = count_unique_parameters(model)
    assert expected_min <= unique_params <= expected_max


def test_weights_only_cross_device_resume_and_rope_context_extension(tmp_path) -> None:
    from trainlm.qna.presets import load_weights_only_checkpoint

    torch.manual_seed(17)
    base_cfg = build_qna_model_config(
        "trainlm_qna_85m",
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        max_position_embeddings=64,
        rope_theta=100000.0,
    )
    model = TrainLMForCausalLM(base_cfg)

    # 1. Reload from HF snapshot directory with 2048->4096-style sequence + rope_theta extension.
    hf_dir = tmp_path / "hf_snap"
    model.save_pretrained(hf_dir)
    ext_from_hf = load_weights_only_checkpoint(
        hf_dir,
        max_position_embeddings=128,
        rope_theta=500000.0,
    )
    assert ext_from_hf.config.max_position_embeddings == 128
    assert ext_from_hf.config.rope_theta == pytest.approx(500000.0)
    for layer in ext_from_hf.model.layers:
        assert layer.self_attn.rotary_emb.rope_theta == pytest.approx(500000.0)
    assert torch.equal(model.model.embed_tokens.weight, ext_from_hf.model.embed_tokens.weight)

    long_ids = torch.randint(0, 128, (1, 96), dtype=torch.long)
    with torch.no_grad():
        logits = ext_from_hf(input_ids=long_ids).logits
    assert logits.shape == (1, 96, 128)

    # 2. Reload weights-only from trainer_state.pt (ignoring optimizer state).
    pt_path = tmp_path / "trainer_state.pt"
    prefixed_sd = {f"_orig_mod.{k}": v for k, v in model.state_dict().items()}
    torch.save({"model": prefixed_sd, "optimizer": {"dummy": 1}, "step": 42}, pt_path)
    ext_from_pt = load_weights_only_checkpoint(
        pt_path,
        arch_preset="trainlm_qna_85m",
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=128,
        max_position_embeddings=128,
        rope_theta=500000.0,
    )
    assert ext_from_pt.config.max_position_embeddings == 128
    assert ext_from_pt.config.rope_theta == pytest.approx(500000.0)
    assert torch.equal(model.model.layers[0].self_attn.q_proj.weight, ext_from_pt.model.layers[0].self_attn.q_proj.weight)

