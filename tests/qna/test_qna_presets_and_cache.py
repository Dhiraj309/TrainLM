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
    assert cfg.use_attn_output_gate is True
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


def test_output_gate_kv_cache_parity_and_compile_safe_cu_seqlens(monkeypatch, tmp_path) -> None:
    import trainlm.model.trainlm.attention as attn_mod
    from scripts.qna import train_stage

    torch.manual_seed(29)
    model = build_qna_model(
        "trainlm_small_165m",
        vocab_size=256,
        hidden_size=256,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=512,
        max_position_embeddings=64,
    )
    model.eval()
    assert model.config.use_attn_output_gate is True
    for layer in model.model.layers:
        assert layer.self_attn.o_gate_proj is not None
        assert torch.isfinite(layer.self_attn.o_gate_proj.weight).all()

    input_ids = torch.randint(0, 256, (1, 10), dtype=torch.long)
    with torch.no_grad():
        full_logits = model(input_ids=input_ids, use_cache=False).logits
    cache = model.allocate_kv_cache(batch_size=1, max_cache_len=16)
    with torch.no_grad():
        prefill = model(
            input_ids=input_ids[:, :5],
            past_key_values=cache,
            use_cache=True,
            cache_position=torch.arange(5, dtype=torch.long),
        )
        torch.testing.assert_close(prefill.logits, full_logits[:, :5, :], atol=1e-4, rtol=1e-4)
        for pos in range(5, 10):
            step = model(
                input_ids=input_ids[:, pos : pos + 1],
                past_key_values=cache,
                use_cache=True,
                cache_position=torch.tensor([pos], dtype=torch.long),
            )
            torch.testing.assert_close(step.logits[:, 0, :], full_logits[:, pos, :], atol=1e-4, rtol=1e-4)

    # When torch.compiler.is_compiling() is active, compute_segment_cu_seqlens must avoid .item().
    monkeypatch.setattr(attn_mod, "_is_torch_compiling", lambda: True)
    seg = torch.tensor([[0, 0, 1, 1, 2, 2]], dtype=torch.long)
    cu, max_len = attn_mod.compute_segment_cu_seqlens(seg)
    assert cu.tolist() == [0, 2, 4, 6]
    assert max_len == 6

    # train_stage must clear num_train_epochs when --max-steps or --max-tokens overrides stage3_sft.yaml.
    s3_cfg = train_stage.load_stage_yaml(train_stage.DEFAULT_STAGE_CONFIGS["stage3"])
    t_args_steps = train_stage.build_stage_training_arguments(
        s3_cfg,
        output_dir=tmp_path / "s3_steps",
        accel_kind="cpu",
        max_steps_override=50,
        batch_size_override=2,
        grad_accum_override=4,
        gradient_checkpointing_override=True,
        save_total_limit_override=2,
        pack_doc_boundary_override=False,
    )
    assert t_args_steps.num_train_epochs is None
    assert t_args_steps.max_steps == 50
    assert t_args_steps.per_device_train_batch_size == 2
    assert t_args_steps.gradient_accumulation_steps == 4
    assert t_args_steps.gradient_checkpointing is True
    assert t_args_steps.save_total_limit == 2
    assert t_args_steps.packing is False

    t_args_toks = train_stage.build_stage_training_arguments(
        s3_cfg,
        output_dir=tmp_path / "s3_toks",
        accel_kind="tpu",
        max_tokens_override=100_000,
    )
    assert t_args_toks.num_train_epochs is None
    assert t_args_toks.max_tokens == 100_000
    assert t_args_toks.save_total_limit == 2


def test_trainlm_gradient_checkpointing_transformers_v5_and_backward() -> None:
    import functools

    from trainlm.api import _enable_model_gradient_checkpointing
    from trainlm.config import TrainLMConfig
    from trainlm.model.trainlm import TrainLMForCausalLM
    from trainlm.qna.presets import prepare_qna_model_for_device

    cfg = TrainLMConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        num_hidden_layers=4,
        max_position_embeddings=64,
        use_qk_norm=True,
        use_value_residual=True,
        use_attn_output_gate=True,
    )
    model = TrainLMForCausalLM(cfg)
    model.train()

    def _is_ckpt_enabled(m: Any) -> bool:
        val = getattr(m, "is_activation_checkpointing", None)
        return bool(val) if val is not None else bool(m.is_gradient_checkpointing)

    # 1. Transformers 4.x/5.x activation_checkpointing_enable()/gradient_checkpointing_enable() via api.py and presets.py.
    _enable_model_gradient_checkpointing(model)
    assert model.config.use_cache is False
    assert _is_ckpt_enabled(model) is True

    input_ids = torch.randint(0, 256, (2, 16))
    out = model(input_ids=input_ids, labels=input_ids)
    out.loss.backward()
    assert model.model.embed_tokens.weight.grad is not None
    model.zero_grad()

    # 2. Direct transformers 5.x _set_gradient_checkpointing(enable=True, gradient_checkpointing_func=..., every_n_layers=2).
    ckpt_calls: list[int] = []

    def _recording_ckpt(fn, *args, **kwargs):
        ckpt_calls.append(len(args))
        return torch.utils.checkpoint.checkpoint(fn, *args, use_reentrant=False, **kwargs)

    model._set_gradient_checkpointing(
        enable=True,
        gradient_checkpointing_func=_recording_ckpt,
        every_n_layers=2,
    )
    assert model.model.layers[0].gradient_checkpointing is True
    assert model.model.layers[1].gradient_checkpointing is False
    assert model.model.layers[2].gradient_checkpointing is True
    assert model.model.layers[3].gradient_checkpointing is False

    out2 = model(input_ids=input_ids, labels=input_ids)
    out2.loss.backward()
    assert len(ckpt_calls) == 2
    model.zero_grad()

    # 3. prepare_qna_model_for_device(..., gradient_checkpointing=True) disables use_cache and runs backward.
    model2 = TrainLMForCausalLM(cfg)
    model2, _, _ = prepare_qna_model_for_device(model2, device="cpu", dtype="fp32", gradient_checkpointing=True)
    assert model2.config.use_cache is False
    assert _is_ckpt_enabled(model2) is True
    model2.train()
    model2(input_ids=input_ids, labels=input_ids).loss.backward()
    assert model2.model.layers[0].self_attn.q_proj.weight.grad is not None

    # 4. Legacy (module, enable) positional signature still works cleanly.
    model2._set_gradient_checkpointing(model2.model, False)
    assert model2.model.gradient_checkpointing is False
    _ = functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=False)

    # 5. Prefer activation_checkpointing_enable over deprecated gradient_checkpointing_enable (zero FutureWarning).
    import warnings

    from trainlm.pretraining import _enable_scratch_gradient_checkpointing

    class _V5CheckpointingStub(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = type("_Cfg", (), {"use_cache": True})()
            self.enabled_via: str | None = None
            self.received_kwargs: dict[str, Any] | None = None

        @property
        def is_activation_checkpointing(self) -> bool:
            return self.enabled_via is not None

        def activation_checkpointing_enable(self, activation_checkpointing_kwargs=None) -> None:
            self.enabled_via = "activation_checkpointing_enable"
            self.received_kwargs = activation_checkpointing_kwargs

        def gradient_checkpointing_enable(self, gradient_checkpointing_kwargs=None) -> None:
            warnings.warn("gradient_checkpointing_enable is deprecated", FutureWarning, stacklevel=2)
            self.enabled_via = "gradient_checkpointing_enable"
            self.received_kwargs = gradient_checkpointing_kwargs

    for helper in (
        _enable_model_gradient_checkpointing,
        _enable_scratch_gradient_checkpointing,
        lambda m: prepare_qna_model_for_device(m, device="cpu", dtype="fp32", gradient_checkpointing=True),
    ):
        stub = _V5CheckpointingStub()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            helper(stub)
        assert not [w for w in caught if issubclass(w.category, FutureWarning)]
        assert stub.enabled_via == "activation_checkpointing_enable"
        assert stub.received_kwargs == {"use_reentrant": False}
        assert stub.is_activation_checkpointing is True
        assert stub.config.use_cache is False


def test_flex_attention_compile_dispatch_and_sm_fallback(monkeypatch) -> None:
    import trainlm.model.trainlm.attention as attn_mod

    assert attn_mod._supports_fused_flex_attention(torch.device("cpu")) is False

    # Simulate CUDA SM 7.5 (Turing T4) vs SM 8.9 (Ada L4/L40S).
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(attn_mod.torch.version, "hip", None, raising=False)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (7, 5))
    assert attn_mod._supports_fused_flex_attention(torch.device("cuda", 0)) is False

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _dev: (8, 9))
    assert attn_mod._supports_fused_flex_attention(torch.device("cuda", 0)) is True

    # Reset cached compiled flex function and test torch.compile dispatch on SM 8.9.
    compile_calls: list[dict] = []
    sentinel_raw = lambda q, k, v, **kw: q  # noqa: E731
    sentinel_compiled = lambda q, k, v, **kw: q + 1  # noqa: E731

    def _fake_compile(fn, **kwargs):
        compile_calls.append({"fn": fn, "kwargs": kwargs})
        return sentinel_compiled

    monkeypatch.setattr(attn_mod, "_FLEX_ATTENTION_FN", sentinel_raw)
    monkeypatch.setattr(attn_mod, "_COMPILED_FLEX_ATTENTION_FN", None)
    monkeypatch.setattr(attn_mod, "_is_torch_compiling", lambda: False)
    monkeypatch.setattr(torch, "compile", _fake_compile)

    resolved_eager = attn_mod._resolve_compiled_flex_attention(sentinel_raw, device=torch.device("cuda", 0))
    assert resolved_eager is sentinel_compiled
    assert len(compile_calls) == 1
    assert compile_calls[0]["kwargs"].get("dynamic") is False

    # Second call reuses cached compiled wrapper.
    assert attn_mod._resolve_compiled_flex_attention(sentinel_raw, device=torch.device("cuda", 0)) is sentinel_compiled
    assert len(compile_calls) == 1

    # Inside outer torch.compile, return raw flex_fn directly.
    monkeypatch.setattr(attn_mod, "_is_torch_compiling", lambda: True)
    assert attn_mod._resolve_compiled_flex_attention(sentinel_raw, device=torch.device("cuda", 0)) is sentinel_raw



