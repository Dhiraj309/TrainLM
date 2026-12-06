"""Tests for static-shape KV caching, V1 value residual parity, and HF generate()."""

from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")

from trainlm.config import LaughLMLoopConfig, TrainLMConfig
from trainlm.model import (
    LaughLMLoopForCausalLM,
    TrainLMForCausalLM,
    TrainLMStaticKVCache,
)


def _tiny_dense_config(**overrides) -> TrainLMConfig:
    defaults = {
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_hidden_layers": 3,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "max_position_embeddings": 32,
        "use_value_residual": True,
        "use_qk_norm": True,
        "use_attn_output_gate": True,
        "use_cache": True,
    }
    defaults.update(overrides)
    return TrainLMConfig(**defaults)


def _tiny_loop_config(**overrides) -> LaughLMLoopConfig:
    defaults = {
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_prelude_layers": 1,
        "num_core_layers": 1,
        "num_coda_layers": 1,
        "num_loop_iterations": 2,
        "train_min_loops": 2,
        "train_max_loops": 2,
        "truncated_bptt_steps": 2,
        "use_pallas_recurrent_norm": False,
        "max_position_embeddings": 32,
        "use_value_residual": True,
        "use_qk_norm": True,
        "use_attn_output_gate": True,
        "use_cache": True,
    }
    defaults.update(overrides)
    return LaughLMLoopConfig(**defaults)


def test_dense_trainlm_static_kv_cache_prefill_decode_parity_and_generate() -> None:
    torch.manual_seed(7)
    cfg = _tiny_dense_config()
    model = TrainLMForCausalLM(cfg)
    model.eval()

    input_ids = torch.randint(0, cfg.vocab_size, (2, 9), dtype=torch.long)
    with torch.no_grad():
        full_logits = model(input_ids=input_ids, use_cache=False).logits

    cache = model.allocate_kv_cache(batch_size=2, max_cache_len=16)
    assert len(cache) == cfg.num_hidden_layers
    for k_buf, v_buf in zip(cache.key_cache, cache.value_cache):
        assert k_buf.shape == (2, cfg.num_key_value_heads, 16, cfg.head_dim)
        assert v_buf.shape == (2, cfg.num_key_value_heads, 16, cfg.head_dim)

    prefill_len = 5
    with torch.no_grad():
        prefill_out = model(
            input_ids=input_ids[:, :prefill_len],
            past_key_values=cache,
            use_cache=True,
            cache_position=torch.arange(prefill_len, dtype=torch.long),
        )
        assert prefill_out.past_key_values is cache
        assert cache.get_seq_length() == prefill_len
        torch.testing.assert_close(
            prefill_out.logits,
            full_logits[:, :prefill_len, :],
            atol=1e-4,
            rtol=1e-4,
        )

        for step_pos in range(prefill_len, input_ids.shape[1]):
            step_out = model(
                input_ids=input_ids[:, step_pos : step_pos + 1],
                past_key_values=cache,
                use_cache=True,
                cache_position=torch.tensor([step_pos], dtype=torch.long),
            )
            assert cache.get_seq_length() == step_pos + 1
            for k_buf, v_buf in zip(cache.key_cache, cache.value_cache):
                assert k_buf.shape == (2, cfg.num_key_value_heads, 16, cfg.head_dim)
                assert v_buf.shape == (2, cfg.num_key_value_heads, 16, cfg.head_dim)
            torch.testing.assert_close(
                step_out.logits[:, 0, :],
                full_logits[:, step_pos, :],
                atol=1e-4,
                rtol=1e-4,
            )

    # Auto-allocated cache path + HF generate() greedy parity (including left-pad mask).
    prompt = input_ids[:1, :4]
    greedy_ids = prompt.clone()
    auto_cache = None
    with torch.no_grad():
        for idx in range(3):
            step_in = greedy_ids if idx == 0 else greedy_ids[:, -1:]
            step_out = model(input_ids=step_in, past_key_values=auto_cache, use_cache=True)
            auto_cache = step_out.past_key_values
            assert isinstance(auto_cache, TrainLMStaticKVCache)
            next_tok = step_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            greedy_ids = torch.cat([greedy_ids, next_tok], dim=-1)

        hf_generated = model.generate(
            prompt,
            max_new_tokens=3,
            do_sample=False,
            use_cache=True,
        )
    assert torch.equal(hf_generated, greedy_ids)

    # Left-padded batch generate smoke test (all-False query rows must stay finite).
    padded_prompt = torch.tensor([[0, 0, 5, 7], [1, 2, 3, 4]], dtype=torch.long)
    padded_mask = torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]], dtype=torch.long)
    with torch.no_grad():
        padded_gen = model.generate(
            padded_prompt,
            attention_mask=padded_mask,
            max_new_tokens=2,
            do_sample=False,
            use_cache=True,
        )
    assert padded_gen.shape == (2, 6)


@pytest.mark.parametrize("num_loops", [1, 2])
def test_laughlm_loop_per_loop_kv_cache_parity(num_loops: int) -> None:
    torch.manual_seed(13)
    cfg = _tiny_loop_config(num_loop_iterations=num_loops)
    model = LaughLMLoopForCausalLM(cfg)
    model.eval()

    input_ids = torch.randint(0, cfg.vocab_size, (2, 8), dtype=torch.long)
    with torch.no_grad():
        full_logits = model(
            input_ids=input_ids,
            use_cache=False,
            num_loops=num_loops,
        ).logits

    cache = model.allocate_kv_cache(
        batch_size=2,
        max_cache_len=16,
        num_loops=num_loops,
        kv_cache_mode="per_loop",
    )
    assert len(cache) == (
        cfg.num_prelude_layers + num_loops * cfg.num_core_layers + cfg.num_coda_layers
    )

    prefill_len = 4
    with torch.no_grad():
        prefill_out = model(
            input_ids=input_ids[:, :prefill_len],
            past_key_values=cache,
            use_cache=True,
            cache_position=torch.arange(prefill_len, dtype=torch.long),
            num_loops=num_loops,
            kv_cache_mode="per_loop",
        )
        torch.testing.assert_close(
            prefill_out.logits,
            full_logits[:, :prefill_len, :],
            atol=1e-4,
            rtol=1e-4,
        )
        for step_pos in range(prefill_len, input_ids.shape[1]):
            step_out = model(
                input_ids=input_ids[:, step_pos : step_pos + 1],
                past_key_values=cache,
                use_cache=True,
                cache_position=torch.tensor([step_pos], dtype=torch.long),
                num_loops=num_loops,
                kv_cache_mode="per_loop",
            )
            torch.testing.assert_close(
                step_out.logits[:, 0, :],
                full_logits[:, step_pos, :],
                atol=1e-4,
                rtol=1e-4,
            )


def test_laughlm_loop_last_loop_kv_cache_static_shape_and_r1_parity() -> None:
    torch.manual_seed(21)
    cfg = _tiny_loop_config(num_loop_iterations=2)
    model = LaughLMLoopForCausalLM(cfg)
    model.eval()

    expected_slots = cfg.num_prelude_layers + cfg.num_core_layers + cfg.num_coda_layers
    cache_r1 = model.allocate_kv_cache(
        batch_size=1, max_cache_len=16, num_loops=1, kv_cache_mode="last_loop"
    )
    cache_r2 = model.allocate_kv_cache(
        batch_size=1, max_cache_len=16, num_loops=2, kv_cache_mode="last_loop"
    )
    assert len(cache_r1) == expected_slots
    assert len(cache_r2) == expected_slots
    assert [t.shape for t in cache_r1.key_cache] == [t.shape for t in cache_r2.key_cache]

    input_ids = torch.randint(0, cfg.vocab_size, (1, 7), dtype=torch.long)
    with torch.no_grad():
        full_r1 = model(input_ids=input_ids, use_cache=False, num_loops=1).logits
        out_r1 = model(
            input_ids=input_ids[:, :3],
            past_key_values=cache_r1,
            use_cache=True,
            cache_position=torch.arange(3, dtype=torch.long),
            num_loops=1,
            kv_cache_mode="last_loop",
        )
        torch.testing.assert_close(out_r1.logits, full_r1[:, :3, :], atol=1e-4, rtol=1e-4)
        for pos in range(3, input_ids.shape[1]):
            step_r1 = model(
                input_ids=input_ids[:, pos : pos + 1],
                past_key_values=cache_r1,
                use_cache=True,
                cache_position=torch.tensor([pos], dtype=torch.long),
                num_loops=1,
                kv_cache_mode="last_loop",
            )
            torch.testing.assert_close(
                step_r1.logits[:, 0, :],
                full_r1[:, pos, :],
                atol=1e-4,
                rtol=1e-4,
            )

        # For R=2, last_loop writes only loop r=R-1, keeps cache shapes invariant, and decodes cleanly.
        out_r2 = model(
            input_ids=input_ids[:, :3],
            past_key_values=cache_r2,
            use_cache=True,
            cache_position=torch.arange(3, dtype=torch.long),
            num_loops=2,
            kv_cache_mode="last_loop",
        )
        assert torch.isfinite(out_r2.logits).all()
        for pos in range(3, input_ids.shape[1]):
            step_r2 = model(
                input_ids=input_ids[:, pos : pos + 1],
                past_key_values=cache_r2,
                use_cache=True,
                cache_position=torch.tensor([pos], dtype=torch.long),
                num_loops=2,
                kv_cache_mode="last_loop",
            )
            assert torch.isfinite(step_r2.logits).all()
        assert [t.shape for t in cache_r2.key_cache] == [
            (1, cfg.num_key_value_heads, 16, cfg.head_dim)
        ] * expected_slots

        generated = model.generate(
            input_ids[:, :3],
            max_new_tokens=3,
            do_sample=False,
            use_cache=True,
            num_loops=2,
            kv_cache_mode="last_loop",
        )
    assert generated.shape == (1, 6)
