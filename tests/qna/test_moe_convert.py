"""CPU/T4-runnable synthetic unit tests for MoE-to-Dense conversion and scoring."""

from __future__ import annotations

import json
from pathlib import Path

import pytest


def test_aimer_scoring_sign_all_zero_and_nan() -> None:
    torch = pytest.importorskip("torch")
    from trainlm.qna.moe_convert import (
        compute_aimer_score,
        score_experts_aimer,
        select_experts_aimer,
    )

    # All-zero expert scores 0.0 and must be retained when pruning highest AIMER.
    zero_w = [torch.zeros(4, 4)]
    # Uniform constant weights maximize sum(|w|)/sqrt(N*sum(w^2)) == 1.0 (most redundant -> pruned first).
    uniform_w = [torch.ones(4, 4)]
    # Sparse/peaky weight has lower AIMER (~0.25 for 1 nonzero out of 16) -> retained over uniform.
    sparse_t = torch.zeros(4, 4)
    sparse_t[0, 0] = 3.0
    sparse_w = [sparse_t]

    scores = score_experts_aimer([uniform_w, zero_w, sparse_w])
    assert scores[1] == 0.0
    assert scores[0] == pytest.approx(1.0, abs=1e-6)
    assert scores[2] < scores[0]

    kept = select_experts_aimer(scores, keep_k=2)
    assert kept == [1, 2]  # highest AIMER (index 0) pruned first; all-zero (index 1) retained.

    # NaN / Inf must raise ValueError.
    with pytest.raises(ValueError, match="Non-finite"):
        compute_aimer_score([torch.tensor([1.0, float("nan")])])
    with pytest.raises(ValueError, match="Non-finite"):
        compute_aimer_score([torch.tensor([1.0, float("inf")])])


def test_gld_reap_pure_pruning_and_down_proj_scaling() -> None:
    torch = pytest.importorskip("torch")
    from trainlm.qna.moe_convert import (
        build_importance_weighted_gram,
        compute_down_proj_scale,
        compute_reap_from_gram,
        select_experts_gld_reap,
        select_experts_gram_logdet,
    )

    # Two identical experts (0, 1) and two orthogonal diverse experts (2, 3).
    gram = torch.tensor(
        [
            [1.0, 1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
    )
    selected_gd = select_experts_gram_logdet(gram, keep_k=3)
    # Must pick both orthogonal experts (2, 3) and exactly one of (0, 1) in selection order.
    assert 2 in selected_gd and 3 in selected_gd and len(selected_gd) == 3

    reap_scores = [0.2, 1.0, 0.9, 0.8]
    # Exact upstream K_{ij} = sqrt(I_i * I_j) * G_{ij} symmetrized in FP64.
    k_mat = build_importance_weighted_gram(gram, reap_scores)
    assert k_mat.dtype == torch.float64
    assert torch.allclose(k_mat, k_mat.T)
    assert k_mat[1, 1].item() == pytest.approx(1.0)
    assert k_mat[0, 1].item() == pytest.approx((0.2 * 1.0) ** 0.5)

    selected_gld = select_experts_gld_reap(reap_scores, gram, keep_k=3, reap_weight=1.0)
    # First picked expert must be highest K diagonal (index 1: 1.0*1.0=1.0), then 2 (0.9), then 3 (0.8).
    assert selected_gld == [1, 2, 3]

    # Exact upstream compute_reap_scores(importance, gram) -> normalized conditional_prob * sqrt(diag(G)).
    reap_proxy = compute_reap_from_gram([1.0, 2.0, 1.0, 0.0], torch.diag(torch.tensor([1.0, 4.0, 9.0, 16.0])))
    assert sum(reap_proxy) == pytest.approx(1.0, abs=1e-6)
    assert reap_proxy[1] == pytest.approx(4.0 / 8.0, abs=1e-6)
    assert reap_proxy[3] == 0.0

    scale_norm = compute_down_proj_scale(num_experts_per_tok=8, keep_k=8, norm_topk_prob=True)
    assert scale_norm == pytest.approx(1.0 / 8.0)
    scale_raw = compute_down_proj_scale(
        num_experts_per_tok=8, keep_k=4, norm_topk_prob=False, mean_routing_weight_sum=0.8
    )
    assert scale_raw == pytest.approx(0.2)


def test_qwen3_moe_to_dense_round_trip_and_qnorm_shape(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    transformers = pytest.importorskip("transformers")
    Qwen3MoeConfig = getattr(transformers, "Qwen3MoeConfig", None)
    Qwen3MoeForCausalLM = getattr(transformers, "Qwen3MoeForCausalLM", None)
    Qwen3ForCausalLM = getattr(transformers, "Qwen3ForCausalLM", None)
    if Qwen3MoeConfig is None or Qwen3MoeForCausalLM is None or Qwen3ForCausalLM is None:
        pytest.skip("Installed transformers lacks Qwen3Moe/Qwen3 classes.")

    from trainlm.qna.moe_convert import convert_moe_checkpoint

    src_cfg = Qwen3MoeConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=64,
        moe_intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        num_experts=4,
        num_experts_per_tok=2,
        norm_topk_prob=True,
        tie_word_embeddings=False,
        max_position_embeddings=64,
    )
    src_model = Qwen3MoeForCausalLM(src_cfg)
    src_dir = tmp_path / "qwen3_moe_src"
    dst_dir = tmp_path / "qwen3_dense_dst"
    src_model.save_pretrained(src_dir, safe_serialization=True)

    manifest = convert_moe_checkpoint(src_dir, dst_dir, scoring="aimer", keep_k=2, dtype=torch.float32)
    assert manifest["target_architecture"] == "Qwen3ForCausalLM"
    assert manifest["intermediate_size"] == 32
    assert (dst_dir / "conversion_manifest.json").is_file()

    dense = Qwen3ForCausalLM.from_pretrained(str(dst_dir))
    assert dense.model.layers[0].self_attn.q_norm.weight.shape == (8,)
    assert dense.model.layers[0].self_attn.k_norm.weight.shape == (8,)
    assert dense.model.layers[0].mlp.gate_proj.weight.shape == (32, 32)
    x = torch.randint(0, 64, (1, 6))
    with torch.no_grad():
        out = dense(input_ids=x)
    assert out.logits.shape == (1, 6, 64)
    assert torch.isfinite(out.logits).all()


def test_olmoe_to_single_expert_dense_round_trip(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    pytest.importorskip("safetensors")
    transformers = pytest.importorskip("transformers")
    OlmoeConfig = getattr(transformers, "OlmoeConfig", None)
    OlmoeForCausalLM = getattr(transformers, "OlmoeForCausalLM", None)
    if OlmoeConfig is None or OlmoeForCausalLM is None:
        pytest.skip("Installed transformers lacks Olmoe classes.")

    from trainlm.qna.moe_convert import convert_moe_checkpoint

    src_cfg = OlmoeConfig(
        vocab_size=64,
        hidden_size=32,
        intermediate_size=16,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=4,
        num_experts=4,
        num_experts_per_tok=2,
        norm_topk_prob=False,
        max_position_embeddings=64,
        eos_token_id=2,
    )
    src_model = OlmoeForCausalLM(src_cfg)
    src_dir = tmp_path / "olmoe_src"
    dst_dir = tmp_path / "olmoe_dense_dst"
    src_model.save_pretrained(src_dir, safe_serialization=True)

    manifest = convert_moe_checkpoint(src_dir, dst_dir, scoring="aimer", keep_k=2, dtype=torch.float32)
    assert manifest["target_architecture"] == "OlmoeForCausalLM"
    assert manifest["num_experts"] == 1
    assert manifest["num_experts_per_tok"] == 1

    dense = OlmoeForCausalLM.from_pretrained(str(dst_dir))
    assert dense.config.num_experts == 1
    assert dense.config.num_experts_per_tok == 1
    # OLMoE q_norm/k_norm remain full-dim [hidden_size].
    assert dense.model.layers[0].self_attn.q_norm.weight.shape == (32,)
    assert dense.model.layers[0].self_attn.k_norm.weight.shape == (32,)
    # Single-expert OlmoeTopKRouter returns (router_logits, router_scores, router_indices).
    router_out = dense.model.layers[0].mlp.gate(torch.randn(2, 32))
    if isinstance(router_out, tuple):
        assert len(router_out) == 3
        router_logits, router_scores, router_indices = router_out
        assert router_logits.shape == (2, 1) and torch.isfinite(router_logits).all()
        assert torch.allclose(
            torch.softmax(router_logits.float(), dim=-1),
            torch.ones(2, 1),
            atol=1e-6,
        )
        assert router_scores.shape == (2, 1)
        assert torch.allclose(router_scores.float(), torch.ones(2, 1), atol=1e-6)
        assert router_indices.shape == (2, 1)
        assert torch.equal(router_indices, torch.zeros_like(router_indices))
    else:
        assert router_out.shape == (2, 1) and torch.isfinite(router_out).all()
        assert torch.allclose(
            torch.softmax(router_out.float(), dim=-1),
            torch.ones(2, 1),
            atol=1e-6,
        )

    with torch.no_grad():
        det_out = dense(torch.tensor([[1, 2, 3, 4]]), output_router_logits=False)
    assert det_out.logits.shape == (1, 4, 64)
    assert torch.isfinite(det_out.logits).all()

    x = torch.randint(0, 64, (1, 6))
    with torch.no_grad():
        out = dense(input_ids=x)
    assert out.logits.shape == (1, 6, 64)
    assert torch.isfinite(out.logits).all()


def test_safetensors_index_reader_streaming(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    save_file = pytest.importorskip("safetensors.torch").save_file
    from trainlm.qna.moe_convert import SafetensorsIndexReader

    sharded_dir = tmp_path / "sharded"
    sharded_dir.mkdir()
    s1 = sharded_dir / "model-00001-of-00002.safetensors"
    s2 = sharded_dir / "model-00002-of-00002.safetensors"
    save_file({"a": torch.arange(4, dtype=torch.float32)}, str(s1))
    save_file({"b": torch.ones(2, 2, dtype=torch.float32)}, str(s2))
    (sharded_dir / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": s1.name, "b": s2.name}}),
        encoding="utf-8",
    )

    reader = SafetensorsIndexReader(sharded_dir)
    assert reader.has_key("a") and reader.has_key("b")
    assert torch.equal(reader.get_tensor("a"), torch.arange(4, dtype=torch.float32))
    assert reader.get_tensor("b").shape == (2, 2)
    reader.release_shard_handles()

    # Single-file model.safetensors path
    single_dir = tmp_path / "single"
    single_dir.mkdir()
    save_file({"solo": torch.tensor([1.0, 2.0], dtype=torch.float32)}, str(single_dir / "model.safetensors"))
    single_reader = SafetensorsIndexReader(single_dir)
    assert single_reader.has_key("solo")
    assert torch.equal(single_reader.get_tensor("solo"), torch.tensor([1.0, 2.0], dtype=torch.float32))
    single_reader.release_shard_handles()
