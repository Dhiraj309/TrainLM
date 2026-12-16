"""Cross-document attention isolation tests for packed sequences."""

from __future__ import annotations

import pytest


def test_packed_doc_boundary_isolates_doc_b_logits_and_cu_seqlens() -> None:
    torch = pytest.importorskip("torch")
    from trainlm.model.trainlm.attention import compute_segment_cu_seqlens_static
    from trainlm.model.trainlm.modeling_trainlm import TrainLMForCausalLM
    from trainlm.qna.presets import build_qna_model_config
    from trainlm.tasks.chunked_loss import compute_packed_doc_ids

    torch.manual_seed(0)
    eos_id = 2
    cfg = build_qna_model_config(
        "trainlm_small_165m",
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        intermediate_size=64,
        max_position_embeddings=32,
        eos_token_id=eos_id,
        pack_doc_boundary_mask=True,
    )
    model = TrainLMForCausalLM(cfg)
    model.eval()

    # Pack [Doc_A (5 tokens), </s>, Doc_B (6 tokens)]
    doc_a = [10, 11, 12, 13, 14]
    doc_b = [20, 21, 22, 23, 24, 25]
    seq1 = torch.tensor([doc_a + [eos_id] + doc_b], dtype=torch.long)

    # Modify tokens strictly inside Doc_A (same length, same </s> boundary, identical Doc_B)
    doc_a_mod = [30, 31, 32, 33, 34]
    seq2 = torch.tensor([doc_a_mod + [eos_id] + doc_b], dtype=torch.long)

    seg1 = compute_packed_doc_ids(seq1, eos_id)
    seg2 = compute_packed_doc_ids(seq2, eos_id)
    assert seg1.tolist() == [[0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]]
    assert torch.equal(seg1, seg2)

    cu_seqlens, max_seqlen = compute_segment_cu_seqlens_static(seg1)
    assert cu_seqlens.dtype == torch.int32
    assert cu_seqlens.tolist() == [0, 6, 12]
    assert max_seqlen == 12

    with torch.no_grad():
        logits1 = model(input_ids=seq1, use_cache=False).logits
        logits2 = model(input_ids=seq2, use_cache=False).logits

    doc_b_start = len(doc_a) + 1
    # Doc_A logits must differ
    assert not torch.allclose(logits1[:, :doc_b_start], logits2[:, :doc_b_start], atol=1e-4)
    # All Doc_B positions must remain invariant
    assert torch.allclose(
        logits1[:, doc_b_start:], logits2[:, doc_b_start:], atol=1e-5, rtol=1e-5
    )
