"""CPU unit tests for TrainLM v2 Track 2 architectures: Soft-MTP, Native MoE, and BDLM."""

from __future__ import annotations

import copy
import math

import pytest


# ---------------------------------------------------------------------------
# Track 2.1: Soft-MTP (arXiv:2610.38331v2)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mtp_style", ["deepseek", "meta"])
@pytest.mark.parametrize("mtp_num_heads", [1, 2])
def test_soft_mtp_gradient_parity_vs_dense_fp32_kl_and_hard_ce_lm_head(
    mtp_style: str,
    mtp_num_heads: int,
) -> None:
    torch = pytest.importorskip("torch")
    F = torch.nn.functional

    from trainlm.model.mtp import MTPConfig, MultiTokenPredictionHead

    torch.manual_seed(1234 + mtp_num_heads)
    batch_size, seq_len, hidden_size, vocab_size = 2, 10, 16, 37
    loss_weight = 0.4
    ignore_index = -100

    cfg = MTPConfig(
        hidden_size=hidden_size,
        mtp_num_heads=mtp_num_heads,
        mtp_loss_weight=loss_weight,
        mtp_style=mtp_style,  # type: ignore[arg-type]
        mtp_mode="soft_mtp",
    )

    mtp_soft = MultiTokenPredictionHead(cfg)
    mtp_ref = copy.deepcopy(mtp_soft)

    trunk_base = torch.randn(batch_size, seq_len, hidden_size)
    embed_base = torch.randn(batch_size, seq_len, hidden_size)
    lm_w_base = torch.randn(vocab_size, hidden_size) * 0.2
    lm_b_base = torch.randn(vocab_size) * 0.1
    labels = torch.randint(0, vocab_size, (batch_size, seq_len))
    # Include ignore_index, loss_mask, and packed doc_ids so N_ntp != N_k.
    labels[0, 3] = ignore_index
    labels[1, 7] = ignore_index
    loss_mask = torch.ones(batch_size, seq_len, dtype=torch.bool)
    loss_mask[0, 1] = False
    loss_mask[1, 8] = False
    doc_ids = torch.tensor(
        [
            [0, 0, 0, 0, 0, 1, 1, 1, 1, 1],
            [0, 0, 0, 1, 1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.int32,
    )

    # 1) Soft-MTP (chunked CE, small chunk_size=3 to exercise multi-chunk accumulation).
    trunk_soft = trunk_base.clone().requires_grad_(True)
    embed_soft = embed_base.clone().requires_grad_(True)
    lm_w_soft = lm_w_base.clone().requires_grad_(True)
    lm_b_soft = lm_b_base.clone().requires_grad_(True)

    out_chunked = mtp_soft.compute_loss(
        trunk_soft,
        lm_w_soft,
        labels,
        lm_head_bias=lm_b_soft,
        token_embeds=embed_soft if mtp_style == "deepseek" else None,
        loss_mask=loss_mask,
        doc_ids=doc_ids,
        ignore_index=ignore_index,
        use_chunked_ce=True,
        chunk_size=3,
    )
    assert out_chunked.mtp_loss is not None
    assert len(out_chunked.per_head_losses) == mtp_num_heads
    assert len(out_chunked.mtp_hiddens) == mtp_num_heads
    out_chunked.total_loss.backward()

    # 2) Soft-MTP dense CE parity check.
    mtp_dense = copy.deepcopy(mtp_ref)
    trunk_dense = trunk_base.clone().requires_grad_(True)
    embed_dense = embed_base.clone().requires_grad_(True)
    lm_w_dense = lm_w_base.clone().requires_grad_(True)
    lm_b_dense = lm_b_base.clone().requires_grad_(True)
    out_dense = mtp_dense.compute_loss(
        trunk_dense,
        lm_w_dense,
        labels,
        lm_head_bias=lm_b_dense,
        token_embeds=embed_dense if mtp_style == "deepseek" else None,
        loss_mask=loss_mask,
        doc_ids=doc_ids,
        ignore_index=ignore_index,
        use_chunked_ce=False,
    )
    out_dense.total_loss.backward()

    assert torch.allclose(out_chunked.total_loss, out_dense.total_loss, atol=1e-6)
    assert torch.allclose(out_chunked.ntp_loss, out_dense.ntp_loss, atol=1e-6)
    assert torch.allclose(out_chunked.mtp_loss, out_dense.mtp_loss, atol=1e-6)
    assert trunk_soft.grad is not None and trunk_dense.grad is not None
    assert torch.allclose(trunk_soft.grad, trunk_dense.grad, atol=1e-5, rtol=1e-4)
    assert lm_w_soft.grad is not None and lm_w_dense.grad is not None
    assert torch.allclose(lm_w_soft.grad, lm_w_dense.grad, atol=1e-5, rtol=1e-4)

    # 3) Explicit dense FP32 Forward-KL reference (for trunk + MTP heads + token_embeds).
    trunk_kl = trunk_base.clone().requires_grad_(True)
    embed_kl = embed_base.clone().requires_grad_(True)
    lm_w_detached = lm_w_base.detach()
    lm_b_detached = lm_b_base.detach()

    ntp_targets, mtp_targets = mtp_ref._build_aligned_targets(
        labels,
        loss_mask=loss_mask,
        doc_ids=doc_ids,
        ignore_index=ignore_index,
    )
    ntp_logits = F.linear(trunk_kl[:, :-1, :].float(), lm_w_detached.float(), lm_b_detached.float())
    ntp_loss_ref = F.cross_entropy(
        ntp_logits.reshape(-1, vocab_size),
        ntp_targets.reshape(-1),
        ignore_index=ignore_index,
        reduction="mean",
    )

    ref_hiddens = mtp_ref(
        trunk_kl,
        token_embeds=embed_kl if mtp_style == "deepseek" else None,
    )
    w_k = loss_weight / float(mtp_num_heads)
    kl_total = ntp_loss_ref.new_zeros(())
    for k, (h_k, y_k) in enumerate(zip(ref_hiddens, mtp_targets), start=1):
        active_k = y_k.ne(ignore_index)
        assert active_k.any()
        teacher_logits_k = ntp_logits[:, k:, :].detach()
        teacher_probs_k = F.softmax(teacher_logits_k, dim=-1)
        teacher_log_probs_k = F.log_softmax(teacher_logits_k, dim=-1)
        student_logits_k = F.linear(h_k.float(), lm_w_detached.float(), lm_b_detached.float())
        student_log_probs_k = F.log_softmax(student_logits_k, dim=-1)
        tok_kl = (teacher_probs_k * (teacher_log_probs_k - student_log_probs_k)).sum(dim=-1)
        kl_k = (tok_kl * active_k.to(dtype=tok_kl.dtype)).sum() / active_k.sum().to(dtype=tok_kl.dtype)
        kl_total = kl_total + w_k * kl_k

    (ntp_loss_ref + kl_total).backward()

    assert trunk_kl.grad is not None
    assert torch.allclose(trunk_soft.grad, trunk_kl.grad, atol=1e-5, rtol=1e-4)
    for (name_s, p_s), (name_r, p_r) in zip(mtp_soft.named_parameters(), mtp_ref.named_parameters()):
        assert name_s == name_r
        assert p_s.grad is not None and p_r.grad is not None
        assert torch.allclose(p_s.grad, p_r.grad, atol=1e-5, rtol=1e-4), f"Mismatch in {name_s}"
    if mtp_style == "deepseek":
        assert embed_soft.grad is not None and embed_kl.grad is not None
        assert torch.allclose(embed_soft.grad, embed_kl.grad, atol=1e-5, rtol=1e-4)

    # 4) Explicit hard CE reference for untied shared LM head (W_theta, b_theta).
    lm_w_hard = lm_w_base.clone().requires_grad_(True)
    lm_b_hard = lm_b_base.clone().requires_grad_(True)
    ntp_logits_hard = F.linear(
        trunk_base[:, :-1, :].detach().float(), lm_w_hard.float(), lm_b_hard.float()
    )
    hard_total = F.cross_entropy(
        ntp_logits_hard.reshape(-1, vocab_size),
        ntp_targets.reshape(-1),
        ignore_index=ignore_index,
        reduction="mean",
    )
    for h_k, y_k in zip(out_chunked.mtp_hiddens, mtp_targets):
        logits_k = F.linear(h_k.detach().float(), lm_w_hard.float(), lm_b_hard.float())
        hard_total = hard_total + w_k * F.cross_entropy(
            logits_k.reshape(-1, vocab_size),
            y_k.reshape(-1),
            ignore_index=ignore_index,
            reduction="mean",
        )
    hard_total.backward()

    assert lm_w_hard.grad is not None and lm_b_hard.grad is not None
    assert lm_b_soft.grad is not None
    assert torch.allclose(lm_w_soft.grad, lm_w_hard.grad, atol=1e-5, rtol=1e-4)
    assert torch.allclose(lm_b_soft.grad, lm_b_hard.grad, atol=1e-5, rtol=1e-4)


def test_soft_mtp_zero_heads_is_clean_noop() -> None:
    torch = pytest.importorskip("torch")

    from trainlm.model.mtp import MTPConfig, MultiTokenPredictionHead
    from trainlm.tasks.chunked_loss import chunked_linear_aligned_cross_entropy

    torch.manual_seed(42)
    cfg = MTPConfig(hidden_size=16, mtp_num_heads=0, mtp_mode="soft_mtp")
    mtp = MultiTokenPredictionHead(cfg)
    assert sum(p.numel() for p in mtp.parameters()) == 0

    h1 = torch.randn(2, 8, 16, requires_grad=True)
    h2 = h1.detach().clone().requires_grad_(True)
    w1 = torch.randn(32, 16, requires_grad=True)
    w2 = w1.detach().clone().requires_grad_(True)
    labels = torch.randint(0, 32, (2, 8))

    assert mtp(h1) == []
    out = mtp.compute_loss(h1, w1, labels, use_chunked_ce=True, chunk_size=4)
    assert out.mtp_loss is None
    assert out.per_head_losses == ()
    assert out.mtp_hiddens == []
    assert torch.equal(out.total_loss, out.ntp_loss)
    out.total_loss.backward()

    ref_loss, _ = chunked_linear_aligned_cross_entropy(
        h2[:, :-1, :].reshape(-1, 16),
        w2,
        labels[:, 1:].reshape(-1),
        chunk_size=4,
        require_non_empty=False,
    )
    ref_loss.backward()

    assert torch.equal(out.total_loss, ref_loss)
    assert h1.grad is not None and h2.grad is not None
    assert w1.grad is not None and w2.grad is not None
    assert torch.equal(h1.grad, h2.grad)
    assert torch.equal(w1.grad, w2.grad)


def test_soft_mtp_edge_cases_short_seq_all_ignored_and_forward_invariance() -> None:
    torch = pytest.importorskip("torch")

    from trainlm.model.mtp import (
        MTPConfig,
        MultiTokenPredictionHead,
        apply_soft_mtp_gradient_routing,
    )

    torch.manual_seed(7)
    cfg = MTPConfig(
        hidden_size=12,
        mtp_num_heads=2,
        mtp_loss_weight=0.3,
        mtp_style="meta",
        mtp_mode="soft_mtp",
    )
    mtp = MultiTokenPredictionHead(cfg)
    lm_w = torch.randn(20, 12, requires_grad=True)

    # Short sequence T=2: both k=1 and k=2 have 0 MTP positions, NTP has 1.
    h_short = torch.randn(2, 2, 12, requires_grad=True)
    y_short = torch.randint(0, 20, (2, 2))
    out_short = mtp.compute_loss(h_short, lm_w, y_short, use_chunked_ce=True, chunk_size=2)
    assert torch.isfinite(out_short.total_loss)
    out_short.total_loss.backward()
    assert h_short.grad is not None and torch.isfinite(h_short.grad).all()

    # All-ignored labels (N_ntp == 0, N_k == 0).
    h_ign = torch.randn(2, 6, 12, requires_grad=True)
    y_ign = torch.full((2, 6), -100, dtype=torch.long)
    out_ign = mtp.compute_loss(h_ign, lm_w, y_ign, use_chunked_ce=True)
    assert torch.isfinite(out_ign.total_loss)
    assert out_ign.total_loss.item() == 0.0
    out_ign.total_loss.backward()
    assert h_ign.grad is not None and torch.all(h_ign.grad == 0.0)

    # Forward invariance of apply_soft_mtp_gradient_routing.
    ntp_h = torch.randn(2, 5, 12, requires_grad=True)
    h1 = torch.randn(2, 4, 12, requires_grad=True)
    ntp_y = torch.randint(0, 20, (2, 5))
    mtp_y = ntp_y[:, 1:].clone()
    aug = apply_soft_mtp_gradient_routing(
        ntp_h, [h1], ntp_y, [mtp_y], mtp_loss_weight=0.5
    )
    assert torch.equal(aug, ntp_h)


# ---------------------------------------------------------------------------
# Track 2.2: Native Pure-PyTorch MoE Block
# ---------------------------------------------------------------------------


