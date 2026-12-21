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


def test_moe_grouped_mm_helper_vs_eager_parity_and_contract(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    F = torch.nn.functional

    from trainlm.model import moe_layer as moe_mod
    from trainlm.model.moe_layer import grouped_mm_or_eager

    torch.manual_seed(101)
    num_experts, k_dim, n_dim = 5, 12, 8
    # Include empty experts at indices 0, 2, and 4!
    counts = torch.tensor([0, 3, 0, 5, 0], dtype=torch.int32)
    offs = torch.cumsum(counts, dim=0).to(dtype=torch.int32)
    total_tokens = int(counts.sum().item())

    mat_a = torch.randn(total_tokens, k_dim, requires_grad=True)
    weight = torch.randn(num_experts, n_dim, k_dim, requires_grad=True)
    mat_b = weight.transpose(-2, -1)  # (E, K, N)

    out = grouped_mm_or_eager(mat_a, mat_b, offs, force_eager=True)
    grad_out = torch.randn_like(out)
    out.backward(grad_out)

    # Reference per-expert loop.
    mat_a_ref = mat_a.detach().clone().requires_grad_(True)
    weight_ref = weight.detach().clone().requires_grad_(True)
    ref_chunks = []
    start = 0
    for idx, end in enumerate(offs.tolist()):
        if end > start:
            ref_chunks.append(mat_a_ref[start:end] @ weight_ref[idx].t())
        start = end
    out_ref = torch.cat(ref_chunks, dim=0)
    out_ref.backward(grad_out)

    assert torch.allclose(out, out_ref, atol=1e-6)
    assert mat_a.grad is not None and mat_a_ref.grad is not None
    assert weight.grad is not None and weight_ref.grad is not None
    assert torch.allclose(mat_a.grad, mat_a_ref.grad, atol=1e-6)
    assert torch.allclose(weight.grad, weight_ref.grad, atol=1e-6)
    # Empty experts receive exact zero gradient.
    for empty_idx in (0, 2, 4):
        assert torch.all(weight.grad[empty_idx] == 0.0)

    # Zero-token batch handled cleanly.
    empty_a = torch.empty((0, k_dim), requires_grad=True)
    empty_offs = torch.zeros((num_experts,), dtype=torch.int32)
    empty_out = grouped_mm_or_eager(empty_a, weight.detach().transpose(-2, -1), empty_offs)
    assert empty_out.shape == (0, n_dim)

    # Invalid offs validation.
    with pytest.raises(ValueError, match="monotonically non-decreasing"):
        grouped_mm_or_eager(
            mat_a.detach(),
            mat_b.detach(),
            torch.tensor([2, 1, 3, 5, 8], dtype=torch.int32),
        )
    with pytest.raises(ValueError, match="exceeds"):
        grouped_mm_or_eager(
            mat_a.detach(),
            mat_b.detach(),
            torch.tensor([0, 3, 3, 5, 9], dtype=torch.int32),
        )

    # Verify F.grouped_mm call contract via monkeypatch.
    recorded_calls: list[dict[str, object]] = []

    def fake_grouped_mm(a, b, *, offs=None, bias=None, out_dtype=None):
        recorded_calls.append(
            {
                "a_shape": tuple(a.shape),
                "a_contig": a.is_contiguous(),
                "b_shape": tuple(b.shape),
                "offs_dtype": offs.dtype,
                "offs_ndim": offs.ndim,
                "bias": bias,
            }
        )
        return grouped_mm_or_eager(a, b, offs, force_eager=True)

    monkeypatch.setattr(moe_mod, "_can_use_grouped_mm", lambda a, b, o: True)
    monkeypatch.setattr(F, "grouped_mm", fake_grouped_mm)

    dispatched_out = grouped_mm_or_eager(mat_a.detach(), mat_b.detach(), offs)
    assert len(recorded_calls) == 1
    assert recorded_calls[0] == {
        "a_shape": (total_tokens, k_dim),
        "a_contig": True,
        "b_shape": (num_experts, k_dim, n_dim),
        "offs_dtype": torch.int32,
        "offs_ndim": 1,
        "bias": None,
    }
    assert torch.allclose(dispatched_out, out_ref, atol=1e-6)


def test_moe_aux_loss_free_bias_update_and_max_vio() -> None:
    torch = pytest.importorskip("torch")

    from trainlm.model.moe_layer import MoELayerConfig, NativeMoELayer

    torch.manual_seed(202)
    cfg = MoELayerConfig(
        hidden_size=8,
        moe_intermediate_size=16,
        num_experts=4,
        top_k=1,
        scoring_func="sigmoid",
        router_bias_update_rate=0.05,
        router_bias=True,
    )
    moe = NativeMoELayer(cfg)
    moe.train()

    # Force router to send all tokens to expert 0 (counts = [12, 0, 0, 0], mean = 3).
    with torch.no_grad():
        moe.router.gate.weight.zero_()
        assert moe.router.gate.bias is not None
        moe.router.gate.bias.copy_(torch.tensor([5.0, -5.0, -5.0, -5.0]))
        moe.router.expert_bias.zero_()

    x = torch.randn(3, 4, 8, requires_grad=True)
    out = moe(x)
    out.hidden_states.sum().backward()

    assert out.expert_counts.tolist() == [12, 0, 0, 0]
    expected_vio = (12.0 - 3.0) / 3.0  # 3.0
    assert math.isclose(out.max_vio.item(), expected_vio, rel_tol=1e-5, abs_tol=1e-6)

    # expert_bias must remain detached with grad is None.
    assert moe.router.expert_bias.requires_grad is False
    assert moe.router.expert_bias.grad is None
    # Expert 0 overloaded -> shifted DOWN (-0.05); experts 1,2,3 underloaded -> shifted UP (+0.05).
    assert torch.allclose(
        moe.router.expert_bias,
        torch.tensor([-0.05, 0.05, 0.05, 0.05]),
        atol=1e-6,
    )

    # Confirm gating weights come from UNBIASED scores, not scores + expert_bias.
    with torch.no_grad():
        moe.eval()
        moe.router.expert_bias.copy_(torch.tensor([-20.0, 20.0, 0.0, 0.0]))
        bias_snapshot = moe.router.expert_bias.clone()
        out_eval = moe(x.detach())
        # Selection flips to expert 1 due to +20 bias, and eval() does NOT update bias.
        assert torch.all(out_eval.topk_idx == 1)
        assert torch.equal(moe.router.expert_bias, bias_snapshot)
        # Unbiased sigmoid(-5.0) normalized across top_k=1 gives 1.0; test top_k=2 with norm_topk_prob=False.

    cfg_unnorm = MoELayerConfig(
        hidden_size=8,
        moe_intermediate_size=16,
        num_experts=4,
        top_k=2,
        scoring_func="sigmoid",
        norm_topk_prob=False,
        router_bias_update_rate=0.0,
        router_bias=True,
    )
    moe_unnorm = NativeMoELayer(cfg_unnorm)
    with torch.no_grad():
        moe_unnorm.router.gate.weight.zero_()
        assert moe_unnorm.router.gate.bias is not None
        moe_unnorm.router.gate.bias.copy_(torch.tensor([0.0, 1.0, -1.0, 2.0]))
        moe_unnorm.router.expert_bias.copy_(torch.tensor([10.0, -10.0, 10.0, -10.0]))
    out_unnorm = moe_unnorm(torch.randn(2, 8))
    # Bias forces selection of experts 0 and 2, while weights must equal sigmoid([0.0, -1.0]).
    expected_scores = torch.sigmoid(torch.tensor([0.0, -1.0]))
    for row in range(2):
        idx_list = out_unnorm.topk_idx[row].tolist()
        assert set(idx_list) == {0, 2}
        raw_ref = torch.sigmoid(torch.tensor([0.0, 1.0, -1.0, 2.0]))[out_unnorm.topk_idx[row]]
        assert torch.allclose(out_unnorm.topk_weights[row], raw_ref, atol=1e-6)
        assert torch.allclose(out_unnorm.topk_weights[row].sort().values, expected_scores.sort().values, atol=1e-6)


def test_moe_clamped_swiglu_bounds_activations_and_finite_grads() -> None:
    torch = pytest.importorskip("torch")
    F = torch.nn.functional

    from trainlm.model.moe_layer import MoELayerConfig, NativeMoELayer, clamped_swiglu

    gate = torch.tensor([1e4, -1e4, 2.0, -2.0], dtype=torch.float32, requires_grad=True)
    up = torch.tensor([1e4, -1e4, 1e4, -1e4], dtype=torch.float32, requires_grad=True)
    limit = 7.0

    y = clamped_swiglu(gate, up, clamp_limit=limit)
    assert torch.isfinite(y).all()
    assert y.abs().max().item() <= limit * limit + 1e-4
    y.sum().backward()
    assert gate.grad is not None and up.grad is not None
    assert torch.isfinite(gate.grad).all()
    assert torch.isfinite(up.grad).all()
    # Clamped extreme positive gate/up have zero gradient at saturated boundary.
    assert gate.grad[0].item() == 0.0
    assert up.grad[0].item() == 0.0

    # Symmetric gate clamp option and disabled parity.
    g2 = torch.tensor([-1e4, 1e4, 0.5], requires_grad=True)
    u2 = torch.tensor([-1e4, 1e4, 0.5], requires_grad=True)
    y_sym = clamped_swiglu(g2, u2, clamp_limit=7.0, gate_clamp_min=-7.0)
    assert torch.isfinite(y_sym).all()
    y_sym.sum().backward()
    assert g2.grad is not None and u2.grad is not None
    assert torch.isfinite(g2.grad).all() and torch.isfinite(u2.grad).all()

    g3 = torch.randn(4, 8)
    u3 = torch.randn(4, 8)
    assert torch.equal(clamped_swiglu(g3, u3, clamp_limit=None), F.silu(g3) * u3)

    # End-to-end inside NativeMoELayer on extreme inputs.
    torch.manual_seed(303)
    cfg = MoELayerConfig(
        hidden_size=8,
        moe_intermediate_size=16,
        num_experts=4,
        top_k=2,
        use_clamped_swiglu=True,
        swiglu_clamp_limit=7.0,
    )
    moe = NativeMoELayer(cfg)
    extreme_x = torch.full((2, 4, 8), 1e4, requires_grad=True)
    out = moe(extreme_x)
    assert torch.isfinite(out.hidden_states).all()
    out.hidden_states.sum().backward()
    assert extreme_x.grad is not None and torch.isfinite(extreme_x.grad).all()
    for p in moe.parameters():
        assert p.grad is not None and torch.isfinite(p.grad).all()


def test_moe_router_replay_fifo_and_checkpoint_parity() -> None:
    torch = pytest.importorskip("torch")
    from torch.utils.checkpoint import checkpoint

    from trainlm.model.moe_layer import (
        MoELayerConfig,
        NativeMoELayer,
        RouterReplay,
        set_global_router_replay_mode,
    )

    # 1) FIFO queue behavior.
    rr = RouterReplay(mode="record")
    idx_first = torch.tensor([[0, 1], [2, 3]])
    idx_second = torch.tensor([[3, 2], [1, 0]])
    rr.record_indices(idx_first)
    rr.record_indices(idx_second)
    assert len(rr.replay_backward_list) == 2
    assert torch.equal(rr.pop_backward_indices(), idx_first)
    assert torch.equal(rr.pop_backward_indices(), idx_second)
    with pytest.raises(RuntimeError, match="empty"):
        rr.pop_backward_indices()

    # 2) Activation checkpointing parity with non-zero router_bias_update_rate!
    # A large update rate (0.5) ensures that WITHOUT RouterReplay, backward recompute
    # would see the mutated expert_bias, flip top-k routing, and double-update expert_bias.
    torch.manual_seed(404)
    cfg = MoELayerConfig(
        hidden_size=12,
        moe_intermediate_size=24,
        num_experts=4,
        top_k=2,
        router_bias_update_rate=0.5,
    )
    moe_plain = NativeMoELayer(cfg)
    moe_ckpt_ctx = copy.deepcopy(moe_plain)
    moe_ckpt_manual = copy.deepcopy(moe_plain)

    x_base = torch.randn(3, 5, 12)
    grad_out = torch.randn_like(x_base)

    # Baseline (no checkpointing).
    x_plain = x_base.clone().requires_grad_(True)
    out_plain = moe_plain(x_plain)
    out_plain.hidden_states.backward(grad_out)

    # Checkpointed with automatic RouterReplay checkpoint_context_fn.
    x_ctx = x_base.clone().requires_grad_(True)
    out_ctx = checkpoint(
        moe_ckpt_ctx,
        x_ctx,
        use_reentrant=False,
        context_fn=moe_ckpt_ctx.router.router_replay.checkpoint_context_fn(),
    )
    out_ctx.hidden_states.backward(grad_out)

    assert torch.equal(out_ctx.topk_idx, out_plain.topk_idx)
    assert torch.allclose(out_ctx.hidden_states, out_plain.hidden_states, atol=1e-6)
    assert torch.equal(moe_ckpt_ctx.router.expert_bias, moe_plain.router.expert_bias)
    assert moe_ckpt_ctx.router.router_replay.mode == "disabled"
    assert len(moe_ckpt_ctx.router.router_replay.replay_backward_list) == 0
    assert x_ctx.grad is not None and x_plain.grad is not None
    assert torch.allclose(x_ctx.grad, x_plain.grad, atol=1e-5, rtol=1e-4)
    for (n_a, p_a), (n_b, p_b) in zip(
        moe_plain.named_parameters(), moe_ckpt_ctx.named_parameters()
    ):
        assert n_a == n_b
        assert p_a.grad is not None and p_b.grad is not None
        assert torch.allclose(p_b.grad, p_a.grad, atol=1e-5, rtol=1e-4), f"Grad mismatch in {n_a}"

    # Checkpointed with explicit Megatron-Core record -> backward_replay mode toggle.
    x_man = x_base.clone().requires_grad_(True)
    set_global_router_replay_mode(moe_ckpt_manual, "record")
    out_man = checkpoint(moe_ckpt_manual, x_man, use_reentrant=False)
    set_global_router_replay_mode(moe_ckpt_manual, "backward_replay")
    out_man.hidden_states.backward(grad_out)
    set_global_router_replay_mode(moe_ckpt_manual, "disabled")

    assert torch.equal(out_man.topk_idx, out_plain.topk_idx)
    assert torch.allclose(out_man.hidden_states, out_plain.hidden_states, atol=1e-6)
    assert torch.equal(moe_ckpt_manual.router.expert_bias, moe_plain.router.expert_bias)
    assert x_man.grad is not None
    assert torch.allclose(x_man.grad, x_plain.grad, atol=1e-5, rtol=1e-4)
    for (n_a, p_a), (n_b, p_b) in zip(
        moe_plain.named_parameters(), moe_ckpt_manual.named_parameters()
    ):
        assert p_a.grad is not None and p_b.grad is not None
        assert torch.allclose(p_b.grad, p_a.grad, atol=1e-5, rtol=1e-4), f"Manual mismatch in {n_a}"

    # Forward replay enforces target_topk_idx and does not mutate expert_bias.
    target = torch.zeros_like(out_plain.topk_idx)
    target[:, 1] = 3
    bias_before = moe_ckpt_manual.router.expert_bias.clone()
    moe_ckpt_manual.router.router_replay.clear()
    moe_ckpt_manual.router.router_replay.set_target_indices(target)
    set_global_router_replay_mode(moe_ckpt_manual, "forward_replay")
    out_fwd = moe_ckpt_manual(x_base)
    assert torch.equal(out_fwd.topk_idx, target)
    assert torch.equal(moe_ckpt_manual.router.expert_bias, bias_before)


# ---------------------------------------------------------------------------
# Track 2.3: Cache-Aligned Block Diffusion (BDLM / BD3-LM)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("seq_len,block_size", [(12, 4), (10, 4)])
def test_bdlm_mask_no_leakage_into_clean_prefix(seq_len: int, block_size: int) -> None:
    torch = pytest.importorskip("torch")

    from trainlm.model.block_diffusion import (
        apply_block_diffusion_attention,
        build_block_diffusion_mask,
    )

    torch.manual_seed(505)

    # --- Two-stream (2L) mask structural & perturbation invariance checks ---
    mask_2s = build_block_diffusion_mask(
        seq_len=seq_len,
        block_size=block_size,
        two_stream=True,
        backend="auto",
    )
    assert mask_2s.backend == "eager"
    assert mask_2s.bool_mask is not None and mask_2s.additive_mask is not None
    assert mask_2s.bool_mask.shape == (1, 1, 2 * seq_len, 2 * seq_len)

    m = mask_2s.bool_mask[0, 0]
    # 1) Clean stream NEVER attends to noisy stream.
    assert not m[:seq_len, seq_len:].any()
    # 2) Clean stream NEVER attends to future clean blocks.
    for q in range(seq_len):
        for k in range(seq_len):
            expected = (k // block_size) <= (q // block_size)
            assert bool(m[q, k].item()) is expected
    # 3) Noisy stream NEVER attends to its own or future clean blocks, and ONLY attends
    #    bidirectionally within its own noisy block.
    for q in range(seq_len):
        q_blk = q // block_size
        for k in range(seq_len):
            k_blk = k // block_size
            assert bool(m[seq_len + q, k].item()) is (k_blk < q_blk)
            assert bool(m[seq_len + q, seq_len + k].item()) is (k_blk == q_blk)

    # Additive mask consistency.
    assert torch.equal(mask_2s.additive_mask == 0.0, mask_2s.bool_mask)
    assert torch.equal(torch.isneginf(mask_2s.additive_mask), ~mask_2s.bool_mask)

    # End-to-end attention perturbation invariance (with GQA: 4 Q heads, 2 KV heads).
    q_t = torch.randn(2, 4, 2 * seq_len, 8)
    k_t = torch.randn(2, 2, 2 * seq_len, 8)
    v_t = torch.randn(2, 2, 2 * seq_len, 8)
    base_out = apply_block_diffusion_attention(q_t, k_t, v_t, mask_2s, enable_gqa=True)
    assert torch.isfinite(base_out).all()

    # Perturb entire noisy stream K/V -> clean stream outputs MUST be bit-identical.
    k_pert_noisy = k_t.clone()
    v_pert_noisy = v_t.clone()
    k_pert_noisy[:, :, seq_len:, :] += 50.0
    v_pert_noisy[:, :, seq_len:, :] -= 50.0
    out_pert_noisy = apply_block_diffusion_attention(q_t, k_pert_noisy, v_pert_noisy, mask_2s, enable_gqa=True)
    assert torch.allclose(base_out[:, :, :seq_len, :], out_pert_noisy[:, :, :seq_len, :], atol=0.0, rtol=0.0)

    # Perturb clean block 1 (positions 4..7) -> clean block 0 (0..3) AND noisy block 1 (L+4..L+7)
    # MUST NOT change (no future clean leakage AND no peeking at own clean block!).
    k_pert_blk1 = k_t.clone()
    v_pert_blk1 = v_t.clone()
    k_pert_blk1[:, :, block_size : 2 * block_size, :] += 25.0
    v_pert_blk1[:, :, block_size : 2 * block_size, :] -= 25.0
    out_pert_blk1 = apply_block_diffusion_attention(q_t, k_pert_blk1, v_pert_blk1, mask_2s, enable_gqa=True)
    assert torch.allclose(
        base_out[:, :, :block_size, :],
        out_pert_blk1[:, :, :block_size, :],
        atol=0.0,
        rtol=0.0,
    )
    assert torch.allclose(
        base_out[:, :, seq_len + block_size : seq_len + 2 * block_size, :],
        out_pert_blk1[:, :, seq_len + block_size : seq_len + 2 * block_size, :],
        atol=0.0,
        rtol=0.0,
    )

    # Confirm active noisy block IS genuinely bidirectional: perturbing last token of noisy block 0
    # DOES change the first token of noisy block 0.
    v_pert_bidir = v_t.clone()
    v_pert_bidir[:, :, seq_len + block_size - 1, :] += 10.0
    out_pert_bidir = apply_block_diffusion_attention(q_t, k_t, v_pert_bidir, mask_2s, enable_gqa=True)
    assert not torch.allclose(
        base_out[:, :, seq_len, :],
        out_pert_bidir[:, :, seq_len, :],
        atol=1e-4,
    )

    # --- Single-stream (L) mask + doc_ids isolation check ---
    doc_ids = torch.zeros((2, seq_len), dtype=torch.int32)
    doc_ids[:, block_size:] = 1
    mask_1s = build_block_diffusion_mask(
        seq_len=seq_len,
        block_size=block_size,
        two_stream=False,
        doc_ids=doc_ids,
        backend="eager",
    )
    assert mask_1s.bool_mask is not None
    assert mask_1s.bool_mask.shape == (2, 1, seq_len, seq_len)
    # Cross-doc attention blocked even from later block 1 back to block 0.
    assert not mask_1s.bool_mask[:, 0, block_size:, :block_size].any()
    # Future block blocked from block 0 to block 1.
    assert not mask_1s.bool_mask[:, 0, :block_size, block_size:].any()

    q_1s = torch.randn(2, 2, seq_len, 8)
    k_1s = torch.randn(2, 2, seq_len, 8)
    v_1s = torch.randn(2, 2, seq_len, 8)
    out_1s = apply_block_diffusion_attention(q_1s, k_1s, v_1s, mask_1s)
    v_1s_pert = v_1s.clone()
    v_1s_pert[:, :, block_size:, :] += 30.0
    out_1s_pert = apply_block_diffusion_attention(q_1s, k_1s, v_1s_pert, mask_1s)
    assert torch.allclose(
        out_1s[:, :, :block_size, :],
        out_1s_pert[:, :, :block_size, :],
        atol=0.0,
        rtol=0.0,
    )


def test_bdlm_noising_and_denoising_loss_ignores_clean_prefix_and_unmasked() -> None:
    torch = pytest.importorskip("torch")
    F = torch.nn.functional

    from trainlm.model.block_diffusion import (
        block_diffusion_denoising_loss,
        noise_block_diffusion_tokens,
    )

    torch.manual_seed(606)
    batch_size, seq_len, vocab_size = 2, 12, 31
    block_size = 4
    mask_token_id = 30

    input_ids = torch.randint(0, 29, (batch_size, seq_len))
    gen = torch.Generator().manual_seed(77)

    # Active block 1 only (positions 4..7); clean prefix 0..3 and tail 8..11 untouched.
    noised = noise_block_diffusion_tokens(
        input_ids,
        mask_token_id=mask_token_id,
        block_size=block_size,
        clean_prefix_len=4,
        active_block_idx=1,
        t_min=0.4,
        t_max=0.9,
        stratified=True,
        generator=gen,
    )
    # Clean prefix and inactive block 2 are strictly untouched.
    assert not noised.mask_positions[:, :4].any()
    assert not noised.mask_positions[:, 8:].any()
    assert torch.equal(noised.noisy_input_ids[:, :4], input_ids[:, :4])
    assert torch.equal(noised.noisy_input_ids[:, 8:], input_ids[:, 8:])
    assert torch.all(noised.active_region[:, 4:8])
    assert not noised.active_region[:, :4].any()
    assert not noised.active_region[:, 8:].any()
    # Every position within the active block shares identical t_b in [t_min, t_max].
    for b in range(batch_size):
        t_vals = noised.noise_levels[b, 4:8]
        assert torch.all(t_vals == t_vals[0])
        assert 0.4 <= t_vals[0].item() <= 0.9

    # Multi-block noising with clean_prefix_len=4.
    gen2 = torch.Generator().manual_seed(88)
    noised_multi = noise_block_diffusion_tokens(
        input_ids,
        mask_token_id=mask_token_id,
        block_size=block_size,
        clean_prefix_len=4,
        t_min=0.2,
        t_max=0.8,
        stratified=True,
        generator=gen2,
    )
    assert not noised_multi.mask_positions[:, :4].any()
    assert torch.equal(noised_multi.noisy_input_ids[:, :4], input_ids[:, :4])
    # Deterministic mask positions with both masked and unmasked active positions.
    mask_pos = torch.zeros((batch_size, seq_len), dtype=torch.bool)
    mask_pos[0, 4] = True
    mask_pos[0, 6] = True
    mask_pos[0, 10] = True
    mask_pos[1, 5] = True
    mask_pos[1, 9] = True
    active_region = torch.zeros((batch_size, seq_len), dtype=torch.bool)
    active_region[:, 4:] = True
    noise_levels = torch.zeros((batch_size, seq_len), dtype=torch.float32)
    noise_levels[:, 4:8] = 0.25
    noise_levels[:, 8:12] = 0.50

    targets = input_ids.clone()
    targets[1, 9] = -100  # Ignored even though mask_pos is True.

    logits = torch.randn(batch_size, seq_len, vocab_size, requires_grad=True)
    loss_elbo = block_diffusion_denoising_loss(
        logits,
        targets,
        mask_pos,
        noise_levels=noise_levels,
        active_region=active_region,
        loss_type="elbo",
        ignore_index=-100,
    )
    loss_elbo.backward()

    # Exact ELBO reference: sum_{(b,i) in valid_masked} (CE_i / t_i) / |effective_active|.
    ce_all = F.cross_entropy(
        logits.detach().reshape(-1, vocab_size),
        targets.reshape(-1),
        ignore_index=-100,
        reduction="none",
    ).reshape(batch_size, seq_len)
    effective_active = active_region & targets.ne(-100)
    valid_masked = mask_pos & effective_active
    expected_elbo = (
        ce_all[0, 4] / 0.25
        + ce_all[0, 6] / 0.25
        + ce_all[0, 10] / 0.50
        + ce_all[1, 5] / 0.25
    ) / effective_active.sum().float()
    assert torch.allclose(loss_elbo, expected_elbo, atol=1e-6)

    # Gradients MUST be identically zero on clean prefix, unmasked tokens, and ignore_index.
    assert logits.grad is not None
    assert torch.all(logits.grad[~valid_masked] == 0.0)
    assert torch.all(logits.grad[valid_masked].abs().sum(dim=-1) > 0.0)

    # Test uniform CE denoising loss over masked positions.
    targets2 = input_ids.clone()
    logits_ce = logits.detach().clone().requires_grad_(True)
    loss_ce = block_diffusion_denoising_loss(
        logits_ce,
        targets2,
        mask_pos,
        active_region=active_region,
        loss_type="ce",
    )
    loss_ce.backward()
    ce_ref = (
        F.cross_entropy(logits_ce.detach()[0, 4:5], targets2[0, 4:5])
        + F.cross_entropy(logits_ce.detach()[0, 6:7], targets2[0, 6:7])
        + F.cross_entropy(logits_ce.detach()[0, 10:11], targets2[0, 10:11])
        + F.cross_entropy(logits_ce.detach()[1, 5:6], targets2[1, 5:6])
        + F.cross_entropy(logits_ce.detach()[1, 9:10], targets2[1, 9:10])
    ) / 5.0
    assert torch.allclose(loss_ce, ce_ref, atol=1e-6)
    assert logits_ce.grad is not None
    assert torch.all(logits_ce.grad[~mask_pos] == 0.0)

    # Zero-masked edge case returns finite differentiable 0.0.
    logits_zero = torch.randn(batch_size, seq_len, vocab_size, requires_grad=True)
    loss_zero = block_diffusion_denoising_loss(
        logits_zero,
        input_ids,
        torch.zeros_like(mask_pos),
        noise_levels=noise_levels,
        active_region=active_region,
        loss_type="elbo",
    )
    assert loss_zero.item() == 0.0
    loss_zero.backward()
    assert logits_zero.grad is not None and torch.all(logits_zero.grad == 0.0)


def test_bdlm_block_size_wsd_schedule_boundaries() -> None:
    pytest.importorskip("torch")

    from trainlm.model.block_diffusion import BlockSizeWSDSchedule

    sched = BlockSizeWSDSchedule(
        total_steps=100,
        warmup_steps=20,
        stable_steps=50,
        min_block_size=4,
        max_block_size=1024,
        deploy_block_size=32,
        power_of_two=True,
    )
    assert sched.decay_steps == 30
    assert sched.block_size_at(0) == 4
    assert sched(0) == 4

    warmup_vals = [sched.block_size_at(s) for s in range(0, 20)]
    stable_vals = [sched.block_size_at(s) for s in range(20, 70)]
    decay_vals = [sched.block_size_at(s) for s in range(70, 100)]

    # Monotonicity and power-of-two checks per phase.
    assert warmup_vals == sorted(warmup_vals)
    assert all(v > 0 and (v & (v - 1)) == 0 for v in warmup_vals)
    assert all(v == 1024 for v in stable_vals)
    assert decay_vals == sorted(decay_vals, reverse=True)
    assert all(v > 0 and (v & (v - 1)) == 0 for v in decay_vals)
    assert decay_vals[0] == 1024
    assert decay_vals[-1] == 32
    assert sched.block_size_at(100) == 32
    assert sched.block_size_at(250) == 32

    # Non-power-of-two linear schedule.
    lin_sched = BlockSizeWSDSchedule(
        total_steps=20,
        warmup_steps=5,
        stable_steps=10,
        min_block_size=6,
        max_block_size=60,
        deploy_block_size=24,
        power_of_two=False,
    )
    assert lin_sched.block_size_at(0) == 6
    assert lin_sched.block_size_at(5) == 60
    assert lin_sched.block_size_at(14) == 60
    assert lin_sched.block_size_at(19) == 24

    # Validation checks.
    with pytest.raises(ValueError):
        BlockSizeWSDSchedule(total_steps=10, warmup_steps=6, stable_steps=5)
    with pytest.raises(ValueError):
        BlockSizeWSDSchedule(
            total_steps=10, warmup_steps=2, stable_steps=4, min_block_size=64, max_block_size=32
        )
    with pytest.raises(ValueError):
        BlockSizeWSDSchedule(
            total_steps=10, warmup_steps=2, stable_steps=4, max_block_size=32, deploy_block_size=64
        )
    with pytest.raises(ValueError):
        BlockSizeWSDSchedule(
            total_steps=10, warmup_steps=2, stable_steps=4, min_block_size=3, power_of_two=True
        )
    with pytest.raises(ValueError):
        sched.block_size_at(-1)


def test_bdlm_sdpa_fallback_preserves_doc_ids_when_bool_mask_is_none() -> None:
    torch = pytest.importorskip("torch")
    from trainlm.model.block_diffusion import (
        BlockDiffusionMask,
        apply_block_diffusion_attention,
        build_block_diffusion_mask,
    )

    torch.manual_seed(23)
    seq_len = 8
    block_size = 4
    # Two documents packed within the same block (positions 0..1 = doc 0, 2..7 = doc 1).
    doc_ids = torch.tensor([[0, 0, 1, 1, 1, 1, 1, 1]], dtype=torch.long)
    eager_ref = build_block_diffusion_mask(
        seq_len,
        block_size,
        two_stream=True,
        doc_ids=doc_ids,
        backend="eager",
    )
    assert eager_ref.doc_ids is not None

    # Simulate a flex_attention mask (bool_mask=None) hitting the SDPA fallback path.
    flex_like_mask = BlockDiffusionMask(
        backend="flex_attention",
        block_mask=None,
        bool_mask=None,
        additive_mask=None,
        mask_mod=eager_ref.mask_mod,
        seq_len=eager_ref.seq_len,
        block_size=eager_ref.block_size,
        two_stream=eager_ref.two_stream,
        total_len=eager_ref.total_len,
        doc_ids=eager_ref.doc_ids,
    )

    q = torch.randn(1, 2, 2 * seq_len, 8)
    k = torch.randn(1, 2, 2 * seq_len, 8)
    v = torch.randn(1, 2, 2 * seq_len, 8)

    out_ref = apply_block_diffusion_attention(q, k, v, eager_ref)
    out_fallback = apply_block_diffusion_attention(q, k, v, flex_like_mask)
    assert torch.allclose(out_ref, out_fallback, atol=1e-6)

    # Perturbing doc 1 tokens must NOT change doc 0 outputs under fallback.
    k_mod = k.clone()
    v_mod = v.clone()
    k_mod[:, :, 2:8, :] += 10.0
    v_mod[:, :, 2:8, :] += 10.0
    k_mod[:, :, seq_len + 2 : 2 * seq_len, :] += 10.0
    v_mod[:, :, seq_len + 2 : 2 * seq_len, :] += 10.0
    out_perturbed = apply_block_diffusion_attention(q, k_mod, v_mod, flex_like_mask)
    assert torch.allclose(out_fallback[:, :, :2, :], out_perturbed[:, :, :2, :], atol=1e-6)
    assert torch.allclose(
        out_fallback[:, :, seq_len : seq_len + 2, :],
        out_perturbed[:, :, seq_len : seq_len + 2, :],
        atol=1e-6,
    )

