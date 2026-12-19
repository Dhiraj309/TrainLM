"""CPU/T4-runnable tests for parameterized Forward-KL / Reverse-KL / JSD and MoE teacher top-k override."""

from __future__ import annotations

import pytest


def test_chunked_kl_modes_match_dense_reference_and_grads() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    from trainlm.tasks.chunked_loss import chunked_teacher_student_kl_loss, chunked_topk_kl_loss

    torch.manual_seed(0)
    b, t, h, v = 2, 5, 16, 24
    s_hidden = torch.randn(b, t, h, requires_grad=True)
    s_weight = torch.randn(v, h, requires_grad=True)
    t_hidden = torch.randn(b, t, h)
    t_weight = torch.randn(v, h)
    mask = torch.ones(b, t)
    mask[0, -1] = 0.0

    with torch.no_grad():
        s_logits = (s_hidden @ s_weight.T).float()
        t_logits = (t_hidden @ t_weight.T).float()
        p_log = F.log_softmax(t_logits, dim=-1)
        q_log = F.log_softmax(s_logits, dim=-1)
        p = p_log.exp()
        q = q_log.exp()
        denom = mask.sum()

        ref_fwd = ((p * (p_log - q_log)).sum(dim=-1) * mask).sum() / denom
        ref_rev = ((q * (q_log - p_log)).sum(dim=-1) * mask).sum() / denom
        m = 0.5 * (p + q)
        m_log = m.clamp(min=1e-8).log()
        ref_jsd = (0.5 * ((p * (p_log - m_log)).sum(-1) + (q * (q_log - m_log)).sum(-1)) * mask).sum() / denom

    for mode, ref in (("forward_kl", ref_fwd), ("reverse_kl", ref_rev), ("jsd", ref_jsd)):
        loss = chunked_teacher_student_kl_loss(
            s_hidden,
            s_weight,
            t_hidden,
            teacher_weight=t_weight,
            top_k=None,
            kl_mode=mode,
            alpha=0.5,
            beta=1.0,
            chunk_size=3,
            mask=mask,
        )
        assert torch.allclose(loss, ref, atol=1e-5), f"{mode}: {loss.item()} != {ref.item()}"
        loss.backward()
        assert s_hidden.grad is not None and torch.isfinite(s_hidden.grad).all()
        s_hidden.grad = None
        s_weight.grad = None

    # Top-K + tail-bucket smoke check via chunked_topk_kl_loss.
    top_lp, top_ids = torch.topk(p_log, k=6, dim=-1)
    tail_mass = (1.0 - top_lp.exp().sum(dim=-1)).clamp(min=0.0)
    for mode in ("forward_kl", "reverse_kl", "jsd"):
        v_loss = chunked_topk_kl_loss(
            s_hidden,
            s_weight,
            top_ids,
            top_lp,
            tail_mass,
            chunk_size=4,
            mask=mask,
            kl_mode=mode,
            alpha=0.5,
            beta=1.5,
        )
        assert torch.isfinite(v_loss)
        assert float(v_loss.item()) >= 0.0


def test_override_moe_teacher_top_k_restores_routing() -> None:
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from trainlm.tasks.chunked_loss import override_moe_teacher_top_k

    class _DummyRouter(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.top_k = 8
            self.top_k_experts = 8
            self.flag = True

    class _DummyMoE(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(num_experts_per_tok=8)
            self.router = _DummyRouter()

    moe = _DummyMoE()
    with override_moe_teacher_top_k(moe, 16):
        assert moe.config.num_experts_per_tok == 16
        assert moe.router.top_k == 16
        assert moe.router.top_k_experts == 16
    assert moe.config.num_experts_per_tok == 8
    assert moe.router.top_k == 8
    assert moe.router.top_k_experts == 8

    # Ensure restore runs cleanly even on exception.
    with pytest.raises(RuntimeError, match="boom"):
        with override_moe_teacher_top_k(moe, 16):
            assert moe.router.top_k == 16
            raise RuntimeError("boom")
    assert moe.config.num_experts_per_tok == 8
    assert moe.router.top_k == 8
    assert moe.router.top_k_experts == 8
