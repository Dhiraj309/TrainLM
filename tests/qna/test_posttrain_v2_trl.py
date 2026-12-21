"""CPU unit tests for TrainLM v2 Track 3 Post-Training (TRL-2026 GRPO, DFT, IW-OPD, QAD, AsyncRolloutBuffer)."""

from __future__ import annotations

import math
import threading
import time
from typing import Any

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F

from trainlm.qna.async_rollout import (
    AsyncRolloutBuffer,
    AsyncRolloutItem,
    AsyncRolloutProducer,
    CallableRolloutWorker,
    VLLMServerRolloutBackend,
    VLLMServerWorkerConfig,
)
from trainlm.qna.posttrain import (
    FakeQuantLinear,
    GRPOConfig,
    OPDConfig,
    OnPolicyDistillationTrainer,
    QADConfig,
    QADTrainer,
    SFTConfig,
    SFTStageTrainer,
    ToolGRPOTrainer,
    _chunked_exopd_loss,
    apply_qad_fake_quantization,
    build_builtin_preference_pairs,
    compute_grpo_advantages,
    compute_grpo_policy_loss,
    compute_iw_opd_prefix_weights,
    compute_sft_loss,
    compute_token_entropy,
    fake_quantize_symmetric_per_channel,
    unwrap_qad_fake_quantization,
)


def _tiny_qna_model_and_tok(seed: int = 17):
    pytest.importorskip("tokenizers")
    pytest.importorskip("transformers")
    from trainlm.model import TrainLMForCausalLM
    from trainlm.qna.presets import build_qna_model_config
    from trainlm.qna.tokenizer import build_qna_bpe_tokenizer

    corpus = [
        "Count how many r letters are in strawberry. There are 3 occurrences of r.",
        "Acme Photonics reported revenue in Austin optical transceivers cannot determine.",
    ] * 16
    tok = build_qna_bpe_tokenizer(corpus, vocab_size=512, min_frequency=1)
    torch.manual_seed(seed)
    cfg = build_qna_model_config(
        "trainlm_qna_85m",
        vocab_size=len(tok),
        hidden_size=48,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        intermediate_size=96,
        max_position_embeddings=256,
    )
    return TrainLMForCausalLM(cfg), tok


# ---------------------------------------------------------------------------
# 1. TRL-2026 6-Mode GRPO Policy Loss + 3 Stability Knobs
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("loss_type", "is_level"),
    [
        ("dapo", "token"),
        ("grpo", "token"),
        ("dr_grpo", "token"),
        ("cispo", "token"),
        ("sapo", "token"),
        ("luspo", "sequence"),
    ],
)
def test_grpo_six_modes_numerical_reference_and_finite_backward(loss_type: str, is_level: str) -> None:
    torch.manual_seed(42)
    B, T = 3, 6
    old_lp = -torch.rand(B, T) - 0.5
    cur_lp = (old_lp + 0.15 * torch.randn(B, T)).detach().requires_grad_(True)
    mask = torch.tensor(
        [
            [True, True, True, True, False, False],
            [True, True, False, False, False, False],
            [True, True, True, True, True, True],
        ]
    )
    advs = torch.tensor([1.2, -0.8, 0.5])
    clip_low, clip_high = 0.20, 0.28
    max_len = 8
    tau_pos, tau_neg = 1.0, 1.05

    loss = compute_grpo_policy_loss(
        cur_lp,
        old_lp,
        advs,
        mask,
        loss_type=loss_type,  # type: ignore[arg-type]
        importance_sampling_level=is_level,  # type: ignore[arg-type]
        clip_low=clip_low,
        clip_high=clip_high,
        max_completion_length=max_len,
        sapo_temperature_pos=tau_pos,
        sapo_temperature_neg=tau_neg,
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert cur_lp.grad is not None
    assert torch.isfinite(cur_lp.grad).all()
    # Masked-out tokens must receive zero gradient.
    assert torch.equal(cur_lp.grad[~mask], torch.zeros_like(cur_lp.grad[~mask]))
    assert cur_lp.grad[mask].abs().sum().item() > 0.0

    # Independent dense reference check.
    mf = mask.float()
    adv_tok = advs.unsqueeze(-1).expand(B, T)
    if is_level == "sequence":
        s_seq = torch.exp(((cur_lp.detach() - old_lp) * mf).sum(dim=-1) / mf.sum(dim=-1))
        ratio = s_seq.unsqueeze(-1).expand(B, T)
    else:
        s_seq = None
        ratio = torch.exp((cur_lp.detach() - old_lp) * mf)

    clipped = torch.clamp(ratio, 1.0 - clip_low, 1.0 + clip_high)
    if loss_type == "dapo":
        ref = (-torch.minimum(ratio * adv_tok, clipped * adv_tok) * mf).sum() / mf.sum()
    elif loss_type == "grpo":
        per_seq = (-torch.minimum(ratio * adv_tok, clipped * adv_tok) * mf).sum(dim=-1) / mf.sum(dim=-1)
        ref = per_seq.mean()
    elif loss_type == "dr_grpo":
        ref = (-torch.minimum(ratio * adv_tok, clipped * adv_tok) * mf).sum() / (B * max_len)
    elif loss_type == "cispo":
        ref = (-clipped * adv_tok * cur_lp.detach() * mf).sum() / mf.sum()
    elif loss_type == "sapo":
        tau = torch.where(adv_tok > 0, torch.full_like(adv_tok, tau_pos), torch.full_like(adv_tok, tau_neg))
        ref = (-(4.0 / tau) * torch.sigmoid(tau * (ratio - 1.0)) * adv_tok * mf).sum() / mf.sum()
    elif loss_type == "luspo":
        assert s_seq is not None
        sc = torch.clamp(s_seq, 1.0 - clip_low, 1.0 + clip_high)
        seq_surr = -torch.minimum(s_seq * advs, sc * advs)
        ref = (mf.sum(dim=-1) * seq_surr).mean()
    else:
        raise AssertionError(loss_type)

    torch.testing.assert_close(loss.detach(), ref, atol=1e-5, rtol=1e-5)


def test_dr_grpo_skips_std_division_and_uses_constant_denominator() -> None:
    rewards = [0.0, 2.0, 0.0, 6.0]
    adv_std = compute_grpo_advantages(rewards, group_size=2, scale_by_std=True)
    adv_raw = compute_grpo_advantages(rewards, group_size=2, scale_by_std=False)
    assert adv_raw == pytest.approx([-1.0, 1.0, -3.0, 3.0])
    assert adv_std[1] == pytest.approx(adv_std[3], abs=1e-4)
    assert abs(adv_raw[3]) > abs(adv_raw[1])

    # Constant denominator B_active * max_completion_length: doubling max_completion_length halves loss.
    old_lp = torch.tensor([[-1.0, -1.0, -1.0, -1.0]])
    cur_lp = torch.tensor([[-0.9, -0.9, -0.9, -0.9]])
    mask = torch.tensor([[True, True, False, False]])
    advs = torch.tensor([1.0])
    loss_l10 = compute_grpo_policy_loss(
        cur_lp, old_lp, advs, mask, loss_type="dr_grpo", max_completion_length=10
    )
    loss_l20 = compute_grpo_policy_loss(
        cur_lp, old_lp, advs, mask, loss_type="dr_grpo", max_completion_length=20
    )
    torch.testing.assert_close(loss_l10, 2.0 * loss_l20)


def test_cispo_and_sapo_gradients_outside_clip_band() -> None:
    # Ratio = exp(0.6) ~= 1.822 > 1 + clip_high (1.28) with positive advantage.
    old_lp = torch.tensor([[-2.0, -2.0]])
    mask = torch.ones(1, 2, dtype=torch.bool)
    advs = torch.tensor([1.5])

    cur_dapo = torch.tensor([[-1.4, -1.4]], requires_grad=True)
    compute_grpo_policy_loss(cur_dapo, old_lp, advs, mask, loss_type="dapo").backward()
    assert cur_dapo.grad is not None
    # DAPO hard clip zeroes gradient when ratio > 1 + clip_high and adv > 0.
    torch.testing.assert_close(cur_dapo.grad, torch.zeros_like(cur_dapo.grad))

    cur_cispo = torch.tensor([[-1.4, -1.4]], requires_grad=True)
    compute_grpo_policy_loss(cur_cispo, old_lp, advs, mask, loss_type="cispo").backward()
    assert cur_cispo.grad is not None
    expected_cispo_grad = -1.28 * 1.5 / 2.0
    torch.testing.assert_close(
        cur_cispo.grad, torch.full_like(cur_cispo.grad, expected_cispo_grad), atol=1e-5, rtol=1e-5
    )

    cur_sapo = torch.tensor([[-1.4, -1.4]], requires_grad=True)
    compute_grpo_policy_loss(cur_sapo, old_lp, advs, mask, loss_type="sapo").backward()
    assert cur_sapo.grad is not None
    assert (cur_sapo.grad.abs() > 0.0).all()

    # Verify d(soft_coef)/d(ratio) == 1.0 at ratio == 1.0 for both tau_pos and tau_neg.
    for tau in (0.7, 1.0, 1.35):
        r = torch.tensor(1.0, requires_grad=True)
        soft_coef = (4.0 / tau) * torch.sigmoid(tau * (r - 1.0))
        soft_coef.backward()
        assert r.grad is not None
        assert float(r.grad.item()) == pytest.approx(1.0, abs=1e-6)


def test_luspo_strictly_requires_sequence_is_level() -> None:
    with pytest.raises(ValueError, match="luspo.*sequence"):
        GRPOConfig(loss_type="luspo", importance_sampling_level="token")

    cfg = GRPOConfig(loss_type="luspo", importance_sampling_level="sequence")
    assert cfg.loss_type == "luspo" and cfg.importance_sampling_level == "sequence"

    old_lp = torch.zeros(2, 4)
    cur_lp = torch.zeros(2, 4, requires_grad=True)
    mask = torch.ones(2, 4, dtype=torch.bool)
    with pytest.raises(ValueError, match="luspo.*sequence"):
        compute_grpo_policy_loss(
            cur_lp, old_lp, [1.0, -1.0], mask, loss_type="luspo", importance_sampling_level="token"
        )


def test_entropy_mask_top_rho_exact_counts_and_token_entropy_parity() -> None:
    torch.manual_seed(7)
    logits = torch.randn(2, 10, 32)
    ent_chunked = compute_token_entropy(logits, chunk_size=3)
    log_p = F.log_softmax(logits.float(), dim=-1)
    ent_dense = -(log_p.exp() * log_p).sum(dim=-1)
    torch.testing.assert_close(ent_chunked, ent_dense, atol=1e-5, rtol=1e-5)

    # Exact count N_act = 100, rho = 0.2 -> exactly 20 active tokens with non-zero gradient.
    B, T = 4, 30
    mask = torch.zeros(B, T, dtype=torch.bool)
    mask[:, :25] = True  # 4 * 25 = 100 active tokens
    entropies = torch.arange(B * T, dtype=torch.float32).reshape(B, T)
    old_lp = torch.full((B, T), -1.0)
    cur_lp = torch.full((B, T), -1.0, requires_grad=True)
    advs = torch.tensor([1.0, -1.0, 1.0, -1.0])

    loss, metrics = compute_grpo_policy_loss(
        cur_lp,
        old_lp,
        advs,
        mask,
        loss_type="dapo",
        token_entropies=entropies,
        entropy_mask_top_rho=0.2,
        return_metrics=True,
    )
    assert metrics["entropy_kept_tokens"] == 20.0
    assert metrics["active_tokens"] == 20.0
    loss.backward()
    assert cur_lp.grad is not None
    nonzero_grad_tokens = int((cur_lp.grad.abs() > 0).sum().item())
    assert nonzero_grad_tokens == 20

    # Ties & N_act = 1 edge cases.
    tied_ent = torch.ones(2, 5)
    mask_13 = torch.zeros(2, 7, dtype=torch.bool)
    mask_13[0, :7] = True
    mask_13[1, :6] = True  # N_act = 13 -> ceil(0.2 * 13) = 3
    cur_tied = torch.zeros(2, 7, requires_grad=True)
    _, m_tied = compute_grpo_policy_loss(
        cur_tied,
        torch.zeros(2, 7),
        [1.0, -1.0],
        mask_13,
        token_entropies=torch.ones(2, 7),
        entropy_mask_top_rho=0.2,
        return_metrics=True,
    )
    assert m_tied["entropy_kept_tokens"] == 3.0

    mask_1 = torch.zeros(1, 5, dtype=torch.bool)
    mask_1[0, 2] = True
    cur_1 = torch.zeros(1, 5, requires_grad=True)
    _, m_1 = compute_grpo_policy_loss(
        cur_1,
        torch.zeros(1, 5),
        [1.0],
        mask_1,
        token_entropies=tied_ent[:1],
        entropy_mask_top_rho=0.05,
        return_metrics=True,
    )
    assert m_1["entropy_kept_tokens"] == 1.0


def test_is_mismatch_token_mask_sequence_truncate_and_opsm_zero_active_safety() -> None:
    old_lp = torch.tensor([[-1.0, -1.0, -1.0, -1.0], [-1.0, -1.0, -1.0, -1.0]])
    # Sequence 0 has token 0 out-of-bounds high (exp(2.0) ~= 7.39 > 2.0), token 1 in-bounds (exp(0)=1.0).
    # Sequence 1 has all tokens out-of-bounds low (exp(-2.0) ~= 0.135 < 0.5).
    rollout_lp = torch.tensor([[-3.0, -1.0, -1.0, -1.0], [1.0, 1.0, 1.0, 1.0]])
    mask = torch.tensor([[True, True, False, False], [True, True, False, False]])
    advs = torch.tensor([1.0, -1.0])

    cur_tm = old_lp.clone().requires_grad_(True)
    loss_tm, m_tm = compute_grpo_policy_loss(
        cur_tm,
        old_lp,
        advs,
        mask,
        rollout_tok_logps=rollout_lp,
        is_mismatch_mode="token_mask",
        is_clip_min=0.5,
        is_clip_max=2.0,
        return_metrics=True,
    )
    assert m_tm["active_tokens"] == 1.0  # Only seq 0, token 1 survives.
    assert m_tm["is_masked_tokens"] == 3.0
    loss_tm.backward()
    assert cur_tm.grad is not None
    assert cur_tm.grad[0, 0].item() == 0.0
    assert cur_tm.grad[0, 1].item() != 0.0
    assert cur_tm.grad[1].abs().sum().item() == 0.0

    # sequence_truncate clamps sequence IS ratio to [0.5, 2.0].
    cur_st = old_lp.clone().requires_grad_(True)
    loss_st = compute_grpo_policy_loss(
        cur_st,
        old_lp,
        advs,
        mask,
        rollout_tok_logps=rollout_lp,
        is_mismatch_mode="sequence_truncate",
        is_clip_min=0.5,
        is_clip_max=2.0,
    )
    # seq 0 weight clamped to 2.0, adv=1.0 -> -2.0 per token; seq 1 weight clamped to 0.5, adv=-1.0 -> +0.5 per token.
    expected_st = (2 * (-2.0) + 2 * (0.5)) / 4.0
    assert float(loss_st.item()) == pytest.approx(expected_st, abs=1e-5)

    # Zero-active-token safety when ALL tokens are masked out by token_mask -> finite 0, zero grad, no NaN.
    cur_all_masked = old_lp.clone().requires_grad_(True)
    loss_zero, m_zero = compute_grpo_policy_loss(
        cur_all_masked,
        old_lp,
        advs,
        mask,
        rollout_tok_logps=torch.full_like(old_lp, -10.0),
        is_mismatch_mode="token_mask",
        is_clip_min=0.5,
        is_clip_max=2.0,
        return_metrics=True,
    )
    assert m_zero["active_tokens"] == 0.0
    assert torch.isfinite(loss_zero) and float(loss_zero.item()) == 0.0
    loss_zero.backward()
    assert cur_all_masked.grad is not None
    assert torch.isfinite(cur_all_masked.grad).all()
    assert cur_all_masked.grad.abs().sum().item() == 0.0

    # OPSM masks negative-advantage off-policy seqs while keeping positive-advantage & on-policy seqs.
    old_opsm = torch.tensor([[-1.0, -1.0], [-1.0, -1.0], [-1.0, -1.0]])
    # seq 0: adv=-1, old-cur = +1.5 > 0.5 -> MASKED
    # seq 1: adv=+1, old-cur = +1.5 > 0.5 -> KEPT (positive adv)
    # seq 2: adv=-1, old-cur = +0.1 <= 0.5 -> KEPT (on-policy)
    cur_opsm = torch.tensor([[-2.5, -2.5], [-2.5, -2.5], [-1.1, -1.1]], requires_grad=True)
    mask_opsm = torch.ones(3, 2, dtype=torch.bool)
    loss_opsm, m_opsm = compute_grpo_policy_loss(
        cur_opsm,
        old_opsm,
        [-1.0, 1.0, -1.0],
        mask_opsm,
        off_policy_mask_threshold=0.5,
        return_metrics=True,
    )
    assert m_opsm["masked_off_policy_seqs"] == 1.0
    assert m_opsm["active_tokens"] == 4.0
    loss_opsm.backward()
    assert cur_opsm.grad is not None
    assert cur_opsm.grad[0].abs().sum().item() == 0.0
    assert cur_opsm.grad[1].abs().sum().item() > 0.0
    assert cur_opsm.grad[2].abs().sum().item() > 0.0


def test_tool_grpo_trainer_step_modes_and_step_from_buffer() -> None:
    from trainlm.qna.tool_loop import ToolLoopTrace

    model, tok = _tiny_qna_model_and_tok(seed=31)
    prompt_ids = tuple(int(t) for t in tok.encode("Count r in strawberry.", add_special_tokens=False))
    resp_good = tuple(int(t) for t in tok.encode("There are 3 occurrences of r.", add_special_tokens=False))
    resp_bad = tuple(int(t) for t in tok.encode("There are 2 occurrences of r.", add_special_tokens=False))

    item = {
        "id": "straw-buf-1",
        "prompt": "Count r in strawberry.",
        "category": "python_trap",
        "expected_answer": "3",
        "forbidden_substrings": ["2"],
    }
    tr_good = ToolLoopTrace(
        prompt=item["prompt"],
        answer="There are 3 occurrences of r.",
        raw_assistant_text="There are 3 occurrences of r.",
        events=(),
        tool_hops=0,
        generated_tokens=len(resp_good),
        prompt_token_ids=prompt_ids,
        response_token_ids=resp_good,
        response_loss_mask=(1,) * len(resp_good),
    )
    tr_bad = ToolLoopTrace(
        prompt=item["prompt"],
        answer="There are 2 occurrences of r.",
        raw_assistant_text="There are 2 occurrences of r.",
        events=(),
        tool_hops=0,
        generated_tokens=len(resp_bad),
        prompt_token_ids=prompt_ids,
        response_token_ids=resp_bad,
        response_loss_mask=(1,) * len(resp_bad),
    )

    class _AlternatingRunner:
        def __init__(self) -> None:
            self.i = 0

        def run(self, prompt: str, search_backend=None):
            tr = tr_good if self.i % 2 == 0 else tr_bad
            self.i += 1
            return tr

    # Verify ToolGRPOTrainer.step() across multiple TRL-2026 modes + entropy masking.
    for ltype, is_lvl, rho in [
        ("grpo", "token", None),
        ("dr_grpo", "token", None),
        ("cispo", "token", 0.5),
        ("sapo", "token", None),
        ("luspo", "sequence", None),
    ]:
        m_copy, _ = _tiny_qna_model_and_tok(seed=31)
        before_w = m_copy.model.layers[0].self_attn.q_proj.weight.detach().clone()
        trainer = ToolGRPOTrainer(
            m_copy,
            tok,
            config=GRPOConfig(
                group_size=2,
                max_new_tokens=24,
                max_steps=1,
                kl_beta=0.0,
                loss_type=ltype,  # type: ignore[arg-type]
                importance_sampling_level=is_lvl,  # type: ignore[arg-type]
                entropy_mask_top_rho=rho,
                device="cpu",
                dtype="fp32",
            ),
        )
        opt = torch.optim.AdamW(m_copy.parameters(), lr=1e-3)
        metrics = trainer.step([item], opt, runner=_AlternatingRunner())
        assert metrics["kept_rollouts"] == 2.0
        assert math.isfinite(metrics["loss"])
        assert not torch.equal(before_w, m_copy.model.layers[0].self_attn.q_proj.weight)

    # Verify ToolGRPOTrainer.step_from_buffer integrates AsyncRolloutBuffer + rollout_logps + version bump.
    buf = AsyncRolloutBuffer(max_size=8, max_staleness_steps=2, staleness_policy="drop")
    assert buf.put(
        AsyncRolloutItem(
            prompt_id="straw-buf-1",
            item=item,
            trace=tr_good,
            policy_version=0,
            rollout_logps=tuple(-6.0 for _ in resp_good),
        )
    )
    assert buf.put(
        AsyncRolloutItem(
            prompt_id="straw-buf-1",
            item=item,
            trace=tr_bad,
            policy_version=0,
            rollout_logps=tuple(-6.0 for _ in resp_bad),
        )
    )
    before_buf_w = model.model.layers[0].self_attn.q_proj.weight.detach().clone()
    grpo_buf = ToolGRPOTrainer(
        model,
        tok,
        config=GRPOConfig(
            group_size=2,
            max_new_tokens=24,
            kl_beta=0.0,
            loss_type="cispo",
            is_mismatch_mode="sequence_truncate",
            is_clip_min=0.5,
            is_clip_max=2.0,
            device="cpu",
            dtype="fp32",
        ),
    )
    opt_buf = torch.optim.AdamW(model.parameters(), lr=1e-3)
    buf_metrics = grpo_buf.step_from_buffer(buf, opt_buf, batch_size=2, timeout=1.0)
    assert buf_metrics["kept_rollouts"] == 2.0
    assert buf_metrics["buffer_policy_version"] == 1.0
    assert buf.policy_version == 1
    assert not torch.equal(before_buf_w, model.model.layers[0].self_attn.q_proj.weight)


# ---------------------------------------------------------------------------
# 2. DFT SFT Loss & SFTStageTrainer
# ---------------------------------------------------------------------------


def test_dft_sft_loss_exact_gradient_and_trainer() -> None:
    torch.manual_seed(5)
    logits = torch.randn(2, 6, 16)
    labels = torch.tensor([[-100, -100, 3, 7, 2, -100], [-100, 4, 5, -100, 8, 9]])
    loss_mask = torch.tensor([[0, 0, 1, 1, 0, 0], [0, 1, 1, 0, 1, 0]])

    logits_ce = logits.clone().requires_grad_(True)
    logits_dft = logits.clone().requires_grad_(True)
    loss_ce = compute_sft_loss(logits_ce, labels, loss_mask, loss_type="ce")
    loss_dft = compute_sft_loss(logits_dft, labels, loss_mask, loss_type="dft")

    assert float(loss_dft.item()) < float(loss_ce.item())
    loss_ce.backward()
    loss_dft.backward()
    assert logits_ce.grad is not None and logits_dft.grad is not None

    # Exact per-token detached probability rescaling check: grad_dft[b, t] == p_target[b, t] * grad_ce[b, t].
    with torch.no_grad():
        shift_lp = F.log_softmax(logits[:, :-1, :].float(), dim=-1)
        shift_lbl = labels[:, 1:]
        active = shift_lbl.ne(-100) & loss_mask[:, 1:].bool()
        safe = torch.where(active, shift_lbl, 0)
        p_target = shift_lp.gather(-1, safe.unsqueeze(-1)).squeeze(-1).exp()
        expected_grad = logits_ce.grad.clone()
        expected_grad[:, :-1, :] = logits_ce.grad[:, :-1, :] * p_target.unsqueeze(-1)
    torch.testing.assert_close(logits_dft.grad, expected_grad, atol=1e-5, rtol=1e-5)

    # Masked positions (prompt / tool_out) have zero grad.
    assert logits_dft.grad[0, 0].abs().sum().item() == 0.0
    assert logits_dft.grad[0, 3].abs().sum().item() == 0.0  # targets token 4 where loss_mask == 0

    # Zero-active-token safety.
    z_logits = torch.randn(1, 4, 8, requires_grad=True)
    z_loss = compute_sft_loss(z_logits, torch.full((1, 4), -100), loss_type="dft")
    assert float(z_loss.item()) == 0.0
    z_loss.backward()
    assert z_logits.grad is not None and z_logits.grad.abs().sum().item() == 0.0

    # End-to-end SFTStageTrainer smoke with DFT.
    model, tok = _tiny_qna_model_and_tok(seed=41)
    before = model.model.layers[0].self_attn.q_proj.weight.detach().clone()
    sft = SFTStageTrainer(
        model,
        tok,
        config=SFTConfig(
            loss_type="dft",
            max_length=128,
            learning_rate=5e-4,
            batch_size=2,
            max_steps=2,
            device="cpu",
            dtype="fp32",
        ),
    )
    summary = sft.train(build_builtin_preference_pairs())
    assert summary["mode"] == "sft"
    assert summary["sft_loss_type"] == "dft"
    assert summary["steps"] == 2
    assert math.isfinite(summary["final_loss"])
    assert not torch.equal(before, model.model.layers[0].self_attn.q_proj.weight)


# ---------------------------------------------------------------------------
# 3. Distillation v2: IW-OPD & Lightweight QAD
# ---------------------------------------------------------------------------


def test_iw_opd_prefix_weights_exopd_composition_and_trainer() -> None:
    # Causal prefix drift: teacher logp << student logp at t=0,1 causes later tokens to have lower weights.
    s_lp = torch.tensor([[-0.5, -0.5, -0.5, -0.5, -0.5]])
    t_lp = torch.tensor([[-2.5, -2.5, -0.5, -0.5, -0.5]])
    valid = torch.tensor([[True, True, True, True, False]])

    w = compute_iw_opd_prefix_weights(s_lp, t_lp, valid, alpha=0.5, clip_min=0.05, clip_max=10.0)
    assert not w.requires_grad
    assert float(w[0, 4].item()) == 0.0  # Inactive token gets 0 weight.
    assert float(w[0, :4].mean().item()) == pytest.approx(1.0, abs=1e-5)  # Self-normalized mean == 1.
    # Token 0 has prefix 0 -> highest weight; token 1 has prefix -2; token 2,3 have prefix -4 -> lower.
    assert float(w[0, 0].item()) > float(w[0, 1].item()) > float(w[0, 2].item())
    assert float(w[0, 2].item()) == pytest.approx(float(w[0, 3].item()), abs=1e-5)

    # Identical student == teacher -> all active weights == 1.0 and forward-KL loss == 0.0.
    w_id = compute_iw_opd_prefix_weights(s_lp, s_lp, valid, alpha=0.5)
    torch.testing.assert_close(w_id[valid], torch.ones(4), atol=1e-6, rtol=1e-6)

    torch.manual_seed(12)
    s_logits = torch.randn(1, 6, 12, requires_grad=True)
    t_logits = torch.randn(1, 6, 12)
    r_logits = torch.randn(1, 6, 12)
    loss_same, _ = _chunked_exopd_loss(
        s_logits, s_logits.detach(), valid, kl_mode="forward_kl", token_weights=w_id
    )
    assert float(loss_same.item()) == pytest.approx(0.0, abs=1e-6)

    # Composition with ExOPD (exopd_lambda=1.25) matches dense weighted Forward-KL - (lam-1)*E_q[log pi_T - log pi_ref].
    lam = 1.25
    loss_iw_ex, corr_iw_ex = _chunked_exopd_loss(
        s_logits,
        t_logits,
        valid,
        ref_logits=r_logits,
        exopd_lambda=lam,
        kl_mode="forward_kl",
        chunk_size=2,
        token_weights=w,
    )
    s_logp = F.log_softmax(s_logits[:, :-1, :].float(), dim=-1)
    t_logp = F.log_softmax(t_logits[:, :-1, :].float(), dim=-1)
    r_logp = F.log_softmax(r_logits[:, :-1, :].float(), dim=-1)
    p = t_logp.exp()
    q = s_logp.exp()
    fwd_kl = (p * (t_logp - s_logp)).sum(dim=-1)
    r_term = (q * (t_logp - r_logp)).sum(dim=-1)
    eff_w = valid.float() * w
    expected = ((fwd_kl - (lam - 1.0) * r_term) * eff_w).sum()
    torch.testing.assert_close(loss_iw_ex, expected, atol=1e-5, rtol=1e-5)
    assert corr_iw_ex == pytest.approx(float(((r_term * eff_w).sum() / valid.float().sum()).item()), abs=1e-5)

    # Trainer smoke with opd_mode="iw_forward_kl".
    student, tok = _tiny_qna_model_and_tok(seed=51)
    teacher, _ = _tiny_qna_model_and_tok(seed=52)
    before_s = student.model.layers[0].self_attn.q_proj.weight.detach().clone()
    before_t = teacher.model.layers[0].self_attn.q_proj.weight.detach().clone()
    opd = OnPolicyDistillationTrainer(
        student,
        teacher,
        tok,
        config=OPDConfig(
            opd_mode="iw_forward_kl",
            iw_alpha=0.5,
            max_new_tokens=8,
            max_tool_hops=1,
            temperature=0.0,
            max_steps=1,
            learning_rate=1e-3,
            device="cpu",
            dtype="fp32",
        ),
    )
    summary = opd.train([{"id": "iw-1", "prompt": "Count how many r letters are in strawberry."}])
    assert summary["opd_mode"] == "iw_forward_kl"
    assert math.isfinite(summary["final_loss"])
    assert not torch.equal(before_s, student.model.layers[0].self_attn.q_proj.weight)
    assert torch.equal(before_t, teacher.model.layers[0].self_attn.q_proj.weight)


@pytest.mark.parametrize("bits", [4, 8])
def test_qad_fake_quant_ste_levels_unwrap_and_trainer(bits: int) -> None:
    torch.manual_seed(99)
    w = torch.randn(4, 512, requires_grad=True)
    wq = fake_quantize_symmetric_per_channel(w, bits=bits)
    max_levels = (1 << bits) - 1  # 15 for 4-bit, 255 for 8-bit
    for row in range(w.shape[0]):
        assert int(torch.unique(wq[row].detach()).numel()) <= max_levels
    wq.sum().backward()
    assert w.grad is not None
    torch.testing.assert_close(w.grad, torch.ones_like(w))

    # Full QADTrainer: student updates, frozen parent teacher bit-identical, unwrap restores clean nn.Linear.
    student, tok = _tiny_qna_model_and_tok(seed=61)
    orig_keys = set(student.state_dict().keys())
    before_s = student.model.layers[0].self_attn.q_proj.weight.detach().clone()

    qad = QADTrainer(
        student,
        tok,
        config=QADConfig(
            bits=bits,
            backend="ste",
            kl_chunk_size=16,
            max_length=128,
            learning_rate=1e-3,
            batch_size=2,
            max_steps=2,
            device="cpu",
            dtype="fp32",
        ),
    )
    assert qad.qad_info["wrapped_layers"] > 0
    assert isinstance(qad.model.model.layers[0].self_attn.q_proj, FakeQuantLinear)
    assert not isinstance(qad.model.lm_head, FakeQuantLinear)
    teacher_before = qad.teacher_model.model.layers[0].self_attn.q_proj.weight.detach().clone()

    summary = qad.train(build_builtin_preference_pairs())
    assert summary["mode"] == "qad"
    assert summary["qad_bits"] == bits
    assert math.isfinite(summary["final_loss"])
    assert not torch.equal(before_s, qad.model.model.layers[0].self_attn.q_proj.weight)
    assert torch.equal(teacher_before, qad.teacher_model.model.layers[0].self_attn.q_proj.weight)

    unwrapped_count = qad.unwrap()
    assert unwrapped_count == qad.qad_info["wrapped_layers"]
    assert isinstance(qad.model.model.layers[0].self_attn.q_proj, torch.nn.Linear)
    assert set(qad.model.state_dict().keys()) == orig_keys
    assert unwrap_qad_fake_quantization(qad.model) == 0


def test_qad_torchao_backend_fallback_warns_cleanly_when_absent() -> None:
    tiny = torch.nn.Sequential(torch.nn.Linear(8, 8))
    try:
        import torchao  # noqa: F401
    except ImportError:
        with pytest.warns(RuntimeWarning, match="torchao"):
            info = apply_qad_fake_quantization(tiny, bits=4, backend="torchao")
        assert info["backend"] == "ste"
        assert info["wrapped_layers"] == 1
        assert unwrap_qad_fake_quantization(tiny) == 1


# ---------------------------------------------------------------------------
# 4. Decoupled Async Rollout Buffer, Staleness, Backpressure & Thread Safety
# ---------------------------------------------------------------------------


def test_async_rollout_buffer_staleness_drop_and_flag_policies() -> None:
    # Drop policy: rejects stale items on put, purges queued stale items, and drops on get.
    buf_drop = AsyncRolloutBuffer(max_size=8, max_staleness_steps=2, staleness_policy="drop")
    buf_drop.set_policy_version(5)
    stale_item = AsyncRolloutItem(prompt_id="p0", item={"prompt": "hi"}, trace="t0", policy_version=2)
    assert buf_drop.put(stale_item) is False
    assert buf_drop.stats().dropped_stale == 1

    fresh_item = AsyncRolloutItem(prompt_id="p1", item={"prompt": "hi"}, trace="t1", policy_version=4)
    assert buf_drop.put(fresh_item) is True
    # Advance to v=7 -> staleness = 7 - 4 = 3 > 2 -> dropped lazily on get.
    buf_drop.advance_policy_version(2, purge_stale=False)
    assert buf_drop.get(timeout=0.05) is None
    assert buf_drop.stats().dropped_stale == 2

    # Advance with purge_stale=True eagerly removes stale items from queue.
    assert buf_drop.put(AsyncRolloutItem(prompt_id="p2", item={}, trace="t2", policy_version=6)) is True
    assert buf_drop.put(AsyncRolloutItem(prompt_id="p3", item={}, trace="t3", policy_version=7)) is True
    buf_drop.advance_policy_version(2, purge_stale=True)  # v=9: p2 (staleness 3) purged, p3 (staleness 2) kept
    assert buf_drop.qsize() == 1
    got = buf_drop.get(timeout=0.1)
    assert got is not None and got.prompt_id == "p3" and not got.is_stale and got.staleness_steps == 2

    # Flag policy: retains stale items with is_stale=True and accurate staleness_steps.
    buf_flag = AsyncRolloutBuffer(max_size=8, max_staleness_steps=1, staleness_policy="flag")
    assert buf_flag.put(AsyncRolloutItem(prompt_id="pf", item={}, trace="tf", policy_version=0)) is True
    buf_flag.advance_policy_version(3)
    flagged = buf_flag.get(timeout=0.1)
    assert flagged is not None
    assert flagged.is_stale is True
    assert flagged.staleness_steps == 3
    assert buf_flag.stats().flagged_stale == 1


def test_async_rollout_buffer_backpressure_close_and_multithreaded_stress() -> None:
    # Backpressure blocks producer when queue is full until consumer drains.
    buf = AsyncRolloutBuffer(max_size=2, max_staleness_steps=10)
    assert buf.put(AsyncRolloutItem("p0", {}, "t0", policy_version=0)) is True
    assert buf.put(AsyncRolloutItem("p1", {}, "t1", policy_version=0)) is True

    put_done = threading.Event()
    put_result: list[bool] = []

    def _blocked_put() -> None:
        res = buf.put(AsyncRolloutItem("p2", {}, "t2", policy_version=0), timeout=2.0)
        put_result.append(res)
        put_done.set()

    t = threading.Thread(target=_blocked_put)
    t.start()
    time.sleep(0.05)
    assert not put_done.is_set()
    first = buf.get(timeout=1.0)
    assert first is not None and first.prompt_id == "p0"
    assert put_done.wait(timeout=2.0)
    t.join(timeout=2.0)
    assert put_result == [True]
    assert buf.stats().backpressure_waits >= 1

    # close() unblocks waiting consumer cleanly.
    empty_buf = AsyncRolloutBuffer(max_size=2, max_staleness_steps=2)
    got_on_close: list[Any] = []

    def _waiting_consumer() -> None:
        got_on_close.append(empty_buf.get(timeout=5.0))

    ct = threading.Thread(target=_waiting_consumer)
    ct.start()
    time.sleep(0.05)
    empty_buf.close()
    ct.join(timeout=2.0)
    assert not ct.is_alive()
    assert got_on_close == [None]

    # Multi-threaded producer + consumer stress test via AsyncRolloutProducer & CallableRolloutWorker.
    stress_buf = AsyncRolloutBuffer(max_size=8, max_staleness_steps=100)
    prompts = [{"id": f"item-{i}", "prompt": f"Solve {i}"} for i in range(40)]
    worker = CallableRolloutWorker(
        lambda it, ver: AsyncRolloutItem(
            prompt_id=str(it["id"]),
            item=it,
            trace=f"trace-{it['id']}",
            policy_version=ver,
            rollout_logps=(-0.5, -0.4),
        )
    )
    consumed: list[AsyncRolloutItem] = []
    with AsyncRolloutProducer(stress_buf, worker, prompts, cycle=False, put_timeout=0.1) as prod:
        while len(consumed) < len(prompts):
            batch = stress_buf.get_batch(5, timeout=2.0)
            assert batch, "Consumer timed out waiting for producer items."
            consumed.extend(batch)
        prod.join(timeout=2.0)
        assert prod.last_error is None
    assert len(consumed) == len(prompts)
    assert {c.prompt_id for c in consumed} == {p["id"] for p in prompts}
    stats = stress_buf.stats()
    assert stats.enqueued == len(prompts)
    assert stats.dequeued == len(prompts)
    assert stats.worker_errors == 0


def test_vllm_server_rollout_backend_mock_transport() -> None:
    captured_requests: list[tuple[str, dict[str, Any]]] = []

    def _mock_transport(url: str, payload: dict[str, Any], headers: dict[str, str], timeout_s: float) -> dict[str, Any]:
        captured_requests.append((url, payload))
        if url.endswith("/v1/completions"):
            return {
                "choices": [
                    {
                        "text": "The answer is 42.",
                        "finish_reason": "stop",
                        "logprobs": {"token_logprobs": [-0.2, -0.3, -0.1, -0.05]},
                    }
                ]
            }
        return {"ok": True}

    backend = VLLMServerRolloutBackend(
        VLLMServerWorkerConfig(
            base_url="http://127.0.0.1:8000",
            model="trainlm-qna",
            weights_sync_endpoint="/internal/sync",
        ),
        transport=_mock_transport,
    )
    rollout = backend.generate({"id": "v1", "prompt": "What is 6*7?"}, policy_version=3)
    assert rollout.prompt_id == "v1"
    assert rollout.policy_version == 3
    assert rollout.rollout_logps == (-0.2, -0.3, -0.1, -0.05)
    assert rollout.trace.answer == "The answer is 42."
    backend.sync_weights({"w": 1}, policy_version=4)
    assert backend.last_synced_version == 4
    assert captured_requests[0][0] == "http://127.0.0.1:8000/v1/completions"
    assert captured_requests[1][0] == "http://127.0.0.1:8000/internal/sync"


# ---------------------------------------------------------------------------
# 5. CLI Parsing & Dry-Run Smoke (scripts/qna/posttrain_stage.py)
# ---------------------------------------------------------------------------


def test_posttrain_stage_v2_cli_flags_and_dry_run_modes() -> None:
    from scripts.qna import posttrain_stage

    parsed_luspo = posttrain_stage.parse_args(
        [
            "--mode",
            "grpo",
            "--grpo-loss-type",
            "luspo",
            "--entropy-mask-top-rho",
            "0.2",
            "--is-mismatch-mode",
            "sequence_truncate",
            "--is-clip-min",
            "0.4",
            "--is-clip-max",
            "2.5",
            "--off-policy-mask-threshold",
            "0.3",
        ]
    )
    assert parsed_luspo.grpo_loss_type == "luspo"
    assert parsed_luspo.entropy_mask_top_rho == pytest.approx(0.2)
    assert parsed_luspo.is_mismatch_mode == "sequence_truncate"
    assert parsed_luspo.off_policy_mask_threshold == pytest.approx(0.3)
    assert parsed_luspo.grpo_dataset is None

    # Dry-run smokes for all new Track 3 CLI modes/flags.
    assert posttrain_stage.main(["--mode", "sft", "--sft-loss-type", "dft", "--dry-run"]) == 0
    assert posttrain_stage.main(["--mode", "qad", "--qad-bits", "4", "--qad-backend", "ste", "--dry-run"]) == 0
    assert posttrain_stage.main(["--mode", "grpo", "--grpo-loss-type", "luspo", "--dry-run"]) == 0
    assert posttrain_stage.main(["--mode", "opd", "--opd-mode", "iw_forward_kl", "--iw-alpha", "0.5", "--dry-run"]) == 0

    # Explicit invalid luspo + token IS level must fail fast with ValueError.
    with pytest.raises(ValueError, match="luspo.*sequence"):
        posttrain_stage.main(
            [
                "--mode",
                "grpo",
                "--grpo-loss-type",
                "luspo",
                "--importance-sampling-level",
                "token",
                "--dry-run",
            ]
        )


def test_load_sft_jsonl_accepts_messages_and_prompt_response_without_rejected(tmp_path: Path) -> None:
    import json
    from trainlm.qna.posttrain import load_preference_jsonl, load_sft_jsonl

    jsonl_path = tmp_path / "sft_rows.jsonl"
    rows = [
        {
            "messages": [
                {"role": "user", "content": "What is 2 + 2?"},
                {"role": "assistant", "content": "4"},
            ]
        },
        {"prompt": "Say hello.", "response": "Hello!"},
        {"prompt": "Pick A.", "chosen": "A", "rejected": "B"},
    ]
    jsonl_path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    loaded = load_sft_jsonl(jsonl_path)
    assert len(loaded) == 3
    assert "messages" in loaded[0]
    assert loaded[1]["response"] == "Hello!"
    assert loaded[2]["chosen"] == "A"

    # Strict preference loader still requires 'rejected'.
    with pytest.raises(ValueError, match="chosen.*rejected"):
        load_preference_jsonl(jsonl_path)

