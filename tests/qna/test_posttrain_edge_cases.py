"""Stress and edge-case tests for posttrain losses (GRPO variants, DFT, IW-OPD, QAD) and AsyncRolloutBuffer."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn

from trainlm.qna.async_rollout import AsyncRolloutBuffer, AsyncRolloutItem
from trainlm.qna.posttrain import (
    GRPOConfig,
    QADConfig,
    QADTrainer,
    _chunked_exopd_loss,
    compute_grpo_policy_loss,
    compute_iw_opd_prefix_weights,
    compute_sft_loss,
)
from trainlm.qna.tool_loop import ToolLoopTrace


class _TinyLM(nn.Module):
    def __init__(self, vocab: int = 32) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, 16)
        self.fc = nn.Linear(16, 16)
        self.lm_head = nn.Linear(16, vocab, bias=False)
        self.config = SimpleNamespace(vocab_size=vocab, max_position_embeddings=64)

    def forward(self, input_ids: torch.Tensor, attention_mask: Any = None, use_cache: bool = False) -> Any:
        del attention_mask, use_cache
        h = torch.relu(self.fc(self.emb(input_ids)))
        return SimpleNamespace(logits=self.lm_head(h))


@pytest.mark.parametrize(
    "loss_type,is_level",
    [
        ("dapo", "token"),
        ("grpo", "token"),
        ("dr_grpo", "token"),
        ("cispo", "token"),
        ("sapo", "token"),
        ("luspo", "sequence"),
    ],
)
def test_grpo_variants_zero_active_tokens_all_masked_and_no_nan(loss_type: str, is_level: str) -> None:
    cur = torch.randn(2, 6, requires_grad=True)
    old = torch.randn(2, 6)
    adv = torch.tensor([1.0, -1.0])
    mask = torch.zeros(2, 6, dtype=torch.bool)
    ent = torch.rand(2, 6)

    loss, metrics = compute_grpo_policy_loss(
        cur,
        old,
        adv,
        mask,
        loss_type=loss_type,  # type: ignore[arg-type]
        importance_sampling_level=is_level,  # type: ignore[arg-type]
        token_entropies=ent,
        entropy_mask_top_rho=0.2,
        return_metrics=True,
    )
    assert torch.isfinite(loss)
    assert float(loss.item()) == 0.0
    assert metrics["active_tokens"] == 0.0
    loss.backward()
    assert cur.grad is not None and torch.isfinite(cur.grad).all()
    assert torch.equal(cur.grad, torch.zeros_like(cur.grad))


@pytest.mark.parametrize(
    "loss_type,is_level",
    [
        ("dapo", "token"),
        ("dr_grpo", "token"),
        ("cispo", "token"),
        ("sapo", "token"),
        ("luspo", "sequence"),
    ],
)
def test_grpo_variants_single_active_token_with_top_rho_0p2(loss_type: str, is_level: str) -> None:
    cur = torch.tensor([[-1.2, -0.8, -0.5, -2.0]], requires_grad=True)
    old = torch.tensor([[-1.1, -0.9, -0.5, -2.1]])
    adv = torch.tensor([1.5])
    mask = torch.tensor([[False, True, False, False]])
    ent = torch.tensor([[0.9, 0.3, 0.8, 0.7]])

    loss, metrics = compute_grpo_policy_loss(
        cur,
        old,
        adv,
        mask,
        loss_type=loss_type,  # type: ignore[arg-type]
        importance_sampling_level=is_level,  # type: ignore[arg-type]
        token_entropies=ent,
        entropy_mask_top_rho=0.2,
        return_metrics=True,
    )
    assert metrics["entropy_kept_tokens"] == 1.0
    assert metrics["active_tokens"] == 1.0
    assert torch.isfinite(loss)
    loss.backward()
    assert cur.grad is not None and torch.isfinite(cur.grad).all()
    assert float(cur.grad[0, 1].abs().item()) > 0.0
    # Masked indices must receive exact 0 gradient
    assert float(cur.grad[0, 0].item()) == 0.0
    assert float(cur.grad[0, 2].item()) == 0.0
    assert float(cur.grad[0, 3].item()) == 0.0


@pytest.mark.parametrize(
    "loss_type,is_level",
    [
        ("dr_grpo", "token"),
        ("cispo", "token"),
        ("sapo", "token"),
        ("luspo", "sequence"),
    ],
)
def test_grpo_variants_extreme_ratios_and_masked_inf_do_not_produce_nan(loss_type: str, is_level: str) -> None:
    # Masked positions carry -inf / +inf; active positions carry extreme deltas (+1000 / -1000).
    base_cur = torch.tensor(
        [
            [float("-inf"), 500.0, -500.0, float("inf")],
            [-500.0, 500.0, float("-inf"), 0.0],
        ],
        dtype=torch.float32,
    )
    cur = base_cur.clone().detach().requires_grad_(True)
    old = torch.tensor(
        [
            [float("-inf"), -500.0, 500.0, float("-inf")],
            [500.0, -500.0, float("inf"), 0.0],
        ],
        dtype=torch.float32,
    )
    adv = torch.tensor([1.0, -1.0])
    mask = torch.tensor(
        [
            [False, True, True, False],
            [True, True, False, True],
        ],
        dtype=torch.bool,
    )

    for is_mode in ("none", "token_mask", "sequence_truncate"):
        if cur.grad is not None:
            cur.grad.zero_()
        loss = compute_grpo_policy_loss(
            cur,
            old,
            adv,
            mask,
            loss_type=loss_type,  # type: ignore[arg-type]
            importance_sampling_level=is_level,  # type: ignore[arg-type]
            is_mismatch_mode=is_mode,  # type: ignore[arg-type]
            off_policy_mask_threshold=0.5,
        )
        assert torch.isfinite(loss), f"Non-finite loss for {loss_type} / {is_mode}: {loss}"
        loss.backward()
        assert cur.grad is not None
        assert torch.isfinite(cur.grad[mask]).all(), f"Non-finite active grad for {loss_type} / {is_mode}"


def test_luspo_requires_sequence_level_is_and_validates_config() -> None:
    with pytest.raises(ValueError, match="sequence"):
        GRPOConfig(loss_type="luspo", importance_sampling_level="token")

    cur = torch.tensor([[-1.0, -1.0]], requires_grad=True)
    old = torch.tensor([[-1.0, -1.0]])
    with pytest.raises(ValueError, match="sequence"):
        compute_grpo_policy_loss(
            cur,
            old,
            torch.tensor([1.0]),
            torch.tensor([[True, True]]),
            loss_type="luspo",
            importance_sampling_level="token",
        )


def test_dft_iw_opd_and_qad_edge_cases_zero_active_and_extreme_values() -> None:
    # 1. DFT & CE with zero active tokens (all -100) and masked extreme logits
    logits = torch.randn(2, 5, 16, requires_grad=True)
    labels_all_masked = torch.full((2, 5), -100, dtype=torch.long)
    for ltype in ("ce", "dft"):
        if logits.grad is not None:
            logits.grad.zero_()
        loss = compute_sft_loss(logits, labels_all_masked, loss_type=ltype)  # type: ignore[arg-type]
        assert torch.isfinite(loss) and float(loss.item()) == 0.0
        loss.backward()
        assert logits.grad is not None and torch.isfinite(logits.grad).all()

    # DFT with extreme logit magnitudes (+1e4 / -1e4)
    extreme_logits = (torch.randn(1, 4, 8) * 1e4).detach().requires_grad_(True)
    labels = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    dft_loss = compute_sft_loss(extreme_logits, labels, loss_type="dft")
    assert torch.isfinite(dft_loss)
    dft_loss.backward()
    assert extreme_logits.grad is not None and torch.isfinite(extreme_logits.grad).all()

    # 2. IW-OPD prefix weights with all-masked row, extreme logprob deltas, and masked -inf
    s_lp = torch.tensor([[float("-inf"), -1000.0, 0.0], [float("-inf"), float("-inf"), float("-inf")]])
    t_lp = torch.tensor([[float("-inf"), 1000.0, -1000.0], [0.0, 0.0, 0.0]])
    valid = torch.tensor([[False, True, True], [False, False, False]])
    w = compute_iw_opd_prefix_weights(s_lp, t_lp, valid, alpha=0.5, clip_min=0.05, clip_max=10.0)
    assert torch.isfinite(w).all()
    assert float(w[1].abs().sum().item()) == 0.0
    assert float(w[0, 0].item()) == 0.0

    # _chunked_exopd_loss with zero active tokens returns finite 0.0 and valid grad
    s_ex = torch.randn(1, 4, 8, requires_grad=True)
    t_ex = torch.randn(1, 4, 8)
    z_mask = torch.zeros(1, 3, dtype=torch.bool)
    ex_loss, ex_rew = _chunked_exopd_loss(s_ex, t_ex, z_mask, kl_mode="forward_kl", token_weights=torch.zeros(1, 3))
    assert torch.isfinite(ex_loss) and float(ex_loss.item()) == 0.0 and ex_rew == 0.0

    # 3. QADTrainer with all-masked batch
    student = _TinyLM(32)
    teacher = _TinyLM(32)
    qad = QADTrainer(student, None, config=QADConfig(bits=4, backend="ste", max_steps=1), teacher_model=teacher)
    batch = {
        "input_ids": torch.randint(0, 32, (2, 6)),
        "labels": torch.full((2, 6), -100, dtype=torch.long),
        "loss_mask": torch.zeros(2, 6, dtype=torch.long),
        "attention_mask": torch.ones(2, 6, dtype=torch.long),
    }
    qad_loss, qad_metrics = qad.compute_batch_loss(batch)
    assert torch.isfinite(qad_loss) and float(qad_loss.item()) == 0.0
    assert qad_metrics["supervised_tokens"] == 0.0
    qad_loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in student.parameters())


def test_async_rollout_buffer_concurrent_staleness_drop_and_flag() -> None:
    def _make_record(version: int, idx: int) -> AsyncRolloutItem:
        tr = ToolLoopTrace(
            prompt=f"p{idx}",
            answer="42",
            raw_assistant_text="42",
            prompt_token_ids=(1, 2),
            response_token_ids=(3, 4),
            response_loss_mask=(1, 1),
        )
        return AsyncRolloutItem(
            prompt_id=f"id_{idx}",
            item={"id": f"id_{idx}", "prompt": f"p{idx}"},
            trace=tr,
            policy_version=version,
        )

    for policy in ("drop", "flag"):
        buf = AsyncRolloutBuffer(
            max_size=6,
            max_staleness_steps=1,
            staleness_policy=policy,
            initial_policy_version=3,
        )
        produced = 30
        consumed: list[AsyncRolloutItem] = []
        errors: list[BaseException] = []

        def _producer() -> None:
            try:
                for i in range(produced):
                    # Alternate fresh (cur version) and stale (cur - 3) items
                    cur_v = buf.policy_version
                    ver = cur_v if (i % 2 == 0) else max(0, cur_v - 3)
                    buf.put(_make_record(ver, i), timeout=2.0)
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)
            finally:
                buf.close()

        def _consumer() -> None:
            try:
                step = 0
                while True:
                    batch = buf.get_batch(2, timeout=0.5)
                    if not batch:
                        if buf.is_closed:
                            break
                        continue
                    consumed.extend(batch)
                    step += 1
                    if step % 2 == 0:
                        buf.advance_policy_version()
            except BaseException as exc:  # pragma: no cover
                errors.append(exc)

        t_prod = threading.Thread(target=_producer, daemon=True)
        t_cons = threading.Thread(target=_consumer, daemon=True)
        t_prod.start()
        t_cons.start()
        t_prod.join(timeout=10.0)
        t_cons.join(timeout=10.0)

        assert not t_prod.is_alive() and not t_cons.is_alive(), "Deadlock detected in AsyncRolloutBuffer."
        assert not errors, f"Worker raised: {errors}"
        stats = buf.stats()
        if policy == "drop":
            assert stats.dropped_stale > 0
            assert all(not r.is_stale for r in consumed)
        else:
            assert stats.enqueued == produced
            assert stats.flagged_stale > 0
            assert any(r.is_stale for r in consumed)
