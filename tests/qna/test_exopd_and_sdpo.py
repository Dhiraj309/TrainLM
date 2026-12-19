"""CPU/T4-runnable tests for ExOPD reward extrapolation, bounded tracebacks, and native SDPO."""

from __future__ import annotations

import pytest


def test_tools_bounded_traceback_preserves_tail_and_assertion() -> None:
    from trainlm.qna.tools import execute_python_sandbox, format_bounded_traceback

    many_lines = "\n".join(f"  line {i}" for i in range(60)) + "\nAssertionError: expected 42 got 7"
    bounded = format_bounded_traceback(many_lines, max_lines=40, max_chars=2000)
    assert "AssertionError: expected 42 got 7" in bounded
    assert bounded.startswith("...")

    res = execute_python_sandbox("def f():\n    assert 1 == 2, 'boom_val'\nf()", timeout_s=3.0)
    assert res.ok is False
    assert res.traceback is not None
    assert "AssertionError: boom_val" in res.traceback
    assert "Traceback" in res.traceback
    assert "AssertionError" in (res.error or "")


def test_exopd_lambda_reduction_and_warning() -> None:
    torch = pytest.importorskip("torch")
    import torch.nn.functional as F
    from trainlm.qna.posttrain import OPDConfig, _chunked_exopd_loss

    # Warning at >= 1.5
    with pytest.warns(RuntimeWarning, match="exopd_lambda"):
        OPDConfig(exopd_lambda=1.5)

    torch.manual_seed(0)
    s_logits = torch.randn(1, 5, 12, requires_grad=True)
    t_logits = torch.randn(1, 5, 12)
    r_logits = torch.randn(1, 5, 12)
    valid = torch.tensor([[True, True, True, False]])

    # lambda=1.0 must equal pure reverse-KL without ref_logits.
    loss_opd, corr_opd = _chunked_exopd_loss(
        s_logits, t_logits, valid, ref_logits=None, exopd_lambda=1.0, chunk_size=2
    )
    assert corr_opd == pytest.approx(0.0)

    s_logp = F.log_softmax(s_logits[:, :-1, :].float(), dim=-1)
    t_logp = F.log_softmax(t_logits[:, :-1, :].float(), dim=-1)
    r_logp = F.log_softmax(r_logits[:, :-1, :].float(), dim=-1)
    q = s_logp.exp()
    ref_rkl = ((q * (s_logp - t_logp)).sum(-1) * valid.float()).sum()
    assert torch.allclose(loss_opd, ref_rkl, atol=1e-5)

    # lambda=1.25 shifts loss by exactly -(lambda - 1) * E_{pi_theta}[log pi_T - log pi_ref].
    lam = 1.25
    loss_ex, corr_ex = _chunked_exopd_loss(
        s_logits, t_logits, valid, ref_logits=r_logits, exopd_lambda=lam, chunk_size=2
    )
    expected_r = ((q * (t_logp - r_logp)).sum(-1) * valid.float()).sum()
    expected_ex = ref_rkl - (lam - 1.0) * expected_r
    assert torch.allclose(loss_ex, expected_ex, atol=1e-5)
    assert corr_ex == pytest.approx(float((expected_r / valid.float().sum()).item()), abs=1e-5)


def test_sdpo_leakage_guard_and_step_smoke() -> None:
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from trainlm.qna.posttrain import NativeSDPOTrainer, SDPOConfig, assert_no_privileged_leak
    from trainlm.qna.tool_loop import ToolCallEvent, ToolLoopTrace

    with pytest.raises(ValueError, match="privileged_context"):
        assert_no_privileged_leak("Solve x\nSECRET_TRACE", "SECRET_TRACE")
    with pytest.raises(ValueError, match="gold answer"):
        assert_no_privileged_leak("Hint: answer is 1234567", "err", gold_answer="1234567")

    class _TinyTok:
        def encode(self, text: str, add_special_tokens: bool = False):
            return [max(1, (ord(c) % 15)) for c in text[:8]] or [1]

    class _TinyLM(torch.nn.Module):
        def __init__(self, vocab: int = 16) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(vocab, 8)
            self.head = torch.nn.Linear(8, vocab)

        def forward(self, input_ids, use_cache: bool = False):
            return SimpleNamespace(logits=self.head(self.emb(input_ids)))

    class _FakeRunner:
        def run(self, prompt: str, search_backend=None):
            return ToolLoopTrace(
                prompt=prompt,
                answer="wrong",
                raw_assistant_text="wrong",
                events=(ToolCallEvent(hop=1, tool="python", query="1/0", output="ZeroDivisionError", ok=False),),
                tool_hops=1,
                generated_tokens=3,
                prompt_token_ids=(1, 2, 3),
                response_token_ids=(4, 5, 6),
                response_loss_mask=(1, 1, 1),
            )

    model = _TinyLM()
    tok = _TinyTok()
    cfg = SDPOConfig(
        group_size=2,
        max_steps=1,
        device="cpu",
        dtype="fp32",
        teacher_model_kind="ema",
        teacher_update_rate=0.5,
        top_k=8,
        empty_success_fallback="traceback_teacher",
    )
    trainer = NativeSDPOTrainer(model, tok, config=cfg)
    before_teacher = trainer.teacher_model.head.weight.detach().clone()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    item = {
        "id": "sdpo-smoke-1",
        "prompt": "Divide 1 by 0 safely.",
        "category": "python_trap",
        "expected_answer": "cannot_divide",
    }
    metrics = trainer.step([item], opt, runner=_FakeRunner())
    assert metrics["empty_success_groups"] == 1.0
    assert metrics["fallback_used"] == 1.0
    assert metrics["supervised_tokens"] > 0.0
    # EMA teacher weights must have synced after step.
    assert not torch.equal(before_teacher, trainer.teacher_model.head.weight.detach())
