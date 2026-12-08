"""Tests for pure-PyTorch Hybrid Muon + AdamW optimizer and Newton-Schulz orthogonalization."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn

from trainlm.config import OptimizerConfig
from trainlm.optimization import (
    HybridMuonAdamW,
    Muon,
    create_optimizer,
    newton_schulz_5,
    partition_muon_adamw_parameters,
)


class _TinyHybridTestLM(nn.Module):
    def __init__(self, *, vocab: int = 32, hidden: int = 16, tie_weights: bool = True) -> None:
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, hidden)
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.gate_proj = nn.Linear(hidden, hidden * 2, bias=True)
        self.down_proj = nn.Linear(hidden * 2, hidden, bias=False)
        self.norm = nn.LayerNorm(hidden)
        self.recurrent_gate = nn.Parameter(torch.zeros(hidden))
        self.scalar_gate = nn.Parameter(torch.tensor(0.5))
        self.lm_head = nn.Linear(hidden, vocab, bias=False)
        if tie_weights:
            self.lm_head.weight = self.embed_tokens.weight

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def forward(self, input_ids: torch.Tensor):
        h = self.embed_tokens(input_ids)
        h = h + self.down_proj(torch.relu(self.gate_proj(self.q_proj(self.norm(h)))))
        h = h + self.recurrent_gate * self.scalar_gate
        return type("Out", (), {"logits": self.lm_head(h)})()


@pytest.mark.parametrize("tie_weights", [True, False])
def test_muon_parameter_routing_handles_tied_embeddings_and_scalars(tie_weights: bool) -> None:
    model = _TinyHybridTestLM(tie_weights=tie_weights)
    muon_params, adamw_params = partition_muon_adamw_parameters(model)

    muon_ids = {id(p) for p in muon_params}
    adamw_ids = {id(p) for p in adamw_params}

    assert muon_ids.isdisjoint(adamw_ids)
    expected_hidden = {
        id(model.q_proj.weight),
        id(model.gate_proj.weight),
        id(model.down_proj.weight),
    }
    assert muon_ids == expected_hidden

    expected_adamw = {
        id(model.embed_tokens.weight),
        id(model.lm_head.weight),
        id(model.gate_proj.bias),
        id(model.norm.weight),
        id(model.norm.bias),
        id(model.recurrent_gate),
        id(model.scalar_gate),
    }
    assert adamw_ids == expected_adamw

    optimizer = create_optimizer(model.parameters(), OptimizerConfig(name="muon"), model=model)
    assert isinstance(optimizer, HybridMuonAdamW)
    assert Muon is HybridMuonAdamW
    all_opt_ids = [id(p) for g in optimizer.param_groups for p in g["params"]]
    assert len(all_opt_ids) == len(set(all_opt_ids))
    assert {id(p) for p in optimizer.param_groups[0]["params"]} == expected_hidden
    assert optimizer.param_groups[0]["use_muon"] is True
    assert {id(p) for p in optimizer.param_groups[1]["params"]} == expected_adamw
    assert optimizer.param_groups[1]["use_muon"] is False


@pytest.mark.parametrize("shape", [(8, 16), (16, 8), (12, 12)])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_newton_schulz_5_orthogonality_and_transpose_symmetry(
    shape: tuple[int, int], dtype: torch.dtype
) -> None:
    torch.manual_seed(13)
    # 1. Gaussian gradient matrix -> compressed singular spread & reduced off-diagonal Gram error in 5 steps.
    gauss = torch.randn(shape)
    gauss_cond = (torch.linalg.svdvals(gauss).max() / torch.linalg.svdvals(gauss).min()).item()
    orth_gauss = newton_schulz_5(gauss, steps=5, compute_dtype=dtype).float()
    assert orth_gauss.shape == shape
    assert torch.isfinite(orth_gauss).all()
    gram_g = orth_gauss @ orth_gauss.T if shape[0] <= shape[1] else orth_gauss.T @ orth_gauss
    off_diag_g = gram_g - torch.diag(torch.diag(gram_g))
    assert off_diag_g.norm().item() < 0.45 * torch.diag(gram_g).norm().item()
    sv_g = torch.linalg.svdvals(orth_gauss)
    sv_g_cond = (sv_g.max() / sv_g.min()).item()
    assert sv_g_cond < 2.2
    assert sv_g_cond < gauss_cond

    # 2. Ill-conditioned matrix -> dramatic condition-number reduction & exact transpose symmetry.
    u, _ = torch.linalg.qr(torch.randn(shape[0], shape[0]))
    v, _ = torch.linalg.qr(torch.randn(shape[1], shape[1]))
    k = min(shape)
    diag = torch.zeros(shape)
    for i in range(k):
        diag[i, i] = 10.0 * (0.5 ** i)
    mat = u @ diag @ v.T
    in_cond = (torch.linalg.svdvals(mat).max() / torch.linalg.svdvals(mat).min()).item()

    orth = newton_schulz_5(mat, steps=5, compute_dtype=dtype).float()
    sv = torch.linalg.svdvals(orth)
    out_cond = (sv.max() / sv.min()).item()
    assert out_cond < 0.1 * in_cond

    # Transpose symmetry: NS(G^T) == NS(G)^T
    orth_t = newton_schulz_5(mat.T, steps=5, compute_dtype=dtype).float()
    sym_tol = 0.15 if (dtype == torch.bfloat16 and shape[0] == shape[1]) else 1e-4
    torch.testing.assert_close(orth_t, orth.T, atol=sym_tol, rtol=sym_tol)

    # Zero input stays finite zero.
    zero_orth = newton_schulz_5(torch.zeros(shape), steps=5, compute_dtype=dtype)
    assert torch.isfinite(zero_orth).all()
    assert torch.count_nonzero(zero_orth) == 0


def test_muon_match_rms_adamw_and_cautious_weight_decay() -> None:
    p_small = nn.Parameter(torch.ones(4, 8))
    p_large = nn.Parameter(torch.ones(4, 32))
    torch.manual_seed(0)
    g_small = torch.randn_like(p_small)
    g_large = torch.randn_like(p_large)
    p_small.grad = g_small.clone()
    p_large.grad = g_large.clone()

    opt = HybridMuonAdamW(
        [("layer1.weight", p_small), ("layer2.weight", p_large)],
        lr=1e-2,
        weight_decay=0.0,
        rms_scale=0.2,
        adjust_lr="match_rms_adamw",
        ns_dtype="float32",
    )
    opt.step()

    delta_small = (1.0 - p_small.detach()).norm().item() / (4 * 8) ** 0.5
    delta_large = (1.0 - p_large.detach()).norm().item() / (4 * 32) ** 0.5
    # With match_rms_adamw, RMS update magnitude scales as 0.2 * sqrt(max(A, B)) / sqrt(max(A, B)) == 0.2 * lr.
    assert delta_small == pytest.approx(delta_large, rel=0.25)

    # Cautious weight decay only decays weights aligned with update direction.
    w = nn.Parameter(torch.tensor([[2.0, -2.0], [2.0, -2.0]]))
    w_std = nn.Parameter(w.detach().clone())
    grad = torch.tensor([[1.0, 1.0], [-1.0, -1.0]])
    w.grad = grad.clone()
    w_std.grad = grad.clone()
    opt_cwd = HybridMuonAdamW(
        [("w.weight", w)],
        lr=0.1,
        weight_decay=0.5,
        cautious_weight_decay=True,
        adjust_lr="none",
        ns_dtype="float32",
    )
    opt_std = HybridMuonAdamW(
        [("w.weight", w_std)],
        lr=0.1,
        weight_decay=0.5,
        cautious_weight_decay=False,
        adjust_lr="none",
        ns_dtype="float32",
    )
    opt_cwd.step()
    opt_std.step()
    assert not torch.allclose(w.detach(), w_std.detach())


def test_hybrid_muon_state_dict_resume_parity_with_grad_clipping() -> None:
    torch.manual_seed(99)
    base_model = _TinyHybridTestLM(vocab=24, hidden=8, tie_weights=True)
    model_full = deepcopy(base_model)
    model_split = deepcopy(base_model)

    opt_full = create_optimizer(
        model_full, OptimizerConfig(name="muon", learning_rate=1e-2, muon_ns_dtype="float32")
    )
    opt_split = create_optimizer(
        model_split, OptimizerConfig(name="muon", learning_rate=1e-2, muon_ns_dtype="float32")
    )

    batches = [torch.randint(0, 24, (2, 6)) for _ in range(6)]
    for step_idx, x in enumerate(batches):
        out_f = model_full(x).logits
        loss_f = out_f.pow(2).mean()
        opt_full.zero_grad()
        loss_f.backward()
        torch.nn.utils.clip_grad_norm_(model_full.parameters(), 1.0)
        opt_full.step()

        if step_idx < 3:
            out_s = model_split(x).logits
            loss_s = out_s.pow(2).mean()
            opt_split.zero_grad()
            loss_s.backward()
            torch.nn.utils.clip_grad_norm_(model_split.parameters(), 1.0)
            opt_split.step()

    saved_model = deepcopy(model_split.state_dict())
    saved_opt = deepcopy(opt_split.state_dict())

    model_resumed = deepcopy(base_model)
    model_resumed.load_state_dict(saved_model)
    opt_resumed = create_optimizer(
        model_resumed, OptimizerConfig(name="muon", learning_rate=1e-2, muon_ns_dtype="float32")
    )
    opt_resumed.load_state_dict(saved_opt)

    for x in batches[3:]:
        out_r = model_resumed(x).logits
        loss_r = out_r.pow(2).mean()
        opt_resumed.zero_grad()
        loss_r.backward()
        torch.nn.utils.clip_grad_norm_(model_resumed.parameters(), 1.0)
        opt_resumed.step()

    for p_full, p_res in zip(model_full.parameters(), model_resumed.parameters()):
        torch.testing.assert_close(p_res, p_full, atol=1e-6, rtol=1e-6)


def test_trainlm_trainer_muon_convergence_and_async_checkpoint_resume(tmp_path: Path) -> None:
    from trainlm import TrainLMTrainer, TrainLMTrainingArguments

    torch.manual_seed(7)
    base_model = _TinyHybridTestLM(vocab=16, hidden=8, tie_weights=True)
    with torch.no_grad():
        nn.init.normal_(base_model.embed_tokens.weight, std=0.05)
    seq = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8], dtype=torch.long)
    dataset = [{"input_ids": seq.clone(), "labels": seq.clone()} for _ in range(4)]

    with torch.no_grad():
        logits0 = base_model(seq.unsqueeze(0)).logits[:, :-1, :]
        initial_loss = torch.nn.functional.cross_entropy(
            logits0.reshape(-1, logits0.shape[-1]), seq[1:]
        ).item()

    run_dir = tmp_path / "muon_run"
    trainer1 = TrainLMTrainer(
        model=deepcopy(base_model),
        train_dataset=dataset,
        args=TrainLMTrainingArguments(
            output_dir=str(run_dir),
            accelerator="cpu",
            optim="muon",
            muon_ns_dtype="float32",
            learning_rate=2e-2,
            lr_scheduler_type="wso",
            warmup_steps=2,
            per_device_train_batch_size=2,
            sequence_length=8,
            max_steps=24,
            save_strategy="steps",
            save_steps=8,
            async_checkpoint=True,
            logging_steps=1,
            report_to="jsonl",
            seed=7,
        ),
    )
    state1 = trainer1.train()
    assert state1.step == 24
    assert state1.loss is not None
    assert state1.loss < initial_loss * 0.6
    assert state1.loss < initial_loss - 0.8

    # Verify resuming from async checkpoint-8 advances cleanly to step 24.
    trainer2 = TrainLMTrainer(
        model=deepcopy(base_model),
        train_dataset=dataset,
        args=TrainLMTrainingArguments(
            output_dir=str(run_dir),
            accelerator="cpu",
            optim="muon",
            muon_ns_dtype="float32",
            learning_rate=2e-2,
            lr_scheduler_type="wso",
            warmup_steps=2,
            per_device_train_batch_size=2,
            sequence_length=8,
            max_steps=24,
            save_strategy="no",
            seed=7,
        ),
    )
    state2 = trainer2.train(resume_from_checkpoint=run_dir / "checkpoint-8")
    assert state2.step == 24
    for p1, p2 in zip(trainer1.model.parameters(), trainer2.model.parameters()):
        torch.testing.assert_close(p2, p1, atol=1e-5, rtol=1e-5)


def test_hybrid_muon_adamw_foreach_group_parity() -> None:
    def _reference_adamw_step(
        param: torch.Tensor,
        grad: torch.Tensor,
        state: dict[str, torch.Tensor],
        *,
        lr: float | torch.Tensor,
        betas: tuple[float, float],
        eps: float,
        weight_decay: float,
        cautious: bool,
    ) -> None:
        if not state:
            state["step"] = torch.zeros((), dtype=torch.float32, device=param.device)
            state["exp_avg"] = torch.zeros_like(param, dtype=torch.float32)
            state["exp_avg_sq"] = torch.zeros_like(param, dtype=torch.float32)
        state["step"].add_(1.0)
        beta1, beta2 = betas
        exp_avg, exp_avg_sq = state["exp_avg"], state["exp_avg_sq"]
        g_f = grad.float()
        exp_avg.lerp_(g_f, 1.0 - beta1)
        exp_avg_sq.mul_(beta2).addcmul_(g_f, g_f, value=1.0 - beta2)
        bc1 = 1.0 - (beta1 ** state["step"])
        bc2_sqrt = torch.sqrt(1.0 - (beta2 ** state["step"]))
        denom = (exp_avg_sq.sqrt() / bc2_sqrt).add_(eps)
        adam_dir = (exp_avg / denom) / bc1
        with torch.no_grad():
            if weight_decay != 0.0:
                if cautious:
                    aligned = (adam_dir.to(dtype=param.dtype) * param) >= 0
                    if isinstance(lr, torch.Tensor):
                        param.add_(torch.where(aligned, param * (-weight_decay * lr.to(dtype=param.dtype)), 0.0))
                    else:
                        param.add_(torch.where(aligned, param, 0.0), alpha=-float(lr) * weight_decay)
                else:
                    if isinstance(lr, torch.Tensor):
                        param.mul_(1.0 - weight_decay * lr.to(dtype=param.dtype))
                    else:
                        param.mul_(1.0 - float(lr) * weight_decay)
            if isinstance(lr, torch.Tensor):
                param.add_((-lr.float() * adam_dir).to(dtype=param.dtype))
            else:
                param.add_(adam_dir.to(dtype=param.dtype), alpha=-float(lr))

    for cautious in (False, True):
        for lr in (0.01, torch.tensor(0.01)):
            torch.manual_seed(17)
            p_emb_vec = nn.Parameter(torch.randn(16, 8, dtype=torch.bfloat16))
            p_norm_vec = nn.Parameter(torch.randn(8, dtype=torch.float32))
            p_scalar_vec = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

            p_emb_ref = nn.Parameter(p_emb_vec.detach().clone())
            p_norm_ref = nn.Parameter(p_norm_vec.detach().clone())
            p_scalar_ref = nn.Parameter(p_scalar_vec.detach().clone())

            opt = HybridMuonAdamW(
                [
                    ("embed_tokens.weight", p_emb_vec),
                    ("norm.weight", p_norm_vec),
                    ("scalar_gate", p_scalar_vec),
                ],
                lr=0.01,
                betas=(0.9, 0.95),
                eps=1e-8,
                weight_decay=0.1,
                cautious_weight_decay=cautious,
            )
            if isinstance(lr, torch.Tensor):
                for group in opt.param_groups:
                    group["lr"] = lr

            ref_states: list[dict[str, torch.Tensor]] = [{}, {}, {}]
            for _ in range(4):
                grads = [
                    torch.randn_like(p_emb_vec),
                    torch.randn_like(p_norm_vec),
                    torch.randn_like(p_scalar_vec),
                ]
                for p, g in zip((p_emb_vec, p_norm_vec, p_scalar_vec), grads):
                    p.grad = g.clone()
                for p, g, st in zip((p_emb_ref, p_norm_ref, p_scalar_ref), grads, ref_states):
                    p.grad = g.clone()
                    _reference_adamw_step(
                        p,
                        p.grad,
                        st,
                        lr=lr,
                        betas=(0.9, 0.95),
                        eps=1e-8,
                        weight_decay=0.1,
                        cautious=cautious,
                    )
                opt.step()

            for p_vec, p_ref in zip((p_emb_vec, p_norm_vec, p_scalar_vec), (p_emb_ref, p_norm_ref, p_scalar_ref)):
                torch.testing.assert_close(p_vec.float(), p_ref.float(), atol=1e-5, rtol=1e-5)

