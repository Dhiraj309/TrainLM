"""Token-based WSD schedule tests."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch.optim import SGD

from trainlm.config import SchedulerConfig
from trainlm.training import SchedulerFactory, TokenWSD, create_scheduler
from trainlm.training import Trainer


def _scheduler(**kwargs):
    parameter = torch.nn.Parameter(torch.ones(()))
    optimizer = SGD([parameter], lr=0.1)
    return optimizer, TokenWSD(optimizer, **kwargs)


def test_wsd_warmup_stable_decay_uses_cumulative_tokens():
    optimizer, scheduler = _scheduler(
        horizon_tokens=100,
        warmup_fraction=0.1,
        stable_fraction=0.5,
        min_lr_ratio=0.2,
    )

    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.0)
    scheduler.step_tokens(5)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.05)
    scheduler.step_tokens(10)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1)
    scheduler.step_tokens(60)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1)
    scheduler.step_tokens(80)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.06)
    scheduler.step_tokens(100)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.02)
    scheduler.step_tokens(200)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.02)


def test_wsd_requires_monotonic_token_progress_and_restores_state():
    optimizer, scheduler = _scheduler(horizon_tokens=100)
    scheduler.step_tokens(25)
    state = scheduler.state_dict()
    with pytest.raises(ValueError, match="monotonic"):
        scheduler.step_tokens(24)

    restored_optimizer, restored = _scheduler(horizon_tokens=100)
    restored.load_state_dict(state)
    assert restored.last_tokens == 25
    assert restored_optimizer.param_groups[0]["lr"] == pytest.approx(
        optimizer.param_groups[0]["lr"]
    )


def test_trainer_advances_wsd_by_global_dp_tokens():
    optimizer, scheduler = _scheduler(
        horizon_tokens=1000, warmup_fraction=0.8, stable_fraction=0.2,
    )
    trainer = SimpleNamespace(
        scheduler=scheduler, state=SimpleNamespace(tokens_seen=50),
        runtime=SimpleNamespace(world_size=8),
    )
    Trainer._advance_scheduler(trainer, total_tokens=50)
    assert scheduler.last_tokens == 400
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.05)


def test_scheduler_factory_builds_wsd_and_rejects_missing_horizon():
    parameter = torch.nn.Parameter(torch.ones(()))
    optimizer = SGD([parameter], lr=0.1)
    scheduler = SchedulerFactory.create(
        optimizer,
        SchedulerConfig(
            name="wsd",
            horizon_tokens=1_000,
            warmup_fraction=0.01,
            stable_fraction=0.95,
            min_lr_ratio=0.05,
        ),
    )
    assert isinstance(scheduler, TokenWSD)
    assert scheduler.horizon_tokens == 1_000

    with pytest.raises(ValueError, match="horizon_tokens"):
        SchedulerConfig(name="wsd")

    assert isinstance(
        create_scheduler(optimizer, SchedulerConfig(name="constant")),
        torch.optim.lr_scheduler.LRScheduler,
    )


@pytest.mark.parametrize(
    ("tokens", "expected_multiplier"),
    (
        (0, 0.0),
        (1, 0.1),
        (9, 0.9),
        (10, 1.0),
        (59, 1.0),
        (60, 1.0),
        (61, 0.98),
        (80, 0.6),
        (99, 0.22),
        (100, 0.2),
        (101, 0.2),
    ),
)
def test_wsd_boundaries_and_resume_are_exact(tokens, expected_multiplier):
    optimizer, scheduler = _scheduler(
        horizon_tokens=100,
        warmup_fraction=0.1,
        stable_fraction=0.5,
        min_lr_ratio=0.2,
    )
    scheduler.step_tokens(tokens)
    saved_optimizer = optimizer.state_dict()
    saved_scheduler = scheduler.state_dict()

    resumed_optimizer, resumed = _scheduler(
        horizon_tokens=100,
        warmup_fraction=0.1,
        stable_fraction=0.5,
        min_lr_ratio=0.2,
    )
    resumed_optimizer.load_state_dict(saved_optimizer)
    resumed.load_state_dict(saved_scheduler)

    expected_lr = 0.1 * expected_multiplier
    assert optimizer.param_groups[0]["lr"] == pytest.approx(expected_lr)
    assert resumed_optimizer.param_groups[0]["lr"] == pytest.approx(expected_lr)
    assert resumed.last_tokens == tokens
    assert resumed.state_dict() == saved_scheduler


def test_wsd_resume_produces_identical_future_schedule():
    optimizer, uninterrupted = _scheduler(
        horizon_tokens=1_000,
        warmup_fraction=0.05,
        stable_fraction=0.8,
        min_lr_ratio=0.1,
    )
    for tokens in (17, 50, 411):
        uninterrupted.step_tokens(tokens)

    resumed_optimizer, resumed = _scheduler(
        horizon_tokens=1_000,
        warmup_fraction=0.05,
        stable_fraction=0.8,
        min_lr_ratio=0.1,
    )
    resumed_optimizer.load_state_dict(optimizer.state_dict())
    resumed.load_state_dict(uninterrupted.state_dict())

    for tokens in (849, 850, 925, 1_000, 1_250):
        uninterrupted.step_tokens(tokens)
        resumed.step_tokens(tokens)
        assert resumed.get_last_lr() == pytest.approx(uninterrupted.get_last_lr())
        assert resumed.state_dict() == uninterrupted.state_dict()


def test_trainlm_trainer_builds_wsd_scheduler_with_derived_horizon_tokens(tmp_path):
    from transformers import GPT2Config, GPT2LMHeadModel
    from trainlm import TrainLMTrainer, TrainLMTrainingArguments

    model = GPT2LMHeadModel(
        GPT2Config(vocab_size=32, n_positions=16, n_embd=8, n_layer=1, n_head=2)
    )
    dataset = [{"input_ids": torch.arange(8, dtype=torch.long)} for _ in range(4)]

    trainer = TrainLMTrainer(
        model=model,
        train_dataset=dataset,
        args=TrainLMTrainingArguments(
            output_dir=str(tmp_path),
            accelerator="cpu",
            per_device_train_batch_size=2,
            sequence_length=8,
            max_steps=5,
            warmup_steps=1,
            lr_scheduler_type="wsd",
            report_to="none",
            save_strategy="no",
        ),
    )

    assert isinstance(trainer.scheduler, TokenWSD)
    assert trainer.scheduler.horizon_tokens == 5 * 2 * 8
    assert trainer.scheduler.warmup_tokens == int((5 * 2 * 8) * (1 / 5))


def test_wso_warmup_and_indefinite_plateau():
    from trainlm.training import TokenWSO

    param = torch.nn.Parameter(torch.ones(()))
    optimizer = SGD([param], lr=0.1)
    scheduler = SchedulerFactory.create(
        optimizer,
        SchedulerConfig(
            name="wso",
            warmup_steps=4,
            horizon_tokens=100,
            warmup_fraction=0.1,
        ),
    )
    assert isinstance(scheduler, TokenWSO)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.0)
    scheduler.step_tokens(5)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.05)
    scheduler.step_tokens(10)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1)
    # Plateau remains flat indefinitely past horizon_tokens.
    scheduler.step_tokens(500)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1)

    # Pure step-based WSO mode without horizon_tokens.
    param_step = torch.nn.Parameter(torch.ones(()))
    opt_step = SGD([param_step], lr=0.2)
    sched_step = SchedulerFactory.create(
        opt_step,
        SchedulerConfig(name="wso", warmup_steps=2),
    )
    assert opt_step.param_groups[0]["lr"] == pytest.approx(0.0)
    sched_step.step()
    assert opt_step.param_groups[0]["lr"] == pytest.approx(0.1)
    sched_step.step()
    assert opt_step.param_groups[0]["lr"] == pytest.approx(0.2)
    for _ in range(10):
        sched_step.step()
    assert opt_step.param_groups[0]["lr"] == pytest.approx(0.2)


@pytest.mark.parametrize("decay_style", ["linear", "cosine", "1-sqrt"])
def test_wsd_decay_styles_and_decay_ratio(decay_style: str):
    import math

    param = torch.nn.Parameter(torch.ones(()))
    optimizer = SGD([param], lr=0.1)
    scheduler = SchedulerFactory.create(
        optimizer,
        SchedulerConfig(
            name="wsd",
            horizon_tokens=100,
            warmup_fraction=0.1,
            decay_ratio=0.4,
            min_lr_ratio=0.2,
            decay_style=decay_style,
        ),
    )
    assert isinstance(scheduler, TokenWSD)
    assert scheduler.warmup_tokens == 10
    assert scheduler.stable_end_tokens == 60

    scheduler.step_tokens(10)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1)
    scheduler.step_tokens(60)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1)

    # Midpoint of decay (progress = 0.5 at tokens = 80).
    scheduler.step_tokens(80)
    if decay_style == "linear":
        expected_mid = 0.2 + (1.0 - 0.5) * 0.8
    elif decay_style == "cosine":
        expected_mid = 0.2 + 0.5 * (1.0 + math.cos(math.pi * 0.5)) * 0.8
    else:
        expected_mid = 0.2 + (1.0 - math.sqrt(0.5)) * 0.8
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.1 * expected_mid)

    # End of horizon hits exact min_lr_ratio * base_lr.
    scheduler.step_tokens(100)
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.02)


def test_step_wsd_and_wso_to_wsd_checkpoint_transition(tmp_path):
    from trainlm import TrainLMTrainer, TrainLMTrainingArguments
    from trainlm.training import StepWSD, TokenWSO

    # Direct scheduler-level WSO -> WSD transition.
    p1 = torch.nn.Parameter(torch.ones(()))
    opt1 = SGD([p1], lr=0.1)
    wso = TokenWSO(opt1, warmup_tokens=20)
    wso.step_tokens(50)
    assert opt1.param_groups[0]["lr"] == pytest.approx(0.1)
    wso_state = wso.state_dict()

    p2 = torch.nn.Parameter(torch.ones(()))
    opt2 = SGD([p2], lr=0.1)
    wsd = TokenWSD(opt2, horizon_tokens=100, min_lr_ratio=0.1, decay_style="cosine")
    wsd.load_wso_state_dict(wso_state, decay_tokens=50)
    assert wsd.last_tokens == 50
    assert wsd.stable_end_tokens == 50
    assert wsd.horizon_tokens == 100
    assert opt2.param_groups[0]["lr"] == pytest.approx(0.1)
    wsd.step_tokens(100)
    assert opt2.param_groups[0]["lr"] == pytest.approx(0.01)

    # StepWSD sanity.
    ps = torch.nn.Parameter(torch.ones(()))
    opts = SGD([ps], lr=0.2)
    step_wsd = SchedulerFactory.create(
        opts,
        SchedulerConfig(
            name="wsd",
            horizon_steps=10,
            warmup_steps=2,
            decay_steps=4,
            min_lr_ratio=0.1,
            decay_style="1-sqrt",
        ),
    )
    assert isinstance(step_wsd, StepWSD)
    for _ in range(6):
        step_wsd.step()
    assert opts.param_groups[0]["lr"] == pytest.approx(0.2)
    for _ in range(4):
        step_wsd.step()
    assert opts.param_groups[0]["lr"] == pytest.approx(0.02)

    # End-to-end TrainLMTrainer checkpoint transition from WSO -> WSD decay.
    from transformers import GPT2Config, GPT2LMHeadModel

    model = GPT2LMHeadModel(
        GPT2Config(vocab_size=32, n_positions=16, n_embd=8, n_layer=1, n_head=2)
    )
    dataset = [{"input_ids": torch.arange(8, dtype=torch.long)} for _ in range(4)]

    trainer_wso = TrainLMTrainer(
        model=model,
        train_dataset=dataset,
        args=TrainLMTrainingArguments(
            output_dir=str(tmp_path),
            accelerator="cpu",
            per_device_train_batch_size=2,
            sequence_length=8,
            max_steps=3,
            warmup_steps=1,
            learning_rate=1e-3,
            lr_scheduler_type="wso",
            save_strategy="steps",
            save_steps=3,
            report_to="none",
        ),
    )
    trainer_wso.train()
    ckpt_dir = tmp_path / "checkpoint-3"
    assert (ckpt_dir / "trainer_state.pt").is_file()

    trainer_wsd = TrainLMTrainer(
        model=GPT2LMHeadModel(
            GPT2Config(vocab_size=32, n_positions=16, n_embd=8, n_layer=1, n_head=2)
        ),
        train_dataset=dataset,
        args=TrainLMTrainingArguments(
            output_dir=str(tmp_path),
            accelerator="cpu",
            per_device_train_batch_size=2,
            sequence_length=8,
            max_steps=6,
            warmup_steps=1,
            learning_rate=1e-3,
            lr_scheduler_type="wsd",
            wsd_decay_steps=3,
            wsd_decay_style="cosine",
            min_lr_ratio=0.1,
            save_strategy="no",
            report_to="none",
        ),
    )
    state_wsd = trainer_wsd.train(resume_from_checkpoint=ckpt_dir)
    assert state_wsd.step == 6
    assert state_wsd.learning_rate == pytest.approx(1e-4)
