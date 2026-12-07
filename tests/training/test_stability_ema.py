"""Tests for zero-host-sync Tail EMA weight averaging and checkpoint parity."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn

from trainlm import TrainLMTrainer, TrainLMTrainingArguments
from trainlm.training import ExponentialMovingAverage


class _TinyEMAModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.emb = nn.Embedding(16, 8)
        self.lin = nn.Linear(8, 16, bias=False)
        self.lin.weight = self.emb.weight

    def forward(self, input_ids: torch.Tensor):
        return type("Out", (), {"logits": self.lin(self.emb(input_ids))})()


def test_tail_ema_start_step_average_and_zero_item_sync(monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(3)
    model = _TinyEMAModel()
    ema = ExponentialMovingAverage(model, decay=0.9, start_step=3, update_every_steps=1)

    orig_item = torch.Tensor.item

    def _forbid_item(self):  # pragma: no cover - assertion helper
        raise AssertionError("EMA update must not call .item() host syncs.")

    monkeypatch.setattr(torch.Tensor, "item", _forbid_item)
    try:
        # Before start_step=3, EMA stays uninitialized.
        assert ema.update(model, step=1) is False
        assert ema.update(model, step=2) is False
        assert not ema.is_initialized

        with torch.no_grad():
            model.emb.weight.fill_(2.0)
        # First active step initializes directly from current weights.
        assert ema.update(model, step=3) is True
        assert ema.num_updates == 1
        torch.testing.assert_close(
            ema.shadow_parameters["emb.weight"], torch.full_like(model.emb.weight, 2.0)
        )

        # Next update blends: 0.9 * 2.0 + 0.1 * 4.0 = 2.2
        with torch.no_grad():
            model.emb.weight.fill_(4.0)
        assert ema.update(model, step=4) is True
        assert ema.num_updates == 2
        torch.testing.assert_close(
            ema.shadow_parameters["emb.weight"], torch.full_like(model.emb.weight, 2.2)
        )
    finally:
        monkeypatch.setattr(torch.Tensor, "item", orig_item)

    with ema.average_parameters(model):
        torch.testing.assert_close(model.emb.weight, torch.full_like(model.emb.weight, 2.2))
    # Original weights restored on exit.
    torch.testing.assert_close(model.emb.weight, torch.full_like(model.emb.weight, 4.0))


def test_tail_ema_trainer_checkpoint_and_async_resume_parity(tmp_path: Path) -> None:
    torch.manual_seed(21)
    base_model = _TinyEMAModel()
    seq = torch.tensor([1, 2, 3, 4, 5, 6, 7, 8], dtype=torch.long)
    dataset = [{"input_ids": seq.clone(), "labels": seq.clone()} for _ in range(4)]

    full_dir = tmp_path / "full"
    trainer_full = TrainLMTrainer(
        model=deepcopy(base_model),
        train_dataset=dataset,
        args=TrainLMTrainingArguments(
            output_dir=str(full_dir),
            accelerator="cpu",
            per_device_train_batch_size=2,
            sequence_length=8,
            max_steps=5,
            learning_rate=1e-2,
            lr_scheduler_type="wso",
            ema_decay=0.9,
            ema_start_step=2,
            save_strategy="steps",
            save_steps=3,
            async_checkpoint=True,
            seed=21,
        ),
    )
    trainer_full.train()
    assert trainer_full.ema is not None
    assert trainer_full.ema.num_updates == 4  # steps 2, 3, 4, 5

    resumed_trainer = TrainLMTrainer(
        model=deepcopy(base_model),
        train_dataset=dataset,
        args=TrainLMTrainingArguments(
            output_dir=str(full_dir),
            accelerator="cpu",
            per_device_train_batch_size=2,
            sequence_length=8,
            max_steps=5,
            learning_rate=1e-2,
            lr_scheduler_type="wso",
            ema_decay=0.9,
            ema_start_step=2,
            save_strategy="no",
            seed=21,
        ),
    )
    resumed_trainer.train(resume_from_checkpoint=full_dir / "checkpoint-3")
    assert resumed_trainer.ema is not None
    assert resumed_trainer.ema.num_updates == trainer_full.ema.num_updates
    for key, val in trainer_full.ema.shadow_parameters.items():
        torch.testing.assert_close(resumed_trainer.ema.shadow_parameters[key], val)
