"""CPU tests for built-in TrainLMTrainer console step logging."""

from __future__ import annotations

from types import SimpleNamespace

import torch
from torch import nn
from torch.utils.data import Dataset

from trainlm.api import TrainLMTrainer, TrainLMTrainingArguments


class _TinyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(16, 8)
        self.proj = nn.Linear(8, 16)

    def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None):
        logits = self.proj(self.embed(input_ids))
        loss = torch.nn.functional.cross_entropy(
            logits.view(-1, logits.size(-1)), labels.view(-1)
        )
        return SimpleNamespace(loss=loss, logits=logits)


class _TinyDataset(Dataset):
    def __len__(self) -> int:
        return 8

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        ids = torch.tensor([1, 2, 3, 4], dtype=torch.long)
        return {"input_ids": ids, "labels": ids.clone()}


def test_trainer_prints_step_logs_by_default_and_respects_quiet(tmp_path, capsys) -> None:
    trainer = TrainLMTrainer(
        model=_TinyModel(),
        train_dataset=_TinyDataset(),
        args=TrainLMTrainingArguments(
            output_dir=str(tmp_path / "normal"),
            max_steps=4,
            logging_steps=2,
            sequence_length=4,
            per_device_train_batch_size=2,
            accelerator="cpu",
            logging_verbosity="normal",
        ),
    )
    from trainlm.api import format_console_step_metrics

    trainer.train()
    out = capsys.readouterr().out
    assert "step 2/4 | " in out
    assert "step 4/4 | " in out
    assert " | tok=" in out
    assert " | loss=" in out
    assert " | ppl=" in out
    assert " | lr=" in out
    assert "tok/s" in out
    assert " | wait=" in out

    quiet_trainer = TrainLMTrainer(
        model=_TinyModel(),
        train_dataset=_TinyDataset(),
        args=TrainLMTrainingArguments(
            output_dir=str(tmp_path / "quiet"),
            max_steps=4,
            logging_steps=2,
            sequence_length=4,
            per_device_train_batch_size=2,
            accelerator="cpu",
            logging_verbosity="quiet",
        ),
    )
    quiet_trainer.train()
    quiet_out = capsys.readouterr().out
    assert quiet_out == ""

    exact_line = format_console_step_metrics(
        step=160,
        total_tokens=250_000_000,
        metrics={
            "tokens_seen": 15_700_000.0,
            "loss": 6.2902,
            "grad_norm": 0.84,
            "learning_rate": 3.0e-4,
            "train_tokens_per_second": 94_000.0,
            "non_embedding_mfu": 0.444,
            "dataloader_wait_fraction": 0.0,
        },
        vram_gb=(14.2, 32.0),
    )
    assert exact_line == (
        "step 160 | tok=15.7M/250M (6.3%) | loss=6.2902 | ppl=539.3 | gnorm=0.84 | "
        "lr=3.00e-4 | 94.0k tok/s | mfu=44.4% | vram=14.2/32.0G | wait=0.0% | eta=42m"
    )
