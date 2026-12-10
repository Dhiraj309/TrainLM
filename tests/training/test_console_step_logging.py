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


def test_metrics_jsonl_written_and_stop_at_tokens_preserves_lr_horizon(tmp_path) -> None:
    import json

    out_dir = tmp_path / "milestone_run"
    trainer = TrainLMTrainer(
        model=_TinyModel(),
        train_dataset=_TinyDataset(),
        args=TrainLMTrainingArguments(
            output_dir=str(out_dir),
            max_steps=None,
            max_tokens=48,
            stop_at_tokens=12,
            write_console_metrics_jsonl=True,
            logging_steps=1,
            save_steps=100,
            sequence_length=4,
            per_device_train_batch_size=2,
            lr_scheduler_type="cosine",
            learning_rate=1e-3,
            accelerator="cpu",
            logging_verbosity="normal",
        ),
    )
    # LR scheduler horizon stays at max_tokens=48, even though stop_at_tokens=12 stops at step 2 (6 supervised tok/step).
    assert trainer.args.max_tokens == 48
    state = trainer.train()
    assert state.step == 2
    assert state.tokens_seen == 12
    assert (out_dir / "checkpoint-2").is_dir()

    metrics_path = out_dir / "metrics.jsonl"
    assert metrics_path.is_file()
    rows = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [row["step"] for row in rows] == [1, 2]
    required_keys = {
        "timestamp",
        "step",
        "tokens",
        "max_tokens",
        "loss",
        "ppl",
        "gnorm",
        "lr",
        "tok_per_sec",
        "mfu",
        "vram_used_gb",
        "wait_pct",
        "eta_seconds",
    }
    assert required_keys.issubset(rows[0].keys())
    assert rows[0]["max_tokens"] == 48
    assert rows[1]["tokens"] == 12

    # Resume to next milestone (stop_at_tokens=24) and verify metrics.jsonl appends continuously.
    resumed = TrainLMTrainer(
        model=_TinyModel(),
        train_dataset=_TinyDataset(),
        args=TrainLMTrainingArguments(
            output_dir=str(out_dir),
            max_steps=None,
            max_tokens=48,
            stop_at_tokens=24,
            write_console_metrics_jsonl=True,
            logging_steps=1,
            save_steps=100,
            sequence_length=4,
            per_device_train_batch_size=2,
            lr_scheduler_type="cosine",
            learning_rate=1e-3,
            accelerator="cpu",
            logging_verbosity="normal",
        ),
    )
    state2 = resumed.train(resume_from_checkpoint="latest")
    assert state2.step == 4
    assert state2.tokens_seen == 24
    rows2 = [json.loads(line) for line in metrics_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert [row["step"] for row in rows2] == [1, 2, 3, 4]
