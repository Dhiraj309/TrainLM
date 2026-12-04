"""HF-like facade lifecycle, cadence, metrics, and local resume."""
import json

from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch.utils.data import (
    DataLoader,
    Dataset,
    IterableDataset,
    RandomSampler,
    SequentialSampler,
)

from trainlm import TrainLMTrainer, TrainLMTrainingArguments
from trainlm.api import _BestModelSelectionCallback, _latest_training_checkpoint
from trainlm.training import (
    TokenWSD,
    TrainerCallback,
    TrainerControl,
    TrainerPhase,
    TrainerState,
)


class TinyModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = torch.nn.Embedding(8, 4)
        self.projection = torch.nn.Linear(4, 8)

    def forward(self, input_ids, labels=None, **kwargs):
        del labels, kwargs
        logits = self.projection(self.embedding(input_ids))
        return SimpleNamespace(logits=logits)


class MetricsRecorder(TrainerCallback):
    def __init__(self):
        self.metrics = []

    def on_metrics(self, state, control, metrics):
        del state, control
        self.metrics.append(dict(metrics))


def _dataset():
    return [
        {
            "input_ids": torch.tensor([0, 1, 2, 3]),
            "labels": torch.tensor([0, 1, 2, 3]),
        }
        for _ in range(4)
    ]


class StatefulListDataset(Dataset):
    """Small custom dataset exercising the optional checkpoint preflight hook."""

    def __init__(self):
        self.position = 0
        self.validation_calls = []
        self.load_calls = 0

    def __len__(self):
        return 4

    def __getitem__(self, index):
        del index
        return {
            "input_ids": torch.tensor([0, 1, 2, 3]),
            "labels": torch.tensor([0, 1, 2, 3]),
        }

    def state_dict(self):
        return {"schema_version": 1, "position": self.position}

    def validate_state_dict(self, state):
        self.validation_calls.append(deepcopy(state))
        if state.get("schema_version") != 1:
            raise ValueError("Unsupported custom dataset state schema.")

    def load_state_dict(self, state):
        self.validate_state_dict(state)
        self.position = state["position"]
        self.load_calls += 1


def test_facade_runs_eval_save_and_forwards_metrics(tmp_path):
    recorder = MetricsRecorder()
    trainer = TrainLMTrainer(
        model=TinyModel(),
        train_dataset=_dataset(),
        eval_dataset=_dataset(),
        callbacks=[recorder],
        args=TrainLMTrainingArguments(
            output_dir=tmp_path,
            max_steps=1,
            sequence_length=4,
            accelerator="cpu",
            logging_steps=1,
            eval_steps=1,
            save_steps=1,
        ),
    )
    assert trainer.latest_checkpoint is None

    state = trainer.train()

    assert state.step == 1
    assert any("loss" in metrics for metrics in recorder.metrics)
    assert any("eval_loss" in metrics for metrics in recorder.metrics)
    assert (tmp_path / "checkpoint-1" / "trainer_state.pt").is_file()
    assert trainer.latest_checkpoint == tmp_path / "checkpoint-1"


def test_epoch_budget_counts_batches_and_flushes_partial_accumulation(tmp_path):
    trainer = TrainLMTrainer(
        model=TinyModel(),
        train_dataset=_dataset(),
        args=TrainLMTrainingArguments(
            output_dir=tmp_path,
            max_steps=None,
            num_train_epochs=2,
            sequence_length=4,
            per_device_train_batch_size=1,
            gradient_accumulation_steps=3,
            accelerator="cpu",
            lr_scheduler_type="constant",
        ),
    )

    assert trainer.training_budget == {
        "num_train_epochs": 2,
        "train_batches_per_epoch": 4,
        "max_train_batches": 8,
        "effective_max_steps": 4,
    }

    state = trainer.train()

    assert state.micro_step == 8
    assert state.epoch == 2
    assert state.step == 4


def test_epoch_budget_rejects_conflicting_steps_and_streaming_data(tmp_path):
    with pytest.raises(ValueError, match="Set max_steps=None"):
        TrainLMTrainingArguments(num_train_epochs=2)

    with pytest.raises(ValueError, match="finite map-style dataset"):
        TrainLMTrainer(
            model=TinyModel(),
            train_dataset=(example for example in _dataset()),
            args=TrainLMTrainingArguments(
                output_dir=tmp_path,
                max_steps=None,
                num_train_epochs=1,
                accelerator="cpu",
            ),
        )


def test_epoch_schedules_flush_updates_then_evaluate_and_save(tmp_path):
    recorder = MetricsRecorder()
    trainer = TrainLMTrainer(
        model=TinyModel(),
        train_dataset=_dataset(),
        eval_dataset=_dataset(),
        callbacks=[recorder],
        args=TrainLMTrainingArguments(
            output_dir=tmp_path,
            max_steps=4,
            sequence_length=4,
            gradient_accumulation_steps=3,
            accelerator="cpu",
            lr_scheduler_type="constant",
            eval_strategy="epoch",
            save_strategy="epoch",
        ),
    )

    state = trainer.train()

    assert state.step == 4
    assert state.micro_step == 8
    assert state.epoch == 2
    assert sum("eval_loss" in metrics for metrics in recorder.metrics) == 2
    assert (tmp_path / "checkpoint-2" / "trainer_state.pt").is_file()
    assert (tmp_path / "checkpoint-4" / "trainer_state.pt").is_file()


def test_epoch_schedules_require_a_finite_map_dataset_and_matching_settings(
    tmp_path,
):
    with pytest.raises(ValueError, match="save_steps is required"):
        TrainLMTrainingArguments(save_strategy="steps")
    with pytest.raises(ValueError, match="eval_steps must be omitted"):
        TrainLMTrainingArguments(eval_strategy="epoch", eval_steps=2)
    with pytest.raises(ValueError, match="requires eval_dataset"):
        TrainLMTrainer(
            model=TinyModel(),
            train_dataset=_dataset(),
            args=TrainLMTrainingArguments(
                output_dir=tmp_path,
                max_steps=1,
                accelerator="cpu",
                eval_strategy="epoch",
            ),
        )
    with pytest.raises(ValueError, match="finite map-style"):
        TrainLMTrainer(
            model=TinyModel(),
            train_dataset=(example for example in _dataset()),
            args=TrainLMTrainingArguments(
                output_dir=tmp_path,
                max_steps=1,
                accelerator="cpu",
                save_strategy="epoch",
            ),
        )


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"load_best_model_at_end": True}, "requires an active eval_strategy"),
        (
            {
                "load_best_model_at_end": True,
                "eval_strategy": "steps",
                "eval_steps": 2,
                "save_strategy": "steps",
                "save_steps": 3,
            },
            "save_steps must be a multiple of eval_steps",
        ),
        (
            {
                "metric_for_best_model": "eval_loss",
            },
            "require load_best_model_at_end=True",
        ),
    ],
)
def test_best_model_selection_requires_compatible_arguments(overrides, message):
    with pytest.raises(ValueError, match=message):
        TrainLMTrainingArguments(**overrides)


def test_load_best_model_saves_and_restores_best_evaluation_checkpoint(tmp_path):
    torch.manual_seed(211)
    model = TinyModel()

    class MakeLaterEvaluationsWorse(TrainerCallback):
        def on_step_end(self, state, control):
            del control
            if state.step == 2:
                with torch.no_grad():
                    model.projection.bias[7] += 100

    trainer = TrainLMTrainer(
        model=model,
        train_dataset=_dataset(),
        eval_dataset=_dataset(),
        callbacks=[MakeLaterEvaluationsWorse()],
        args=TrainLMTrainingArguments(
            output_dir=tmp_path,
            max_steps=3,
            sequence_length=4,
            accelerator="cpu",
            lr_scheduler_type="constant",
            eval_strategy="steps",
            eval_steps=1,
            save_strategy="steps",
            save_steps=2,
            save_total_limit=1,
            load_best_model_at_end=True,
            metric_for_best_model="loss",
            greater_is_better=False,
        ),
    )

    state = trainer.train()

    selection = trainer.best_model_selection
    assert state.step == 3
    assert selection is not None
    assert selection["metric_name"] == "eval_loss"
    assert selection["step"] == 1
    assert selection["checkpoint"] == str(tmp_path / "checkpoint-1")
    assert (tmp_path / "checkpoint-1" / "trainer_state.pt").is_file()
    assert (tmp_path / "checkpoint-3" / "trainer_state.pt").is_file()
    assert {
        path.name for path in tmp_path.iterdir() if path.name.startswith("checkpoint-")
    } == {"checkpoint-1", "checkpoint-3"}

    best_payload = torch.load(
        tmp_path / "checkpoint-1" / "trainer_state.pt",
        map_location="cpu",
        weights_only=False,
    )
    for name, value in trainer.model.state_dict().items():
        torch.testing.assert_close(value, best_payload["model"][name], rtol=0, atol=0)


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        (
            {
                "load_best_model_at_end": True,
                "eval_strategy": "steps",
                "eval_steps": 1,
                "save_strategy": "steps",
                "save_steps": 1,
                "early_stopping_patience": 0,
            },
            "early_stopping_patience must be a positive integer",
        ),
        (
            {
                "early_stopping_patience": 1,
            },
            "requires load_best_model_at_end=True",
        ),
        (
            {
                "early_stopping_threshold": 0.1,
            },
            "requires early_stopping_patience",
        ),
        (
            {
                "load_best_model_at_end": True,
                "eval_strategy": "steps",
                "eval_steps": 1,
                "save_strategy": "steps",
                "save_steps": 1,
                "early_stopping_patience": 1,
                "early_stopping_threshold": -0.1,
            },
            "early_stopping_threshold must be a finite, non-negative number",
        ),
    ],
)
def test_early_stopping_validates_settings(overrides, message):
    with pytest.raises(ValueError, match=message):
        TrainLMTrainingArguments(**overrides)


def test_early_stopping_threshold_counts_only_significant_improvement():
    callback = _BestModelSelectionCallback(
        metric_name="eval_loss",
        greater_is_better=False,
        early_stopping_patience=2,
        early_stopping_threshold=0.5,
    )

    controls = []
    for step, loss in enumerate((5.0, 4.8, 4.6), start=1):
        state = TrainerState(step=step, phase=TrainerPhase.EVALUATING)
        control = TrainerControl()
        callback.on_metrics(state, control, {"eval_loss": loss})
        controls.append(control)

    assert callback.best_step == 3
    assert callback.early_stopping_best_metric == 5.0
    assert callback.early_stopping_wait == 2
    assert controls[-1].should_stop is True


def test_early_stopping_wait_state_resumes_and_stops_on_patience(tmp_path):
    torch.manual_seed(212)
    model = TinyModel()

    class MakeSecondEvaluationWorse(TrainerCallback):
        def on_step_end(self, state, control):
            del control
            if state.step == 2:
                with torch.no_grad():
                    model.projection.bias[7] += 100

    def make_trainer(*, max_steps, callbacks=None):
        return TrainLMTrainer(
            model=model if callbacks else TinyModel(),
            train_dataset=_dataset(),
            eval_dataset=_dataset(),
            callbacks=callbacks,
            args=TrainLMTrainingArguments(
                output_dir=tmp_path,
                max_steps=max_steps,
                sequence_length=4,
                accelerator="cpu",
                lr_scheduler_type="constant",
                eval_strategy="steps",
                eval_steps=1,
                save_strategy="steps",
                save_steps=2,
                save_total_limit=1,
                load_best_model_at_end=True,
                early_stopping_patience=2,
            ),
        )

    first = make_trainer(max_steps=2, callbacks=[MakeSecondEvaluationWorse()])
    first_state = first.train()

    assert first_state.step == 2
    assert first.best_model_selection["step"] == 1
    assert first.best_model_selection["early_stopping"] == {
        "patience": 2,
        "threshold": 0.0,
        "evaluations_without_improvement": 1,
    }
    assert (tmp_path / "checkpoint-2" / "trainer_state.pt").is_file()

    resumed = make_trainer(max_steps=5)
    resumed_state = resumed.train(resume_from_checkpoint="latest")

    assert resumed_state.step == 3
    assert resumed_state.should_stop is True
    assert resumed.best_model_selection["step"] == 1
    assert resumed.best_model_selection["early_stopping"][
        "evaluations_without_improvement"
    ] == 2


def test_epoch_schedule_resume_derives_epoch_from_batch_cursor(tmp_path):
    def make_trainer(output_dir, *, max_steps, callbacks=None, eval_strategy=None):
        return TrainLMTrainer(
            model=TinyModel(),
            train_dataset=_dataset(),
            eval_dataset=_dataset() if eval_strategy == "epoch" else None,
            callbacks=callbacks,
            args=TrainLMTrainingArguments(
                output_dir=output_dir,
                max_steps=max_steps,
                sequence_length=4,
                accelerator="cpu",
                lr_scheduler_type="constant",
                save_steps=1 if eval_strategy is None else None,
                save_strategy=("no" if eval_strategy == "epoch" else None),
                eval_strategy=eval_strategy,
            ),
        )

    checkpoint_source = make_trainer(tmp_path / "source", max_steps=4)
    checkpoint_source.train()
    checkpoint = checkpoint_source.latest_checkpoint
    assert checkpoint is not None
    checkpoint_state = checkpoint / "trainer_state.pt"
    payload = torch.load(checkpoint_state, map_location="cpu", weights_only=False)
    payload["trainer"]["epoch"] = 0  # Simulate a pre-epoch-counter checkpoint.
    torch.save(payload, checkpoint_state)

    recorder = MetricsRecorder()
    resumed = make_trainer(
        tmp_path / "resumed",
        max_steps=5,
        callbacks=[recorder],
        eval_strategy="epoch",
    )
    state = resumed.train(resume_from_checkpoint=checkpoint)

    assert state.micro_step == 5
    assert state.epoch == 1
    assert not any("eval_loss" in metrics for metrics in recorder.metrics)


def test_epoch_budget_resume_replays_map_dataset_cursor(tmp_path):
    class StopAfterFirstUpdate(TrainerCallback):
        def on_step_end(self, state, control):
            if state.step == 1:
                control.request_stop()

    def make_trainer(output_dir, *, callbacks=None):
        return TrainLMTrainer(
            model=TinyModel(),
            train_dataset=_dataset(),
            callbacks=callbacks,
            args=TrainLMTrainingArguments(
                output_dir=output_dir,
                max_steps=None,
                num_train_epochs=2,
                sequence_length=4,
                per_device_train_batch_size=1,
                gradient_accumulation_steps=3,
                accelerator="cpu",
                lr_scheduler_type="constant",
                save_steps=1,
                seed=29,
            ),
        )

    torch.manual_seed(31)
    reference = make_trainer(tmp_path / "reference")
    reference_state = reference.train()
    expected = deepcopy(reference.model.state_dict())

    torch.manual_seed(31)
    interrupted = make_trainer(
        tmp_path / "interrupted",
        callbacks=[StopAfterFirstUpdate()],
    )
    interrupted_state = interrupted.train()
    assert interrupted_state.step == 1
    assert interrupted_state.micro_step == 3
    checkpoint = interrupted.latest_checkpoint
    assert checkpoint is not None

    resumed = make_trainer(tmp_path / "resumed")
    resumed_state = resumed.train(resume_from_checkpoint=checkpoint)

    assert resumed_state.step == reference_state.step == 4
    assert resumed_state.micro_step == reference_state.micro_step == 8
    assert resumed_state.epoch == reference_state.epoch == 2
    for name, tensor in expected.items():
        torch.testing.assert_close(
            resumed.model.state_dict()[name], tensor, rtol=0, atol=0
        )


def test_facade_resumes_local_training_state(tmp_path):
    first = TrainLMTrainer(
        model=TinyModel(),
        train_dataset=_dataset(),
        args=TrainLMTrainingArguments(
            output_dir=tmp_path,
            max_steps=1,
            sequence_length=4,
            accelerator="cpu",
            save_steps=1,
        ),
    )
    first.train()
    # An interrupted write must not hide the last published checkpoint.
    (tmp_path / "checkpoint-99").mkdir()
    checkpoint = tmp_path / "checkpoint-1"
    checkpoint_state = checkpoint / "trainer_state.pt"
    payload = torch.load(checkpoint_state, map_location="cpu", weights_only=False)
    payload.pop("optimizer_type")
    payload.pop("scheduler_type")
    torch.save(payload, checkpoint_state)

    resumed = TrainLMTrainer(
        model=TinyModel(),
        train_dataset=_dataset(),
        args=TrainLMTrainingArguments(
            output_dir=tmp_path,
            max_steps=2,
            sequence_length=4,
            accelerator="cpu",
        ),
    )
    state = resumed.train(resume_from_checkpoint="latest")

    assert state.step == 2
    assert state.micro_step == 2


def test_latest_resume_requires_a_committed_checkpoint(tmp_path):
    trainer = TrainLMTrainer(
        model=TinyModel(),
        train_dataset=_dataset(),
        args=TrainLMTrainingArguments(
            output_dir=tmp_path,
            max_steps=1,
            sequence_length=4,
            accelerator="cpu",
        ),
    )
    assert trainer.latest_checkpoint is None
    (tmp_path / "checkpoint-2").mkdir()
    assert trainer.latest_checkpoint is None

    with pytest.raises(FileNotFoundError, match="No committed training checkpoints"):
        trainer.train(resume_from_checkpoint="latest")


def test_latest_checkpoint_recognizes_published_tpu_manifest(tmp_path):
    (tmp_path / "checkpoint-9").mkdir()
    (tmp_path / "checkpoint-9" / "manifest.json").write_text(
        '{"status":"committed"}\n', encoding="utf-8"
    )
    (tmp_path / "checkpoint-10").mkdir()
    (tmp_path / "checkpoint-100").mkdir()
    (tmp_path / "checkpoint-100" / "manifest.json.tmp").write_text(
        '{"status":"committed"}\n', encoding="utf-8"
    )

    assert _latest_training_checkpoint(tmp_path) == tmp_path / "checkpoint-9"
    trainer = TrainLMTrainer(
        model=TinyModel(),
        train_dataset=_dataset(),
        args=TrainLMTrainingArguments(
            output_dir=tmp_path,
            max_steps=1,
            sequence_length=4,
            accelerator="cpu",
        ),
    )
    assert trainer.latest_checkpoint == tmp_path / "checkpoint-9"


@pytest.mark.parametrize("limit", [None, 1, 2])
def test_checkpoint_retention_preserves_latest_resume_parity(tmp_path, limit):
    torch.manual_seed(97)
    model = TinyModel()

    def make_trainer(path, steps, keep):
        return TrainLMTrainer(
            model=deepcopy(model),
            train_dataset=_dataset(),
            args=TrainLMTrainingArguments(
                output_dir=path, max_steps=steps, sequence_length=4,
                accelerator="cpu", lr_scheduler_type="constant", save_steps=1,
                save_total_limit=keep,
            ),
        )

    root = tmp_path / "resumed"
    first = make_trainer(root, 3, limit)
    first.train()
    expected = range(1, 4) if limit is None else range(4 - limit, 4)
    assert {path.name for path in root.iterdir()} == {
        f"checkpoint-{step}" for step in expected
    }
    resumed = make_trainer(root, 5, 1)
    result = resumed.train(resume_from_checkpoint="latest")
    reference = make_trainer(tmp_path / "reference", 5, None)
    reference.train()

    assert result.step == 5
    assert {path.name for path in root.iterdir()} == {"checkpoint-5"}
    for name, tensor in reference.model.state_dict().items():
        torch.testing.assert_close(resumed.model.state_dict()[name], tensor, rtol=0, atol=0)


@pytest.mark.parametrize("failure", ["serialize", "publish"])
def test_checkpoint_retention_waits_for_successful_save(tmp_path, monkeypatch, failure):
    trainer = TrainLMTrainer(
        model=TinyModel(), train_dataset=_dataset(),
        args=TrainLMTrainingArguments(
            output_dir=tmp_path, max_steps=2, sequence_length=4,
            accelerator="cpu", save_steps=1,
        ),
    )
    trainer.train()
    limited = TrainLMTrainer(
        model=TinyModel(), train_dataset=_dataset(),
        args=TrainLMTrainingArguments(
            output_dir=tmp_path, max_steps=3, sequence_length=4,
            accelerator="cpu", save_total_limit=1,
        ),
    )
    if failure == "serialize":
        def fail_save(payload, path):
            Path(path).write_bytes(b"partial write")
            raise OSError("simulated serialization failure")
        monkeypatch.setattr(torch, "save", fail_save)
    else:
        original_replace = Path.replace

        def fail_publish(path, target):
            if Path(target).name == "trainer_state.pt":
                raise OSError("simulated publication failure")
            return original_replace(path, target)
        monkeypatch.setattr(Path, "replace", fail_publish)

    # A failed overwrite of an existing save must not trigger any cleanup.
    limited.engine.state.step = 2
    with pytest.raises(OSError, match="simulated"):
        limited._save_training_checkpoint(limited.engine, "checkpoint-2")
    assert _latest_training_checkpoint(tmp_path) == tmp_path / "checkpoint-2"
    assert (tmp_path / "checkpoint-1" / "trainer_state.pt").is_file()
    assert (tmp_path / "checkpoint-2" / "trainer_state.pt").is_file()


@pytest.mark.parametrize("link", ["directory", "temporary"])
def test_checkpoint_save_refuses_symlink_destinations(tmp_path, link):
    root = tmp_path / "run"
    root.mkdir()
    outside = tmp_path / "outside"
    outside.mkdir()
    protected = outside / "trainer_state.pt"
    protected.write_bytes(b"preserve user file")
    checkpoint = root / "checkpoint-1"
    if link == "directory":
        checkpoint.symlink_to(outside, target_is_directory=True)
    else:
        checkpoint.mkdir()
        (checkpoint / "trainer_state.pt.tmp").symlink_to(protected)
    trainer = TrainLMTrainer(
        model=TinyModel(), train_dataset=_dataset(),
        args=TrainLMTrainingArguments(
            output_dir=root, max_steps=1, sequence_length=4,
            accelerator="cpu", save_steps=1, save_total_limit=1,
        ),
    )
    with pytest.raises(ValueError, match="cannot be a symlink"):
        trainer.train()
    assert protected.read_bytes() == b"preserve user file"


def test_checkpoint_retention_allows_distributed_runtime_with_rank0_pruning(tmp_path):
    barriers: list[str | None] = []
    worker_runtime = SimpleNamespace(
        device=torch.device("cpu"),
        precision="fp32",
        world_size=2,
        rank=1,
        local_rank=1,
        is_distributed=True,
        is_primary_process=False,
        is_main_process=False,
        name="pytorch",
        initialize=lambda: None,
        finalize=lambda: None,
        on_train_begin=lambda: None,
        on_train_end=lambda: None,
        on_step_begin=lambda step: None,
        on_step_end=lambda step: None,
        prepare_model=lambda model: model,
        prepare_optimizer=lambda opt: opt,
        prepare_dataloader=lambda loader: loader,
        prepare_batch=lambda batch: batch,
        autocast=lambda: __import__("contextlib").nullcontext(),
        barrier=lambda name=None: barriers.append(name),
        before_checkpoint=lambda name: barriers.append(f"before:{name}"),
        after_checkpoint=lambda name, *, success: barriers.append(f"after:{name}:{success}"),
        reduce_sum=lambda t: t,
        clip_gradients=lambda params, max_norm: None,
        scale_gradients=lambda params, scale: None,
        needs_explicit_grad_all_reduce=lambda **kw: False,
        all_reduce_gradients=lambda grads: None,
        optimizer_step=lambda opt: opt.step(),
        zero_grad=lambda opt: opt.zero_grad(set_to_none=True),
        state_dict=lambda: {},
        load_state_dict=lambda state: None,
    )
    trainer = TrainLMTrainer(
        model=TinyModel(),
        train_dataset=_dataset(),
        runtime=worker_runtime,
        args=TrainLMTrainingArguments(
            output_dir=tmp_path,
            max_steps=2,
            sequence_length=4,
            accelerator="cpu",
            save_strategy="steps",
            save_steps=1,
            save_total_limit=1,
            async_checkpoint=False,
        ),
    )
    trainer.train()
    assert not any(p.name.startswith("checkpoint-") for p in tmp_path.iterdir())
    assert "before-checkpoint-save" in barriers
    assert "after-checkpoint-save" in barriers
    assert "after-flush-checkpoints" in barriers


def test_custom_dataset_preflight_rejects_state_before_trainer_mutation(tmp_path):
    source = TrainLMTrainer(
        model=TinyModel(),
        train_dataset=StatefulListDataset(),
        args=TrainLMTrainingArguments(
            output_dir=tmp_path / "source",
            max_steps=1,
            sequence_length=4,
            accelerator="cpu",
        ),
    )
    source.train()
    checkpoint = source.save_state(tmp_path / "checkpoint")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    payload["train_dataset_state"]["schema_version"] = 2
    torch.save(payload, checkpoint)

    resumed_dataset = StatefulListDataset()
    resumed = TrainLMTrainer(
        model=TinyModel(),
        train_dataset=resumed_dataset,
        args=TrainLMTrainingArguments(
            output_dir=tmp_path / "resume",
            max_steps=2,
            sequence_length=4,
            accelerator="cpu",
        ),
    )
    before_model = {
        key: value.detach().clone() for key, value in resumed.model.state_dict().items()
    }
    before_scheduler = deepcopy(resumed.scheduler.state_dict())
    before_trainer_state = deepcopy(resumed.engine.state)

    with pytest.raises(ValueError, match="Unsupported custom dataset state schema"):
        resumed._load_training_checkpoint(resumed.engine, checkpoint)

    assert resumed_dataset.validation_calls == [payload["train_dataset_state"]]
    assert resumed_dataset.load_calls == 0
    assert resumed_dataset.position == 0
    assert all(
        torch.equal(before_model[key], value)
        for key, value in resumed.model.state_dict().items()
    )
    assert resumed.engine.optimizer.state == {}
    assert resumed.scheduler.state_dict() == before_scheduler
    assert resumed.engine.state == before_trainer_state


@pytest.mark.parametrize(
    ("corruption", "message"),
    [
        ("optimizer_type", "optimizer type does not match"),
        ("scheduler_type", "scheduler type does not match"),
        ("optimizer_groups", "parameter-group count does not match"),
        ("optimizer_slot_shape", "optimizer slot 'exp_avg' shape"),
        (
            "optimizer_step_shape",
            "optimizer state 'step' must be a non-negative scalar",
        ),
        ("scheduler_lr_count", "scheduler field 'base_lrs' must contain one value"),
        (
            "scheduler_epoch_type",
            "scheduler field 'last_epoch' has an incompatible value",
        ),
        ("scheduler_missing_field", "scheduler state is missing required fields"),
        (
            "trainer_epoch_negative",
            "trainer field 'epoch' must be a non-negative integer",
        ),
        (
            "trainer_tokens_bool",
            "trainer field 'tokens_seen' must be a non-negative integer",
        ),
        (
            "trainer_samples_type",
            "trainer field 'samples_seen' must be a non-negative integer",
        ),
        (
            "trainer_batch_negative",
            "trainer field 'global_batch_size' must be a non-negative integer",
        ),
        (
            "trainer_learning_rate_nan",
            "trainer field 'learning_rate' must be a finite non-negative scalar",
        ),
        ("trainer_loss_infinite", "trainer field 'loss' must be a finite scalar"),
        (
            "trainer_grad_norm_negative",
            "trainer field 'grad_norm' must be a finite non-negative scalar",
        ),
        ("trainer_phase", "trainer field 'phase' is not persisted"),
        ("trainer_is_training", "trainer field 'is_training' is not persisted"),
        ("trainer_should_stop", "trainer field 'should_stop' is not persisted"),
        ("trainer_failure", "trainer field 'failure' is not persisted"),
    ],
)
def test_resume_preflights_checkpoint_state_before_mutation(
    tmp_path, corruption, message
):
    first = TrainLMTrainer(
        model=TinyModel(),
        train_dataset=_dataset(),
        args=TrainLMTrainingArguments(
            output_dir=tmp_path / "source",
            max_steps=1,
            sequence_length=4,
            accelerator="cpu",
        ),
    )
    first.train()
    checkpoint = first.save_state(tmp_path / "checkpoint")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if corruption == "optimizer_type":
        payload["optimizer_type"] = "torch.optim.SGD"
    elif corruption == "scheduler_type":
        payload["scheduler_type"] = "torch.optim.lr_scheduler.StepLR"
    elif corruption == "optimizer_slot_shape":
        parameter_id = next(iter(payload["optimizer"]["state"]))
        payload["optimizer"]["state"][parameter_id]["exp_avg"] = torch.zeros(1)
    elif corruption == "optimizer_step_shape":
        parameter_id = next(iter(payload["optimizer"]["state"]))
        payload["optimizer"]["state"][parameter_id]["step"] = torch.ones(2)
    elif corruption == "scheduler_lr_count":
        payload["scheduler"]["base_lrs"] = []
    elif corruption == "scheduler_epoch_type":
        payload["scheduler"]["last_epoch"] = "zero"
    elif corruption == "scheduler_missing_field":
        payload["scheduler"].pop("_last_lr")
    elif corruption == "trainer_epoch_negative":
        payload["trainer"]["epoch"] = -1
    elif corruption == "trainer_tokens_bool":
        payload["trainer"]["tokens_seen"] = True
    elif corruption == "trainer_samples_type":
        payload["trainer"]["samples_seen"] = "three"
    elif corruption == "trainer_batch_negative":
        payload["trainer"]["global_batch_size"] = -1
    elif corruption == "trainer_learning_rate_nan":
        payload["trainer"]["learning_rate"] = float("nan")
    elif corruption == "trainer_loss_infinite":
        payload["trainer"]["loss"] = float("inf")
    elif corruption == "trainer_grad_norm_negative":
        payload["trainer"]["grad_norm"] = -0.5
    elif corruption == "trainer_phase":
        payload["trainer"]["phase"] = "failed"
    elif corruption == "trainer_is_training":
        payload["trainer"]["is_training"] = True
    elif corruption == "trainer_should_stop":
        payload["trainer"]["should_stop"] = True
    elif corruption == "trainer_failure":
        payload["trainer"]["failure"] = "stale failure"
    else:
        payload["optimizer"]["param_groups"] = []
    torch.save(payload, checkpoint)

    resumed = TrainLMTrainer(
        model=TinyModel(),
        train_dataset=_dataset(),
        args=TrainLMTrainingArguments(
            output_dir=tmp_path / "resume",
            max_steps=2,
            sequence_length=4,
            accelerator="cpu",
        ),
    )
    before_model = {
        key: value.detach().clone()
        for key, value in resumed.model.state_dict().items()
    }
    before_scheduler = deepcopy(resumed.scheduler.state_dict())
    before_trainer_state = deepcopy(resumed.engine.state)

    with pytest.raises(ValueError, match=message):
        resumed._load_training_checkpoint(resumed.engine, checkpoint)

    assert all(
        torch.equal(before_model[key], value)
        for key, value in resumed.model.state_dict().items()
    )
    assert resumed.engine.optimizer.state == {}
    assert resumed.scheduler.state_dict() == before_scheduler
    assert resumed.engine.state == before_trainer_state


def test_resume_rejects_random_sampler_without_saved_rng_before_mutation(tmp_path):
    source = TrainLMTrainer(
        model=TinyModel(),
        train_dataset=_dataset(),
        args=TrainLMTrainingArguments(
            output_dir=tmp_path / "source",
            max_steps=1,
            sequence_length=4,
            accelerator="cpu",
            seed=31,
        ),
    )
    assert isinstance(source.engine.train_dataloader.sampler, RandomSampler)
    assert source.train().step == 1
    checkpoint = source.save_state(tmp_path / "checkpoint")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert "loader_generator_initial_state" in payload
    payload.pop("loader_generator_initial_state")
    torch.save(payload, checkpoint)

    resumed = TrainLMTrainer(
        model=TinyModel(),
        train_dataset=_dataset(),
        args=TrainLMTrainingArguments(
            output_dir=tmp_path / "resume",
            max_steps=2,
            sequence_length=4,
            accelerator="cpu",
            seed=31,
        ),
    )
    assert isinstance(resumed.engine.train_dataloader.sampler, RandomSampler)
    before_model = {
        key: value.detach().clone()
        for key, value in resumed.model.state_dict().items()
    }
    before_optimizer = deepcopy(resumed.optimizer.state_dict())
    before_scheduler = deepcopy(resumed.scheduler.state_dict())
    before_trainer_state = deepcopy(resumed.engine.state)
    before_loader_rng = resumed._train_loader_generator.get_state().clone()

    with pytest.raises(
        ValueError,
        match="Exact resume requires a TrainLM-owned deterministic train loader",
    ):
        resumed._load_training_checkpoint(resumed.engine, checkpoint)

    assert all(
        torch.equal(before_model[key], value)
        for key, value in resumed.model.state_dict().items()
    )
    assert resumed.optimizer.state_dict() == before_optimizer
    assert resumed.scheduler.state_dict() == before_scheduler
    assert resumed.engine.state == before_trainer_state
    assert torch.equal(resumed._train_loader_generator.get_state(), before_loader_rng)


@pytest.mark.parametrize(
    (
        "max_steps",
        "checkpoint_step",
        "row_count",
        "batch_size",
        "gradient_accumulation_steps",
    ),
    [
        (2, 1, 4, 1, 1),
        (6, 4, 4, 1, 1),
        (2, 1, 6, 2, 2),
        (2, 1, 5, 2, 2),
    ],
    ids=[
        "within-epoch",
        "at-epoch-boundary",
        "batched-gradient-accumulation",
        "partial-tail-with-gradient-accumulation",
    ],
)
def test_resume_replays_sequential_loader_without_saved_rng(
    tmp_path,
    max_steps,
    checkpoint_step,
    row_count,
    batch_size,
    gradient_accumulation_steps,
):
    rows = [
        {
            "input_ids": torch.tensor(
                [(offset + position) % 8 for position in range(4)]
            ),
            "labels": torch.tensor(
                [(offset + position) % 8 for position in range(4)]
            ),
        }
        for offset in range(row_count)
    ]

    def make_loader():
        return DataLoader(
            rows,
            batch_size=batch_size,
            sampler=SequentialSampler(rows),
            drop_last=False,
        )

    assert len(make_loader()) == (row_count + batch_size - 1) // batch_size

    def make_trainer(output_dir, *, save_steps=None):
        return TrainLMTrainer(
            model=TinyModel(),
            train_dataset=make_loader(),
            args=TrainLMTrainingArguments(
                output_dir=output_dir,
                max_steps=max_steps,
                sequence_length=4,
                accelerator="cpu",
                seed=17,
                save_steps=save_steps,
                gradient_accumulation_steps=gradient_accumulation_steps,
            ),
        )

    torch.manual_seed(17)
    uninterrupted = make_trainer(tmp_path / "uninterrupted")
    uninterrupted.train()
    expected = deepcopy(uninterrupted.model.state_dict())

    torch.manual_seed(17)
    first = make_trainer(
        tmp_path / "source", save_steps=checkpoint_step
    )
    assert isinstance(first.engine.train_dataloader.sampler, SequentialSampler)
    assert first._train_loader_generator is None
    first.train()
    checkpoint = (
        tmp_path
        / "source"
        / f"checkpoint-{checkpoint_step}"
        / "trainer_state.pt"
    )
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert payload["trainer"]["micro_step"] == (
        checkpoint_step * gradient_accumulation_steps
    )
    assert payload["loader_generator_initial_state"] is None
    payload.pop("loader_generator_initial_state")
    torch.save(payload, checkpoint)

    resumed = make_trainer(tmp_path / "resume")
    resumed.train(resume_from_checkpoint=checkpoint)

    assert all(
        torch.equal(expected[name], value)
        for name, value in resumed.model.state_dict().items()
    )


@pytest.mark.parametrize(
    ("checkpoint_step", "expected_micro_step"),
    [(1, 2), (2, 4)],
    ids=["within-epoch", "exact-epoch-boundary"],
)
def test_resume_replays_trainlm_random_sampler_across_epoch_boundary(
    tmp_path, checkpoint_step, expected_micro_step
):
    rows = [
        {
            "input_ids": torch.tensor(
                [(offset + position) % 8 for position in range(4)]
            ),
            "labels": torch.tensor(
                [(offset + position) % 8 for position in range(4)]
            ),
        }
        for offset in range(8)
    ]

    def make_trainer(output_dir, *, save_steps=None):
        return TrainLMTrainer(
            model=TinyModel(),
            train_dataset=rows,
            args=TrainLMTrainingArguments(
                output_dir=output_dir,
                max_steps=3,
                sequence_length=4,
                accelerator="cpu",
                seed=29,
                per_device_train_batch_size=2,
                gradient_accumulation_steps=2,
                save_steps=save_steps,
            ),
        )

    torch.manual_seed(29)
    uninterrupted = make_trainer(tmp_path / "uninterrupted")
    uninterrupted.train()
    expected = deepcopy(uninterrupted.model.state_dict())

    torch.manual_seed(29)
    first = make_trainer(
        tmp_path / "source", save_steps=checkpoint_step
    )
    assert isinstance(first.engine.train_dataloader.sampler, RandomSampler)
    first.train()
    checkpoint = (
        tmp_path
        / "source"
        / f"checkpoint-{checkpoint_step}"
        / "trainer_state.pt"
    )
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert payload["trainer"]["micro_step"] == expected_micro_step
    assert payload["loader_generator_initial_state"] is not None

    resumed = make_trainer(tmp_path / "resume")
    state = resumed.train(resume_from_checkpoint=checkpoint)

    assert state.step == 3
    assert state.micro_step == 6
    assert all(
        torch.equal(expected[name], value)
        for name, value in resumed.model.state_dict().items()
    )


def test_token_scheduler_preflight_rejects_inconsistent_cursor_without_mutation():
    parameter = torch.nn.Parameter(torch.ones(()))
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    scheduler = TokenWSD(
        optimizer,
        horizon_tokens=100,
        warmup_fraction=0.1,
        stable_fraction=0.5,
    )
    state = scheduler.state_dict()

    TrainLMTrainer._preflight_scheduler_state(
        scheduler, state, optimizer_group_count=1
    )
    corrupt = {**state, "stable_end_tokens": 80}

    with pytest.raises(ValueError, match="token scheduler state is inconsistent"):
        TrainLMTrainer._preflight_scheduler_state(
            scheduler, corrupt, optimizer_group_count=1
        )

    assert scheduler.last_tokens == 0
    assert optimizer.param_groups[0]["lr"] == pytest.approx(0.0)


def test_resume_preflights_model_shapes_before_mutating_trainer(tmp_path):
    first = TrainLMTrainer(
        model=TinyModel(),
        train_dataset=_dataset(),
        args=TrainLMTrainingArguments(
            output_dir=tmp_path / "source",
            max_steps=1,
            sequence_length=4,
            accelerator="cpu",
        ),
    )
    first.train()
    checkpoint = first.save_state(tmp_path / "checkpoint")
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    payload["model"]["projection.bias"] = torch.zeros(1)
    torch.save(payload, checkpoint)

    resumed = TrainLMTrainer(
        model=TinyModel(),
        train_dataset=_dataset(),
        args=TrainLMTrainingArguments(
            output_dir=tmp_path / "resume",
            max_steps=2,
            sequence_length=4,
            accelerator="cpu",
        ),
    )
    before = {
        key: value.detach().clone()
        for key, value in resumed.model.state_dict().items()
    }

    with pytest.raises(ValueError, match="model tensor shape mismatch"):
        resumed.train(resume_from_checkpoint=checkpoint)

    assert all(
        torch.equal(before[key], value)
        for key, value in resumed.model.state_dict().items()
    )
    assert resumed.engine.optimizer.state == {}
    assert resumed.engine.state.step == 0


def test_resume_preflights_runtime_state_before_mutating_trainer(tmp_path):
    first = TrainLMTrainer(
        model=TinyModel(),
        train_dataset=_dataset(),
        args=TrainLMTrainingArguments(
            output_dir=tmp_path / "source",
            max_steps=1,
            sequence_length=4,
            accelerator="cpu",
        ),
    )
    checkpoint = first.save_state(tmp_path / "checkpoint")

    resumed = TrainLMTrainer(
        model=TinyModel(),
        train_dataset=_dataset(),
        args=TrainLMTrainingArguments(
            output_dir=tmp_path / "resume",
            max_steps=2,
            sequence_length=4,
            accelerator="cpu",
        ),
    )
    before = {
        key: value.detach().clone()
        for key, value in resumed.model.state_dict().items()
    }
    validated = []

    def reject_runtime_state(state):
        validated.append(state)
        raise ValueError("runtime state is incompatible")

    resumed.runtime.validate_state_dict = reject_runtime_state

    with pytest.raises(ValueError, match="runtime state is incompatible"):
        resumed._load_training_checkpoint(resumed.engine, checkpoint)

    assert validated == [{}]
    assert all(
        torch.equal(before[key], value)
        for key, value in resumed.model.state_dict().items()
    )
    assert resumed.engine.optimizer.state == {}
    assert resumed.engine.state.step == 0


def test_manual_state_export_is_resumable(tmp_path):
    first = TrainLMTrainer(
        model=TinyModel(),
        train_dataset=_dataset(),
        args=TrainLMTrainingArguments(
            output_dir=tmp_path,
            max_steps=1,
            sequence_length=4,
            accelerator="cpu",
        ),
    )
    first.train()
    state_path = first.save_state(tmp_path / "manual-state")
    payload = torch.load(state_path, map_location="cpu", weights_only=False)
    assert payload["schema_version"] == 1
    assert {"model", "optimizer", "scheduler", "runtime", "trainer"} <= payload.keys()

    resumed = TrainLMTrainer(
        model=TinyModel(),
        train_dataset=_dataset(),
        args=TrainLMTrainingArguments(
            output_dir=tmp_path,
            max_steps=2,
            sequence_length=4,
            accelerator="cpu",
        ),
    )
    state = resumed.train(resume_from_checkpoint=state_path)

    assert state.step == 2
    assert state.micro_step == 2


def test_cpu_resumed_weights_match_uninterrupted_four_step_run(tmp_path):
    initial_model = TinyModel()
    rows = _dataset()

    def make_trainer(model, max_steps, output_dir):
        return TrainLMTrainer(
            model=model,
            train_dataset=rows,
            args=TrainLMTrainingArguments(
                output_dir=output_dir,
                max_steps=max_steps,
                sequence_length=4,
                accelerator="cpu",
                lr_scheduler_type="constant",
                seed=42,
            ),
        )

    first = make_trainer(deepcopy(initial_model), 3, tmp_path / "resumed")
    assert first.train().step == 3
    checkpoint = first.save_state(tmp_path / "resumed" / "checkpoint")
    weights_after_three = {
        name: value.detach().clone() for name, value in first.model.state_dict().items()
    }

    resumed = make_trainer(deepcopy(initial_model), 4, tmp_path / "resumed")
    assert resumed.train(resume_from_checkpoint=checkpoint).step == 4

    uninterrupted = make_trainer(deepcopy(initial_model), 4, tmp_path / "reference")
    assert uninterrupted.train().step == 4

    resumed_weights = resumed.model.state_dict()
    reference_weights = uninterrupted.model.state_dict()
    assert resumed_weights.keys() == reference_weights.keys()
    assert any(
        not torch.equal(weights_after_three[name], value)
        for name, value in resumed_weights.items()
    )
    for name, value in resumed_weights.items():
        torch.testing.assert_close(value, reference_weights[name], rtol=0, atol=0)


class _IterableRows(torch.utils.data.IterableDataset):
    def __iter__(self):
        return iter(_dataset())


class StatefulTokenStream(IterableDataset):
    def __init__(self, rows=8):
        self.rows = rows
        self.position = 0

    def __iter__(self):
        while self.position < self.rows:
            offset = self.position
            self.position += 1
            yield {
                "input_ids": torch.tensor([offset % 8, 1, 2, 3]),
                "labels": torch.tensor([offset % 8, 1, 2, 3]),
            }

    def state_dict(self):
        return {"position": self.position}

    def load_state_dict(self, state):
        self.position = state["position"]


def test_iterable_checkpoint_resume_matches_uninterrupted_and_checks_identity(tmp_path):
    def make_trainer(output_dir, *, identity="pinned-stream-v1"):
        return TrainLMTrainer(
            model=TinyModel(),
            train_dataset=StatefulTokenStream(),
            train_dataset_identity=identity,
            args=TrainLMTrainingArguments(
                output_dir=output_dir,
                max_steps=4,
                sequence_length=4,
                accelerator="cpu",
                seed=47,
                save_steps=2,
                dataloader_num_workers=0,
            ),
        )

    torch.manual_seed(47)
    uninterrupted = make_trainer(tmp_path / "stream-uninterrupted")
    uninterrupted.train()
    expected = deepcopy(uninterrupted.model.state_dict())

    torch.manual_seed(47)
    first = make_trainer(tmp_path / "stream-source")
    first.train()
    checkpoint = (
        tmp_path / "stream-source" / "checkpoint-2" / "trainer_state.pt"
    )
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    assert payload["train_dataset_state"] == {"position": 2}
    assert payload["train_dataset_identity"] == "pinned-stream-v1"

    resumed = make_trainer(tmp_path / "stream-resume")
    state = resumed.train(resume_from_checkpoint=checkpoint)
    assert state.step == 4
    assert all(
        torch.equal(expected[name], value)
        for name, value in resumed.model.state_dict().items()
    )

    changed_source = make_trainer(
        tmp_path / "stream-mismatch", identity="different-stream-v1"
    )
    before = deepcopy(changed_source.model.state_dict())
    with pytest.raises(ValueError, match="dataset identity changed"):
        changed_source.train(resume_from_checkpoint=checkpoint)
    assert all(
        torch.equal(before[name], value)
        for name, value in changed_source.model.state_dict().items()
    )


def _native_resume_validator(dataset, sampler, *, workers=0, generator=True):
    trainer = object.__new__(TrainLMTrainer)
    trainer.runtime = SimpleNamespace(name="torchtpu")
    trainer._train_loader_generator = object() if generator else None
    loader = SimpleNamespace(dataset=dataset, sampler=sampler, num_workers=workers)
    engine = SimpleNamespace(train_dataloader=loader)
    return trainer, engine


def test_native_resume_allows_owned_random_or_sequential_map_loaders():
    rows = _dataset()
    random_trainer, random_engine = _native_resume_validator(
        rows, RandomSampler(rows), generator=True
    )
    random_trainer._validate_native_resume_data(random_engine)

    sequential_trainer, sequential_engine = _native_resume_validator(
        rows, SequentialSampler(rows), generator=False
    )
    sequential_trainer._validate_native_resume_data(sequential_engine)


def test_native_resume_rejects_iterable_sources_workers_and_unknown_samplers():
    iterable = _IterableRows()
    trainer, engine = _native_resume_validator(
        iterable, SequentialSampler(_dataset()), generator=False
    )
    with pytest.raises(ValueError, match="map-style dataset"):
        trainer._validate_native_resume_data(engine)

    rows = _dataset()
    trainer, engine = _native_resume_validator(
        rows, SequentialSampler(rows), workers=1, generator=False
    )
    with pytest.raises(ValueError, match="dataloader_num_workers=0"):
        trainer._validate_native_resume_data(engine)

    trainer, engine = _native_resume_validator(rows, object())
    with pytest.raises(ValueError, match="custom sampler state"):
        trainer._validate_native_resume_data(engine)


def test_native_random_resume_requires_trainlm_owned_generator():
    rows = _dataset()
    trainer, engine = _native_resume_validator(
        rows, RandomSampler(rows), generator=False
    )

    with pytest.raises(ValueError, match="TrainLM-owned deterministic"):
        trainer._validate_native_resume_data(engine)


def test_jsonl_reporter_writes_training_and_evaluation_metrics(tmp_path):
    trainer = TrainLMTrainer(
        model=TinyModel(),
        train_dataset=_dataset(),
        eval_dataset=_dataset(),
        args=TrainLMTrainingArguments(
            output_dir=tmp_path,
            max_steps=1,
            sequence_length=4,
            logging_steps=1,
            eval_steps=1,
            report_to="jsonl",
        ),
    )
    trainer.train()

    rows = [json.loads(line) for line in (tmp_path / "metrics.jsonl").read_text().splitlines()]
    assert any(row["phase"] == "training" and "loss" in row["metrics"] for row in rows)
    assert any(row["phase"] == "evaluating" and "eval_loss" in row["metrics"] for row in rows)


def test_report_to_rejects_unimplemented_integrations():
    with pytest.raises(ValueError, match="supports none, jsonl"):
        TrainLMTrainingArguments(report_to="mlflow")

def test_gradient_checkpointing_is_enabled_and_loss_choice_reaches_task(tmp_path):
    class CheckpointModel(TinyModel):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(use_cache=True)
            self.checkpointing_enabled = False

        def gradient_checkpointing_enable(self):
            self.checkpointing_enabled = True

    model = CheckpointModel()
    trainer = TrainLMTrainer(
        model=model,
        train_dataset=_dataset(),
        args=TrainLMTrainingArguments(
            output_dir=tmp_path,
            max_steps=1,
            sequence_length=4,
            gradient_checkpointing=True,
            loss_implementation="model",
        ),
    )

    assert model.checkpointing_enabled
    assert model.config.use_cache is False
    assert trainer.engine.task.loss_implementation == "model"

def test_chunked_linear_loss_uses_explicit_model_training_view(tmp_path):
    from trainlm.optimization import inspect_dense_causal_lm
    from trainlm.tasks import LinearCausalLMTrainingView

    class LinearHeadModel(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(8, 4)
            self.body = torch.nn.Linear(4, 4)
            self.head = torch.nn.Linear(4, 8)

        def get_input_embeddings(self):
            return self.embedding

        def get_output_embeddings(self):
            return self.head

        def forward(self, input_ids, labels=None, **kwargs):
            del labels, kwargs
            return SimpleNamespace(logits=self.head(self.body(self.embedding(input_ids))))

    def view_factory(model):
        return LinearCausalLMTrainingView(
            model=model,
            capabilities=inspect_dense_causal_lm(model),
            hidden_state_provider=lambda current, batch: current.body(
                current.embedding(batch["input_ids"])
            ),
            provider_id="test.linear_body",
        )

    model = LinearHeadModel()
    trainer = TrainLMTrainer(
        model=model,
        train_dataset=_dataset(),
        args=TrainLMTrainingArguments(
            output_dir=tmp_path,
            max_steps=1,
            sequence_length=4,
            loss_implementation="chunked_linear",
            logits_chunk_size=2,
        ),
        training_view_factory=view_factory,
    )

    assert trainer.engine.task.loss_implementation == "chunked_linear"
    assert trainer.engine.task.training_view.model is model
    assert trainer.train().step == 1


def test_wandb_reporter_logs_metrics_and_finishes_run(tmp_path, monkeypatch):
    import sys
    from types import ModuleType
    from trainlm.api import _MetricsReporterCallback

    calls = {"logs": [], "finished": False}

    class Run:
        def log(self, values, *, step):
            calls["logs"].append((values, step))

        def finish(self):
            calls["finished"] = True

    wandb = ModuleType("wandb")
    wandb.init = lambda **kwargs: Run()
    monkeypatch.setitem(sys.modules, "wandb", wandb)
    reporter = _MetricsReporterCallback(tmp_path, ("wandb",))
    state = SimpleNamespace(step=2, phase=TrainerPhase.TRAINING)
    reporter.on_metrics(state, TrainerControl(), {"loss": 1.25})
    reporter.on_train_end(state, TrainerControl())

    assert calls["logs"] == [({"training/loss": 1.25}, 2)]
    assert calls["finished"] is True


def test_tensorboard_reporter_writes_and_closes(tmp_path, monkeypatch):
    import sys
    from types import ModuleType
    from trainlm.api import _MetricsReporterCallback

    calls = {"scalars": [], "closed": False}

    class Writer:
        def add_scalar(self, name, value, step):
            calls["scalars"].append((name, value, step))

        def close(self):
            calls["closed"] = True

    torch_utils = ModuleType("torch.utils.tensorboard")
    torch_utils.SummaryWriter = lambda **kwargs: Writer()
    monkeypatch.setitem(sys.modules, "torch.utils.tensorboard", torch_utils)
    reporter = _MetricsReporterCallback(tmp_path, ("tensorboard",))
    state = SimpleNamespace(step=3, phase=TrainerPhase.EVALUATING)
    reporter.on_metrics(state, TrainerControl(), {"eval_loss": 0.75})
    reporter.on_train_end(state, TrainerControl())

    assert calls["scalars"] == [("evaluating/eval_loss", 0.75, 3)]
    assert calls["closed"] is True


def test_auto_training_view_resolves_hf_causal_lm_without_factory(tmp_path):
    from transformers import LlamaConfig, LlamaForCausalLM

    model = LlamaForCausalLM(
        LlamaConfig(
            vocab_size=32,
            hidden_size=8,
            intermediate_size=16,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            max_position_embeddings=16,
        )
    )
    trainer = TrainLMTrainer(
        model=model,
        train_dataset=_dataset(),
        args=TrainLMTrainingArguments(
            output_dir=tmp_path,
            max_steps=1,
            sequence_length=4,
            loss_implementation="chunked_linear",
            logits_chunk_size=2,
        ),
    )

    assert trainer.engine.task.loss_implementation == "chunked_linear"
    assert trainer.engine.task.training_view is not None
    assert trainer.engine.task.training_view.model is model
    assert trainer.train().step == 1
