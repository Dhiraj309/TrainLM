"""Tests for bounded async checkpoint staging, error propagation, and resume parity."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path
import threading
import time
from types import SimpleNamespace

import pytest


def _tiny_lm():
    torch = pytest.importorskip("torch")
    from torch import nn

    class _TinyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(24, 8)
            self.proj = nn.Linear(8, 24)

        def forward(self, input_ids, attention_mask=None):
            del attention_mask
            return SimpleNamespace(logits=self.proj(self.emb(input_ids)))

    torch.manual_seed(101)
    return _TinyLM()


def test_async_checkpoint_config_validation() -> None:
    pytest.importorskip("torch")
    from trainlm.config import CheckpointConfig

    assert CheckpointConfig().async_checkpoint is True
    with pytest.raises(ValueError, match="async_checkpoint"):
        CheckpointConfig(async_checkpoint="no")  # type: ignore[arg-type]


def test_async_checkpoint_training_arg_validation() -> None:
    pytest.importorskip("torch")
    from trainlm import TrainLMTrainingArguments

    assert TrainLMTrainingArguments().async_checkpoint is True
    with pytest.raises(ValueError, match="async_checkpoint"):
        TrainLMTrainingArguments(async_checkpoint="yes")  # type: ignore[arg-type]


def test_async_checkpoint_snapshot_isolates_in_place_weight_and_optimizer_mutations(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    from trainlm import PackedBinDataset, TrainLMTrainer, TrainLMTrainingArguments
    from trainlm.data.writer import write_packed_binary_shard
    from trainlm.training.callback import TrainerCallback

    tokens = [((i * 5 + 1) % 23) + 1 for i in range(64 * 8)]
    data_dir = tmp_path / "shards"
    write_packed_binary_shard([tokens], data_dir, shard_id="train", vocab_size=24)

    orig_save = torch.save
    step1_save_entered = threading.Event()
    release_step1_save = threading.Event()
    expected_step1_state: dict[str, torch.Tensor] = {}
    expected_step1_exp_avg: list[torch.Tensor] = []
    mutation_applied_before_save_finished = False

    def _gated_torch_save(obj, f, *args, **kwargs):
        target_name = Path(f).parent.name
        if target_name == "checkpoint-1":
            step1_save_entered.set()
            assert release_step1_save.wait(timeout=5.0)
        return orig_save(obj, f, *args, **kwargs)

    monkeypatch.setattr(torch, "save", _gated_torch_save)

    class _MutateOnStep2Callback(TrainerCallback):
        def __init__(self, trainer_holder: list[TrainLMTrainer]) -> None:
            self.holder = trainer_holder

        def on_save_checkpoint(self, state, control) -> None:
            del control
            if state.step == 1:
                trainer = self.holder[0]
                for name, param in trainer.model.named_parameters():
                    expected_step1_state[name] = param.detach().cpu().clone()
                for param in trainer.model.parameters():
                    st = trainer.optimizer.state.get(param, {})
                    if "exp_avg" in st:
                        expected_step1_exp_avg.append(st["exp_avg"].detach().cpu().clone())

        def on_step_end(self, state, control) -> None:
            nonlocal mutation_applied_before_save_finished
            del control
            if state.step == 2:
                # Step 1 background write may or may not have entered torch.save yet;
                # wait for background save thread to start, then mutate live state!
                assert step1_save_entered.wait(timeout=5.0)
                trainer = self.holder[0]
                with torch.no_grad():
                    for param in trainer.model.parameters():
                        param.add_(100.0)
                    for st in trainer.optimizer.state.values():
                        if "exp_avg" in st:
                            st["exp_avg"].add_(500.0)
                mutation_applied_before_save_finished = True
                release_step1_save.set()

    holder: list[TrainLMTrainer] = []
    ds = PackedBinDataset.from_directory(data_dir, sequence_length=8, split="train", seed=7)
    trainer = TrainLMTrainer(
        model=_tiny_lm(),
        train_dataset=ds,
        callbacks=[_MutateOnStep2Callback(holder)],
        args=TrainLMTrainingArguments(
            output_dir=str(tmp_path / "run"),
            accelerator="cpu",
            per_device_train_batch_size=2,
            sequence_length=8,
            max_steps=2,
            learning_rate=1e-3,
            lr_scheduler_type="constant",
            logging_steps=1,
            save_strategy="steps",
            save_steps=1,
            async_checkpoint=True,
            seed=7,
        ),
    )
    holder.append(trainer)
    try:
        state = trainer.train()
        assert state.step == 2
        assert mutation_applied_before_save_finished is True
    finally:
        release_step1_save.set()
        ds.close()

    ckpt1 = torch.load(
        tmp_path / "run" / "checkpoint-1" / "trainer_state.pt",
        map_location="cpu",
        weights_only=False,
    )
    assert expected_step1_state
    for name, expected_tensor in expected_step1_state.items():
        torch.testing.assert_close(ckpt1["model"][name], expected_tensor, rtol=0, atol=0)
    saved_exp_avgs = [
        slot["exp_avg"]
        for slot in ckpt1["optimizer"]["state"].values()
        if "exp_avg" in slot
    ]
    assert len(saved_exp_avgs) == len(expected_step1_exp_avg) > 0
    for saved, expected in zip(saved_exp_avgs, expected_step1_exp_avg):
        torch.testing.assert_close(saved, expected, rtol=0, atol=0)


def test_async_checkpoint_writer_mock_cuda_pinned_pool_and_stream_sync(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    torch = pytest.importorskip("torch")
    from trainlm.runtime.async_checkpoint import AsyncCheckpointWriter

    events: list[str] = []

    class _FakeCudaDevice:
        type = "cuda"
        index = 0

        def __eq__(self, other):
            return isinstance(other, _FakeCudaDevice)

        def __hash__(self):
            return hash(("cuda", 0))

    class _FakeStream:
        def __init__(self, device=None) -> None:
            self.device = device

        def __enter__(self):
            events.append("enter_stream")
            return self

        def __exit__(self, exc_type, exc, tb):
            events.append("exit_stream")

        def wait_stream(self, other) -> None:
            events.append(f"wait_stream:{getattr(other, 'tag', 'default')}")

        def synchronize(self) -> None:
            events.append("synchronize")

    class _FakeTensor(torch.Tensor):
        @staticmethod
        def __new__(cls, data):
            return torch.Tensor._make_subclass(cls, data, require_grad=False)

        @property
        def device(self):  # type: ignore[override]
            return _FakeCudaDevice()

        def detach(self):  # type: ignore[override]
            return self

    current_stream_obj = SimpleNamespace(tag="compute")
    monkeypatch.setattr(torch.cuda, "Stream", _FakeStream)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev=None: current_stream_obj)
    monkeypatch.setattr(torch.cuda, "stream", lambda s: s)

    orig_empty = torch.empty
    pin_flags: list[bool] = []

    def _recording_empty(*args, **kwargs):
        if "pin_memory" in kwargs:
            pin_flags.append(bool(kwargs.pop("pin_memory")))
        return orig_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", _recording_empty)

    writer = AsyncCheckpointWriter()
    try:
        src = _FakeTensor(torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
        snap1 = writer.snapshot_payload({"model": {"w": src}})
        assert pin_flags == [True]
        assert events == [
            "wait_stream:compute",
            "enter_stream",
            "exit_stream",
            "synchronize",
        ]
        torch.testing.assert_close(snap1["model"]["w"], torch.tensor([[1.0, 2.0], [3.0, 4.0]]))
        # Mutating source tensor after snapshot_payload must not change snap1.
        torch.Tensor.add_(src, 50.0)
        torch.testing.assert_close(snap1["model"]["w"], torch.tensor([[1.0, 2.0], [3.0, 4.0]]))

        # Reuse cached pinned staging tensor on subsequent snapshot after flush.
        snap2 = writer.snapshot_payload({"model": {"w": src}})
        assert len(pin_flags) == 1
        assert snap2["model"]["w"].data_ptr() == snap1["model"]["w"].data_ptr()
        torch.testing.assert_close(snap2["model"]["w"], torch.tensor([[51.0, 52.0], [53.0, 54.0]]))
    finally:
        writer.close()


def test_async_checkpoint_serializes_concurrent_saves_and_propagates_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    from trainlm import PackedBinDataset, TrainLMTrainer, TrainLMTrainingArguments
    from trainlm.data.writer import write_packed_binary_shard
    from trainlm.training.state import TrainerPhase

    tokens = [((i * 3 + 2) % 23) + 1 for i in range(64 * 8)]
    data_dir = tmp_path / "shards"
    write_packed_binary_shard([tokens], data_dir, shard_id="train", vocab_size=24)

    # 1. Single bounded writer enforces max concurrency == 1 across back-to-back saves.
    orig_save = torch.save
    lock = threading.Lock()
    active_writers = 0
    max_concurrent = 0

    def _slow_save(obj, f, *args, **kwargs):
        nonlocal active_writers, max_concurrent
        with lock:
            active_writers += 1
            max_concurrent = max(max_concurrent, active_writers)
        time.sleep(0.03)
        try:
            return orig_save(obj, f, *args, **kwargs)
        finally:
            with lock:
                active_writers -= 1

    monkeypatch.setattr(torch, "save", _slow_save)
    ds1 = PackedBinDataset.from_directory(data_dir, sequence_length=8, split="train", seed=3)
    t1 = TrainLMTrainer(
        model=_tiny_lm(),
        train_dataset=ds1,
        args=TrainLMTrainingArguments(
            output_dir=str(tmp_path / "serial"),
            accelerator="cpu",
            per_device_train_batch_size=2,
            sequence_length=8,
            max_steps=3,
            learning_rate=1e-3,
            lr_scheduler_type="constant",
            logging_steps=1,
            save_strategy="steps",
            save_steps=1,
            async_checkpoint=True,
            seed=3,
        ),
    )
    try:
        st1 = t1.train()
        assert st1.step == 3
        assert max_concurrent == 1
    finally:
        ds1.close()

    # 2. Background exception propagates on next save_checkpoint or _finish_training shutdown.
    def _fail_first_save(obj, f, *args, **kwargs):
        raise OSError("disk full on background writer")

    monkeypatch.setattr(torch, "save", _fail_first_save)
    ds2 = PackedBinDataset.from_directory(data_dir, sequence_length=8, split="train", seed=3)
    t2 = TrainLMTrainer(
        model=_tiny_lm(),
        train_dataset=ds2,
        args=TrainLMTrainingArguments(
            output_dir=str(tmp_path / "fail_next"),
            accelerator="cpu",
            per_device_train_batch_size=2,
            sequence_length=8,
            max_steps=2,
            learning_rate=1e-3,
            lr_scheduler_type="constant",
            logging_steps=1,
            save_strategy="steps",
            save_steps=1,
            async_checkpoint=True,
            seed=3,
        ),
    )
    try:
        with pytest.raises(OSError, match="disk full on background writer"):
            t2.train()
        assert t2.engine.state.phase == TrainerPhase.FINALIZED
        assert t2.engine.state.failure == "disk full on background writer"
    finally:
        ds2.close()

    # 3. Single async save whose writer fails surfaces during _finish_training flush.
    ds3 = PackedBinDataset.from_directory(data_dir, sequence_length=8, split="train", seed=3)
    t3 = TrainLMTrainer(
        model=_tiny_lm(),
        train_dataset=ds3,
        args=TrainLMTrainingArguments(
            output_dir=str(tmp_path / "fail_shutdown"),
            accelerator="cpu",
            per_device_train_batch_size=2,
            sequence_length=8,
            max_steps=1,
            learning_rate=1e-3,
            lr_scheduler_type="constant",
            logging_steps=1,
            save_strategy="steps",
            save_steps=1,
            async_checkpoint=True,
            seed=3,
        ),
    )
    try:
        with pytest.raises(OSError, match="disk full on background writer"):
            t3.train()
        assert t3.engine.state.phase == TrainerPhase.FINALIZED
        assert t3.engine.state.failure == "disk full on background writer"
    finally:
        ds3.close()


def test_async_checkpoint_resume_parity_cursor_best_model_and_retention(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    from trainlm import PackedBinDataset, TrainLMTrainer, TrainLMTrainingArguments
    from trainlm.data.writer import write_packed_binary_shard
    from trainlm.training.callback import TrainerCallback

    train_tokens = [((i * 11 + 3) % 23) + 1 for i in range(80 * 8)]
    eval_tokens = [((i * 7 + 5) % 23) + 1 for i in range(16 * 8)]
    train_dir = tmp_path / "train_shards"
    eval_dir = tmp_path / "eval_shards"
    write_packed_binary_shard([train_tokens], train_dir, shard_id="train", vocab_size=24)
    write_packed_binary_shard([eval_tokens], eval_dir, shard_id="eval", vocab_size=24)

    base_model = _tiny_lm()

    class _DegradeAfterStep2(TrainerCallback):
        def __init__(self, model) -> None:
            self._model = model

        def on_step_end(self, state, control) -> None:
            del control
            if state.step >= 3:
                with torch.no_grad():
                    self._model.proj.bias[0] += 100.0

    def _run(out_dir: Path, *, async_ckpt: bool, max_steps: int, resume: str | Path | None = None):
        model = deepcopy(base_model)
        tr_ds = PackedBinDataset.from_directory(train_dir, sequence_length=8, split="train", seed=19)
        ev_ds = PackedBinDataset.from_directory(eval_dir, sequence_length=8, split="validation")
        trainer = TrainLMTrainer(
            model=model,
            train_dataset=tr_ds,
            eval_dataset=ev_ds,
            callbacks=[_DegradeAfterStep2(model)],
            args=TrainLMTrainingArguments(
                output_dir=str(out_dir),
                accelerator="cpu",
                per_device_train_batch_size=2,
                sequence_length=8,
                max_steps=max_steps,
                learning_rate=1e-3,
                lr_scheduler_type="constant",
                logging_steps=1,
                eval_strategy="steps",
                eval_steps=2,
                save_strategy="steps",
                save_steps=2,
                save_total_limit=1,
                load_best_model_at_end=True,
                metric_for_best_model="loss",
                greater_is_better=False,
                async_checkpoint=async_ckpt,
                seed=19,
            ),
        )
        try:
            torch.manual_seed(19)
            state = trainer.train(resume_from_checkpoint=resume)
            return state, trainer.model.state_dict(), trainer.best_model_selection
        finally:
            tr_ds.close()
            ev_ds.close()

    sync_dir = tmp_path / "sync_run"
    async_dir = tmp_path / "async_run"
    sync_state, sync_weights, sync_best = _run(sync_dir, async_ckpt=False, max_steps=6)
    async_state, async_weights, async_best = _run(async_dir, async_ckpt=True, max_steps=6)

    assert sync_best is not None and async_best is not None
    assert async_best["step"] == 2
    assert {**sync_best, "checkpoint": Path(sync_best["checkpoint"]).name} == {
        **async_best,
        "checkpoint": Path(async_best["checkpoint"]).name,
    }
    assert sync_state.tokens_seen == async_state.tokens_seen
    assert sync_state.loss == pytest.approx(async_state.loss, abs=1e-6)
    sync_ckpts = {p.name for p in sync_dir.iterdir() if p.name.startswith("checkpoint-")}
    async_ckpts = {p.name for p in async_dir.iterdir() if p.name.startswith("checkpoint-")}
    assert sync_ckpts == async_ckpts == {"checkpoint-2", "checkpoint-6"}

    for ckpt_name in ("checkpoint-2", "checkpoint-6"):
        sp = torch.load(sync_dir / ckpt_name / "trainer_state.pt", map_location="cpu", weights_only=False)
        ap = torch.load(async_dir / ckpt_name / "trainer_state.pt", map_location="cpu", weights_only=False)
        assert sp["trainer"] == ap["trainer"]
        assert sp["scheduler"] == ap["scheduler"]
        assert sp["train_dataset_state"] == ap["train_dataset_state"]
        assert sp["best_model_selection"] == ap["best_model_selection"]
        assert torch.equal(sp["cpu_rng_state"], ap["cpu_rng_state"])
        for name, tensor in sp["model"].items():
            torch.testing.assert_close(ap["model"][name], tensor, rtol=0, atol=0)

    for name, tensor in sync_weights.items():
        torch.testing.assert_close(async_weights[name], tensor, rtol=0, atol=0)

    # Resumed async training from an intermediate checkpoint preserves exact final state.
    resumed_dir = tmp_path / "resumed_run"
    p1_tr = PackedBinDataset.from_directory(train_dir, sequence_length=8, split="train", seed=19)
    p1_model = deepcopy(base_model)
    p1_trainer = TrainLMTrainer(
        model=p1_model,
        train_dataset=p1_tr,
        args=TrainLMTrainingArguments(
            output_dir=str(resumed_dir),
            accelerator="cpu",
            per_device_train_batch_size=2,
            sequence_length=8,
            max_steps=4,
            learning_rate=1e-3,
            lr_scheduler_type="constant",
            logging_steps=1,
            save_strategy="steps",
            save_steps=2,
            save_total_limit=1,
            async_checkpoint=True,
            seed=19,
        ),
    )
    try:
        torch.manual_seed(19)
        p1_trainer.train()
    finally:
        p1_tr.close()

    uninterrupted_dir = tmp_path / "uninterrupted_run"
    u_tr = PackedBinDataset.from_directory(train_dir, sequence_length=8, split="train", seed=19)
    u_trainer = TrainLMTrainer(
        model=deepcopy(base_model),
        train_dataset=u_tr,
        args=TrainLMTrainingArguments(
            output_dir=str(uninterrupted_dir),
            accelerator="cpu",
            per_device_train_batch_size=2,
            sequence_length=8,
            max_steps=6,
            learning_rate=1e-3,
            lr_scheduler_type="constant",
            logging_steps=1,
            save_strategy="steps",
            save_steps=2,
            save_total_limit=1,
            async_checkpoint=True,
            seed=19,
        ),
    )
    try:
        torch.manual_seed(19)
        u_state = u_trainer.train()
    finally:
        u_tr.close()

    p2_tr = PackedBinDataset.from_directory(train_dir, sequence_length=8, split="train", seed=19)
    p2_trainer = TrainLMTrainer(
        model=deepcopy(base_model),
        train_dataset=p2_tr,
        args=TrainLMTrainingArguments(
            output_dir=str(resumed_dir),
            accelerator="cpu",
            per_device_train_batch_size=2,
            sequence_length=8,
            max_steps=6,
            learning_rate=1e-3,
            lr_scheduler_type="constant",
            logging_steps=1,
            save_strategy="steps",
            save_steps=2,
            save_total_limit=1,
            async_checkpoint=True,
            seed=19,
        ),
    )
    try:
        r_state = p2_trainer.train(resume_from_checkpoint="latest")
        assert r_state.step == 6
        assert r_state.tokens_seen == u_state.tokens_seen
        assert r_state.loss == pytest.approx(u_state.loss, abs=1e-6)
        for name, tensor in u_trainer.model.state_dict().items():
            torch.testing.assert_close(p2_trainer.model.state_dict()[name], tensor, rtol=0, atol=0)
    finally:
        p2_tr.close()
