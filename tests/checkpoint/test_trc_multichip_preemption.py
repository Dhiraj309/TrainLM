"""Tests for rank-0 distributed save_total_limit retention and SIGTERM preemption checkpoints."""

from __future__ import annotations

from contextlib import nullcontext
from copy import deepcopy
import logging
from pathlib import Path
import os
import signal
import threading
import time
from types import SimpleNamespace

import pytest


def _make_distributed_mock_runtime(
    torch,
    *,
    rank: int,
    world_size: int = 2,
    use_is_main_process: bool = False,
):
    barriers: list[str | None] = []
    attrs: dict[str, object] = {}
    if use_is_main_process:
        attrs["is_main_process"] = rank == 0
        attrs["is_primary_process"] = rank == 0
    else:
        attrs["is_primary_process"] = rank == 0
    return (
        SimpleNamespace(
            device=torch.device("cpu"),
            precision="fp32",
            world_size=world_size,
            rank=rank,
            local_rank=rank,
            is_distributed=True,
            name="pytorch",
            mean_reduces_gradients_before_clipping=False,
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
            autocast=lambda: nullcontext(),
            barrier=lambda name=None: barriers.append(name),
            before_checkpoint=lambda name: barriers.append(f"before:{name}"),
            after_checkpoint=lambda name, *, success: barriers.append(
                f"after:{name}:{success}"
            ),
            reduce_sum=lambda t: t,
            clip_gradients=lambda params, max_norm: None,
            scale_gradients=lambda params, scale: None,
            needs_explicit_grad_all_reduce=lambda **kw: False,
            all_reduce_gradients=lambda grads: None,
            optimizer_step=lambda opt: opt.step(),
            zero_grad=lambda opt: opt.zero_grad(set_to_none=True),
            state_dict=lambda: {},
            load_state_dict=lambda state: None,
            **attrs,
        ),
        barriers,
    )


def _tiny_lm_and_shard(tmp_path: Path, torch, *, seed: int = 17):
    from torch import nn
    from trainlm.data.writer import write_packed_binary_shard

    class _TinyLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(24, 8)
            self.proj = nn.Linear(8, 24)

        def forward(self, input_ids, attention_mask=None):
            del attention_mask
            return SimpleNamespace(logits=self.proj(self.emb(input_ids)))

    torch.manual_seed(seed)
    model = _TinyLM()
    tokens = [((i * 7 + 3) % 23) + 1 for i in range(64 * 8)]
    shard_dir = tmp_path / "shards"
    write_packed_binary_shard([tokens], shard_dir, shard_id="train", vocab_size=24)
    return model, shard_dir


def test_graceful_sigterm_checkpoint_config_and_arg_validation() -> None:
    pytest.importorskip("torch")
    from trainlm import TrainLMTrainingArguments
    from trainlm.config import CheckpointConfig

    assert CheckpointConfig().graceful_sigterm_checkpoint is True
    assert TrainLMTrainingArguments().graceful_sigterm_checkpoint is True
    with pytest.raises(ValueError, match="graceful_sigterm_checkpoint"):
        CheckpointConfig(graceful_sigterm_checkpoint="yes")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="graceful_sigterm_checkpoint"):
        TrainLMTrainingArguments(graceful_sigterm_checkpoint="no")  # type: ignore[arg-type]


@pytest.mark.parametrize("async_checkpoint", [False, True])
def test_distributed_save_total_limit_runs_strictly_on_rank0_with_barriers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    async_checkpoint: bool,
) -> None:
    torch = pytest.importorskip("torch")
    import trainlm.api as api_mod
    from trainlm import PackedBinDataset, TrainLMTrainer, TrainLMTrainingArguments

    base_model, shard_dir = _tiny_lm_and_shard(tmp_path, torch)
    retention_calls: list[tuple[str, int, int | None]] = []
    orig_maintain = api_mod.maintain_local_checkpoints

    def _spy_maintain(*, output_dir, just_saved, step, limit, protected_steps=()):
        retention_calls.append((Path(just_saved).name, step, limit))
        return orig_maintain(
            output_dir=output_dir,
            just_saved=just_saved,
            step=step,
            limit=limit,
            protected_steps=protected_steps,
        )

    monkeypatch.setattr(api_mod, "maintain_local_checkpoints", _spy_maintain)

    out_dir = tmp_path / "dist_run"
    rt0, barriers0 = _make_distributed_mock_runtime(
        torch, rank=0, use_is_main_process=True
    )
    ds0 = PackedBinDataset.from_directory(shard_dir, sequence_length=8, split="train", seed=17)
    try:
        trainer0 = TrainLMTrainer(
            model=deepcopy(base_model),
            train_dataset=ds0,
            runtime=rt0,
            args=TrainLMTrainingArguments(
                output_dir=str(out_dir),
                accelerator="cpu",
                per_device_train_batch_size=2,
                sequence_length=8,
                max_steps=4,
                learning_rate=1e-3,
                lr_scheduler_type="constant",
                save_strategy="steps",
                save_steps=1,
                save_total_limit=2,
                async_checkpoint=async_checkpoint,
                seed=17,
            ),
        )
        trainer0.train()
    finally:
        ds0.close()

    assert [name for name, _, _ in retention_calls] == [
        "checkpoint-1",
        "checkpoint-2",
        "checkpoint-3",
        "checkpoint-4",
    ]
    assert {p.name for p in out_dir.iterdir() if p.name.startswith("checkpoint-")} == {
        "checkpoint-3",
        "checkpoint-4",
    }
    assert (out_dir / "checkpoint-4" / "trainer_state.pt").is_file()
    assert (out_dir / "checkpoint-4" / ".trainlm-checkpoint.json").is_file()
    assert not (out_dir / "checkpoint-4" / "trainer_state.pt.tmp").exists()
    expected_before = (
        "before-checkpoint-snapshot" if async_checkpoint else "before-checkpoint-save"
    )
    expected_after = (
        "after-checkpoint-snapshot" if async_checkpoint else "after-checkpoint-save"
    )
    assert expected_before in barriers0
    assert expected_after in barriers0
    assert "after-flush-checkpoints" in barriers0

    retention_calls.clear()
    rt1, barriers1 = _make_distributed_mock_runtime(
        torch, rank=1, use_is_main_process=True
    )
    ds1 = PackedBinDataset.from_directory(shard_dir, sequence_length=8, split="train", seed=17)
    try:
        trainer1 = TrainLMTrainer(
            model=deepcopy(base_model),
            train_dataset=ds1,
            runtime=rt1,
            args=TrainLMTrainingArguments(
                output_dir=str(out_dir),
                accelerator="cpu",
                per_device_train_batch_size=2,
                sequence_length=8,
                max_steps=4,
                learning_rate=1e-3,
                lr_scheduler_type="constant",
                save_strategy="steps",
                save_steps=1,
                save_total_limit=2,
                async_checkpoint=async_checkpoint,
                seed=17,
            ),
        )
        trainer1.train()
    finally:
        ds1.close()

    # Rank 1 must never run retention or touch checkpoint directories on disk.
    assert retention_calls == []
    assert {p.name for p in out_dir.iterdir() if p.name.startswith("checkpoint-")} == {
        "checkpoint-3",
        "checkpoint-4",
    }
    assert expected_before in barriers1
    assert expected_after in barriers1
    assert "after-flush-checkpoints" in barriers1


def test_distributed_async_save_total_limit_resume_parity(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    from trainlm import PackedBinDataset, TrainLMTrainer, TrainLMTrainingArguments

    base_model, shard_dir = _tiny_lm_and_shard(tmp_path, torch, seed=29)

    uninterrupted_dir = tmp_path / "uninterrupted"
    u_rt, _ = _make_distributed_mock_runtime(torch, rank=0)
    u_ds = PackedBinDataset.from_directory(shard_dir, sequence_length=8, split="train", seed=29)
    try:
        u_trainer = TrainLMTrainer(
            model=deepcopy(base_model),
            train_dataset=u_ds,
            runtime=u_rt,
            args=TrainLMTrainingArguments(
                output_dir=str(uninterrupted_dir),
                accelerator="cpu",
                per_device_train_batch_size=2,
                sequence_length=8,
                max_steps=5,
                learning_rate=1e-3,
                lr_scheduler_type="constant",
                logging_steps=1,
                save_strategy="steps",
                save_steps=1,
                save_total_limit=1,
                async_checkpoint=True,
                seed=29,
            ),
        )
        torch.manual_seed(29)
        u_state = u_trainer.train()
    finally:
        u_ds.close()

    resumed_dir = tmp_path / "resumed"
    p1_rt, _ = _make_distributed_mock_runtime(torch, rank=0)
    p1_ds = PackedBinDataset.from_directory(shard_dir, sequence_length=8, split="train", seed=29)
    try:
        p1_trainer = TrainLMTrainer(
            model=deepcopy(base_model),
            train_dataset=p1_ds,
            runtime=p1_rt,
            args=TrainLMTrainingArguments(
                output_dir=str(resumed_dir),
                accelerator="cpu",
                per_device_train_batch_size=2,
                sequence_length=8,
                max_steps=3,
                learning_rate=1e-3,
                lr_scheduler_type="constant",
                logging_steps=1,
                save_strategy="steps",
                save_steps=1,
                save_total_limit=1,
                async_checkpoint=True,
                seed=29,
            ),
        )
        torch.manual_seed(29)
        p1_trainer.train()
    finally:
        p1_ds.close()

    assert {p.name for p in resumed_dir.iterdir() if p.name.startswith("checkpoint-")} == {
        "checkpoint-3"
    }

    p2_rt, _ = _make_distributed_mock_runtime(torch, rank=0)
    p2_ds = PackedBinDataset.from_directory(shard_dir, sequence_length=8, split="train", seed=29)
    try:
        p2_trainer = TrainLMTrainer(
            model=deepcopy(base_model),
            train_dataset=p2_ds,
            runtime=p2_rt,
            args=TrainLMTrainingArguments(
                output_dir=str(resumed_dir),
                accelerator="cpu",
                per_device_train_batch_size=2,
                sequence_length=8,
                max_steps=5,
                learning_rate=1e-3,
                lr_scheduler_type="constant",
                logging_steps=1,
                save_strategy="steps",
                save_steps=1,
                save_total_limit=1,
                async_checkpoint=True,
                seed=29,
            ),
        )
        r_state = p2_trainer.train(resume_from_checkpoint="latest")
        assert r_state.step == 5
        assert r_state.tokens_seen == u_state.tokens_seen
        assert r_state.loss == pytest.approx(u_state.loss, abs=1e-6)
        for name, tensor in u_trainer.model.state_dict().items():
            torch.testing.assert_close(
                p2_trainer.model.state_dict()[name], tensor, rtol=0, atol=0
            )
    finally:
        p2_ds.close()


def test_sigterm_finishes_active_step_flushes_async_checkpoint_restores_handler_and_resumes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    if threading.current_thread() is not threading.main_thread() or not hasattr(
        signal, "SIGTERM"
    ):
        pytest.skip("SIGTERM handler test requires POSIX SIGTERM on the main thread.")

    torch = pytest.importorskip("torch")
    from trainlm import PackedBinDataset, TrainLMTrainer, TrainLMTrainingArguments
    from trainlm.training import TrainerCallback, TrainerPhase

    base_model, shard_dir = _tiny_lm_and_shard(tmp_path, torch, seed=41)

    orig_save = torch.save
    save_finished_before_return = False
    save_in_progress = False

    def _delayed_torch_save(obj, f, *args, **kwargs):
        nonlocal save_finished_before_return, save_in_progress
        save_in_progress = True
        time.sleep(0.05)
        result = orig_save(obj, f, *args, **kwargs)
        save_in_progress = False
        save_finished_before_return = True
        return result

    monkeypatch.setattr(torch, "save", _delayed_torch_save)

    sentinel_calls: list[int] = []

    def _sentinel_handler(signum, frame):
        del frame
        sentinel_calls.append(signum)

    previous_global_handler = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, _sentinel_handler)
    try:
        # Reference uninterrupted 4-step run.
        uninterrupted_dir = tmp_path / "uninterrupted_sigterm"
        u_ds = PackedBinDataset.from_directory(shard_dir, sequence_length=8, split="train", seed=41)
        try:
            u_trainer = TrainLMTrainer(
                model=deepcopy(base_model),
                train_dataset=u_ds,
                args=TrainLMTrainingArguments(
                    output_dir=str(uninterrupted_dir),
                    accelerator="cpu",
                    per_device_train_batch_size=1,
                    gradient_accumulation_steps=2,
                    sequence_length=8,
                    max_steps=4,
                    learning_rate=1e-3,
                    lr_scheduler_type="constant",
                    logging_steps=1,
                    save_strategy="no",
                    async_checkpoint=True,
                    seed=41,
                ),
            )
            torch.manual_seed(41)
            u_state = u_trainer.train()
        finally:
            u_ds.close()

        class _SigtermDuringStep2(TrainerCallback):
            def __init__(self) -> None:
                self.triggered = False

            def on_step_begin(self, state, control) -> None:
                del control
                # Step index is 1 when starting optimizer step 2 (0-based before update).
                if state.step == 1 and not self.triggered:
                    self.triggered = True
                    # While inside train(), SIGTERM must be handled by EngineTrainer,
                    # not the sentinel handler.
                    assert signal.getsignal(signal.SIGTERM) is not _sentinel_handler
                    os.kill(os.getpid(), signal.SIGTERM)

        preempt_dir = tmp_path / "preempt_run"
        p_ds = PackedBinDataset.from_directory(shard_dir, sequence_length=8, split="train", seed=41)
        caplog.set_level(logging.WARNING, logger="trainlm.training.trainer")
        try:
            p_trainer = TrainLMTrainer(
                model=deepcopy(base_model),
                train_dataset=p_ds,
                callbacks=(_SigtermDuringStep2(),),
                args=TrainLMTrainingArguments(
                    output_dir=str(preempt_dir),
                    accelerator="cpu",
                    per_device_train_batch_size=1,
                    gradient_accumulation_steps=2,
                    sequence_length=8,
                    max_steps=4,
                    learning_rate=1e-3,
                    lr_scheduler_type="constant",
                    logging_steps=1,
                    # Periodic saves disabled: SIGTERM still forces an emergency save.
                    save_strategy="no",
                    async_checkpoint=True,
                    graceful_sigterm_checkpoint=True,
                    seed=41,
                ),
            )
            torch.manual_seed(41)
            p_state = p_trainer.train()
        finally:
            p_ds.close()

        # Handler restored immediately upon exit and sentinel was never invoked.
        assert signal.getsignal(signal.SIGTERM) is _sentinel_handler
        assert sentinel_calls == []

        # Active optimizer step 2 (2 microsteps due to grad_accum=2) completed cleanly.
        assert p_state.step == 2
        assert p_state.micro_step == 4
        assert p_state.phase == TrainerPhase.FINALIZED
        assert p_state.should_stop is True
        assert p_trainer.engine.preempted is True

        # Async checkpoint writer was flushed before train() returned.
        assert save_finished_before_return is True
        assert save_in_progress is False
        ckpt_path = preempt_dir / "checkpoint-2"
        assert (ckpt_path / "trainer_state.pt").is_file()
        assert not (ckpt_path / "trainer_state.pt.tmp").exists()
        assert p_trainer.latest_checkpoint == ckpt_path
        assert f"to {ckpt_path}" in caplog.text
        assert f"--resume {ckpt_path}" in caplog.text

        # Resume cleanly from the emergency checkpoint and verify parity.
        r_ds = PackedBinDataset.from_directory(shard_dir, sequence_length=8, split="train", seed=41)
        try:
            r_trainer = TrainLMTrainer(
                model=deepcopy(base_model),
                train_dataset=r_ds,
                args=TrainLMTrainingArguments(
                    output_dir=str(preempt_dir),
                    accelerator="cpu",
                    per_device_train_batch_size=1,
                    gradient_accumulation_steps=2,
                    sequence_length=8,
                    max_steps=4,
                    learning_rate=1e-3,
                    lr_scheduler_type="constant",
                    logging_steps=1,
                    save_strategy="no",
                    async_checkpoint=True,
                    seed=41,
                ),
            )
            r_state = r_trainer.train(resume_from_checkpoint="latest")
            assert r_state.step == 4
            assert r_state.tokens_seen == u_state.tokens_seen
            assert r_state.loss == pytest.approx(u_state.loss, abs=1e-6)
            for name, tensor in u_trainer.model.state_dict().items():
                torch.testing.assert_close(
                    r_trainer.model.state_dict()[name], tensor, rtol=0, atol=0
                )
        finally:
            r_ds.close()
    finally:
        signal.signal(signal.SIGTERM, previous_global_handler)


def test_sigterm_handler_restored_on_exception_and_skipped_when_disabled(
    tmp_path: Path,
) -> None:
    if threading.current_thread() is not threading.main_thread() or not hasattr(
        signal, "SIGTERM"
    ):
        pytest.skip("SIGTERM handler test requires POSIX SIGTERM on the main thread.")

    torch = pytest.importorskip("torch")
    from trainlm import PackedBinDataset, TrainLMTrainer, TrainLMTrainingArguments
    from trainlm.training import TrainerCallback

    base_model, shard_dir = _tiny_lm_and_shard(tmp_path, torch, seed=53)
    seen_inside_disabled: list[object] = []

    def _sentinel(signum, frame):
        del signum, frame

    previous = signal.getsignal(signal.SIGTERM)
    signal.signal(signal.SIGTERM, _sentinel)
    try:
        class _ObserveAndBoom(TrainerCallback):
            def __init__(self, fail: bool) -> None:
                self.fail = fail

            def on_step_begin(self, state, control) -> None:
                del state, control
                seen_inside_disabled.append(signal.getsignal(signal.SIGTERM))
                if self.fail:
                    raise RuntimeError("boom during step")

        ds_disabled = PackedBinDataset.from_directory(
            shard_dir, sequence_length=8, split="train", seed=53
        )
        try:
            t_disabled = TrainLMTrainer(
                model=deepcopy(base_model),
                train_dataset=ds_disabled,
                callbacks=(_ObserveAndBoom(fail=False),),
                args=TrainLMTrainingArguments(
                    output_dir=str(tmp_path / "disabled"),
                    accelerator="cpu",
                    per_device_train_batch_size=2,
                    sequence_length=8,
                    max_steps=1,
                    graceful_sigterm_checkpoint=False,
                ),
            )
            t_disabled.train()
        finally:
            ds_disabled.close()
        assert seen_inside_disabled == [_sentinel]
        assert signal.getsignal(signal.SIGTERM) is _sentinel

        ds_boom = PackedBinDataset.from_directory(
            shard_dir, sequence_length=8, split="train", seed=53
        )
        try:
            t_boom = TrainLMTrainer(
                model=deepcopy(base_model),
                train_dataset=ds_boom,
                callbacks=(_ObserveAndBoom(fail=True),),
                args=TrainLMTrainingArguments(
                    output_dir=str(tmp_path / "boom"),
                    accelerator="cpu",
                    per_device_train_batch_size=2,
                    sequence_length=8,
                    max_steps=2,
                    graceful_sigterm_checkpoint=True,
                ),
            )
            with pytest.raises(RuntimeError, match="boom during step"):
                t_boom.train()
        finally:
            ds_boom.close()
        assert signal.getsignal(signal.SIGTERM) is _sentinel
    finally:
        signal.signal(signal.SIGTERM, previous)
