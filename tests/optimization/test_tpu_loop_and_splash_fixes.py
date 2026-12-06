"""Tests for packing=True Splash eligibility, static loop .item() removal, and looped DDP defaulting."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn

from trainlm import TrainLMTrainer, TrainLMTrainingArguments
from trainlm.config import LaughLMLoopConfig
from trainlm.model import LaughLMLoopForCausalLM
from trainlm.runtime import TorchRuntime, prepare_distributed_model, resolve_distributed_strategy


def _tiny_loop_config(**overrides) -> LaughLMLoopConfig:
    defaults = {
        "vocab_size": 64,
        "hidden_size": 32,
        "intermediate_size": 64,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "num_prelude_layers": 1,
        "num_core_layers": 1,
        "num_coda_layers": 1,
        "num_loop_iterations": 2,
        "train_min_loops": 2,
        "train_max_loops": 4,
        "truncated_bptt_steps": 2,
        "use_pallas_recurrent_norm": False,
        "max_position_embeddings": 128,
        "pack_doc_boundary_mask": True,
        "eos_token_id": 0,
    }
    defaults.update(overrides)
    return LaughLMLoopConfig(**defaults)


def test_auto_splash_enabled_on_tpu_with_packing_and_segment_ids(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import trainlm.optimization as opt_mod

    captured_splash_runtimes: list[object | None] = []

    def _splash_with_segments(q, k, v, *, segment_ids=None, **kwargs):
        del k, v, segment_ids, kwargs
        return q

    def _splash_no_segments(q, k, v, *, causal=True):
        del k, v, causal
        return q

    fake_torch_tpu = ModuleType("torch_tpu")
    fake_torch_tpu.__version__ = "0.2.0"
    monkeypatch.setitem(sys.modules, "torch_tpu", fake_torch_tpu)

    monkeypatch.setattr(
        opt_mod,
        "apply_torchtpu_kernel_plan",
        lambda model, *, splash_runtime=None, pack_mlp=True, **kw: (
            captured_splash_runtimes.append(splash_runtime),
            SimpleNamespace(packed_mlp_paths=(), attention_installation=None),
        )[1],
    )

    class _FakeTPURuntime(TorchRuntime):
        def __init__(self) -> None:
            super().__init__(device="cpu", precision="fp32")
            self._device = SimpleNamespace(type="tpu")

        @property
        def name(self) -> str:
            return "torchtpu"

        def diagnostics(self):
            return SimpleNamespace(values={"device_name": "TPU v5e"})

        def prepare_model(self, model):
            return model

    ds = [{"input_ids": torch.arange(128) % 64, "labels": torch.arange(128) % 64}]

    # 1. packing=True + pack_doc_boundary_mask=True + EOS + segment_ids kernel => Splash active.
    monkeypatch.setattr(opt_mod, "probe_torchtpu_splash_kernel", lambda: _splash_with_segments)
    captured_splash_runtimes.clear()
    TrainLMTrainer(
        model=LaughLMLoopForCausalLM(_tiny_loop_config(pack_doc_boundary_mask=True, eos_token_id=0)),
        train_dataset=ds,
        runtime=_FakeTPURuntime(),
        args=TrainLMTrainingArguments(
            output_dir=str(tmp_path / "run_on"),
            sequence_length=128,
            per_device_train_batch_size=1,
            packing=True,
            attn_implementation="auto",
            loss_implementation="model",
            report_to="none",
        ),
    )
    assert len(captured_splash_runtimes) == 1
    assert captured_splash_runtimes[0] is not None
    assert captured_splash_runtimes[0].segment_ids_verified is True

    # 2. Explicit opt-out (attn_implementation='sdpa') keeps Splash off.
    captured_splash_runtimes.clear()
    TrainLMTrainer(
        model=LaughLMLoopForCausalLM(_tiny_loop_config(pack_doc_boundary_mask=True, eos_token_id=0)),
        train_dataset=ds,
        runtime=_FakeTPURuntime(),
        args=TrainLMTrainingArguments(
            output_dir=str(tmp_path / "run_optout"),
            sequence_length=128,
            per_device_train_batch_size=1,
            packing=True,
            attn_implementation="sdpa",
            loss_implementation="model",
            report_to="none",
        ),
    )
    assert captured_splash_runtimes == []

    # 3. packing=True with pack_doc_boundary_mask=False keeps auto Splash off.
    captured_splash_runtimes.clear()
    TrainLMTrainer(
        model=LaughLMLoopForCausalLM(_tiny_loop_config(pack_doc_boundary_mask=False, eos_token_id=0)),
        train_dataset=ds,
        runtime=_FakeTPURuntime(),
        args=TrainLMTrainingArguments(
            output_dir=str(tmp_path / "run_no_doc_mask"),
            sequence_length=128,
            per_device_train_batch_size=1,
            packing=True,
            attn_implementation="auto",
            loss_implementation="model",
            report_to="none",
        ),
    )
    assert captured_splash_runtimes == []

    # 4. packing=True when Splash kernel lacks segment_ids keeps auto Splash off.
    monkeypatch.setattr(opt_mod, "probe_torchtpu_splash_kernel", lambda: _splash_no_segments)
    captured_splash_runtimes.clear()
    TrainLMTrainer(
        model=LaughLMLoopForCausalLM(_tiny_loop_config(pack_doc_boundary_mask=True, eos_token_id=0)),
        train_dataset=ds,
        runtime=_FakeTPURuntime(),
        args=TrainLMTrainingArguments(
            output_dir=str(tmp_path / "run_no_seg_kernel"),
            sequence_length=128,
            per_device_train_batch_size=1,
            packing=True,
            attn_implementation="auto",
            loss_implementation="model",
            report_to="none",
        ),
    )
    assert captured_splash_runtimes == []


def test_laughlm_loop_forward_never_calls_tensor_item(monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_sched = _tiny_loop_config(
        train_min_loops=1,
        train_max_loops=4,
        num_loop_iterations=2,
        loop_depth_schedule=(2, 4),
    )
    model_sched = LaughLMLoopForCausalLM(cfg_sched)
    model_sched.train()

    cfg_rand = _tiny_loop_config(
        train_min_loops=1,
        train_max_loops=4,
        num_loop_iterations=2,
        loop_depth_schedule=None,
    )
    model_rand = LaughLMLoopForCausalLM(cfg_rand)
    model_rand.train()

    input_ids = torch.randint(1, cfg_sched.vocab_size, (2, 16), dtype=torch.long)

    def _forbid_item(self, *args, **kwargs):
        raise AssertionError("Unexpected Tensor.item() host sync inside loop forward.")

    monkeypatch.setattr(torch.Tensor, "item", _forbid_item)
    out_static = model_sched(input_ids=input_ids, num_loops=3)
    assert out_static.logits.shape == (2, 16, cfg_sched.vocab_size)

    out_sched = model_sched(input_ids=input_ids)
    assert out_sched.logits.shape == (2, 16, cfg_sched.vocab_size)

    out_rand = model_rand(input_ids=input_ids)
    assert out_rand.logits.shape == (2, 16, cfg_rand.vocab_size)


def test_looped_model_defaults_auto_to_ddp_and_warns_on_explicit_fsdp2(
    tmp_path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import trainlm.runtime.distributed_overlap as dist_overlap

    model = LaughLMLoopForCausalLM(_tiny_loop_config())
    assert resolve_distributed_strategy(model, "auto") == "ddp"

    with pytest.warns(RuntimeWarning, match="fsdp2"):
        assert resolve_distributed_strategy(model, "fsdp2") == "fsdp2"

    ddp_calls: list[nn.Module] = []
    fsdp_calls: list[nn.Module] = []
    monkeypatch.setattr(dist_overlap, "_is_distributed_ready", lambda: (True, 8))
    monkeypatch.setattr(
        dist_overlap,
        "apply_distributed_data_parallel",
        lambda m, **kw: (ddp_calls.append(m), (m, dist_overlap.DistributedWrapResult(strategy="ddp", wrapped=True)))[1],
    )
    monkeypatch.setattr(
        dist_overlap,
        "apply_fsdp2_fully_shard",
        lambda m, **kw: (fsdp_calls.append(m), (m, dist_overlap.DistributedWrapResult(strategy="fsdp2", wrapped=True)))[1],
    )

    _, res_auto = prepare_distributed_model(model, strategy="auto")
    assert res_auto.strategy == "ddp"
    assert len(ddp_calls) == 1
    assert fsdp_calls == []

    # TrainLMTrainer with distributed_strategy="fsdp2" on a looped model warns once.
    class _FakeDistRuntime(TorchRuntime):
        def __init__(self) -> None:
            super().__init__(device="cpu", precision="fp32")

        @property
        def is_distributed(self) -> bool:
            return True

        @property
        def world_size(self) -> int:
            return 8

        def prepare_model(self, m):
            return m

    with pytest.warns(RuntimeWarning, match="core_layers"):
        trainer = TrainLMTrainer(
            model=model,
            train_dataset=[{"input_ids": torch.arange(8), "labels": torch.arange(8)}],
            runtime=_FakeDistRuntime(),
            args=TrainLMTrainingArguments(
                output_dir=str(tmp_path / "dist_fsdp"),
                distributed_strategy="fsdp2",
                max_steps=1,
                sequence_length=8,
                per_device_train_batch_size=1,
                report_to="none",
            ),
        )
    assert trainer._distributed_wrap_result.strategy == "fsdp2"
    assert len(fsdp_calls) == 1
