"""Multi-rank FSDP2 + Distributed HybridMuonAdamW + DCP resharding tests."""

from __future__ import annotations

import faulthandler
import os
from pathlib import Path
import signal
import socket

import pytest

torch = pytest.importorskip("torch")
import torch.distributed as dist
import torch.multiprocessing as mp


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _spawn_with_timeout(fn, args: tuple, *, nprocs: int = 2, timeout_s: int = 60) -> None:
    def _on_alarm(signum, frame):
        raise TimeoutError(f"mp.spawn({fn.__name__}) timed out after {timeout_s}s")

    prev_handler = signal.signal(signal.SIGALRM, _on_alarm)
    signal.alarm(timeout_s)
    faulthandler.dump_traceback_later(max(1, timeout_s - 5), repeat=False)
    try:
        mp.spawn(fn, args=args, nprocs=nprocs, join=True)
    finally:
        signal.alarm(0)
        faulthandler.cancel_dump_traceback_later()
        signal.signal(signal.SIGALRM, prev_handler)


def _tiny_qna_config(*, intermediate_size: int = 128):
    from trainlm.config import TrainLMConfig

    return TrainLMConfig(
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        intermediate_size=intermediate_size,
        max_position_embeddings=32,
        tie_word_embeddings=True,
        use_qk_norm=True,
        use_value_residual=True,
        use_attn_output_gate=True,
        deep_init_scale=True,
    )


def _make_muon_optimizer(model):
    from trainlm.optimization.optimizers import HybridMuonAdamW, _is_muon_excluded_name

    muon_params = []
    adam_params = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if p.ndim == 2 and not _is_muon_excluded_name(name):
            muon_params.append(p)
        else:
            adam_params.append(p)
    groups = [
        {"params": muon_params, "use_muon": True, "lr": 1e-3, "weight_decay": 0.01},
        {"params": adam_params, "use_muon": False, "lr": 3e-4, "weight_decay": 0.01},
    ]
    return HybridMuonAdamW(groups)


def _run_1rank_reference(init_state_dict, batches_per_step):
    from trainlm.model.trainlm.modeling_trainlm import TrainLMForCausalLM

    torch.manual_seed(0)
    cfg = _tiny_qna_config()
    model = TrainLMForCausalLM(cfg)
    model.load_state_dict(init_state_dict)
    model.train()
    opt = _make_muon_optimizer(model)

    losses = []
    gnorms = []
    for step_batches in batches_per_step:
        opt.zero_grad(set_to_none=True)
        total_loss = 0.0
        # 4 microbatches total (2 ranks * grad_accum=2)
        for micro_batch in step_batches:
            out = model(input_ids=micro_batch, labels=micro_batch)
            (out.loss / len(step_batches)).backward()
            total_loss += float(out.loss.detach()) / len(step_batches)
        gnorm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
        opt.step()
        losses.append(total_loss)
        gnorms.append(gnorm)
    final_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    return losses, gnorms, final_sd


def _worker_2rank_parity(rank: int, world_size: int, port: int, init_sd, batches_per_step, out_path: str):
    from torch.distributed.checkpoint.state_dict import StateDictOptions, get_model_state_dict
    from trainlm.model.trainlm.modeling_trainlm import TrainLMForCausalLM
    from trainlm.runtime import TorchRuntime, prepare_distributed_model, set_fsdp2_requires_gradient_sync

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)

    runtime = TorchRuntime(device="cpu", precision="fp32", distributed_strategy="fsdp2")
    try:
        cfg = _tiny_qna_config()
        model = TrainLMForCausalLM(cfg)
        model.load_state_dict(init_sd)
        model.train()
        model, wrap_res = prepare_distributed_model(
            model,
            strategy="fsdp2",
            mesh=runtime.dp_mesh,
            reshard_after_forward=False,
        )
        assert wrap_res.strategy == "fsdp2" and wrap_res.wrapped is True
        opt = _make_muon_optimizer(model)

        losses = []
        gnorms = []
        for step_batches in batches_per_step:
            opt.zero_grad(set_to_none=True)
            # Rank 0 takes microbatches [0, 1], Rank 1 takes [2, 3]
            local_micros = step_batches[rank * 2 : (rank + 1) * 2]
            loss_sum = torch.zeros((), dtype=torch.float32)
            for m_idx, micro_batch in enumerate(local_micros):
                set_fsdp2_requires_gradient_sync(model, m_idx == len(local_micros) - 1)
                out = model(input_ids=micro_batch, labels=micro_batch)
                (out.loss / len(local_micros)).backward()
                loss_sum += out.loss.detach() / len(local_micros)
            mean_loss = float(runtime.reduce_mean(loss_sum))
            gnorm_t = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            if hasattr(gnorm_t, "full_tensor"):
                gnorm_t = gnorm_t.full_tensor()
            opt.step()
            losses.append(mean_loss)
            gnorms.append(float(gnorm_t))

        full_sd = get_model_state_dict(
            model,
            options=StateDictOptions(full_state_dict=True, cpu_offload=True),
        )
        if rank == 0:
            torch.save({"losses": losses, "gnorms": gnorms, "state_dict": full_sd}, out_path)
        runtime.barrier("parity-done")
    finally:
        runtime.finalize()


def test_fsdp2_hybrid_muon_1rank_vs_2rank_numerical_parity(tmp_path: Path) -> None:
    if not hasattr(dist, "is_available") or not dist.is_available():
        pytest.skip("torch.distributed unavailable")
    try:
        from torch.distributed.fsdp import fully_shard  # noqa: F401
        from torch.distributed.device_mesh import init_device_mesh  # noqa: F401
    except ImportError:
        pytest.skip("FSDP2 / DeviceMesh unavailable in this PyTorch build")

    from trainlm.model.trainlm.modeling_trainlm import TrainLMForCausalLM

    torch.manual_seed(123)
    init_model = TrainLMForCausalLM(_tiny_qna_config())
    init_sd = {k: v.detach().cpu().clone() for k, v in init_model.state_dict().items()}
    batches_per_step = [
        [torch.randint(0, 128, (2, 16)) for _ in range(4)]
        for _ in range(5)
    ]

    ref_losses, ref_gnorms, ref_sd = _run_1rank_reference(init_sd, batches_per_step)
    out_file = str(tmp_path / "rank0_parity.pt")
    port = _find_free_port()
    _spawn_with_timeout(
        _worker_2rank_parity,
        args=(2, port, init_sd, batches_per_step, out_file),
        nprocs=2,
    )
    dist_res = torch.load(out_file, map_location="cpu", weights_only=False)
    for l_ref, l_dist in zip(ref_losses, dist_res["losses"]):
        assert l_dist == pytest.approx(l_ref, rel=1e-4, abs=1e-4)
    for g_ref, g_dist in zip(ref_gnorms, dist_res["gnorms"]):
        assert g_dist == pytest.approx(g_ref, rel=1e-4, abs=1e-4)
    for key, val in ref_sd.items():
        assert torch.allclose(dist_res["state_dict"][key], val, rtol=1e-4, atol=1e-4), f"Mismatch in {key}"


def _worker_uneven_shard(rank: int, world_size: int, port: int):
    from trainlm.model.trainlm.modeling_trainlm import TrainLMForCausalLM
    from trainlm.runtime import TorchRuntime, prepare_distributed_model

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)

    runtime = TorchRuntime(device="cpu", precision="fp32", distributed_strategy="fsdp2")
    try:
        model = TrainLMForCausalLM(_tiny_qna_config(intermediate_size=131))
        model.train()
        model, _ = prepare_distributed_model(
            model, strategy="fsdp2", mesh=runtime.dp_mesh, reshard_after_forward=True
        )
        opt = _make_muon_optimizer(model)
        for step in range(3):
            opt.zero_grad(set_to_none=True)
            x = torch.randint(0, 128, (2, 12))
            loss = model(input_ids=x, labels=x).loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            assert torch.isfinite(loss)
        runtime.barrier("uneven-done")
    finally:
        runtime.finalize()


def test_fsdp2_distributed_muon_uneven_shard_safety() -> None:
    if not hasattr(dist, "is_available") or not dist.is_available():
        pytest.skip("torch.distributed unavailable")
    try:
        from torch.distributed.fsdp import fully_shard  # noqa: F401
    except ImportError:
        pytest.skip("FSDP2 unavailable")

    port = _find_free_port()
    _spawn_with_timeout(_worker_uneven_shard, args=(2, port), nprocs=2)


def test_packed_bin_dataset_disjoint_ranks(tmp_path: Path) -> None:
    from trainlm.data import PackedBinDataset
    from trainlm.data.writer import write_packed_binary_shard

    docs = [[(i * 17 + j) % 128 for j in range(16)] for i in range(64)]
    write_packed_binary_shard(
        docs,
        tmp_path,
        shard_id="shard_00000",
        vocab_size=128,
    )
    ds0 = PackedBinDataset.from_directory(tmp_path, sequence_length=16, rank=0, world_size=2)
    ds1 = PackedBinDataset.from_directory(tmp_path, sequence_length=16, rank=1, world_size=2)
    rows0 = [tuple(item["input_ids"].tolist()) for item in ds0]
    rows1 = [tuple(item["input_ids"].tolist()) for item in ds1]
    assert len(rows0) > 0
    assert len(rows0) == len(rows1)
    assert set(rows0).isdisjoint(set(rows1))


def _worker_dcp_save_2rank(rank: int, world_size: int, port: int, shard_dir: str, out_dir: str):
    from trainlm import PackedBinDataset, TrainLMTrainer, TrainLMTrainingArguments
    from trainlm.model.trainlm.modeling_trainlm import TrainLMForCausalLM

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)

    model = TrainLMForCausalLM(_tiny_qna_config())
    ds = PackedBinDataset.from_directory(shard_dir, sequence_length=16, rank=rank, world_size=world_size)
    args = TrainLMTrainingArguments(
        output_dir=out_dir,
        max_steps=2,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=1,
        sequence_length=16,
        optim="muon",
        distributed_strategy="fsdp2",
        save_strategy="steps",
        save_steps=2,
        async_checkpoint=False,
        logging_steps=1,
        torch_compile=False,
        bf16=False,
    )
    trainer = TrainLMTrainer(model=model, args=args, train_dataset=ds)
    try:
        trainer.train()
    finally:
        trainer.runtime.finalize()


def test_fsdp2_dcp_topology_reshard_2_to_1(tmp_path: Path) -> None:
    if not hasattr(dist, "is_available") or not dist.is_available():
        pytest.skip("torch.distributed unavailable")
    try:
        import torch.distributed.checkpoint as dcp  # noqa: F401
        from torch.distributed.fsdp import fully_shard  # noqa: F401
    except ImportError:
        pytest.skip("FSDP2 / DCP unavailable")

    from trainlm import PackedBinDataset, TrainLMTrainer, TrainLMTrainingArguments
    from trainlm.model.trainlm.modeling_trainlm import TrainLMForCausalLM

    shard_dir = tmp_path / "shards"
    out_dir = tmp_path / "run"
    docs = [[(i * 13 + j) % 128 for j in range(16)] for i in range(64)]
    from trainlm.data.writer import write_packed_binary_shard

    write_packed_binary_shard(
        docs,
        shard_dir,
        shard_id="shard_00000",
        vocab_size=128,
    )
    port = _find_free_port()
    _spawn_with_timeout(
        _worker_dcp_save_2rank,
        args=(2, port, str(shard_dir), str(out_dir)),
        nprocs=2,
    )
    ckpt_dir = out_dir / "checkpoint-2"
    assert (ckpt_dir / "dcp").is_dir()
    assert (ckpt_dir / "trainer_meta.pt").is_file()

    # Resume on world_size=1 and train 2 more steps (total step=4)
    def _on_resume_alarm(signum, frame):
        raise TimeoutError("DCP resume timed out after 60s")

    prev_handler = signal.signal(signal.SIGALRM, _on_resume_alarm)
    signal.alarm(60)
    faulthandler.dump_traceback_later(55, repeat=False)
    try:
        os.environ["WORLD_SIZE"] = "1"
        os.environ["RANK"] = "0"
        os.environ["LOCAL_RANK"] = "0"
        model1 = TrainLMForCausalLM(_tiny_qna_config())
        ds1 = PackedBinDataset.from_directory(shard_dir, sequence_length=16, rank=0, world_size=1)
        args1 = TrainLMTrainingArguments(
            output_dir=str(out_dir),
            max_steps=4,
            per_device_train_batch_size=2,
            gradient_accumulation_steps=1,
            sequence_length=16,
            optim="muon",
            distributed_strategy="none",
            logging_steps=1,
            torch_compile=False,
            bf16=False,
        )
        trainer1 = TrainLMTrainer(model=model1, args=args1, train_dataset=ds1)
        state = trainer1.train(resume_from_checkpoint=str(ckpt_dir))
        assert state.step == 4
    finally:
        signal.alarm(0)
        faulthandler.cancel_dump_traceback_later()
        signal.signal(signal.SIGALRM, prev_handler)


def _worker_base_model_direct(rank: int, world_size: int, port: int):
    from torch.distributed.tensor import DTensor
    from trainlm.model.trainlm.modeling_trainlm import TrainLMForCausalLM
    from trainlm.runtime import TorchRuntime, prepare_distributed_model, set_fsdp2_requires_gradient_sync

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)

    runtime = TorchRuntime(device="cpu", precision="fp32", distributed_strategy="fsdp2")
    try:
        model = TrainLMForCausalLM(_tiny_qna_config())
        model.train()
        model, res = prepare_distributed_model(
            model, strategy="fsdp2", mesh=runtime.dp_mesh, reshard_after_forward=False
        )
        assert res.wrapped
        assert all(isinstance(p, DTensor) for p in model.parameters())
        set_fsdp2_requires_gradient_sync(model, True)
        x = torch.randint(0, 128, (2, 12))
        # Bypass the outer wrapper's pre-forward hook, as task training views do.
        out = model.model(input_ids=x)
        hidden = out[0] if isinstance(out, (tuple, list)) else out.last_hidden_state
        hidden.float().pow(2).mean().backward()
        assert any(p.grad is not None for p in model.parameters())
        runtime.barrier("base-direct-done")
    finally:
        runtime.finalize()


def test_fsdp2_base_model_direct_forward_backward() -> None:
    if not hasattr(dist, "is_available") or not dist.is_available():
        pytest.skip("torch.distributed unavailable")
    try:
        from torch.distributed.fsdp import fully_shard  # noqa: F401
    except ImportError:
        pytest.skip("FSDP2 unavailable")
    port = _find_free_port()
    _spawn_with_timeout(_worker_base_model_direct, args=(2, port), nprocs=2)


def _worker_chunked_loss(rank: int, world_size: int, port: int, tie: bool):
    from torch.distributed.tensor import DTensor
    from trainlm.model.trainlm.modeling_trainlm import TrainLMForCausalLM
    from trainlm.runtime import TorchRuntime, prepare_distributed_model
    from trainlm.tasks.chunked_loss import chunked_linear_causal_cross_entropy

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)

    runtime = TorchRuntime(device="cpu", precision="fp32", distributed_strategy="fsdp2")
    try:
        cfg = _tiny_qna_config()
        cfg.tie_word_embeddings = tie
        model = TrainLMForCausalLM(cfg)
        model.train()
        model, _ = prepare_distributed_model(
            model, strategy="fsdp2", mesh=runtime.dp_mesh, reshard_after_forward=False
        )
        x = torch.randint(0, 128, (2, 12))
        out = model.model(input_ids=x)
        hidden = out[0] if isinstance(out, (tuple, list)) else out.last_hidden_state
        loss, _ = chunked_linear_causal_cross_entropy(
            hidden, model.lm_head.weight, x, chunk_size=8
        )
        assert torch.isfinite(loss)
        loss.backward()
        head_grad = model.lm_head.weight.grad
        assert head_grad is not None
        if not tie:
            assert isinstance(head_grad, DTensor)
        runtime.barrier("chunked-loss-done")
    finally:
        runtime.finalize()


@pytest.mark.parametrize("tie", [True, False])
def test_fsdp2_chunked_loss_with_sharded_lm_head(tie: bool) -> None:
    if not hasattr(dist, "is_available") or not dist.is_available():
        pytest.skip("torch.distributed unavailable")
    try:
        from torch.distributed.fsdp import fully_shard  # noqa: F401
    except ImportError:
        pytest.skip("FSDP2 unavailable")
    port = _find_free_port()
    _spawn_with_timeout(_worker_chunked_loss, args=(2, port, tie), nprocs=2)


def _worker_dcp_helpers(rank: int, world_size: int, port: int, root: str):
    import torch.distributed.checkpoint as dcp  # noqa: F401
    from trainlm.runtime import TorchRuntime
    from trainlm.runtime.distributed_checkpoint import (
        load_distributed_checkpoint,
        save_distributed_checkpoint,
        wait_for_checkpoint_future,
    )

    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world_size)

    runtime = TorchRuntime(device="cpu", precision="fp32", distributed_strategy="fsdp2")
    try:
        future = None
        for mode, use_async in (("sync", False), ("async", True)):
            state = {"w": torch.full((4, 4), 3.0 if use_async else 1.0)}
            target = Path(root) / mode / "dcp"
            # Second call awaits the first future before starting.
            future = save_distributed_checkpoint(
                state, target, async_save=use_async, previous_future=future
            )
            wait_for_checkpoint_future(future)
            future = None
            loaded = {"w": torch.zeros(4, 4)}
            load_distributed_checkpoint(loaded, target)
            assert torch.equal(loaded["w"], state["w"])
        runtime.barrier("dcp-helpers-done")
    finally:
        runtime.finalize()


def test_dcp_helpers_sync_and_async_2rank(tmp_path: Path) -> None:
    if not hasattr(dist, "is_available") or not dist.is_available():
        pytest.skip("torch.distributed unavailable")
    try:
        import torch.distributed.checkpoint as dcp  # noqa: F401
    except ImportError:
        pytest.skip("DCP unavailable")
    port = _find_free_port()
    _spawn_with_timeout(_worker_dcp_helpers, args=(2, port, str(tmp_path)), nprocs=2)


def test_auto_strategy_resolves_to_ddp_when_distributed(monkeypatch) -> None:
    import torch.nn as nn
    import trainlm.runtime.distributed_overlap as dist_overlap

    monkeypatch.setattr(dist_overlap, "_is_distributed_ready", lambda: (True, 2))
    assert dist_overlap.resolve_distributed_strategy(nn.Linear(4, 4), "auto") == "ddp"
    assert dist_overlap.resolve_distributed_strategy(nn.Linear(4, 4), "fsdp2") == "fsdp2"
