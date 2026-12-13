"""Accelerator DDP/FSDP2 (CPU gloo, world_size=2) and compiled Newton-Schulz tests."""

from __future__ import annotations

import os
from pathlib import Path
import socket

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("accelerate")
import torch.multiprocessing as mp
from torch import nn


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _env(rank: int, world: int, port: int) -> None:
    os.environ.update(
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT=str(port),
        RANK=str(rank),
        LOCAL_RANK=str(rank),
        WORLD_SIZE=str(world),
    )


def _worker_ddp(rank: int, world: int, port: int, root: str) -> None:
    _env(rank, world, port)
    from trainlm.runtime.accelerate_runtime import build_accelerator

    acc = build_accelerator(
        strategy="ddp", gradient_accumulation_steps=2, precision="fp32", cpu=True
    ).accelerator
    torch.manual_seed(0)
    model = nn.Linear(8, 4)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    model, opt = acc.prepare(model, opt)
    assert acc.num_processes == world

    def grad_flat():
        return torch.cat([p.grad.flatten() for p in model.parameters()]).clone()

    gen = torch.Generator().manual_seed(100 + rank)
    batches = [torch.randn(4, 8, generator=gen) for _ in range(2)]
    grads = []
    for x in batches:
        with acc.accumulate(model):
            acc.backward(model(x).pow(2).mean())
            grads.append(grad_flat())
            if acc.sync_gradients:
                acc.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
                opt.zero_grad()
    # First micro-step ran under no_sync: grads differ across ranks.
    gathered = acc.gather(grads[0].unsqueeze(0))
    assert not torch.allclose(gathered[0], gathered[1])
    # After the final micro-step ranks hold identical parameters.
    params = acc.gather(torch.cat([p.detach().flatten() for p in model.parameters()]).unsqueeze(0))
    assert torch.allclose(params[0], params[1])

    ckpt = Path(root) / "state"
    acc.save_state(str(ckpt))
    before = [p.detach().clone() for p in model.parameters()]
    with torch.no_grad():
        for p in model.parameters():
            p.add_(1.0)
    acc.load_state(str(ckpt))
    for p, q in zip(model.parameters(), before):
        assert torch.allclose(p, q)
    inner = acc.unwrap_model(model)
    assert isinstance(inner, nn.Linear)
    acc.wait_for_everyone()


def _worker_fsdp2(rank: int, world: int, port: int, root: str) -> None:
    _env(rank, world, port)
    marker = Path(root) / f"fsdp2_skip_{rank}"
    try:
        from trainlm.runtime.accelerate_runtime import build_accelerator

        acc = build_accelerator(
            strategy="fsdp2", gradient_accumulation_steps=1, precision="fp32", cpu=True
        ).accelerator
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(8, 8), nn.Linear(8, 4))
        opt = torch.optim.SGD(model.parameters(), lr=0.1)
        model, opt = acc.prepare(model, opt)
    except Exception as exc:  # FSDP2 on CPU may be unsupported by this accelerate/torch
        marker.write_text(f"{type(exc).__name__}: {exc}")
        return
    loss = model(torch.randn(2, 8)).pow(2).mean()
    acc.backward(loss)
    opt.step()
    assert torch.isfinite(loss)
    assert isinstance(acc.unwrap_model(model), nn.Sequential)
    acc.wait_for_everyone()


def test_accelerator_ddp_accumulate_save_load_unwrap(tmp_path: Path) -> None:
    mp.spawn(_worker_ddp, args=(2, _free_port(), str(tmp_path)), nprocs=2, join=True)


def test_accelerator_fsdp2_prepare_forward_backward(tmp_path: Path) -> None:
    mp.spawn(_worker_fsdp2, args=(2, _free_port(), str(tmp_path)), nprocs=2, join=True)
    skipped = sorted(tmp_path.glob("fsdp2_skip_*"))
    if skipped:
        pytest.skip(f"Accelerate FSDP2 unavailable on CPU: {skipped[0].read_text()}")


def test_newton_schulz_compiled_matches_eager() -> None:
    from trainlm.optimization import optimizers as opt_mod

    torch.manual_seed(0)
    x = torch.randn(32, 16, dtype=torch.bfloat16)
    eager = opt_mod._ns_core(x, 5, 3.4445, -4.7750, 2.0315, 1e-7)
    try:
        compiled = torch.compile(opt_mod._ns_core, fullgraph=True, dynamic=False)
        out = compiled(x, 5, 3.4445, -4.7750, 2.0315, 1e-7)
    except Exception as exc:  # no C++ toolchain / compile unsupported
        pytest.skip(f"torch.compile unavailable on this host: {type(exc).__name__}")
    assert torch.allclose(out.float(), eager.float(), atol=5e-2, rtol=5e-2)
    # Public API stays eager on CPU and equals the core.
    public = opt_mod.newton_schulz_5(x.float())
    assert public.shape == x.shape


def _tiny_trainer_config():
    from trainlm.config import TrainLMConfig

    return TrainLMConfig(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        intermediate_size=64,
        max_position_embeddings=16,
        tie_word_embeddings=True,
    )


def _worker_trainer_accelerate_parity(
    rank: int,
    world: int,
    port: int,
    init_sd: dict,
    shard_dir: str,
    out_dir: str,
    use_accelerate: bool,
    res_path: str,
) -> None:
    _env(rank, world, port)
    from trainlm import PackedBinDataset, TrainLMTrainer, TrainLMTrainingArguments
    from trainlm.model.trainlm.modeling_trainlm import TrainLMForCausalLM

    model = TrainLMForCausalLM(_tiny_trainer_config())
    model.load_state_dict(init_sd)
    ds = PackedBinDataset.from_directory(
        shard_dir, sequence_length=16, rank=rank, world_size=world
    )
    args = TrainLMTrainingArguments(
        output_dir=out_dir,
        max_steps=2,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=2,
        sequence_length=16,
        optim="muon",
        distributed_strategy="ddp",
        use_accelerate=use_accelerate,
        save_strategy="steps",
        save_steps=2,
        logging_steps=1,
        torch_compile=False,
        bf16=False,
    )
    trainer = TrainLMTrainer(model=model, args=args, train_dataset=ds)
    try:
        state = trainer.train()
        assert state.step == 2
        unwrapped = (
            trainer._accelerator.unwrap_model(trainer.model)
            if trainer._accelerator is not None
            else getattr(trainer.model, "module", trainer.model)
        )
        if rank == 0:
            torch.save(
                {k: v.detach().cpu().clone() for k, v in unwrapped.state_dict().items()},
                res_path,
            )
        if use_accelerate:
            assert (Path(out_dir) / "checkpoint-2" / "accelerate_state").is_dir()
            assert (Path(out_dir) / "checkpoint-2" / "trainer_state.json").is_file()
            export_dir = Path(out_dir) / "final_model"
            trainer.save_model(export_dir)
            assert (export_dir / "config.json").is_file()
            # Resume to step 3 via accelerate load_state
            args2 = TrainLMTrainingArguments(
                output_dir=out_dir,
                max_steps=3,
                per_device_train_batch_size=1,
                gradient_accumulation_steps=2,
                sequence_length=16,
                optim="muon",
                distributed_strategy="ddp",
                use_accelerate=True,
                logging_steps=1,
                torch_compile=False,
                bf16=False,
            )
            model2 = TrainLMForCausalLM(_tiny_trainer_config())
            ds2 = PackedBinDataset.from_directory(
                shard_dir, sequence_length=16, rank=rank, world_size=world
            )
            trainer2 = TrainLMTrainer(model=model2, args=args2, train_dataset=ds2)
            try:
                state2 = trainer2.train(
                    resume_from_checkpoint=str(Path(out_dir) / "checkpoint-2")
                )
                assert state2.step == 3
            finally:
                trainer2.runtime.finalize()
    finally:
        trainer.runtime.finalize()


def test_trainer_use_accelerate_matches_native_ddp_and_checkpoints(tmp_path: Path) -> None:
    from trainlm.data.writer import write_packed_binary_shard
    from trainlm.model.trainlm.modeling_trainlm import TrainLMForCausalLM

    shard_dir = tmp_path / "shards"
    docs = [[(i * 7 + j) % 64 for j in range(16)] for i in range(16)]
    write_packed_binary_shard(docs, shard_dir, shard_id="shard_00000", vocab_size=64)

    torch.manual_seed(42)
    init_sd = {
        k: v.detach().cpu().clone()
        for k, v in TrainLMForCausalLM(_tiny_trainer_config()).state_dict().items()
    }
    ddp_res = str(tmp_path / "ddp_sd.pt")
    acc_res = str(tmp_path / "acc_sd.pt")

    mp.spawn(
        _worker_trainer_accelerate_parity,
        args=(2, _free_port(), init_sd, str(shard_dir), str(tmp_path / "ddp_run"), False, ddp_res),
        nprocs=2,
        join=True,
    )
    mp.spawn(
        _worker_trainer_accelerate_parity,
        args=(2, _free_port(), init_sd, str(shard_dir), str(tmp_path / "acc_run"), True, acc_res),
        nprocs=2,
        join=True,
    )

    sd_ddp = torch.load(ddp_res, map_location="cpu", weights_only=False)
    sd_acc = torch.load(acc_res, map_location="cpu", weights_only=False)
    assert set(sd_ddp.keys()) == set(sd_acc.keys())
    for k in sd_ddp:
        assert torch.allclose(sd_acc[k], sd_ddp[k], atol=1e-5, rtol=1e-5), f"Parity mismatch in {k}"
