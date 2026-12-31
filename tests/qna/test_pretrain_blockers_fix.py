"""Unit tests covering the 17 pretraining-blocker FIX-* items and carried-over runtime checks."""

from __future__ import annotations

import json
from pathlib import Path
import sys
from unittest.mock import patch

import pytest
import torch
from torch import nn
import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))
if str(REPO_ROOT / "scripts" / "qna") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "scripts" / "qna"))

from trainlm.config import LaughLMLoopConfig, OptimizerConfig, SchedulerConfig
from trainlm.data import PackedBinDataset
from trainlm.data.partition import _global_batch_order
from trainlm.model.trainlm.attention import (
    compute_cu_seqlens_from_doc_ids_host,
    compute_segment_cu_seqlens_static,
)
from trainlm.model.trainlm.loop import LaughLMLoopForCausalLM
from trainlm.model.trainlm.modeling_trainlm import _build_selective_op_save_set
from trainlm.model.trainlm.rotary import TrainLMRotaryEmbedding
from trainlm.optimization.optimizers import (
    HybridMuonAdamW,
    _infer_qkv_split_sizes,
    _is_adamw_no_decay_name,
    _is_muon_excluded_name,
    partition_muon_adamw_parameters,
)
from trainlm.optimization.quantized_training import apply_quantized_training
from trainlm.training.performance import _resolve_hardware_peak
from trainlm.training.scheduler import create_scheduler


def _tiny_loop_config(**overrides) -> LaughLMLoopConfig:
    defaults = dict(
        vocab_size=128,
        hidden_size=64,
        intermediate_size=128,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        num_prelude_layers=1,
        num_core_layers=2,
        num_coda_layers=1,
        num_loop_iterations=4,
        train_min_loops=4,
        train_max_loops=4,
        truncated_bptt_steps=2,
        max_position_embeddings=64,
        rope_theta=10000.0,
        rms_norm_eps=1e-5,
        tie_word_embeddings=True,
        use_qk_norm=True,
        use_attn_output_gate=True,
        use_value_embeddings=True,
        value_embed_dim_mode="kv",
        use_arloop=True,
        arloop_window=3,
        use_input_injection=True,
        pack_doc_boundary_mask=True,
        eos_token_id=2,
        pad_token_id=0,
        bos_token_id=1,
    )
    defaults.update(overrides)
    return LaughLMLoopConfig(**defaults)


def test_fix14_wsd_linear_decay_smooth_and_zero_min_lr():
    cfg_path = REPO_ROOT / "configs" / "qna" / "ablations" / "ablation_d_loop_upgraded.yaml"
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    assert cfg["lr_scheduler_type"] == "wsd"
    assert cfg["min_lr_ratio"] == 0.0
    assert cfg["wsd_stable_fraction"] == pytest.approx(0.89)
    assert cfg["wsd_decay_style"] == "linear"

    p = nn.Parameter(torch.ones(4, 4))
    opt = torch.optim.SGD([p], lr=3e-3)
    sched = create_scheduler(
        opt,
        SchedulerConfig(
            name="wsd",
            horizon_tokens=1000,
            warmup_fraction=0.01,
            stable_fraction=0.89,
            min_lr_ratio=0.0,
            decay_style="linear",
        ),
    )
    # Stable phase stays at 3e-3
    sched.step_tokens(500)
    assert opt.param_groups[0]["lr"] == pytest.approx(3e-3)
    # Midpoint of decay (950/1000) is exactly 1.5e-3 (no ~9-step cliff!)
    sched.step_tokens(950)
    assert opt.param_groups[0]["lr"] == pytest.approx(1.5e-3)
    # End of decay reaches 0.0
    sched.step_tokens(1000)
    assert opt.param_groups[0]["lr"] == pytest.approx(0.0)


def test_fix14_stage1_stage2_configs_and_optimizer_handoff():
    for s1_name, s2_name in (
        ("pretrain_47m_20b_stage1.yaml", "pretrain_47m_20b_stage2_anneal.yaml"),
        ("pretrain_47m_10b_gate_stage1.yaml", "pretrain_47m_10b_gate_stage2_anneal.yaml"),
    ):
        s1 = yaml.safe_load((REPO_ROOT / "configs" / "qna" / s1_name).read_text())
        s2 = yaml.safe_load((REPO_ROOT / "configs" / "qna" / s2_name).read_text())
        assert s1["distributed_strategy"] == "ddp"
        assert s1["cautious_weight_decay"] is True
        assert s1["pin_pre_anneal_checkpoint"]
        assert s2["wsd_stable_fraction"] == 0.0
        assert s2["wsd_decay_ratio"] == pytest.approx(1.0)
        assert s2["min_lr_ratio"] == 0.0
        assert s2["init_optimizer_from"] == s1["pin_pre_anneal_checkpoint"]

    # Stage 1 -> Stage 2 optimizer handoff keeps Muon momentum buffers cleanly
    # while a fresh Stage 2 scheduler starts smoothly at 3e-3 and decays linearly to 0.
    model1 = LaughLMLoopForCausalLM(_tiny_loop_config())
    opt1 = HybridMuonAdamW(model1, lr=3e-3, weight_decay=0.1, cautious_weight_decay=True)
    x = torch.randint(3, 120, (2, 8))
    model1(input_ids=x, labels=x).loss.backward()
    opt1.step()
    saved_opt = opt1.state_dict()
    assert any("momentum_buffer" in st for st in saved_opt["state"].values())

    model2 = LaughLMLoopForCausalLM(_tiny_loop_config())
    model2.load_state_dict(model1.state_dict())
    opt2 = HybridMuonAdamW(model2, lr=3e-3, weight_decay=0.1, cautious_weight_decay=True)
    opt2.load_state_dict(saved_opt)
    sched2 = create_scheduler(
        opt2,
        SchedulerConfig(
            name="wsd",
            horizon_tokens=100,
            warmup_fraction=0.0,
            stable_fraction=0.0,
            decay_ratio=1.0,
            min_lr_ratio=0.0,
            decay_style="linear",
        ),
    )
    assert opt2.param_groups[0]["lr"] == pytest.approx(3e-3)
    sched2.step_tokens(50)
    assert opt2.param_groups[0]["lr"] == pytest.approx(1.5e-3)
    sched2.step_tokens(100)
    assert opt2.param_groups[0]["lr"] == pytest.approx(0.0)


def test_fix15_fix16_optimizer_routing_and_qkv_split():
    assert _is_muon_excluded_name("model.core_layers.0.self_attn.o_gate_proj.weight") is True
    assert _is_adamw_no_decay_name("model.core_layers.0.self_attn.o_gate_proj.weight") is True
    assert _is_muon_excluded_name("model.value_embed_tokens.weight") is True
    assert _is_muon_excluded_name("model.value_embed_proj.weight") is False

    model = LaughLMLoopForCausalLM(_tiny_loop_config())
    muon_params, adamw_params = partition_muon_adamw_parameters(model)
    muon_ids = {id(p) for p in muon_params}
    adamw_ids = {id(p) for p in adamw_params}

    assert id(model.model.value_embed_proj.weight) in muon_ids
    assert id(model.model.value_embed_tokens.weight) in adamw_ids
    o_gate_w = model.model.core_layers[0].self_attn.o_gate_proj.weight
    assert id(o_gate_w) in adamw_ids

    opt = HybridMuonAdamW(model, lr=3e-3, weight_decay=0.1, cautious_weight_decay=True)
    no_decay_groups = [g for g in opt.param_groups if not g["use_muon"] and g["weight_decay"] == 0.0]
    assert len(no_decay_groups) == 1
    assert id(o_gate_w) in {id(p) for p in no_decay_groups[0]["params"]}

    # Verify Q/K/V split helper on a fused GQA module
    class _FakeAttn(nn.Module):
        def __init__(self):
            super().__init__()
            self.num_attention_heads = 4
            self.num_key_value_heads = 2
            self.head_dim = 16
            self.qkv_proj = nn.Linear(64, (4 + 2 + 2) * 16, bias=False)

    fake = _FakeAttn()
    assert _infer_qkv_split_sizes(fake, "qkv_proj.weight", fake.qkv_proj.weight) == (64, 32, 32)
    fake_opt = HybridMuonAdamW(fake, lr=1e-3, weight_decay=0.0)
    assert fake_opt._qkv_split_sizes[id(fake.qkv_proj.weight)] == (64, 32, 32)
    fake.qkv_proj.weight.grad = torch.randn_like(fake.qkv_proj.weight)
    fake_opt.step()
    assert torch.isfinite(fake.qkv_proj.weight).all()


def test_fix17_cwd_cli_and_epoch0_shuffle():
    import train_stage

    args = train_stage.parse_args(["--cautious-weight-decay", "--wsd-decay-ratio", "0.1"])
    assert args.cautious_weight_decay is True
    assert args.wsd_decay_ratio == pytest.approx(0.1)
    assert "cautious_weight_decay" in train_stage._KNOWN_STAGE_YAML_KEYS

    class _FakeShard:
        shard_id = "shard_000"

    class _FakeLayout:
        batches_per_shard = (16,)

    class _FakeReader:
        layout = _FakeLayout()
        shards = (_FakeShard(),)

        def __len__(self) -> int:
            return 16

    order = _global_batch_order(_FakeReader(), (0,), seed=42, epoch=0, split="train")
    assert sorted(order) == list(range(16))
    assert list(order) != list(range(16))


def test_fix11_fix12_fix13_loop_semantics_and_rotary_decode():
    cfg = _tiny_loop_config(kv_cache_mode="shared_last", loop_stochastic_depth=0.25)
    model = LaughLMLoopForCausalLM(cfg)
    model.train()

    # FIX-11: allocate_kv_cache accepts 'shared_last' alias
    kv = model.model.allocate_kv_cache(batch_size=1, max_cache_len=32, kv_cache_mode="shared_last")
    assert kv.kv_cache_mode == "last_loop"

    # FIX-12: input_injection skipped at step_idx == 0; forward + backward run cleanly
    # with arloop depth_history appended after core_layers and TBPTT detached.
    x = torch.tensor([[1, 5, 6, 2, 7, 8, 9, 10]], dtype=torch.long)
    out = model(input_ids=x, labels=x)
    assert torch.isfinite(out.loss)
    out.loss.backward()

    # FIX-13: rotary decode past max_position_embeddings does not raise IndexError
    rope = TrainLMRotaryEmbedding(_tiny_loop_config(max_position_embeddings=8, head_dim=16))
    pos = torch.tensor([[25]], dtype=torch.long)
    cos, sin = rope(torch.zeros(1, 1, 1, 16), pos)
    assert cos.shape == (1, 1, 1, 16)
    assert sin.shape == (1, 1, 1, 16)
    assert torch.isfinite(cos).all()


def test_fix07_host_padded_cu_seqlens_no_nonzero():
    doc_ids = torch.tensor([[0, 0, 0, 1, 1, 2], [0, 0, 1, 1, 1, 1]], dtype=torch.long)
    cu_host, max_seg = compute_cu_seqlens_from_doc_ids_host(doc_ids, max_docs=8)
    assert cu_host.dtype == torch.int32
    assert max_seg == 4
    assert cu_host.tolist() == [0, 3, 5, 6, 8, 12, 12, 12, 12]

    cu_static, static_max = compute_segment_cu_seqlens_static(doc_ids)
    assert cu_static.dtype == torch.int32
    assert static_max == 6
    assert cu_static.tolist() == [0, 3, 5, 6, 8, 12]


def test_fix06_selective_op_save_set_and_fix25_mfu_and_int8_guard():
    save_ops = _build_selective_op_save_set()
    assert len(save_ops) > 0

    pro_bf16, _ = _resolve_hardware_peak(
        device_type="cuda", device_name="NVIDIA RTX PRO 6000 Blackwell Workstation Edition", precision="bf16"
    )
    pro_fp8, _ = _resolve_hardware_peak(
        device_type="cuda", device_name="NVIDIA RTX PRO 6000 Blackwell Workstation Edition", precision="fp8"
    )
    pro_fp4, _ = _resolve_hardware_peak(
        device_type="cuda", device_name="NVIDIA RTX PRO 6000 Blackwell Workstation Edition", precision="fp4"
    )
    rtx_bf16, _ = _resolve_hardware_peak(
        device_type="cuda", device_name="NVIDIA GeForce RTX 5090", precision="bf16"
    )
    rtx_fp8, _ = _resolve_hardware_peak(
        device_type="cuda", device_name="NVIDIA GeForce RTX 5090", precision="fp8"
    )
    rtx_fp4, _ = _resolve_hardware_peak(
        device_type="cuda", device_name="NVIDIA GeForce RTX 5090", precision="fp4"
    )
    assert pro_bf16 == pytest.approx(503.8e12)
    assert pro_fp8 == pytest.approx(1007.6e12)
    assert pro_fp4 == pytest.approx(2015.0e12)
    assert rtx_bf16 == pytest.approx(209.5e12)
    assert rtx_fp8 == pytest.approx(419.0e12)
    assert rtx_fp4 == pytest.approx(1676.0e12)

    m = nn.Sequential(nn.Linear(16, 16))
    with patch("torch.cuda.is_available", return_value=True), patch(
        "torch.cuda.get_device_capability", return_value=(12, 0)
    ):
        with pytest.raises(RuntimeError, match="unsupported on Blackwell SM120"):
            apply_quantized_training(m, mode="int8")


def test_dataclean_explicit_v1_uint16_header_bytes_zero(tmp_path: Path):
    import hashlib
    import numpy as np

    tokens = np.arange(0, 64, dtype=np.uint16)
    bin_path = tmp_path / "train_00000.bin"
    raw = tokens.tobytes()
    bin_path.write_bytes(raw)
    sha = hashlib.sha256(raw).hexdigest()
    manifest = {
        "schema_version": 1,
        "compatibility_profile": "explicit_v1",
        "shard_id": "train_00000",
        "data_path": bin_path.name,
        "token_dtype": "uint16",
        "byte_order": sys.byteorder,
        "header_bytes": 0,
        "token_count": int(tokens.size),
        "token_id_min": int(tokens.min()),
        "token_id_max": int(tokens.max()),
        "file_size_bytes": len(raw),
        "sha256": sha,
        "vocab_size": 16384,
        "documents": {"storage": "unavailable"},
    }
    (tmp_path / "train_00000.manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    ds = PackedBinDataset.from_directory(tmp_path, sequence_length=8)
    sample = next(iter(ds))
    assert sample["input_ids"].shape == (8,)
    assert sample["labels"].shape == (8,)


def test_telemetry_jsonl_non_null_fields(tmp_path: Path):
    import train_stage

    tel_path = tmp_path / "telemetry.jsonl"
    cb = train_stage._TelemetryAndBpbCallback(
        out_root=tmp_path,
        telemetry_path=tel_path,
        bytes_per_token=4.0,
        val_bin_path=None,
        val_utf8_bytes=None,
        seq_len=2048,
        eval_bpb_every_steps=0,
    )

    class _State:
        step = 10
        loss = 5.5

    cb.on_metrics(
        _State(),
        None,
        {
            "loss": 5.5,
            "grad_norm": 0.9,
            "train_tokens_per_second": 100000.0,
            "non_embedding_mfu": 0.45,
            "train_wall_seconds": 1.25,
            "dataloader_wait_seconds": 0.01,
        },
    )
    row = json.loads(tel_path.read_text(encoding="utf-8").strip().splitlines()[-1])
    assert row["tokens_per_sec"] == pytest.approx(100000.0)
    assert row["mfu_bf16_pct"] == pytest.approx(45.0)
    assert row["step_ms_p50"] == pytest.approx(125.0)
