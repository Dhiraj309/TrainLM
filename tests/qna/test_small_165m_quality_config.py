"""Verification tests for trainlm_small_165m quality defaults and 7B-token cosine scheduling."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load_train_stage():
    spec = importlib.util.spec_from_file_location(
        "qna_train_stage_quality", ROOT / "scripts" / "qna" / "train_stage.py"
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_small_165m_preset_quality_flags() -> None:
    from trainlm.qna.presets import build_qna_model_config

    cfg = build_qna_model_config("trainlm_small_165m")
    assert cfg.vocab_size == 32768
    assert cfg.hidden_size == 768
    assert cfg.num_hidden_layers == 22
    assert cfg.num_attention_heads == 6
    assert cfg.num_key_value_heads == 2
    assert cfg.intermediate_size == 2048
    assert cfg.tie_word_embeddings is True
    assert cfg.use_qk_norm is True
    assert cfg.use_value_residual is True
    assert cfg.use_attn_output_gate is True
    assert cfg.deep_init_scale is True
    assert cfg.rope_theta == 100000.0


def test_stage1_7b_yaml_and_cli_overrides() -> None:
    mod = _load_train_stage()
    cfg = mod.load_stage_yaml(ROOT / "configs" / "qna" / "stage1_small_165m_7b.yaml")
    args = mod.build_stage_training_arguments(
        cfg,
        output_dir="/tmp/test_7b_out",
        accel_kind="cuda",
        arch_preset="trainlm_small_165m",
        stage="stage1",
        world_size=4,
    )
    assert args.max_tokens == 7_000_000_000
    assert args.lr_scheduler_type == "cosine"
    assert args.min_lr_ratio == pytest.approx(0.1)
    assert args.z_loss_weight == pytest.approx(1e-4)
    assert args.weight_decay == pytest.approx(0.1)
    assert args.learning_rate == pytest.approx(0.0025)
    # 4 GPUs * 8 * 2 * 2048 = 131,072 tok/step -> 53,406 steps * 0.025 = 1,335 warmup steps
    assert args.warmup_steps == 1335

    parsed = mod.parse_args(
        [
            "--lr-scheduler-type",
            "cosine",
            "--warmup-ratio",
            "0.025",
            "--min-lr-ratio",
            "0.1",
            "--weight-decay",
            "0.1",
            "--z-loss-weight",
            "0.0001",
            "--muon-lr",
            "0.0025",
            "--adamw-lr",
            "0.0003",
        ]
    )
    assert parsed.lr_scheduler_type == "cosine"
    assert parsed.warmup_ratio == pytest.approx(0.025)
    assert parsed.min_lr_ratio == pytest.approx(0.1)
    assert parsed.weight_decay == pytest.approx(0.1)
    assert parsed.z_loss_weight == pytest.approx(1e-4)
    assert parsed.learning_rate == pytest.approx(0.0025)
    assert parsed.adamw_lr == pytest.approx(0.0003)


def test_cosine_scheduler_derives_horizon_from_max_tokens_and_10step_smoke(
    tmp_path: Path,
) -> None:
    torch = pytest.importorskip("torch")
    from trainlm import TrainLMTrainer, TrainLMTrainingArguments
    from trainlm.model.trainlm.modeling_trainlm import TrainLMForCausalLM
    from trainlm.qna.presets import build_qna_model_config

    # Verify cosine horizon_steps scales to 7B tokens even when max_steps=None
    cfg_small = build_qna_model_config("trainlm_small_165m")
    # Use a tiny model for fast 10-step CPU smoke forward+backward+checkpoint
    tiny_cfg = build_qna_model_config(
        "trainlm_small_165m",
        vocab_size=128,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=32,
        intermediate_size=128,
        max_position_embeddings=32,
    )
    assert tiny_cfg.use_qk_norm is True
    assert tiny_cfg.use_value_residual is True
    assert tiny_cfg.rope_theta == 100000.0
    assert cfg_small.rope_theta == 100000.0

    model = TrainLMForCausalLM(tiny_cfg)
    ds = [{"input_ids": torch.randint(0, 128, (32,)), "labels": torch.randint(0, 128, (32,))} for _ in range(32)]
    args_7b_sched = TrainLMTrainingArguments(
        output_dir=str(tmp_path / "sched_check"),
        per_device_train_batch_size=8,
        gradient_accumulation_steps=2,
        sequence_length=2048,
        max_tokens=7_000_000_000,
        lr_scheduler_type="cosine",
        warmup_steps=1335,
        min_lr_ratio=0.1,
        optim="muon",
        learning_rate=0.0025,
        muon_adamw_lr=0.0003,
        z_loss_weight=1e-4,
        torch_compile=False,
        bf16=False,
    )
    trainer_sched = TrainLMTrainer(model=model, args=args_7b_sched, train_dataset=ds)
    sched_cfg = trainer_sched._scheduler_config()
    # Single-process 8 * 2 * 2048 = 32,768 tok/step -> ceil(7B / 32768) = 213,624
    assert sched_cfg.horizon_steps == 213624
    assert sched_cfg.warmup_steps == 1335
    assert sched_cfg.min_lr_ratio == pytest.approx(0.1)

    # 10-step forward + backward + checkpoint save/reload smoke
    args_smoke = TrainLMTrainingArguments(
        output_dir=str(tmp_path / "smoke"),
        max_steps=10,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=1,
        sequence_length=32,
        lr_scheduler_type="cosine",
        warmup_steps=2,
        min_lr_ratio=0.1,
        optim="muon",
        learning_rate=0.0025,
        muon_adamw_lr=0.0003,
        z_loss_weight=1e-4,
        save_strategy="steps",
        save_steps=5,
        logging_steps=5,
        torch_compile=False,
        bf16=False,
    )
    trainer = TrainLMTrainer(model=model, args=args_smoke, train_dataset=ds)
    state = trainer.train()
    assert state.step == 10
    assert (tmp_path / "smoke" / "checkpoint-10" / "trainer_state.pt").is_file()

    # Reload checkpoint and run 2 more steps
    model2 = TrainLMForCausalLM(tiny_cfg)
    args_resume = TrainLMTrainingArguments(
        output_dir=str(tmp_path / "smoke"),
        max_steps=12,
        per_device_train_batch_size=2,
        gradient_accumulation_steps=1,
        sequence_length=32,
        lr_scheduler_type="cosine",
        warmup_steps=2,
        min_lr_ratio=0.1,
        optim="muon",
        learning_rate=0.0025,
        muon_adamw_lr=0.0003,
        z_loss_weight=1e-4,
        torch_compile=False,
        bf16=False,
    )
    trainer2 = TrainLMTrainer(model=model2, args=args_resume, train_dataset=ds)
    state2 = trainer2.train(resume_from_checkpoint="latest")
    assert state2.step == 12
