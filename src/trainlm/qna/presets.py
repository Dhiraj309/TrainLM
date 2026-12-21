"""Model presets, weights-only cross-device loading, and RoPE context extension."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from trainlm.config import LaughLMLoopConfig, TrainLMConfig

QNA_ARCH_PRESETS = (
    "trainlm_qna_85m",
    "laughlm_micro_44m",
    "trainlm_small_165m",
    "trainlm_medium_385m",
    "trainlm_big_1b",
    "trainlm_coder_4b",
)

DEFAULT_PRESET_VOCAB_SIZES: dict[str, int] = {
    "trainlm_qna_85m": 16384,
    "laughlm_micro_44m": 16384,
    "trainlm_small_165m": 32768,
    "trainlm_medium_385m": 32768,
    "trainlm_big_1b": 32768,
    "trainlm_coder_4b": 32768,
}

PRESET_STAGE_LR_DEFAULTS: dict[str, dict[str, float]] = {
    "trainlm_qna_85m": {"stage1": 0.003, "stage2": 0.0015, "stage3": 0.0002},
    "laughlm_micro_44m": {"stage1": 0.003, "stage2": 0.0015, "stage3": 0.0002},
    "trainlm_small_165m": {"stage1": 0.0025, "stage2": 0.0012, "stage3": 0.00015},
    "trainlm_medium_385m": {"stage1": 0.0018, "stage2": 0.0009, "stage3": 0.00012},
    "trainlm_big_1b": {"stage1": 0.0012, "stage2": 0.0006, "stage3": 0.00008},
    "trainlm_coder_4b": {"stage1": 0.0008, "stage2": 0.0004, "stage3": 0.00005},
}


def resolve_stage_preset_learning_rate(arch_preset: str, stage: str) -> float | None:
    """Return scale-aware Muon+AdamW peak LR for ``(arch_preset, stage)``."""
    stage_map = PRESET_STAGE_LR_DEFAULTS.get(arch_preset)
    if stage_map is None:
        return None
    return stage_map.get(stage)


def resolve_preset_vocab_size(
    arch_preset: str,
    vocab_size: int | None = None,
) -> int:
    """Return explicit vocab_size or the preset's native vocab size (16k vs 32k)."""
    if vocab_size is not None:
        return int(vocab_size)
    if arch_preset not in DEFAULT_PRESET_VOCAB_SIZES:
        raise ValueError(
            f"Unsupported arch_preset {arch_preset!r}; expected one of {QNA_ARCH_PRESETS}."
        )
    return int(DEFAULT_PRESET_VOCAB_SIZES[arch_preset])


def build_qna_model_config(
    arch_preset: str = "trainlm_qna_85m",
    *,
    vocab_size: int | None = None,
    max_position_embeddings: int = 2048,
    rope_theta: float | None = None,
    pack_doc_boundary_mask: bool = False,
    use_attn_output_gate: bool | None = None,
    use_pallas_recurrent_norm: bool = True,
    **overrides: Any,
) -> TrainLMConfig:
    """Build a 128-aligned dense or looped TrainLM configuration from a preset name."""
    resolved_vocab = resolve_preset_vocab_size(arch_preset, vocab_size)
    common_kwargs: dict[str, Any] = {
        "vocab_size": resolved_vocab,
        "max_position_embeddings": int(max_position_embeddings),
        "pack_doc_boundary_mask": bool(pack_doc_boundary_mask),
    }
    if rope_theta is not None:
        common_kwargs["rope_theta"] = float(rope_theta)
    if use_attn_output_gate is not None:
        common_kwargs["use_attn_output_gate"] = bool(use_attn_output_gate)
    common_kwargs.update(overrides)

    if arch_preset == "trainlm_qna_85m":
        return TrainLMConfig.trainlm_qna_85m(**common_kwargs)
    if arch_preset == "trainlm_small_165m":
        return TrainLMConfig.trainlm_small_165m(**common_kwargs)
    if arch_preset == "trainlm_medium_385m":
        return TrainLMConfig.trainlm_medium_385m(**common_kwargs)
    if arch_preset == "trainlm_big_1b":
        return TrainLMConfig.trainlm_big_1b(**common_kwargs)
    if arch_preset == "trainlm_coder_4b":
        return TrainLMConfig.trainlm_coder_4b(**common_kwargs)
    if arch_preset == "laughlm_micro_44m":
        defaults: dict[str, Any] = {
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "use_qk_norm": True,
            "use_value_residual": True,
            "deep_init_scale": True,
            "use_pallas_recurrent_norm": bool(use_pallas_recurrent_norm),
        }
        if "qk_norm" in common_kwargs:
            defaults["use_qk_norm"] = bool(common_kwargs.pop("qk_norm"))
        defaults.update(common_kwargs)
        return LaughLMLoopConfig.laughlm_micro_44m(**defaults)
    raise ValueError(
        f"Unsupported arch_preset {arch_preset!r}; expected one of {QNA_ARCH_PRESETS}."
    )


def apply_context_extension_overrides(
    model: Any,
    *,
    max_position_embeddings: int | None = None,
    rope_theta: float | None = None,
) -> Any:
    """Update ``max_position_embeddings`` (extending only) and live RoPE ``rope_theta`` modules cleanly."""
    if max_position_embeddings is not None:
        existing_max_pos = getattr(getattr(model, "config", None), "max_position_embeddings", None)
        target_max_pos = int(max_position_embeddings)
        if existing_max_pos is None or target_max_pos > int(existing_max_pos):
            model.config.max_position_embeddings = target_max_pos
    effective_theta = (
        float(rope_theta)
        if rope_theta is not None
        else getattr(getattr(model, "config", None), "rope_theta", None)
    )
    if effective_theta is not None:
        theta = float(effective_theta)
        model.config.rope_theta = theta
        for module in model.modules():
            if hasattr(module, "rope_theta"):
                module.rope_theta = theta
    return model


def _load_state_dict_from_file(path: Path) -> dict[str, Any]:
    import torch

    if path.suffix == ".safetensors":
        try:
            from safetensors.torch import load_file
        except ImportError as exc:
            raise RuntimeError(
                "Loading '.safetensors' checkpoints requires the 'safetensors' package."
            ) from exc
        raw = load_file(str(path), device="cpu")
    else:
        raw = torch.load(path, map_location="cpu", weights_only=False)
        if isinstance(raw, dict) and isinstance(raw.get("model"), dict):
            raw = raw["model"]
    if not isinstance(raw, dict):
        raise ValueError(f"Unsupported checkpoint state_dict payload in {path}.")
    return {
        k.removeprefix("_orig_mod.").removeprefix("module."): v
        for k, v in raw.items()
    }


def _read_checkpoint_config_metadata(config_file: Path) -> dict[str, Any]:
    if not config_file.is_file():
        return {}
    try:
        parsed = json.loads(config_file.read_text(encoding="utf-8"))
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        return {}


def load_weights_only_checkpoint(
    checkpoint_path: str | Path,
    *,
    arch_preset: str = "trainlm_qna_85m",
    vocab_size: int | None = None,
    max_position_embeddings: int | None = None,
    rope_theta: float | None = None,
    pack_doc_boundary_mask: bool | None = None,
    use_attn_output_gate: bool | None = None,
    use_pallas_recurrent_norm: bool = True,
    **overrides: Any,
) -> Any:
    """Load only model weights (no optimizer/scheduler state) for cross-device resume."""
    from trainlm.model import LaughLMLoopForCausalLM, TrainLMForCausalLM

    ckpt_path = Path(checkpoint_path).expanduser().resolve()
    if not ckpt_path.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {ckpt_path}")

    resolved_pack_doc = bool(pack_doc_boundary_mask) if pack_doc_boundary_mask is not None else False
    if ckpt_path.is_file():
        meta = _read_checkpoint_config_metadata(ckpt_path.parent / "config.json")
        eff_vocab = vocab_size if vocab_size is not None else meta.get("vocab_size")
        eff_max_pos = (
            max_position_embeddings
            if max_position_embeddings is not None
            else (meta.get("max_position_embeddings") or 2048)
        )
        eff_theta = rope_theta if rope_theta is not None else meta.get("rope_theta")
        eff_gate = (
            use_attn_output_gate
            if use_attn_output_gate is not None
            else meta.get("use_attn_output_gate")
        )
        cfg = build_qna_model_config(
            arch_preset,
            vocab_size=eff_vocab,
            max_position_embeddings=int(eff_max_pos),
            rope_theta=float(eff_theta) if eff_theta is not None else None,
            pack_doc_boundary_mask=resolved_pack_doc,
            use_attn_output_gate=eff_gate,
            use_pallas_recurrent_norm=use_pallas_recurrent_norm,
            **overrides,
        )
        model_cls = (
            LaughLMLoopForCausalLM
            if isinstance(cfg, LaughLMLoopConfig)
            else TrainLMForCausalLM
        )
        model = model_cls(cfg)
        state_dict = _load_state_dict_from_file(ckpt_path)
        model.load_state_dict(state_dict, strict=True)
        if hasattr(model, "tie_weights"):
            model.tie_weights()
    else:
        model_dir = ckpt_path / "model" if (ckpt_path / "model").is_dir() else ckpt_path
        trainer_state = ckpt_path / "trainer_state.pt"
        safetensors_file = model_dir / "model.safetensors"
        pytorch_bin = model_dir / "pytorch_model.bin"
        config_file = model_dir / "config.json"

        has_hf_weights = safetensors_file.is_file() or pytorch_bin.is_file()
        if config_file.is_file() and has_hf_weights:
            meta_type = str(_read_checkpoint_config_metadata(config_file).get("model_type", "")).lower()
            if meta_type and meta_type not in {"trainlm", "laughlm_loop"}:
                from transformers import AutoModelForCausalLM

                model = AutoModelForCausalLM.from_pretrained(str(model_dir))
            else:
                cfg_cls = (
                    LaughLMLoopForCausalLM
                    if arch_preset == "laughlm_micro_44m"
                    else TrainLMForCausalLM
                )
                try:
                    model = cfg_cls.from_pretrained(str(model_dir))
                except Exception:
                    from transformers import AutoModelForCausalLM

                    model = AutoModelForCausalLM.from_pretrained(str(model_dir))
        elif trainer_state.is_file() or has_hf_weights:
            weight_file = (
                trainer_state
                if trainer_state.is_file()
                else (safetensors_file if safetensors_file.is_file() else pytorch_bin)
            )
            meta = _read_checkpoint_config_metadata(
                config_file if config_file.is_file() else (ckpt_path / "config.json")
            )
            eff_vocab = vocab_size if vocab_size is not None else meta.get("vocab_size")
            eff_max_pos = (
                max_position_embeddings
                if max_position_embeddings is not None
                else (meta.get("max_position_embeddings") or 2048)
            )
            eff_theta = rope_theta if rope_theta is not None else meta.get("rope_theta")
            eff_gate = (
                use_attn_output_gate
                if use_attn_output_gate is not None
                else meta.get("use_attn_output_gate")
            )
            cfg = build_qna_model_config(
                arch_preset,
                vocab_size=eff_vocab,
                max_position_embeddings=int(eff_max_pos),
                rope_theta=float(eff_theta) if eff_theta is not None else None,
                pack_doc_boundary_mask=resolved_pack_doc,
                use_attn_output_gate=eff_gate,
                use_pallas_recurrent_norm=use_pallas_recurrent_norm,
                **overrides,
            )
            model_cls = (
                LaughLMLoopForCausalLM
                if isinstance(cfg, LaughLMLoopConfig)
                else TrainLMForCausalLM
            )
            model = model_cls(cfg)
            state_dict = _load_state_dict_from_file(weight_file)
            model.load_state_dict(state_dict, strict=True)
            if hasattr(model, "tie_weights"):
                model.tie_weights()
        else:
            from transformers import AutoModelForCausalLM

            model = AutoModelForCausalLM.from_pretrained(str(model_dir))

    if pack_doc_boundary_mask is not None:
        model.config.pack_doc_boundary_mask = bool(pack_doc_boundary_mask)
    if "attn_impl" in overrides and overrides["attn_impl"] is not None:
        resolved_attn_impl = str(overrides["attn_impl"]).lower()
        model.config.attn_impl = resolved_attn_impl
        for module in model.modules():
            if hasattr(module, "attn_impl"):
                module.attn_impl = resolved_attn_impl
    if isinstance(model.config, LaughLMLoopConfig):
        model.config.use_pallas_recurrent_norm = bool(use_pallas_recurrent_norm)
    apply_context_extension_overrides(
        model,
        max_position_embeddings=max_position_embeddings,
        rope_theta=rope_theta,
    )
    model.config.use_cache = False
    return model


def build_qna_model(
    arch_preset: str = "trainlm_qna_85m",
    *,
    init_checkpoint: str | Path | None = None,
    vocab_size: int | None = None,
    max_position_embeddings: int | None = None,
    rope_theta: float | None = None,
    pack_doc_boundary_mask: bool | None = None,
    use_attn_output_gate: bool | None = None,
    use_pallas_recurrent_norm: bool = True,
    **overrides: Any,
) -> Any:
    """Initialize a fresh TrainLM causal LM or load weights from a checkpoint."""
    from trainlm.model import LaughLMLoopForCausalLM, TrainLMForCausalLM

    if init_checkpoint is not None:
        return load_weights_only_checkpoint(
            init_checkpoint,
            arch_preset=arch_preset,
            vocab_size=vocab_size,
            max_position_embeddings=max_position_embeddings,
            rope_theta=rope_theta,
            pack_doc_boundary_mask=pack_doc_boundary_mask,
            use_attn_output_gate=use_attn_output_gate,
            use_pallas_recurrent_norm=use_pallas_recurrent_norm,
            **overrides,
        )

    cfg = build_qna_model_config(
        arch_preset,
        vocab_size=vocab_size,
        max_position_embeddings=int(max_position_embeddings if max_position_embeddings is not None else 2048),
        rope_theta=rope_theta,
        pack_doc_boundary_mask=bool(pack_doc_boundary_mask) if pack_doc_boundary_mask is not None else False,
        use_attn_output_gate=use_attn_output_gate,
        use_pallas_recurrent_norm=use_pallas_recurrent_norm,
        **overrides,
    )
    if isinstance(cfg, LaughLMLoopConfig):
        return LaughLMLoopForCausalLM(cfg)
    return TrainLMForCausalLM(cfg)


def count_unique_parameters(model: Any) -> int:
    """Count unique trainable parameters (without double-counting tied weights)."""
    seen: set[tuple[int, int]] = set()
    total = 0
    for param in model.parameters():
        ptr = param.data_ptr()
        key = (1, ptr) if ptr != 0 else (0, id(param))
        if key in seen:
            continue
        seen.add(key)
        total += param.numel()
    return total


def resolve_qna_device_and_dtype(
    device: str = "auto",
    dtype: str = "auto",
) -> tuple[Any, Any]:
    """Resolve target torch.device ('cuda'/'tpu'/'cpu') and dtype without private TPU APIs."""
    import torch

    req_dev = str(device).strip().lower()
    if req_dev == "auto":
        if torch.cuda.is_available():
            resolved_device = torch.device("cuda")
        else:
            tpu_device = None
            try:
                import torch_tpu  # noqa: F401
            except ModuleNotFoundError:
                torch_tpu = None
            if torch_tpu is not None:
                accel = getattr(torch, "accelerator", None)
                is_avail = getattr(accel, "is_available", None)
                cur_dev = getattr(accel, "current_accelerator", None)
                if callable(is_avail) and is_avail() and callable(cur_dev):
                    tpu_device = cur_dev()
            resolved_device = tpu_device if tpu_device is not None else torch.device("cpu")
    elif req_dev == "tpu":
        accel = getattr(torch, "accelerator", None)
        cur_dev = getattr(accel, "current_accelerator", None)
        if callable(cur_dev):
            resolved_device = cur_dev()
        else:
            import torch_tpu  # noqa: F401

            resolved_device = torch.device("tpu")
    else:
        resolved_device = torch.device(req_dev)

    req_dtype = str(dtype).strip().lower()
    if req_dtype == "auto":
        dev_type = getattr(resolved_device, "type", "cpu")
        if dev_type in {"cuda", "tpu", "xla"}:
            resolved_dtype = torch.bfloat16
        else:
            resolved_dtype = torch.float32
    elif req_dtype in {"bf16", "bfloat16"}:
        resolved_dtype = torch.bfloat16
    elif req_dtype in {"fp16", "float16"}:
        resolved_dtype = torch.float16
    elif req_dtype in {"fp32", "float32"}:
        resolved_dtype = torch.float32
    else:
        raise ValueError(f"Unsupported dtype {dtype!r}; expected 'auto', 'bf16', 'fp16', or 'fp32'.")
    return resolved_device, resolved_dtype


def prepare_qna_model_for_device(
    model: Any,
    *,
    device: str = "auto",
    dtype: str = "auto",
    gradient_checkpointing: bool = False,
) -> tuple[Any, Any, Any]:
    """Move a Q&A model onto CUDA/TPU/CPU in the requested dtype and optionally enable grad ckpt."""
    import torch

    target_device, target_dtype = resolve_qna_device_and_dtype(device=device, dtype=dtype)
    if isinstance(model, torch.nn.Module):
        model = model.to(device=target_device, dtype=target_dtype)
        cfg = getattr(model, "config", None)
        if getattr(cfg, "tie_word_embeddings", False) and hasattr(model, "tie_weights"):
            model.tie_weights()
        if gradient_checkpointing:
            enable_fn = getattr(model, "activation_checkpointing_enable", None)
            if not callable(enable_fn):
                enable_fn = getattr(model, "gradient_checkpointing_enable", None)
            if callable(enable_fn):
                import inspect

                if cfg is not None and hasattr(cfg, "use_cache"):
                    cfg.use_cache = False
                try:
                    params = inspect.signature(enable_fn).parameters
                except (TypeError, ValueError):
                    params = {}
                if "activation_checkpointing_kwargs" in params:
                    enable_fn(activation_checkpointing_kwargs={"use_reentrant": False})
                elif "gradient_checkpointing_kwargs" in params or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
                ):
                    enable_fn(gradient_checkpointing_kwargs={"use_reentrant": False})
                else:
                    enable_fn()
    return model, target_device, target_dtype


__all__ = [
    "DEFAULT_PRESET_VOCAB_SIZES",
    "PRESET_STAGE_LR_DEFAULTS",
    "QNA_ARCH_PRESETS",
    "apply_context_extension_overrides",
    "build_qna_model",
    "build_qna_model_config",
    "count_unique_parameters",
    "load_weights_only_checkpoint",
    "prepare_qna_model_for_device",
    "resolve_preset_vocab_size",
    "resolve_qna_device_and_dtype",
    "resolve_stage_preset_learning_rate",
]
