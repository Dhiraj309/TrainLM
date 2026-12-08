"""Model presets for TrainLM's from-scratch tool-using Q&A pipeline."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from trainlm.config import LaughLMLoopConfig, TrainLMConfig

QNA_ARCH_PRESETS = ("trainlm_qna_85m", "laughlm_micro_44m")


def build_qna_model_config(
    arch_preset: str = "trainlm_qna_85m",
    *,
    vocab_size: int = 16384,
    max_position_embeddings: int = 2048,
    pack_doc_boundary_mask: bool = False,
    use_pallas_recurrent_norm: bool = True,
    **overrides: Any,
) -> TrainLMConfig:
    """Build a TPU-aligned Q&A model configuration from a named architecture preset."""
    if arch_preset == "trainlm_qna_85m":
        return TrainLMConfig.trainlm_qna_85m(
            vocab_size=int(vocab_size),
            max_position_embeddings=int(max_position_embeddings),
            pack_doc_boundary_mask=bool(pack_doc_boundary_mask),
            **overrides,
        )
    if arch_preset == "laughlm_micro_44m":
        defaults: dict[str, Any] = {
            "vocab_size": int(vocab_size),
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "max_position_embeddings": int(max_position_embeddings),
            "pack_doc_boundary_mask": bool(pack_doc_boundary_mask),
            "use_qk_norm": True,
            "use_value_residual": True,
            "deep_init_scale": True,
            "use_pallas_recurrent_norm": bool(use_pallas_recurrent_norm),
        }
        if "qk_norm" in overrides:
            defaults["use_qk_norm"] = bool(overrides.pop("qk_norm"))
        defaults.update(overrides)
        return LaughLMLoopConfig.laughlm_micro_44m(**defaults)
    raise ValueError(
        f"Unsupported arch_preset {arch_preset!r}; expected one of {QNA_ARCH_PRESETS}."
    )


def build_qna_model(
    arch_preset: str = "trainlm_qna_85m",
    *,
    init_checkpoint: str | Path | None = None,
    vocab_size: int = 16384,
    max_position_embeddings: int = 2048,
    pack_doc_boundary_mask: bool = False,
    use_pallas_recurrent_norm: bool = True,
    **overrides: Any,
) -> Any:
    """Initialize a fresh Q&A causal LM or load from an exported snapshot/checkpoint."""
    import torch

    from trainlm.model import LaughLMLoopForCausalLM, TrainLMForCausalLM

    if init_checkpoint is not None:
        ckpt_path = Path(init_checkpoint)
        model_dir = ckpt_path / "model" if (ckpt_path / "model").is_dir() else ckpt_path
        trainer_state = ckpt_path / "trainer_state.pt"
        if (model_dir / "config.json").is_file():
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
        elif trainer_state.is_file():
            cfg = build_qna_model_config(
                arch_preset,
                vocab_size=vocab_size,
                max_position_embeddings=max_position_embeddings,
                pack_doc_boundary_mask=pack_doc_boundary_mask,
                use_pallas_recurrent_norm=use_pallas_recurrent_norm,
                **overrides,
            )
            model_cls = (
                LaughLMLoopForCausalLM
                if isinstance(cfg, LaughLMLoopConfig)
                else TrainLMForCausalLM
            )
            model = model_cls(cfg)
            payload = torch.load(trainer_state, map_location="cpu", weights_only=False)
            state_dict = {
                k.removeprefix("_orig_mod.").removeprefix("module."): v
                for k, v in payload["model"].items()
            }
            model.load_state_dict(state_dict, strict=True)
        else:
            from transformers import AutoModelForCausalLM

            model = AutoModelForCausalLM.from_pretrained(str(model_dir))
        if pack_doc_boundary_mask:
            model.config.pack_doc_boundary_mask = True
        if isinstance(model.config, LaughLMLoopConfig):
            model.config.use_pallas_recurrent_norm = bool(use_pallas_recurrent_norm)
        model.config.use_cache = False
        return model

    cfg = build_qna_model_config(
        arch_preset,
        vocab_size=vocab_size,
        max_position_embeddings=max_position_embeddings,
        pack_doc_boundary_mask=pack_doc_boundary_mask,
        use_pallas_recurrent_norm=use_pallas_recurrent_norm,
        **overrides,
    )
    if isinstance(cfg, LaughLMLoopConfig):
        return LaughLMLoopForCausalLM(cfg)
    return TrainLMForCausalLM(cfg)


def count_unique_parameters(model: Any) -> int:
    """Count unique trainable parameters (without double-counting tied weights)."""
    seen: set[int] = set()
    total = 0
    for param in model.parameters():
        ptr = param.data_ptr()
        if ptr in seen:
            continue
        seen.add(ptr)
        total += param.numel()
    return total


__all__ = [
    "QNA_ARCH_PRESETS",
    "build_qna_model",
    "build_qna_model_config",
    "count_unique_parameters",
]
