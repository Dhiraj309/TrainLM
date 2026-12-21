#!/usr/bin/env python3
"""Unroll plain looped checkpoints into flat HF checkpoints + Android manifest.

Supports exporting to:
  - ``qwen3`` (native ``Qwen3ForCausalLM``; default when ``use_qk_norm=True``)
  - ``llama`` (native ``LlamaForCausalLM``; default when ``use_qk_norm=False``)
  - ``trainlm`` (flat ``TrainLMForCausalLM``)

For ``qwen3`` and ``llama``, no ``auto_map`` is written so ``transformers``,
``llama.cpp`` ``convert_hf_to_gguf.py``, ``ExecuTorch``, and ``LiteRT-LM`` can
load the exported directory with ``trust_remote_code=False``.
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file


def _check_unroll_compatibility(
    cfg: dict[str, Any], *, target_arch: str | None = None
) -> list[str]:
    reasons: list[str] = []
    if bool(cfg.get("use_arloop", False)):
        reasons.append("use_arloop=True requires custom depth-attention runtime")
    if bool(cfg.get("use_value_embeddings", False)):
        reasons.append("use_value_embeddings=True requires custom value-embedding runtime")
    if str(cfg.get("mlp_activation", "swiglu")) != "swiglu":
        reasons.append(f"mlp_activation={cfg.get('mlp_activation')!r} requires custom MLP kernel")
    if bool(cfg.get("use_attn_output_gate", False)):
        reasons.append("use_attn_output_gate=True requires custom o_gate_proj runtime")
    if bool(cfg.get("use_value_residual", False)):
        reasons.append("use_value_residual=True requires custom value-residual runtime")
    if bool(cfg.get("use_fused_projections", False)):
        reasons.append("use_fused_projections=True requires unfused q/k/v/gate/up projections for flat export")
    if target_arch == "llama" and bool(cfg.get("use_qk_norm", False)):
        reasons.append("target_arch='llama' does not support q_norm/k_norm; use --target-arch qwen3")
    return reasons


def _resolve_target_arch(cfg: dict[str, Any], target_arch: str | None) -> str:
    if target_arch is not None and target_arch != "auto":
        if target_arch not in {"qwen3", "llama", "trainlm"}:
            raise ValueError(
                f"Unsupported target_arch {target_arch!r}; expected one of ('qwen3', 'llama', 'trainlm')."
            )
        return target_arch
    return "qwen3" if bool(cfg.get("use_qk_norm", False)) else "llama"


def _estimate_kv_cache_mib(
    *,
    effective_layers: int,
    num_kv_heads: int,
    head_dim: int,
    ctx_len: int = 4096,
    bytes_per_elem: int = 2,
) -> float:
    total_bytes = 2 * effective_layers * num_kv_heads * head_dim * ctx_len * bytes_per_elem
    return total_bytes / (1024.0 * 1024.0)


def _build_flat_config(
    cfg: dict[str, Any], *, target_arch: str, eff_layers: int
) -> dict[str, Any]:
    num_heads = int(cfg["num_attention_heads"])
    num_kv_heads = int(cfg.get("num_key_value_heads", num_heads))
    hidden_size = int(cfg["hidden_size"])
    head_dim = int(cfg.get("head_dim", hidden_size // num_heads))
    intermediate_size = int(cfg["intermediate_size"])
    vocab_size = int(cfg["vocab_size"])
    rms_norm_eps = float(cfg.get("rms_norm_eps", 1e-5))
    rope_theta = float(cfg.get("rope_theta", 100000.0))
    max_pos = int(cfg.get("max_position_embeddings", 4096))
    tie_emb = bool(cfg.get("tie_word_embeddings", True))

    if target_arch == "qwen3":
        flat_cfg: dict[str, Any] = {
            "architectures": ["Qwen3ForCausalLM"],
            "model_type": "qwen3",
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "num_hidden_layers": eff_layers,
            "num_attention_heads": num_heads,
            "num_key_value_heads": num_kv_heads,
            "head_dim": head_dim,
            "hidden_act": "silu",
            "max_position_embeddings": max_pos,
            "rms_norm_eps": rms_norm_eps,
            "rope_theta": rope_theta,
            "tie_word_embeddings": tie_emb,
            "attention_bias": bool(cfg.get("attention_bias", False)),
            "use_cache": True,
            "bos_token_id": cfg.get("bos_token_id", 1),
            "eos_token_id": cfg.get("eos_token_id", 2),
            "pad_token_id": cfg.get("pad_token_id", 0),
        }
        if "torch_dtype" in cfg:
            flat_cfg["torch_dtype"] = cfg["torch_dtype"]
        return flat_cfg

    if target_arch == "llama":
        flat_cfg = {
            "architectures": ["LlamaForCausalLM"],
            "model_type": "llama",
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "num_hidden_layers": eff_layers,
            "num_attention_heads": num_heads,
            "num_key_value_heads": num_kv_heads,
            "head_dim": head_dim,
            "hidden_act": "silu",
            "max_position_embeddings": max_pos,
            "rms_norm_eps": rms_norm_eps,
            "rope_theta": rope_theta,
            "tie_word_embeddings": tie_emb,
            "attention_bias": bool(cfg.get("attention_bias", False)),
            "mlp_bias": bool(cfg.get("mlp_bias", False)),
            "use_cache": True,
            "bos_token_id": cfg.get("bos_token_id", 1),
            "eos_token_id": cfg.get("eos_token_id", 2),
            "pad_token_id": cfg.get("pad_token_id", 0),
        }
        if "torch_dtype" in cfg:
            flat_cfg["torch_dtype"] = cfg["torch_dtype"]
        return flat_cfg

    # target_arch == "trainlm"
    flat_cfg = dict(cfg)
    flat_cfg["model_type"] = "trainlm"
    flat_cfg["architectures"] = ["TrainLMForCausalLM"]
    flat_cfg["num_hidden_layers"] = eff_layers
    for loop_key in (
        "num_prelude_layers",
        "num_core_layers",
        "num_coda_layers",
        "num_loop_iterations",
        "train_min_loops",
        "train_max_loops",
        "truncated_bptt_steps",
    ):
        flat_cfg.pop(loop_key, None)
    return flat_cfg


def export_unrolled_loop_hf(
    src_dir: str | Path,
    dst_dir: str | Path,
    *,
    target_arch: str = "auto",
) -> dict[str, Any]:
    """Unroll Prelude + Core*R + Coda into a flat HF checkpoint (qwen3/llama/trainlm)."""
    src = Path(src_dir)
    dst = Path(dst_dir)
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))
    resolved_arch = _resolve_target_arch(cfg, target_arch)

    reasons = _check_unroll_compatibility(cfg, target_arch=resolved_arch)
    if reasons:
        raise ValueError(
            "Cannot flat-unroll looped checkpoint for standard Android/GGUF export: "
            + "; ".join(reasons)
        )

    if bool(cfg.get("use_input_injection", True)):
        warnings.warn(
            "Source checkpoint has use_input_injection=True; flat unrolling drops recurrent "
            "h_0 input injection and recurrent_norm, so logits will differ unless trained "
            "with use_input_injection=False.",
            UserWarning,
            stacklevel=2,
        )

    weights_path = src / "model.safetensors"
    if weights_path.is_file():
        sd = load_file(str(weights_path))
    else:
        sd = torch.load(src / "pytorch_model.bin", map_location="cpu", weights_only=True)

    n_pre = int(cfg.get("num_prelude_layers", 0))
    n_core = int(cfg.get("num_core_layers", 1))
    n_coda = int(cfg.get("num_coda_layers", 0))
    r_loops = int(cfg.get("num_loop_iterations", 1))
    eff_layers = n_pre + n_core * r_loops + n_coda
    tie_emb = bool(cfg.get("tie_word_embeddings", True))

    drop_suffixes = (
        ("self_attn.rotary_emb.inv_freq",)
        if resolved_arch in {"qwen3", "llama"}
        else ()
    )

    flat_sd: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k.startswith("model.prelude_layers."):
            rest = k[len("model.prelude_layers."):]
            idx_str, suffix = rest.split(".", 1)
            if suffix in drop_suffixes:
                continue
            flat_sd[f"model.layers.{int(idx_str)}.{suffix}"] = v.clone()
        elif k.startswith("model.core_layers."):
            rest = k[len("model.core_layers."):]
            idx_str, suffix = rest.split(".", 1)
            if suffix in drop_suffixes:
                continue
            core_idx = int(idx_str)
            for loop_i in range(r_loops):
                target_idx = n_pre + loop_i * n_core + core_idx
                flat_sd[f"model.layers.{target_idx}.{suffix}"] = v.clone()
        elif k.startswith("model.coda_layers."):
            rest = k[len("model.coda_layers."):]
            idx_str, suffix = rest.split(".", 1)
            if suffix in drop_suffixes:
                continue
            target_idx = n_pre + r_loops * n_core + int(idx_str)
            flat_sd[f"model.layers.{target_idx}.{suffix}"] = v.clone()
        elif k in {"model.embed_tokens.weight", "model.norm.weight"}:
            flat_sd[k] = v.clone()
        elif k == "lm_head.weight" and not (tie_emb and resolved_arch in {"qwen3", "llama"}):
            flat_sd[k] = v.clone()

    dst.mkdir(parents=True, exist_ok=True)
    save_file(flat_sd, str(dst / "model.safetensors"))

    flat_cfg = _build_flat_config(cfg, target_arch=resolved_arch, eff_layers=eff_layers)
    (dst / "config.json").write_text(json.dumps(flat_cfg, indent=2) + "\n", encoding="utf-8")

    num_kv_heads = int(cfg.get("num_key_value_heads", cfg.get("num_attention_heads", 1)))
    head_dim = int(cfg.get("head_dim", int(cfg["hidden_size"]) // int(cfg["num_attention_heads"])))
    kv_mode = str(cfg.get("kv_cache_mode", "per_loop"))
    is_shared_kv = kv_mode in {"shared_last", "last_loop"}
    kv_layers = (n_pre + n_core + n_coda) if is_shared_kv else eff_layers
    unique_params = sum(t.numel() for k, t in sd.items() if k != "lm_head.weight")

    manifest: dict[str, Any] = {
        "target_arch": resolved_arch,
        "physical_layers": n_pre + n_core + n_coda,
        "effective_layers": eff_layers,
        "num_loop_iterations": r_loops,
        "kv_cache_mode": kv_mode,
        "vocab_size": int(cfg["vocab_size"]),
        "tie_word_embeddings": tie_emb,
        "estimated_4bit_weight_mb": round((unique_params * 0.5) / (1024.0 * 1024.0), 2),
        "kv_cache_4k_fp16_mib": round(
            _estimate_kv_cache_mib(
                effective_layers=kv_layers,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                ctx_len=4096,
                bytes_per_elem=2,
            ),
            2,
        ),
        "kv_cache_4k_int8_mib": round(
            _estimate_kv_cache_mib(
                effective_layers=kv_layers,
                num_kv_heads=num_kv_heads,
                head_dim=head_dim,
                ctx_len=4096,
                bytes_per_elem=1,
            ),
            2,
        ),
    }
    if is_shared_kv:
        manifest["kv_cache_alignment_note"] = (
            "kv_cache_mode='shared_last' / 'last_loop' requires a brief BeNice! loop-1 KV "
            "alignment fine-tune (injecting final-loop KV into loop 1) before production "
            "Android deployment."
        )
    (dst / "android_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export unrolled looped checkpoint for Android.")
    p.add_argument("--src-dir", type=Path, required=True)
    p.add_argument("--dst-dir", type=Path, required=True)
    p.add_argument(
        "--target-arch",
        choices=("auto", "qwen3", "llama", "trainlm"),
        default="auto",
        help="Target HF architecture (default: qwen3 when use_qk_norm=True, else llama).",
    )
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = export_unrolled_loop_hf(
        args.src_dir, args.dst_dir, target_arch=args.target_arch
    )
    print(f"[export_android] Exported flat {manifest['target_arch']} HF checkpoint -> {args.dst_dir}")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
