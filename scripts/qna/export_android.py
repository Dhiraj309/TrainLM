#!/usr/bin/env python3
"""Unroll plain looped checkpoints into flat HF checkpoints + Android manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from safetensors.torch import load_file, save_file


def _check_unroll_compatibility(cfg: dict[str, Any]) -> list[str]:
    reasons: list[str] = []
    if bool(cfg.get("use_arloop", False)):
        reasons.append("use_arloop=True requires custom depth-attention runtime")
    if bool(cfg.get("use_value_embeddings", False)):
        reasons.append("use_value_embeddings=True requires custom value-embedding runtime")
    if str(cfg.get("mlp_activation", "swiglu")) != "swiglu":
        reasons.append(f"mlp_activation={cfg.get('mlp_activation')!r} requires custom MLP kernel")
    if bool(cfg.get("use_attn_output_gate", False)):
        reasons.append("use_attn_output_gate=True requires custom o_gate_proj runtime")
    return reasons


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


def export_unrolled_loop_hf(src_dir: str | Path, dst_dir: str | Path) -> dict[str, Any]:
    """Unroll Prelude + Core*R + Coda into a flat TrainLM/Llama-style HF checkpoint."""
    src = Path(src_dir)
    dst = Path(dst_dir)
    cfg = json.loads((src / "config.json").read_text(encoding="utf-8"))

    reasons = _check_unroll_compatibility(cfg)
    if reasons:
        raise ValueError(
            "Cannot flat-unroll looped checkpoint for standard Android/GGUF export: "
            + "; ".join(reasons)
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

    flat_sd: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        if k.startswith("model.prelude_layers."):
            rest = k[len("model.prelude_layers."):]
            idx_str, suffix = rest.split(".", 1)
            flat_sd[f"model.layers.{int(idx_str)}.{suffix}"] = v.clone()
        elif k.startswith("model.core_layers."):
            rest = k[len("model.core_layers."):]
            idx_str, suffix = rest.split(".", 1)
            core_idx = int(idx_str)
            for loop_i in range(r_loops):
                target_idx = n_pre + loop_i * n_core + core_idx
                flat_sd[f"model.layers.{target_idx}.{suffix}"] = v.clone()
        elif k.startswith("model.coda_layers."):
            rest = k[len("model.coda_layers."):]
            idx_str, suffix = rest.split(".", 1)
            target_idx = n_pre + r_loops * n_core + int(idx_str)
            flat_sd[f"model.layers.{target_idx}.{suffix}"] = v.clone()
        elif k in {"model.embed_tokens.weight", "model.norm.weight", "lm_head.weight"}:
            flat_sd[k] = v.clone()

    dst.mkdir(parents=True, exist_ok=True)
    save_file(flat_sd, str(dst / "model.safetensors"))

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
    (dst / "config.json").write_text(json.dumps(flat_cfg, indent=2) + "\n", encoding="utf-8")

    num_kv_heads = int(cfg.get("num_key_value_heads", cfg.get("num_attention_heads", 1)))
    head_dim = int(cfg.get("head_dim", int(cfg["hidden_size"]) // int(cfg["num_attention_heads"])))
    kv_mode = str(cfg.get("kv_cache_mode", "per_loop"))
    kv_layers = (n_pre + n_core + n_coda) if kv_mode == "shared_last" else eff_layers
    unique_params = sum(t.numel() for k, t in sd.items() if k != "lm_head.weight")

    manifest = {
        "physical_layers": n_pre + n_core + n_coda,
        "effective_layers": eff_layers,
        "num_loop_iterations": r_loops,
        "kv_cache_mode": kv_mode,
        "vocab_size": int(cfg["vocab_size"]),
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
    (dst / "android_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export unrolled looped checkpoint for Android.")
    p.add_argument("--src-dir", type=Path, required=True)
    p.add_argument("--dst-dir", type=Path, required=True)
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    manifest = export_unrolled_loop_hf(args.src_dir, args.dst_dir)
    print(f"[export_android] Exported flat HF checkpoint -> {args.dst_dir}")
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
