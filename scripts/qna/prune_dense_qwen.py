"""Activation L2-norm calibration and structured width pruning for pure-dense Qwen3 models."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Structured width pruning (FFN + GQA-valid query heads) for dense Qwen3 checkpoints."
    )
    parser.add_argument("--model", required=True, help="Source HF model ID or path (e.g. Qwen/Qwen3-1.7B or Qwen/Qwen3-8B).")
    parser.add_argument("--output-dir", required=True, help="Output pruned HF checkpoint directory.")
    parser.add_argument("--target-intermediate-size", type=int, required=True)
    parser.add_argument("--target-num-attention-heads", type=int, required=True)
    parser.add_argument("--calibration-texts", nargs="*", default=None)
    parser.add_argument("--max-calib-seq-len", type=int, default=256)
    parser.add_argument("--dtype", choices=("bf16", "fp16", "fp32"), default="bf16")
    return parser.parse_args(argv)


def _prune_linear_out(linear: Any, keep_idx: Any) -> Any:
    import torch
    import torch.nn as nn

    new_lin = nn.Linear(
        linear.in_features,
        len(keep_idx),
        bias=linear.bias is not None,
        device=linear.weight.device,
        dtype=linear.weight.dtype,
    )
    with torch.no_grad():
        new_lin.weight.copy_(linear.weight[keep_idx])
        if linear.bias is not None:
            new_lin.bias.copy_(linear.bias[keep_idx])
    return new_lin


def _prune_linear_in(linear: Any, keep_idx: Any) -> Any:
    import torch
    import torch.nn as nn

    new_lin = nn.Linear(
        len(keep_idx),
        linear.out_features,
        bias=linear.bias is not None,
        device=linear.weight.device,
        dtype=linear.weight.dtype,
    )
    with torch.no_grad():
        new_lin.weight.copy_(linear.weight[:, keep_idx])
        if linear.bias is not None:
            new_lin.bias.copy_(linear.bias)
    return new_lin


def prune_dense_qwen_model(
    model: Any,
    tokenizer: Any,
    *,
    target_intermediate_size: int,
    target_num_attention_heads: int,
    calibration_inputs: list[Any] | None = None,
) -> Any:
    """Calibrate activation L2 norms and prune FFN width + GQA-valid query heads in-place."""
    import torch

    cfg = model.config
    num_kv_heads = int(cfg.num_key_value_heads)
    if target_num_attention_heads <= 0 or target_num_attention_heads % num_kv_heads != 0:
        raise ValueError(
            f"target_num_attention_heads ({target_num_attention_heads}) must be positive and divisible by num_key_value_heads ({num_kv_heads})."
        )
    if target_num_attention_heads > int(cfg.num_attention_heads):
        raise ValueError("target_num_attention_heads cannot exceed source num_attention_heads.")
    if target_intermediate_size <= 0 or target_intermediate_size > int(cfg.intermediate_size):
        raise ValueError("target_intermediate_size must be in (0, source intermediate_size].")

    head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads))
    src_q_heads = int(cfg.num_attention_heads)
    heads_per_kv_src = src_q_heads // num_kv_heads
    heads_per_kv_dst = target_num_attention_heads // num_kv_heads

    ffn_scores: dict[int, torch.Tensor] = {}
    attn_scores: dict[int, torch.Tensor] = {}
    hooks = []

    for idx, layer in enumerate(model.model.layers):
        def _make_ffn_hook(layer_i: int):
            def _hook(_mod, inp, _out):
                x = inp[0].detach().float()
                sq = x.pow(2).sum(dim=tuple(range(x.ndim - 1)))
                ffn_scores[layer_i] = ffn_scores.get(layer_i, 0) + sq.cpu()
            return _hook

        def _make_attn_hook(layer_i: int):
            def _hook(_mod, inp, _out):
                x = inp[0].detach().float()
                x_heads = x.view(-1, src_q_heads, head_dim)
                sq = x_heads.pow(2).sum(dim=(0, 2))
                attn_scores[layer_i] = attn_scores.get(layer_i, 0) + sq.cpu()
            return _hook

        hooks.append(layer.mlp.down_proj.register_forward_hook(_make_ffn_hook(idx)))
        hooks.append(layer.self_attn.o_proj.register_forward_hook(_make_attn_hook(idx)))

    try:
        model.eval()
        if calibration_inputs:
            with torch.no_grad():
                for batch in calibration_inputs:
                    model(**batch, use_cache=False)
    finally:
        for h in hooks:
            h.remove()

    for idx, layer in enumerate(model.model.layers):
        # FFN pruning
        if idx in ffn_scores:
            keep_ffn = torch.topk(ffn_scores[idx].sqrt(), k=target_intermediate_size, sorted=True).indices
            keep_ffn, _ = torch.sort(keep_ffn)
        else:
            keep_ffn = torch.arange(target_intermediate_size)
        keep_ffn = keep_ffn.to(layer.mlp.gate_proj.weight.device)
        layer.mlp.gate_proj = _prune_linear_out(layer.mlp.gate_proj, keep_ffn)
        layer.mlp.up_proj = _prune_linear_out(layer.mlp.up_proj, keep_ffn)
        layer.mlp.down_proj = _prune_linear_in(layer.mlp.down_proj, keep_ffn)

        # GQA-valid query head pruning (select top heads_per_kv_dst within each KV group)
        if idx in attn_scores:
            h_score = attn_scores[idx].sqrt().view(num_kv_heads, heads_per_kv_src)
            keep_heads_list = []
            for g in range(num_kv_heads):
                top_local = torch.topk(h_score[g], k=heads_per_kv_dst, sorted=True).indices
                top_local, _ = torch.sort(top_local)
                keep_heads_list.append(top_local + g * heads_per_kv_src)
            keep_heads = torch.cat(keep_heads_list, dim=0)
        else:
            keep_heads = torch.cat(
                [torch.arange(heads_per_kv_dst) + g * heads_per_kv_src for g in range(num_kv_heads)],
                dim=0,
            )
        keep_q_dims = torch.cat(
            [torch.arange(int(h) * head_dim, (int(h) + 1) * head_dim) for h in keep_heads],
            dim=0,
        ).to(layer.self_attn.q_proj.weight.device)
        layer.self_attn.q_proj = _prune_linear_out(layer.self_attn.q_proj, keep_q_dims)
        layer.self_attn.o_proj = _prune_linear_in(layer.self_attn.o_proj, keep_q_dims)
        if hasattr(layer.self_attn, "num_heads"):
            layer.self_attn.num_heads = target_num_attention_heads
        if hasattr(layer.self_attn, "num_key_value_groups"):
            layer.self_attn.num_key_value_groups = heads_per_kv_dst

    cfg.intermediate_size = int(target_intermediate_size)
    cfg.num_attention_heads = int(target_num_attention_heads)
    return model


def main(argv: list[str] | None = None) -> int:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    args = parse_args(argv)
    dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[args.dtype]
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=dtype, trust_remote_code=True)

    calib_texts = args.calibration_texts or [
        "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = arr[0]\n    return quicksort([x for x in arr[1:] if x < pivot]) + [pivot] + quicksort([x for x in arr[1:] if x >= pivot])\n",
        "Let x = 12 and y = 15. Then x * y = 180 and x + y = 27.",
    ]
    calib_batches = []
    for txt in calib_texts:
        enc = tok(txt, return_tensors="pt", truncation=True, max_length=args.max_calib_seq_len)
        enc.pop("token_type_ids", None)
        calib_batches.append({k: v.to(model.device) for k, v in enc.items()})

    prune_dense_qwen_model(
        model,
        tok,
        target_intermediate_size=args.target_intermediate_size,
        target_num_attention_heads=args.target_num_attention_heads,
        calibration_inputs=calib_batches,
    )
    out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_dir, safe_serialization=True)
    tok.save_pretrained(out_dir)
    print(f"[prune_dense_qwen] saved pruned checkpoint -> {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
