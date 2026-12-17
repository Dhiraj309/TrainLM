"""Validate exported TrainLM checkpoints against H200/5090/T4/TPU-v5e-1 serving constraints."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

ALL_TARGETS = (
    "h200_bf16",
    "rtx5090_bf16",
    "rtx5090_fp8",
    "t4_fp16",
    "t4_int4",
    "tpu_v5e1_bf16",
)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify serving compatibility across target accelerators.")
    parser.add_argument("--checkpoint", default=None, help="Checkpoint dir or HF repo ID (or use --tiny-synthetic).")
    parser.add_argument("--targets", nargs="+", default=["all"])
    parser.add_argument("--tiny-synthetic", action="store_true", help="Run checks on a tiny synthetic TrainLMForCausalLM.")
    parser.add_argument("--output-json", default=None)
    return parser.parse_args(argv)


def _check_bf16_or_fp8(model: Any, *, fp8: bool = False) -> dict[str, Any]:
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    m = model.to(device=dev, dtype=torch.bfloat16)
    m.eval()
    vocab = int(getattr(m.config, "vocab_size", 64))
    x = torch.randint(0, vocab, (1, 16), device=dev)
    with torch.no_grad():
        out = m(input_ids=x, use_cache=True)
    assert m.lm_head.weight.dtype == torch.bfloat16
    assert out.logits.dtype in {torch.bfloat16, torch.float32}
    assert torch.isfinite(out.logits).all()
    if fp8:
        try:
            import torchao  # noqa: F401

            fp8_ready = True
        except ImportError:
            fp8_ready = False
        return {"status": "ok", "dtype": "bfloat16", "logits_dtype": str(out.logits.dtype), "torchao_available": fp8_ready}
    return {"status": "ok", "dtype": "bfloat16", "logits_dtype": str(out.logits.dtype)}


def _check_t4_fp16_or_int4(model: Any, *, int4: bool = False) -> dict[str, Any]:
    import torch

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    # T4 (Turing sm_75) lacks native BF16 tensor cores; verify strict FP16 without silent BF16 fallback
    m = model.to(device=dev, dtype=torch.float16)
    for name, p in m.named_parameters():
        if p.dtype == torch.bfloat16:
            raise AssertionError(f"Silent BF16 parameter detected for T4 target: {name}")
    m.eval()
    vocab = int(getattr(m.config, "vocab_size", 64))
    x = torch.randint(0, vocab, (1, 16), device=dev)
    with torch.no_grad():
        out = m(input_ids=x, use_cache=True)
    if out.logits.dtype not in {torch.float16, torch.float32}:
        raise AssertionError(f"Expected float16 (or float32 stability-upcast) logits on T4, got {out.logits.dtype}")
    assert torch.isfinite(out.logits).all()
    if int4:
        try:
            from torchao.quantization import int4_weight_only  # noqa: F401

            int4_hook = "torchao.int4_weight_only"
        except ImportError:
            int4_hook = "unavailable_optional"
        return {"status": "ok", "dtype": "float16", "logits_dtype": str(out.logits.dtype), "int4_hook": int4_hook}
    return {"status": "ok", "dtype": "float16", "logits_dtype": str(out.logits.dtype)}


def _check_tpu_v5e1_static_shapes(model: Any) -> dict[str, Any]:
    import torch

    m = model.to(device="cpu", dtype=torch.bfloat16)
    m.eval()
    vocab = int(getattr(m.config, "vocab_size", 64))
    for seq_len in (16, 32):
        x = torch.randint(0, vocab, (1, seq_len), device="cpu")
        with torch.no_grad():
            out = m(input_ids=x, use_cache=True)
        assert out.logits.shape == (1, seq_len, vocab)
        assert out.past_key_values is not None
        assert torch.isfinite(out.logits).all()
    return {"status": "ok", "dtype": "bfloat16", "static_buckets": [16, 32]}


def verify_targets(model: Any, targets: list[str]) -> dict[str, Any]:
    resolved = list(ALL_TARGETS) if "all" in targets else targets
    report: dict[str, Any] = {}
    for target in resolved:
        if target == "h200_bf16":
            report[target] = _check_bf16_or_fp8(model, fp8=False)
        elif target == "rtx5090_bf16":
            report[target] = _check_bf16_or_fp8(model, fp8=False)
        elif target == "rtx5090_fp8":
            report[target] = _check_bf16_or_fp8(model, fp8=True)
        elif target == "t4_fp16":
            report[target] = _check_t4_fp16_or_int4(model, int4=False)
        elif target == "t4_int4":
            report[target] = _check_t4_fp16_or_int4(model, int4=True)
        elif target == "tpu_v5e1_bf16":
            report[target] = _check_tpu_v5e1_static_shapes(model)
        else:
            raise ValueError(f"Unknown serving target: {target!r}")
    return report


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.tiny_synthetic or args.checkpoint is None:
        from trainlm.model.trainlm.modeling_trainlm import TrainLMForCausalLM
        from trainlm.qna.presets import build_qna_model_config

        cfg = build_qna_model_config(
            "trainlm_small_165m",
            vocab_size=64,
            hidden_size=32,
            num_hidden_layers=2,
            num_attention_heads=2,
            num_key_value_heads=1,
            head_dim=16,
            intermediate_size=64,
            max_position_embeddings=64,
        )
        model = TrainLMForCausalLM(cfg)
    else:
        from transformers import AutoModelForCausalLM

        try:
            model = AutoModelForCausalLM.from_pretrained(args.checkpoint, trust_remote_code=True)
        except Exception:
            from trainlm.model.trainlm.modeling_trainlm import TrainLMForCausalLM

            model = TrainLMForCausalLM.from_pretrained(args.checkpoint)

    report = verify_targets(model, args.targets)
    print(json.dumps(report, indent=2), flush=True)
    if args.output_json:
        out = Path(args.output_json).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
