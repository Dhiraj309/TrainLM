"""Pure-PyTorch MoE calibration statistics collector for DO-ACP (``gld_reap``) / REAP.

Collects per-layer ``reap_scores``, float64 expert-output ``gram_matrix`` ``[E, E]``,
and ``mean_routing_weight_sum`` with bounded activation memory (micro-chunked tokens
under ``torch.no_grad()``) and saves a ``weights_only=True``-safe ``.pt`` file directly
consumable by ``scripts/qna/convert_moe_to_dense.py --layer-stats-pt``.
"""

from __future__ import annotations

import argparse
from collections.abc import Iterable, Iterator, Mapping, Sequence
import json
from pathlib import Path
import sys
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
for _p in (str(SRC_ROOT), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from trainlm.qna.moe_convert import compute_reap_scores


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Collect per-layer MoE REAP scores and expert-output Gram matrices "
            "for convert_moe_to_dense.py --layer-stats-pt."
        )
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Hugging Face model ID or local MoE checkpoint directory.",
    )
    parser.add_argument(
        "--calib-jsonl",
        default=None,
        help="Path to calibration JSONL file (expects 'text', 'content', 'messages', or 'input_ids').",
    )
    parser.add_argument(
        "--calib-pt",
        default=None,
        help="Path to pre-tokenized .pt file (Tensor [N, S], list of tensors, or dict with 'input_ids').",
    )
    parser.add_argument(
        "--output",
        required=True,
        help="Output .pt path for collected per-layer MoE calibration statistics.",
    )
    parser.add_argument(
        "--tokenizer",
        default=None,
        help="Optional tokenizer path/ID (defaults to --model when --calib-jsonl is used).",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=128,
        help="Maximum calibration sequences to stream (default: 128).",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=512,
        help="Maximum token length per calibration sequence (default: 512).",
    )
    parser.add_argument(
        "--token-chunk-size",
        type=int,
        default=64,
        help="Micro-chunk size along flattened tokens to bound peak activation RAM/VRAM (default: 64).",
    )
    parser.add_argument(
        "--stats-device",
        choices=("cpu", "cuda"),
        default="cpu",
        help="Device on which float64 Gram/REAP accumulators are kept (default: cpu).",
    )
    parser.add_argument(
        "--dtype",
        choices=("float32", "bfloat16", "float16"),
        default="bfloat16",
        help="Model load dtype (default: bfloat16).",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cpu", "cuda"),
        default="auto",
        help="Execution device for model forward passes (default: auto).",
    )
    return parser.parse_args(argv)


def _discover_moe_mlp_layers(model: nn.Module) -> list[tuple[int, nn.Module]]:
    """Discover ``(layer_idx, moe_mlp_module)`` pairs structurally without family guessing."""
    layers_container: Sequence[nn.Module] | None = None
    for parent in (getattr(model, "model", None), getattr(model, "transformer", None), model):
        if parent is None:
            continue
        for attr in ("layers", "h", "blocks"):
            candidate = getattr(parent, attr, None)
            if isinstance(candidate, (nn.ModuleList, list, tuple)) and len(candidate) > 0:
                layers_container = candidate
                break
        if layers_container is not None:
            break

    discovered: list[tuple[int, nn.Module]] = []
    if layers_container is not None:
        for idx, layer in enumerate(layers_container):
            for mlp_attr in ("mlp", "block_sparse_moe", "moe", "feed_forward"):
                mlp = getattr(layer, mlp_attr, None)
                if mlp is not None and hasattr(mlp, "gate") and hasattr(mlp, "experts"):
                    discovered.append((idx, mlp))
                    break
        if discovered:
            return discovered

    # Structural fallback: scan named_modules for any module with both .gate and .experts.
    idx = 0
    for _name, mod in model.named_modules():
        if hasattr(mod, "gate") and hasattr(mod, "experts"):
            discovered.append((idx, mod))
            idx += 1
    return discovered


def _infer_num_experts(experts_mod: Any, mlp_mod: Any, config: Any) -> int:
    for obj in (experts_mod, mlp_mod, config):
        val = getattr(obj, "num_experts", None)
        if isinstance(val, int) and val > 0:
            return val
    if hasattr(experts_mod, "__len__"):
        try:
            length = len(experts_mod)
            if length > 0:
                return int(length)
        except TypeError:
            pass
    for attr in ("gate_up_proj", "gate_proj", "down_proj"):
        param = getattr(experts_mod, attr, None)
        if isinstance(param, torch.Tensor) and param.ndim == 3:
            return int(param.shape[0])
    raise ValueError(f"Could not determine num_experts for {type(experts_mod).__name__!r}.")


def _infer_top_k(gate_mod: Any, mlp_mod: Any, config: Any, num_experts: int) -> int:
    for obj, attr in (
        (gate_mod, "top_k"),
        (mlp_mod, "top_k"),
        (config, "num_experts_per_tok"),
        (config, "top_k"),
    ):
        val = getattr(obj, attr, None)
        if isinstance(val, int) and val > 0:
            return min(val, num_experts)
    return min(2, num_experts)


def _infer_norm_topk_prob(gate_mod: Any, mlp_mod: Any, config: Any) -> bool:
    for obj in (gate_mod, mlp_mod, config):
        val = getattr(obj, "norm_topk_prob", None)
        if isinstance(val, bool):
            return val
    return False


def _compute_routing(
    gate_mod: nn.Module,
    x_chunk: torch.Tensor,
    *,
    top_k: int,
    norm_topk_prob: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run MoE router and return ``(topk_weights [N, k], topk_indices [N, k])``."""
    router_out = gate_mod(x_chunk)
    if isinstance(router_out, tuple):
        if len(router_out) == 3:
            router_logits, router_scores, router_indices = router_out
            indices = router_indices.reshape(-1, router_indices.shape[-1]).to(dtype=torch.long)
            scores = router_scores.reshape(-1, router_scores.shape[-1]).float()
            if scores.shape[-1] != indices.shape[-1]:
                scores = scores.gather(-1, indices)
            return scores, indices
        if len(router_out) == 2:
            first, second = router_out
            if second.dtype in (torch.int32, torch.int64, torch.int16, torch.uint8):
                indices = second.reshape(-1, second.shape[-1]).to(dtype=torch.long)
                scores = first.reshape(-1, first.shape[-1]).float()
                if scores.shape[-1] != indices.shape[-1]:
                    scores = scores.gather(-1, indices)
                return scores, indices
            router_logits = first
        else:
            router_logits = router_out[0]
    else:
        router_logits = router_out

    logits_2d = router_logits.reshape(-1, router_logits.shape[-1]).float()
    probs = F.softmax(logits_2d, dim=-1)
    k = min(int(top_k), int(probs.shape[-1]))
    topk_weights, topk_indices = torch.topk(probs, k=k, dim=-1)
    if norm_topk_prob:
        topk_weights = topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp(min=1e-12)
    return topk_weights, topk_indices.to(dtype=torch.long)


def _linear_or_matmul(x: torch.Tensor, w: torch.Tensor, *, expected_in: int) -> torch.Tensor:
    """Apply 2D weight matrix supporting both ``(out, in)`` and ``(in, out)`` layouts."""
    if w.ndim != 2:
        raise ValueError(f"Expected 2D expert projection weight, got shape {tuple(w.shape)}.")
    if w.shape[1] == expected_in:
        return F.linear(x, w)
    if w.shape[0] == expected_in:
        return x @ w
    raise ValueError(
        f"Incompatible weight shape {tuple(w.shape)} for input feature size {expected_in}."
    )


def _compute_all_expert_outputs(
    experts_mod: Any,
    x_chunk: torch.Tensor,
    *,
    num_experts: int,
) -> torch.Tensor:
    """Evaluate every expert on ``x_chunk`` ``[N, H]`` and return ``[N, E, H]``."""
    hidden_size = int(x_chunk.shape[-1])
    act_fn = getattr(experts_mod, "act_fn", F.silu)

    # Layout 1: HF v4 / legacy nn.ModuleList of per-expert modules.
    if hasattr(experts_mod, "__getitem__"):
        first_expert = None
        try:
            first_expert = experts_mod[0]
        except Exception:
            first_expert = None
        if isinstance(first_expert, nn.Module):
            outputs = [experts_mod[e](x_chunk) for e in range(num_experts)]
            return torch.stack(outputs, dim=1)

    # Layout 2: HF v5 batched experts (OlmoeExperts / Qwen3MoeExperts):
    # gate_up_proj [E, 2*I, H] (or [E, H, 2*I]) + down_proj [E, H, I] (or [E, I, H]).
    if hasattr(experts_mod, "gate_up_proj") and hasattr(experts_mod, "down_proj"):
        gu_all = experts_mod.gate_up_proj
        dp_all = experts_mod.down_proj
        x_in = x_chunk.to(device=gu_all.device, dtype=gu_all.dtype)
        outputs = []
        for e in range(num_experts):
            gu_e = gu_all[e]
            dp_e = dp_all[e]
            # Standard HF v5 stores (2*I, H) and (H, I); check dim 1 == hidden_size first.
            if gu_e.shape[1] == hidden_size:
                h_gu = F.linear(x_in, gu_e)
            elif gu_e.shape[0] == hidden_size:
                h_gu = x_in @ gu_e
            else:
                raise ValueError(
                    f"Incompatible gate_up_proj[{e}] shape {tuple(gu_e.shape)} for H={hidden_size}."
                )
            gate, up = h_gu.chunk(2, dim=-1)
            inter = act_fn(gate) * up
            inter_dim = int(inter.shape[-1])
            if dp_e.shape == (hidden_size, inter_dim):
                y_e = F.linear(inter, dp_e)
            elif dp_e.shape == (inter_dim, hidden_size):
                y_e = inter @ dp_e
            else:
                y_e = _linear_or_matmul(inter, dp_e, expected_in=inter_dim)
            outputs.append(y_e)
        return torch.stack(outputs, dim=1)

    # Layout 3: Separate 3D gate_proj / up_proj / down_proj batched tensors.
    if all(hasattr(experts_mod, attr) for attr in ("gate_proj", "up_proj", "down_proj")):
        g_all = experts_mod.gate_proj
        u_all = experts_mod.up_proj
        d_all = experts_mod.down_proj
        x_in = x_chunk.to(device=g_all.device, dtype=g_all.dtype)
        outputs = []
        for e in range(num_experts):
            gate = _linear_or_matmul(x_in, g_all[e], expected_in=hidden_size)
            up = _linear_or_matmul(x_in, u_all[e], expected_in=hidden_size)
            inter = act_fn(gate) * up
            y_e = _linear_or_matmul(inter, d_all[e], expected_in=int(inter.shape[-1]))
            outputs.append(y_e)
        return torch.stack(outputs, dim=1)

    raise TypeError(
        f"Unsupported experts module type {type(experts_mod).__name__!r}; "
        "expected ModuleList, batched gate_up_proj/down_proj, or separate 3D projections."
    )


def collect_moe_layer_stats(
    model: nn.Module,
    token_batches: Iterable[torch.Tensor | Mapping[str, Any]],
    *,
    token_chunk_size: int = 64,
    stats_device: str = "cpu",
) -> dict[int, dict[str, Any]]:
    """Collect per-layer REAP scores and float64 Gram matrices via forward hooks.

    Returns a ``weights_only=True``-safe dict keyed by ``int(layer_idx)``:
    ``{"reap_scores": list[float], "gram_matrix": Tensor[E, E] (float64 CPU),
    "mean_routing_weight_sum": float, "token_counts": Tensor[E], "num_tokens": int}``.
    """
    if token_chunk_size < 1:
        raise ValueError(f"token_chunk_size must be >= 1, got {token_chunk_size}.")
    acc_device = torch.device(stats_device)
    if acc_device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("stats_device='cuda' requested, but CUDA is not available.")

    moe_layers = _discover_moe_mlp_layers(model)
    if not moe_layers:
        raise ValueError("No MoE MLP layers with '.gate' and '.experts' were found on model.")

    config = getattr(model, "config", None)
    accumulators: dict[int, dict[str, Any]] = {}
    handles: list[Any] = []

    for layer_idx, mlp_mod in moe_layers:
        gate_mod = mlp_mod.gate
        experts_mod = mlp_mod.experts
        num_experts = _infer_num_experts(experts_mod, mlp_mod, config)
        top_k = _infer_top_k(gate_mod, mlp_mod, config, num_experts)
        norm_topk_prob = _infer_norm_topk_prob(gate_mod, mlp_mod, config)

        state = {
            "num_experts": num_experts,
            "gram_acc": torch.zeros((num_experts, num_experts), dtype=torch.float64, device=acc_device),
            "router_weight_sum": torch.zeros((num_experts,), dtype=torch.float64, device=acc_device),
            "activation_norm_weighted_sum": torch.zeros(
                (num_experts,), dtype=torch.float64, device=acc_device
            ),
            "token_counts": torch.zeros((num_experts,), dtype=torch.float64, device=acc_device),
            "routing_weight_sum_total": 0.0,
            "num_tokens": 0,
        }
        accumulators[layer_idx] = state

        def _make_hook(
            _layer_idx: int,
            _gate: nn.Module,
            _experts: Any,
            _num_experts: int,
            _top_k: int,
            _norm_topk: bool,
            _state: dict[str, Any],
        ):
            def _pre_hook(_mod: nn.Module, inputs: tuple[Any, ...]) -> None:
                if not inputs:
                    return
                hidden_states = inputs[0]
                if not isinstance(hidden_states, torch.Tensor):
                    return
                with torch.no_grad():
                    flat_x = hidden_states.detach().reshape(-1, hidden_states.shape[-1])
                    total_n = int(flat_x.shape[0])
                    if total_n == 0:
                        return
                    step = int(token_chunk_size)
                    for start in range(0, total_n, step):
                        stop = min(start + step, total_n)
                        x_chunk = flat_x[start:stop]
                        n_chunk = int(x_chunk.shape[0])

                        topk_w, topk_idx = _compute_routing(
                            _gate,
                            x_chunk,
                            top_k=_top_k,
                            norm_topk_prob=_norm_topk,
                        )
                        expert_outs = _compute_all_expert_outputs(
                            _experts,
                            x_chunk,
                            num_experts=_num_experts,
                        )

                        y_acc = expert_outs.detach().to(device=acc_device, dtype=torch.float64)
                        _state["gram_acc"].add_(torch.einsum("neh,nfh->ef", y_acc, y_acc))

                        y_norms = torch.linalg.vector_norm(y_acc, dim=-1)  # [N_chunk, E]
                        idx_acc = topk_idx.detach().to(device=acc_device, dtype=torch.long)
                        w_acc = topk_w.detach().to(device=acc_device, dtype=torch.float64)

                        routed_norms = y_norms.gather(1, idx_acc)
                        flat_idx = idx_acc.reshape(-1)
                        flat_w = w_acc.reshape(-1)
                        flat_wn = (w_acc * routed_norms).reshape(-1)

                        _state["router_weight_sum"].scatter_add_(0, flat_idx, flat_w)
                        _state["activation_norm_weighted_sum"].scatter_add_(0, flat_idx, flat_wn)
                        _state["token_counts"].scatter_add_(
                            0, flat_idx, torch.ones_like(flat_w)
                        )
                        _state["routing_weight_sum_total"] += float(w_acc.sum().item())
                        _state["num_tokens"] += n_chunk

            return _pre_hook

        handle = mlp_mod.register_forward_pre_hook(
            _make_hook(
                layer_idx,
                gate_mod,
                experts_mod,
                num_experts,
                top_k,
                norm_topk_prob,
                state,
            )
        )
        handles.append(handle)

    was_training = model.training
    model.eval()
    try:
        model_device = next(model.parameters()).device
    except StopIteration:
        model_device = torch.device("cpu")

    seen_batches = 0
    try:
        with torch.no_grad():
            for batch in token_batches:
                if isinstance(batch, Mapping):
                    input_ids = batch["input_ids"]
                    attention_mask = batch.get("attention_mask")
                else:
                    input_ids = batch
                    attention_mask = None
                if not isinstance(input_ids, torch.Tensor):
                    input_ids = torch.as_tensor(input_ids, dtype=torch.long)
                if input_ids.ndim == 1:
                    input_ids = input_ids.unsqueeze(0)
                if input_ids.numel() == 0:
                    continue
                kwargs: dict[str, Any] = {
                    "input_ids": input_ids.to(device=model_device, dtype=torch.long),
                    "use_cache": False,
                }
                if attention_mask is not None:
                    am = torch.as_tensor(attention_mask, dtype=torch.long)
                    if am.ndim == 1:
                        am = am.unsqueeze(0)
                    kwargs["attention_mask"] = am.to(device=model_device)
                model(**kwargs)
                seen_batches += 1
    finally:
        for handle in handles:
            handle.remove()
        if was_training:
            model.train()

    if seen_batches == 0:
        raise ValueError("No non-empty calibration token batches were provided.")

    results: dict[int, dict[str, Any]] = {}
    for layer_idx in sorted(accumulators.keys()):
        st = accumulators[layer_idx]
        n_tok = int(st["num_tokens"])
        if n_tok <= 0:
            raise RuntimeError(f"MoE layer {layer_idx} observed 0 tokens during calibration.")
        gram_raw = st["gram_acc"].detach().cpu().to(dtype=torch.float64)
        gram_sym = ((gram_raw + gram_raw.T) * 0.5) / float(n_tok)

        r_sum_cpu = st["router_weight_sum"].detach().cpu()
        a_sum_cpu = st["activation_norm_weighted_sum"].detach().cpu()
        counts_cpu = st["token_counts"].detach().cpu()

        reap_scores = compute_reap_scores(r_sum_cpu, a_sum_cpu, counts_cpu)
        mean_routing_weight_sum = float(st["routing_weight_sum_total"] / float(n_tok))

        results[int(layer_idx)] = {
            "reap_scores": [float(x) for x in reap_scores],
            "gram_matrix": gram_sym.contiguous(),
            "mean_routing_weight_sum": mean_routing_weight_sum,
            "token_counts": counts_cpu.to(dtype=torch.long).contiguous(),
            "num_tokens": n_tok,
        }
    return results


def _extract_text_from_jsonl_row(row: Mapping[str, Any]) -> str | None:
    for key in ("text", "content", "prompt"):
        val = row.get(key)
        if isinstance(val, str) and val.strip():
            return val
    messages = row.get("messages")
    if isinstance(messages, list):
        parts: list[str] = []
        for msg in messages:
            if isinstance(msg, Mapping):
                content = msg.get("content")
                if isinstance(content, str) and content.strip():
                    parts.append(content)
        if parts:
            return "\n".join(parts)
    return None


def _iter_calib_jsonl_batches(
    jsonl_path: Path,
    *,
    tokenizer: Any | None,
    max_samples: int,
    seq_len: int,
) -> Iterator[torch.Tensor]:
    emitted = 0
    with jsonl_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            if emitted >= max_samples:
                break
            stripped = line.strip()
            if not stripped:
                continue
            row = json.loads(stripped)
            if not isinstance(row, Mapping):
                continue
            raw_ids = row.get("input_ids")
            if isinstance(raw_ids, list) and raw_ids:
                ids = [int(x) for x in raw_ids[:seq_len]]
                yield torch.tensor([ids], dtype=torch.long)
                emitted += 1
                continue
            text = _extract_text_from_jsonl_row(row)
            if text is None:
                continue
            if tokenizer is None:
                raise ValueError(
                    "JSONL calibration row contains text without 'input_ids', "
                    "so a tokenizer is required."
                )
            enc = tokenizer(
                text,
                return_tensors="pt",
                truncation=True,
                max_length=seq_len,
                add_special_tokens=True,
            )
            input_ids = enc["input_ids"]
            if input_ids.numel() > 0:
                yield input_ids.to(dtype=torch.long)
                emitted += 1


def _iter_calib_pt_batches(
    pt_path: Path,
    *,
    max_samples: int,
    seq_len: int,
) -> Iterator[torch.Tensor]:
    payload = torch.load(pt_path, map_location="cpu", weights_only=True)
    if isinstance(payload, Mapping):
        payload = payload["input_ids"]
    emitted = 0
    if isinstance(payload, torch.Tensor):
        if payload.ndim == 1:
            yield payload[:seq_len].unsqueeze(0).to(dtype=torch.long)
            return
        for row_idx in range(min(int(payload.shape[0]), max_samples)):
            seq = payload[row_idx, :seq_len]
            if seq.numel() > 0:
                yield seq.unsqueeze(0).to(dtype=torch.long)
                emitted += 1
        return
    if isinstance(payload, Sequence):
        for item in payload:
            if emitted >= max_samples:
                break
            t = torch.as_tensor(item, dtype=torch.long)
            if t.ndim == 1:
                t = t[:seq_len].unsqueeze(0)
            elif t.ndim >= 2:
                t = t.reshape(-1, t.shape[-1])[0:1, :seq_len]
            if t.numel() > 0:
                yield t
                emitted += 1
        return
    raise ValueError(
        f"Unsupported --calib-pt payload type {type(payload).__name__!r}; "
        "expected Tensor, Sequence of tensors/lists, or dict with 'input_ids'."
    )


def main(argv: list[str] | None = None) -> int:
    from transformers import AutoModelForCausalLM, AutoTokenizer

    args = parse_args(argv)
    if (args.calib_jsonl is None) == (args.calib_pt is None):
        raise ValueError("Provide exactly one of --calib-jsonl or --calib-pt.")

    dtype_map = {
        "float32": torch.float32,
        "bfloat16": torch.bfloat16,
        "float16": torch.float16,
    }
    load_dtype = dtype_map[args.dtype]

    if args.device == "auto":
        run_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        run_device = torch.device(args.device)
        if run_device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested, but CUDA is not available.")

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=load_dtype,
        low_cpu_mem_usage=True,
    )
    model = model.to(run_device)
    model.eval()

    if args.calib_pt is not None:
        batches: Iterable[torch.Tensor] = _iter_calib_pt_batches(
            Path(args.calib_pt).expanduser().resolve(),
            max_samples=int(args.max_samples),
            seq_len=int(args.seq_len),
        )
    else:
        jsonl_path = Path(args.calib_jsonl).expanduser().resolve()
        tokenizer = None
        tok_source = args.tokenizer or args.model
        try:
            tokenizer = AutoTokenizer.from_pretrained(tok_source)
        except Exception:
            # Allow pre-tokenized JSONL rows with "input_ids" even without a tokenizer directory.
            tokenizer = None
        batches = _iter_calib_jsonl_batches(
            jsonl_path,
            tokenizer=tokenizer,
            max_samples=int(args.max_samples),
            seq_len=int(args.seq_len),
        )

    stats = collect_moe_layer_stats(
        model,
        batches,
        token_chunk_size=int(args.token_chunk_size),
        stats_device=str(args.stats_device),
    )

    out_path = Path(args.output).expanduser().resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(stats, out_path)
    print(
        f"[collect_moe_stats] layers={len(stats)} stats_device={args.stats_device} -> {out_path}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
