"""Pure-PyTorch MoE-to-Dense conversion (DO-ACP gld_reap, REAP, Gram Log-Det, AIMER).

Ported conceptually from krafton-ai/moe-to-dense (Apache-2.0) without nvidia-modelopt
or DeepSpeed dependencies, and AIMER (vllm-project/llm-compressor, arXiv:2603.18492).

Host-RAM safety: streams safetensors shards layer-by-layer via ``safe_open`` so
large MoE checkpoints (e.g. Qwen3-Coder-30B-A3B ~61 GB BF16) never require holding
a second full state dict in CPU RAM.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from pathlib import Path
from typing import Any, Literal, Mapping, Sequence

ScoringMethod = Literal["gld_reap", "reap", "gram_logdet", "aimer"]


@dataclass(frozen=True, slots=True)
class LayerConversionRecord:
    layer_idx: int
    selected_experts: tuple[int, ...]
    scores: tuple[float, ...]
    down_proj_scale: float
    scoring: str


class SafetensorsIndexReader:
    """Stream individual tensors from a HF safetensors checkpoint without full RAM load."""

    def __init__(self, model_dir: str | Path) -> None:
        self.model_dir = Path(model_dir).expanduser().resolve()
        index_path = self.model_dir / "model.safetensors.index.json"
        single_path = self.model_dir / "model.safetensors"
        if index_path.is_file():
            payload = json.loads(index_path.read_text(encoding="utf-8"))
            self._weight_map: dict[str, Path] = {
                str(k): self.model_dir / str(v)
                for k, v in payload.get("weight_map", {}).items()
            }
        elif single_path.is_file():
            from safetensors import safe_open

            with safe_open(str(single_path), framework="pt", device="cpu") as f:
                self._weight_map = {str(k): single_path for k in f.keys()}
        else:
            raise FileNotFoundError(
                f"No model.safetensors.index.json or model.safetensors found in {self.model_dir}"
            )
        self._handles: dict[Path, Any] = {}

    def keys(self) -> list[str]:
        return list(self._weight_map.keys())

    def has_key(self, key: str) -> bool:
        return key in self._weight_map

    def _open_shard(self, path: Path) -> Any:
        handle = self._handles.get(path)
        if handle is None:
            from safetensors import safe_open

            handle = safe_open(str(path), framework="pt", device="cpu")
            self._handles[path] = handle
        return handle

    def get_tensor(self, key: str, *, device: str = "cpu") -> Any:
        shard_path = self._weight_map.get(key)
        if shard_path is None:
            raise KeyError(f"Tensor key {key!r} not found in safetensors index under {self.model_dir}")
        handle = self._open_shard(shard_path)
        tensor = handle.get_tensor(key)
        return tensor.to(device=device) if device != "cpu" else tensor

    def release_shard_handles(self) -> None:
        self._handles.clear()


def compute_aimer_score(weights: Sequence[Any]) -> float:
    """Compute calibration-free AIMER score: ``sum(|w|) / sqrt(N * sum(w^2))``.

    Higher AIMER indicates more uniform/redundant weights; pruning removes the
    **highest** AIMER scores first. All-zero experts score ``0.0`` and are retained.
    Raises ``ValueError`` if any tensor contains NaN or Inf.
    """
    import torch

    total_abs = 0.0
    total_sq = 0.0
    total_n = 0
    for w in weights:
        t = w.detach().float()
        if not torch.isfinite(t).all():
            raise ValueError("Non-finite weight (NaN/Inf) encountered during AIMER scoring.")
        total_abs += float(t.abs().sum().item())
        total_sq += float(t.pow(2).sum().item())
        total_n += int(t.numel())
    if total_n == 0 or total_sq == 0.0:
        return 0.0
    denom = math.sqrt(float(total_n) * total_sq)
    if denom == 0.0 or not math.isfinite(denom):
        raise ValueError("Invalid AIMER denominator (non-finite or zero).")
    return total_abs / denom


def score_experts_aimer(expert_weights: Sequence[Sequence[Any]]) -> list[float]:
    """Return one AIMER score per expert (lower = more important, prune highest first)."""
    return [compute_aimer_score(tensors) for tensors in expert_weights]


def select_experts_aimer(scores: Sequence[float], keep_k: int) -> list[int]:
    """Select the ``keep_k`` experts with the **lowest** AIMER scores (pruning highest)."""
    if keep_k <= 0 or keep_k > len(scores):
        raise ValueError(f"keep_k={keep_k} must be in [1, {len(scores)}].")
    for s in scores:
        if not math.isfinite(float(s)):
            raise ValueError(f"Non-finite AIMER score encountered: {s!r}")
    # Stable sort ascending: all-zero experts (score=0.0) are kept first; highest pruned.
    ranked = sorted(range(len(scores)), key=lambda idx: (float(scores[idx]), idx))
    return sorted(ranked[:keep_k])


def compute_reap_scores(
    router_weight_sum: Any,
    activation_norm_weighted_sum: Any,
    token_counts: Any,
) -> list[float]:
    """Compute REAP (routing-weighted activation norm) importance per expert.

    Matches upstream ``krafton-ai/moe-to-dense`` ``modules/expert_importance.py``
    conditional-mean convention: divides accumulated routed signal by per-expert
    ``selected_count`` (returning ``0.0`` when an expert was never routed).
    """
    import torch

    r_sum = router_weight_sum.detach().float()
    a_sum = activation_norm_weighted_sum.detach().float()
    raw_counts = token_counts.detach().float()
    counts = raw_counts.clamp(min=1.0)
    scores = torch.where(raw_counts > 0, a_sum / counts, torch.zeros_like(r_sum))
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite REAP score encountered.")
    return [float(x) for x in scores.cpu().tolist()]


def compute_reap_from_gram(
    importance_scores: Any,
    gram_matrix: Any,
    *,
    normalize: bool = True,
) -> list[float]:
    """Compute upstream REAP proxy: ``conditional_prob * sqrt(diag(G))``.

    Directly mirrors ``modules/gram_logdet.py:compute_reap_scores`` in
    ``krafton-ai/moe-to-dense`` (normalizing to sum to 1 when ``normalize=True``).
    """
    import torch

    imp = torch.as_tensor(importance_scores, dtype=torch.float32).detach().cpu()
    g = gram_matrix.detach().float().cpu()
    if g.ndim != 2 or g.shape[0] != g.shape[1] or g.shape[0] != imp.numel():
        raise ValueError(
            f"Incompatible shapes: importance {tuple(imp.shape)}, gram {tuple(g.shape)}."
        )
    if not torch.isfinite(imp).all() or not torch.isfinite(g).all():
        raise ValueError("Non-finite values in importance_scores or gram_matrix.")
    act_norm = torch.diag(g).clamp(min=0.0).sqrt()
    scores = imp.clamp(min=0.0) * act_norm
    if normalize:
        total = float(scores.sum().item())
        scores = scores / total if total > 0.0 else torch.ones_like(scores) / max(1, scores.numel())
    return [float(x) for x in scores.tolist()]


def build_importance_weighted_gram(
    gram_matrix: Any,
    importance_scores: Sequence[float] | Any,
    *,
    reap_weight: float = 1.0,
) -> Any:
    """Build upstream DO-ACP importance-weighted Gram matrix ``K_{ij} = sqrt(I_i * I_j) * G_{ij}``.

    Mirrors ``modules/gram_logdet.py:build_importance_weighted_gram`` in
    ``krafton-ai/moe-to-dense`` (symmetrized ``(K + K.T) / 2``, PSD in FP64).
    ``reap_weight=1.0`` (default) matches exact upstream ``sqrt(I)``.
    """
    import torch

    g = gram_matrix.detach().double().cpu()
    imp = torch.as_tensor(importance_scores, dtype=torch.float64).detach().cpu()
    if g.ndim != 2 or g.shape[0] != g.shape[1] or g.shape[0] != imp.numel():
        raise ValueError(
            f"Gram matrix shape {tuple(g.shape)} must match len(importance_scores)={imp.numel()}."
        )
    if not torch.isfinite(imp).all() or not torch.isfinite(g).all():
        raise ValueError("Non-finite values in importance_scores or gram_matrix.")
    w = imp.clamp(min=0.0).pow(0.5 * float(reap_weight))
    k_mat = g * w.unsqueeze(0) * w.unsqueeze(1)
    return (k_mat + k_mat.T) * 0.5


def select_experts_gram_logdet(
    gram_matrix: Any,
    keep_k: int,
    *,
    lambda_reg: float | None = None,
    eps: float | None = None,
) -> list[int]:
    """Greedy Schur-complement maximization of ``log det(K_S + lambda_reg * I)``.

    Aligned with upstream ``krafton-ai/moe-to-dense`` ``modules/gram_logdet.py:gram_logdet_greedy``:
    - Computes in ``float64`` for numerical stability.
    - Defaults ``lambda_reg = max(mean(diag(K)) / keep_k, 1e-10)`` when unset.
    - Uses Schur complement ``K[e,e] + lambda_reg - K_eS (K_SS + lambda_reg I)^{-1} K_Se``.
    - Returns the ``keep_k`` selected expert indices in **selection order** (first = most valuable).
    """
    import torch

    k_mat = gram_matrix.detach().double().cpu()
    if k_mat.ndim != 2 or k_mat.shape[0] != k_mat.shape[1]:
        raise ValueError(f"Expected square Gram matrix [E, E], got {tuple(k_mat.shape)}.")
    num_experts = int(k_mat.shape[0])
    if keep_k <= 0 or keep_k > num_experts:
        raise ValueError(f"keep_k={keep_k} must be in [1, {num_experts}].")
    if not torch.isfinite(k_mat).all():
        raise ValueError("Non-finite values in Gram matrix.")

    reg = lambda_reg if lambda_reg is not None else eps
    if reg is None:
        reg = float(k_mat.diag().mean().item()) / float(keep_k)
    reg = max(float(reg), 1e-10)

    selected: list[int] = []
    remaining = set(range(num_experts))

    for _ in range(keep_k):
        best_gain = -float("inf")
        best_e = -1
        if not selected:
            for e in sorted(remaining):
                gain = float(torch.log((k_mat[e, e] + reg).clamp(min=1e-30)).item())
                if gain > best_gain:
                    best_gain = gain
                    best_e = e
        else:
            s_idx = selected
            k_ss = k_mat[s_idx][:, s_idx] + reg * torch.eye(len(s_idx), dtype=k_mat.dtype)
            k_ss_inv = torch.linalg.inv(k_ss)
            for e in sorted(remaining):
                k_es = k_mat[e, s_idx]
                schur = k_mat[e, e] + reg - k_es @ k_ss_inv @ k_es
                gain = float(torch.log(schur.clamp(min=1e-30)).item())
                if gain > best_gain:
                    best_gain = gain
                    best_e = e
        if best_e < 0:
            best_e = min(remaining)
        selected.append(best_e)
        remaining.remove(best_e)
    return selected


def select_experts_gld_reap(
    reap_scores: Sequence[float],
    gram_matrix: Any,
    keep_k: int,
    *,
    eps: float | None = None,
    reap_weight: float = 1.0,
) -> list[int]:
    """DO-ACP (``gld_reap``): greedy D-optimal selection on ``K_{ij} = sqrt(I_i * I_j) * G_{ij}``.

    Aligned with upstream ``krafton-ai/moe-to-dense`` ``modules/gram_logdet.py``:
    builds the symmetrized importance-weighted Gram matrix without correlation
    normalization and runs FP64 Schur-complement greedy selection.
    """
    k_mat = build_importance_weighted_gram(
        gram_matrix, reap_scores, reap_weight=reap_weight
    )
    return select_experts_gram_logdet(k_mat, keep_k, lambda_reg=eps)


def select_experts(
    scoring: ScoringMethod,
    *,
    keep_k: int,
    reap_scores: Sequence[float] | None = None,
    gram_matrix: Any | None = None,
    aimer_scores: Sequence[float] | None = None,
    reap_weight: float = 1.0,
    eps: float | None = None,
) -> tuple[list[int], list[float]]:
    """Dispatch expert selection by scoring method and return ``(selected_ids, score_list)``."""
    if scoring == "aimer":
        if aimer_scores is None:
            raise ValueError("aimer_scores required for scoring='aimer'.")
        return select_experts_aimer(aimer_scores, keep_k), [float(x) for x in aimer_scores]
    if scoring == "reap":
        if reap_scores is None:
            raise ValueError("reap_scores required for scoring='reap'.")
        ranked = sorted(range(len(reap_scores)), key=lambda i: (-float(reap_scores[i]), i))
        return sorted(ranked[:keep_k]), [float(x) for x in reap_scores]
    if scoring == "gram_logdet":
        if gram_matrix is None:
            raise ValueError("gram_matrix required for scoring='gram_logdet'.")
        sel = select_experts_gram_logdet(gram_matrix, keep_k, lambda_reg=eps)
        diag_scores = [float(x) for x in gram_matrix.detach().float().diag().cpu().tolist()]
        return sel, diag_scores
    if scoring == "gld_reap":
        if reap_scores is None or gram_matrix is None:
            raise ValueError("reap_scores and gram_matrix required for scoring='gld_reap'.")
        sel = select_experts_gld_reap(
            reap_scores, gram_matrix, keep_k, eps=eps, reap_weight=reap_weight
        )
        return sel, [float(x) for x in reap_scores]
    raise ValueError(f"Unsupported scoring method: {scoring!r}")


def compute_down_proj_scale(
    *,
    num_experts_per_tok: int,
    keep_k: int,
    norm_topk_prob: bool,
    mean_routing_weight_sum: float | None = None,
    scaling: Literal["uniform", "proportional"] = "uniform",
) -> float:
    """Scale concatenated pure-pruned expert ``down_proj`` weights to approximate MoE routing.

    Aligned with upstream ``krafton-ai/moe-to-dense`` ``modules/expert_merger.py``:
    - ``scaling="uniform"`` scales each of the ``G = keep_k`` groups by ``1 / keep_k``
      (or ``mean_routing_weight_sum / keep_k`` when unnormalized routing mass is supplied).
    - When ``norm_topk_prob=False`` and no ``mean_routing_weight_sum`` is provided,
      falls back to ``1 / num_experts_per_tok``.
    """
    if keep_k <= 0:
        raise ValueError(f"keep_k must be positive, got {keep_k}.")
    if scaling not in {"uniform", "proportional"}:
        raise ValueError(f"Unsupported scaling={scaling!r}; expected 'uniform' or 'proportional'.")
    if mean_routing_weight_sum is not None and mean_routing_weight_sum > 0.0:
        return float(mean_routing_weight_sum) / float(keep_k)
    if norm_topk_prob:
        return 1.0 / float(keep_k)
    return 1.0 / float(max(1, num_experts_per_tok))


def _concat_pure_pruned_experts(
    expert_triples: Sequence[tuple[Any, Any, Any]],
    *,
    down_proj_scale: float,
) -> tuple[Any, Any, Any]:
    """Concatenate ``K=k`` selected ``(gate_proj, up_proj, down_proj)`` expert weights."""
    import torch

    gate = torch.cat([g.detach() for g, _u, _d in expert_triples], dim=0).contiguous()
    up = torch.cat([u.detach() for _g, u, _d in expert_triples], dim=0).contiguous()
    down = torch.cat(
        [(d.detach().float() * float(down_proj_scale)).to(dtype=d.dtype) for _g, _u, d in expert_triples],
        dim=1,
    ).contiguous()
    return gate, up, down


def _copy_expert_weights_into_module(
    experts_mod: Any,
    expert_idx: int,
    gate_w: Any,
    up_w: Any,
    down_w: Any,
) -> None:
    """Copy concatenated ``(gate, up, down)`` weights into legacy ModuleList or v5 batched experts."""
    import torch

    # Legacy transformers <=4.x: nn.ModuleList of per-expert SwiGLU modules
    if hasattr(experts_mod, "__getitem__"):
        try:
            exp = experts_mod[expert_idx]
        except TypeError:
            exp = None
        if exp is not None and hasattr(exp, "gate_proj"):
            exp.gate_proj.weight.copy_(gate_w)
            exp.up_proj.weight.copy_(up_w)
            exp.down_proj.weight.copy_(down_w)
            return

    # transformers 5.x batched OlmoeExperts: fused gate_up_proj [E, 2*I, H] (or [E, H, 2*I]) + down_proj
    if hasattr(experts_mod, "gate_up_proj") and hasattr(experts_mod, "down_proj"):
        gu_target = experts_mod.gate_up_proj[expert_idx]
        d_target = experts_mod.down_proj[expert_idx]
        gate_up = torch.cat([gate_w, up_w], dim=0)
        if tuple(gu_target.shape) == tuple(gate_up.shape):
            gu_target.copy_(gate_up)
        elif tuple(gu_target.shape) == (gate_up.shape[1], gate_up.shape[0]):
            gu_target.copy_(gate_up.T)
        else:
            raise ValueError(
                f"Incompatible gate_up_proj shape: target {tuple(gu_target.shape)} vs {tuple(gate_up.shape)}."
            )
        if tuple(d_target.shape) == tuple(down_w.shape):
            d_target.copy_(down_w)
        elif tuple(d_target.shape) == (down_w.shape[1], down_w.shape[0]):
            d_target.copy_(down_w.T)
        else:
            raise ValueError(
                f"Incompatible down_proj shape: target {tuple(d_target.shape)} vs {tuple(down_w.shape)}."
            )
        return

    # Fallback: separate batched 3D gate_proj / up_proj / down_proj tensors
    if all(hasattr(experts_mod, attr) for attr in ("gate_proj", "up_proj", "down_proj")):
        experts_mod.gate_proj[expert_idx].copy_(gate_w)
        experts_mod.up_proj[expert_idx].copy_(up_w)
        experts_mod.down_proj[expert_idx].copy_(down_w)
        return

    raise TypeError(
        f"Unsupported experts module type {type(experts_mod).__name__!r}; "
        "expected subscriptable ModuleList or batched gate_up_proj/down_proj parameters."
    )


def convert_qwen3_moe_to_dense(
    source_config: Any,
    reader: SafetensorsIndexReader,
    output_dir: str | Path,
    *,
    scoring: ScoringMethod = "gld_reap",
    keep_k: int | None = None,
    layer_stats: Mapping[int, Mapping[str, Any]] | None = None,
    reap_weight: float = 1.0,
    dtype: Any | None = None,
    pre_distill_ppl: float | None = None,
) -> dict[str, Any]:
    """Convert ``Qwen3MoeForCausalLM`` to native HF ``Qwen3ForCausalLM`` (per-head q/k norm)."""
    import torch
    from transformers import Qwen3Config, Qwen3ForCausalLM

    target_k = int(keep_k or getattr(source_config, "num_experts_per_tok"))
    num_layers = int(source_config.num_hidden_layers)
    num_experts = int(source_config.num_experts)
    moe_inter = int(source_config.moe_intermediate_size)
    head_dim = int(getattr(source_config, "head_dim", source_config.hidden_size // source_config.num_attention_heads))
    norm_topk = bool(getattr(source_config, "norm_topk_prob", True))
    tie_emb = bool(getattr(source_config, "tie_word_embeddings", False))

    dense_cfg = Qwen3Config(
        vocab_size=int(source_config.vocab_size),
        hidden_size=int(source_config.hidden_size),
        intermediate_size=target_k * moe_inter,
        num_hidden_layers=num_layers,
        num_attention_heads=int(source_config.num_attention_heads),
        num_key_value_heads=int(source_config.num_key_value_heads),
        head_dim=head_dim,
        max_position_embeddings=int(getattr(source_config, "max_position_embeddings", 32768)),
        rms_norm_eps=float(getattr(source_config, "rms_norm_eps", 1e-6)),
        rope_theta=float(getattr(source_config, "rope_theta", 1000000.0)),
        tie_word_embeddings=tie_emb,
        bos_token_id=getattr(source_config, "bos_token_id", 151643),
        eos_token_id=getattr(source_config, "eos_token_id", 151645),
        pad_token_id=getattr(source_config, "pad_token_id", None),
        hidden_act=str(getattr(source_config, "hidden_act", "silu")),
    )
    model = Qwen3ForCausalLM(dense_cfg)
    if dtype is not None:
        model = model.to(dtype=dtype)

    records: list[dict[str, Any]] = []
    with torch.no_grad():
        # Stream embeddings / final norm / lm_head
        if reader.has_key("model.embed_tokens.weight"):
            model.model.embed_tokens.weight.copy_(reader.get_tensor("model.embed_tokens.weight"))
        if reader.has_key("model.norm.weight"):
            model.model.norm.weight.copy_(reader.get_tensor("model.norm.weight"))
        if not tie_emb and reader.has_key("lm_head.weight"):
            model.lm_head.weight.copy_(reader.get_tensor("lm_head.weight"))
        elif tie_emb:
            model.tie_weights()

        for layer_idx in range(num_layers):
            prefix = f"model.layers.{layer_idx}"
            layer = model.model.layers[layer_idx]
            for src_suffix, target_param in (
                ("input_layernorm.weight", layer.input_layernorm.weight),
                ("post_attention_layernorm.weight", layer.post_attention_layernorm.weight),
                ("self_attn.q_proj.weight", layer.self_attn.q_proj.weight),
                ("self_attn.k_proj.weight", layer.self_attn.k_proj.weight),
                ("self_attn.v_proj.weight", layer.self_attn.v_proj.weight),
                ("self_attn.o_proj.weight", layer.self_attn.o_proj.weight),
                ("self_attn.q_norm.weight", layer.self_attn.q_norm.weight),
                ("self_attn.k_norm.weight", layer.self_attn.k_norm.weight),
            ):
                key = f"{prefix}.{src_suffix}"
                if reader.has_key(key):
                    t = reader.get_tensor(key)
                    if src_suffix in {"self_attn.q_norm.weight", "self_attn.k_norm.weight"}:
                        if tuple(t.shape) != (head_dim,):
                            raise ValueError(
                                f"Expected Qwen3 per-head {src_suffix} shape ({head_dim},), got {tuple(t.shape)}."
                            )
                    target_param.copy_(t)

            stats = (layer_stats or {}).get(layer_idx, {})
            if scoring == "aimer":
                aimer_scores = []
                for e in range(num_experts):
                    g = reader.get_tensor(f"{prefix}.mlp.experts.{e}.gate_proj.weight")
                    u = reader.get_tensor(f"{prefix}.mlp.experts.{e}.up_proj.weight")
                    d = reader.get_tensor(f"{prefix}.mlp.experts.{e}.down_proj.weight")
                    aimer_scores.append(compute_aimer_score((g, u, d)))
                    del g, u, d
                selected, raw_scores = select_experts("aimer", keep_k=target_k, aimer_scores=aimer_scores)
            else:
                selected, raw_scores = select_experts(
                    scoring,
                    keep_k=target_k,
                    reap_scores=stats.get("reap_scores"),
                    gram_matrix=stats.get("gram_matrix"),
                    reap_weight=reap_weight,
                )

            scale = compute_down_proj_scale(
                num_experts_per_tok=int(source_config.num_experts_per_tok),
                keep_k=target_k,
                norm_topk_prob=norm_topk,
                mean_routing_weight_sum=stats.get("mean_routing_weight_sum"),
            )
            triples = [
                (
                    reader.get_tensor(f"{prefix}.mlp.experts.{e}.gate_proj.weight"),
                    reader.get_tensor(f"{prefix}.mlp.experts.{e}.up_proj.weight"),
                    reader.get_tensor(f"{prefix}.mlp.experts.{e}.down_proj.weight"),
                )
                for e in selected
            ]
            gate_w, up_w, down_w = _concat_pure_pruned_experts(triples, down_proj_scale=scale)
            layer.mlp.gate_proj.weight.copy_(gate_w)
            layer.mlp.up_proj.weight.copy_(up_w)
            layer.mlp.down_proj.weight.copy_(down_w)
            del triples, gate_w, up_w, down_w
            records.append(
                {
                    "layer_idx": layer_idx,
                    "selected_experts": selected,
                    "scores": raw_scores,
                    "down_proj_scale": scale,
                    "scoring": scoring,
                }
            )

    reader.release_shard_handles()
    out_path = Path(output_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_path, safe_serialization=True)
    manifest = {
        "adapter": "qwen3_moe_to_qwen3_dense",
        "target_architecture": "Qwen3ForCausalLM",
        "scoring": scoring,
        "keep_k": target_k,
        "norm_topk_prob": norm_topk,
        "tie_word_embeddings": tie_emb,
        "intermediate_size": target_k * moe_inter,
        "pre_distill_ppl": pre_distill_ppl,
        "layers": records,
    }
    (out_path / "conversion_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def convert_olmoe_to_dense(
    source_config: Any,
    reader: SafetensorsIndexReader,
    output_dir: str | Path,
    *,
    scoring: ScoringMethod = "gld_reap",
    keep_k: int | None = None,
    layer_stats: Mapping[int, Mapping[str, Any]] | None = None,
    reap_weight: float = 1.0,
    dtype: Any | None = None,
    pre_distill_ppl: float | None = None,
) -> dict[str, Any]:
    """Convert ``OlmoeForCausalLM`` to POC ``OlmoeForCausalLM(num_experts=1, num_experts_per_tok=1)``.

    Preserves OLMoE's full-dim ``[hidden_size]`` ``q_norm``/``k_norm`` directly without
    mis-converting into ``Qwen3ForCausalLM``.
    """
    import torch
    from transformers import OlmoeConfig, OlmoeForCausalLM

    target_k = int(keep_k or getattr(source_config, "num_experts_per_tok"))
    num_layers = int(source_config.num_hidden_layers)
    num_experts = int(source_config.num_experts)
    src_inter = int(source_config.intermediate_size)
    hidden_size = int(source_config.hidden_size)
    norm_topk = bool(getattr(source_config, "norm_topk_prob", False))
    tie_emb = bool(getattr(source_config, "tie_word_embeddings", False))

    dense_cfg = OlmoeConfig(
        vocab_size=int(source_config.vocab_size),
        hidden_size=hidden_size,
        intermediate_size=target_k * src_inter,
        num_hidden_layers=num_layers,
        num_attention_heads=int(source_config.num_attention_heads),
        num_key_value_heads=int(getattr(source_config, "num_key_value_heads", source_config.num_attention_heads)),
        max_position_embeddings=int(getattr(source_config, "max_position_embeddings", 4096)),
        rms_norm_eps=float(getattr(source_config, "rms_norm_eps", 1e-5)),
        rope_theta=float(getattr(source_config, "rope_theta", 10000.0)),
        num_experts=1,
        num_experts_per_tok=1,
        norm_topk_prob=norm_topk,
        output_router_logits=False,
        tie_word_embeddings=tie_emb,
        bos_token_id=getattr(source_config, "bos_token_id", None),
        eos_token_id=getattr(source_config, "eos_token_id", 50279),
        pad_token_id=getattr(source_config, "pad_token_id", 1),
    )
    model = OlmoeForCausalLM(dense_cfg)
    if dtype is not None:
        model = model.to(dtype=dtype)

    records: list[dict[str, Any]] = []
    with torch.no_grad():
        if reader.has_key("model.embed_tokens.weight"):
            model.model.embed_tokens.weight.copy_(reader.get_tensor("model.embed_tokens.weight"))
        if reader.has_key("model.norm.weight"):
            model.model.norm.weight.copy_(reader.get_tensor("model.norm.weight"))
        if not tie_emb and reader.has_key("lm_head.weight"):
            model.lm_head.weight.copy_(reader.get_tensor("lm_head.weight"))
        elif tie_emb:
            model.tie_weights()

        for layer_idx in range(num_layers):
            prefix = f"model.layers.{layer_idx}"
            layer = model.model.layers[layer_idx]
            for src_suffix, target_param in (
                ("input_layernorm.weight", layer.input_layernorm.weight),
                ("post_attention_layernorm.weight", layer.post_attention_layernorm.weight),
                ("self_attn.q_proj.weight", layer.self_attn.q_proj.weight),
                ("self_attn.k_proj.weight", layer.self_attn.k_proj.weight),
                ("self_attn.v_proj.weight", layer.self_attn.v_proj.weight),
                ("self_attn.o_proj.weight", layer.self_attn.o_proj.weight),
                ("self_attn.q_norm.weight", layer.self_attn.q_norm.weight),
                ("self_attn.k_norm.weight", layer.self_attn.k_norm.weight),
            ):
                key = f"{prefix}.{src_suffix}"
                if reader.has_key(key):
                    t = reader.get_tensor(key)
                    if src_suffix in {"self_attn.q_norm.weight", "self_attn.k_norm.weight"}:
                        if tuple(t.shape) != (hidden_size,):
                            raise ValueError(
                                f"Expected OLMoE full-dim {src_suffix} shape ({hidden_size},), got {tuple(t.shape)}."
                            )
                    target_param.copy_(t)

            # Set single-expert router gate to zero so softmax([0.0]) == 1.0 deterministically.
            layer.mlp.gate.weight.zero_()

            stats = (layer_stats or {}).get(layer_idx, {})
            if scoring == "aimer":
                aimer_scores = []
                for e in range(num_experts):
                    g = reader.get_tensor(f"{prefix}.mlp.experts.{e}.gate_proj.weight")
                    u = reader.get_tensor(f"{prefix}.mlp.experts.{e}.up_proj.weight")
                    d = reader.get_tensor(f"{prefix}.mlp.experts.{e}.down_proj.weight")
                    aimer_scores.append(compute_aimer_score((g, u, d)))
                    del g, u, d
                selected, raw_scores = select_experts("aimer", keep_k=target_k, aimer_scores=aimer_scores)
            else:
                selected, raw_scores = select_experts(
                    scoring,
                    keep_k=target_k,
                    reap_scores=stats.get("reap_scores"),
                    gram_matrix=stats.get("gram_matrix"),
                    reap_weight=reap_weight,
                )

            scale = compute_down_proj_scale(
                num_experts_per_tok=int(source_config.num_experts_per_tok),
                keep_k=target_k,
                norm_topk_prob=norm_topk,
                mean_routing_weight_sum=stats.get("mean_routing_weight_sum"),
            )
            triples = [
                (
                    reader.get_tensor(f"{prefix}.mlp.experts.{e}.gate_proj.weight"),
                    reader.get_tensor(f"{prefix}.mlp.experts.{e}.up_proj.weight"),
                    reader.get_tensor(f"{prefix}.mlp.experts.{e}.down_proj.weight"),
                )
                for e in selected
            ]
            gate_w, up_w, down_w = _concat_pure_pruned_experts(triples, down_proj_scale=scale)
            _copy_expert_weights_into_module(layer.mlp.experts, 0, gate_w, up_w, down_w)
            del triples, gate_w, up_w, down_w
            records.append(
                {
                    "layer_idx": layer_idx,
                    "selected_experts": selected,
                    "scores": raw_scores,
                    "down_proj_scale": scale,
                    "scoring": scoring,
                }
            )

    reader.release_shard_handles()
    out_path = Path(output_dir).expanduser().resolve()
    out_path.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(out_path, safe_serialization=True)
    manifest = {
        "adapter": "olmoe_to_olmoe_single_expert_dense",
        "target_architecture": "OlmoeForCausalLM",
        "num_experts": 1,
        "num_experts_per_tok": 1,
        "scoring": scoring,
        "keep_k": target_k,
        "norm_topk_prob": norm_topk,
        "tie_word_embeddings": tie_emb,
        "intermediate_size": target_k * src_inter,
        "pre_distill_ppl": pre_distill_ppl,
        "layers": records,
    }
    (out_path / "conversion_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def convert_moe_checkpoint(
    model_dir: str | Path,
    output_dir: str | Path,
    *,
    scoring: ScoringMethod = "gld_reap",
    keep_k: int | None = None,
    layer_stats: Mapping[int, Mapping[str, Any]] | None = None,
    reap_weight: float = 1.0,
    dtype: Any | None = None,
    pre_distill_ppl: float | None = None,
) -> dict[str, Any]:
    """Auto-dispatch MoE-to-Dense conversion by ``config.model_type``."""
    from transformers import AutoConfig

    cfg = AutoConfig.from_pretrained(str(model_dir))
    reader = SafetensorsIndexReader(model_dir)
    model_type = str(getattr(cfg, "model_type", "")).lower()
    if model_type == "qwen3_moe":
        return convert_qwen3_moe_to_dense(
            cfg,
            reader,
            output_dir,
            scoring=scoring,
            keep_k=keep_k,
            layer_stats=layer_stats,
            reap_weight=reap_weight,
            dtype=dtype,
            pre_distill_ppl=pre_distill_ppl,
        )
    if model_type == "olmoe":
        return convert_olmoe_to_dense(
            cfg,
            reader,
            output_dir,
            scoring=scoring,
            keep_k=keep_k,
            layer_stats=layer_stats,
            reap_weight=reap_weight,
            dtype=dtype,
            pre_distill_ppl=pre_distill_ppl,
        )
    raise ValueError(
        f"Unsupported MoE model_type={model_type!r}; supported: 'qwen3_moe', 'olmoe'."
    )


__all__ = [
    "LayerConversionRecord",
    "SafetensorsIndexReader",
    "ScoringMethod",
    "build_importance_weighted_gram",
    "compute_aimer_score",
    "compute_down_proj_scale",
    "compute_reap_from_gram",
    "compute_reap_scores",
    "convert_moe_checkpoint",
    "convert_olmoe_to_dense",
    "convert_qwen3_moe_to_dense",
    "score_experts_aimer",
    "select_experts",
    "select_experts_aimer",
    "select_experts_gld_reap",
    "select_experts_gram_logdet",
]
