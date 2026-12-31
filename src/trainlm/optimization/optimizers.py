"""Backend-neutral optimizer construction, Hybrid Muon+AdamW, and state-dtype policy."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
import math
import os
from typing import Any, Literal

import torch
from torch import nn

from trainlm.config import OptimizerConfig

_TORCH_DTYPES = {
    "float32": torch.float32,
    "float16": torch.float16,
    "bfloat16": torch.bfloat16,
}

_EXCLUDED_MUON_SEGMENTS = frozenset(
    {
        "emb",
        "embed",
        "embeds",
        "embedding",
        "embeddings",
        "embed_in",
        "embed_out",
        "embed_tokens",
        "lm_head",
        "output_head",
        "pos_emb",
        "position_embeddings",
        "scalar",
        "scalar_gate",
        "gate_scalar",
        "layer_scale",
        "tok_embeddings",
        "token_embedding",
        "word_embeddings",
        "wpe",
        "wte",
    }
)


def _is_muon_excluded_name(name: str) -> bool:
    segments = [seg for seg in name.lower().split(".") if seg]
    for seg in segments:
        if seg == "o_gate_proj":
            return True
        if seg == "value_embed_proj":
            # Dense projection from KV-sized value embeddings into hidden_size:
            # treat as a hidden linear matrix (not an nn.Embedding lookup table).
            continue
        if (
            seg in _EXCLUDED_MUON_SEGMENTS
            or "embed" in seg
            or "lm_head" in seg
            or "scalar" in seg
        ):
            return True
    if segments and (segments[-1] == "bias" or "norm" in segments[-1]):
        return True
    return False


def _is_adamw_no_decay_name(name: str) -> bool:
    segments = [seg for seg in name.lower().split(".") if seg]
    if any(seg == "o_gate_proj" for seg in segments):
        return True
    return _is_muon_excluded_name(name)


def _infer_qkv_split_sizes(
    module: nn.Module,
    param_name: str,
    param: torch.Tensor,
) -> tuple[int, int, int] | None:
    """Return ``(q_dim, k_dim, v_dim)`` for fused ``qkv_proj.weight`` modules."""
    segments = [seg for seg in param_name.split(".") if seg]
    if len(segments) < 2 or segments[-1] != "weight" or segments[-2] != "qkv_proj":
        return None
    if param.ndim != 2:
        return None
    out_dim = int(param.shape[0])
    parent_path = ".".join(segments[:-2])
    parent: Any = module
    if parent_path:
        for seg in parent_path.split("."):
            parent = getattr(parent, seg, None)
            if parent is None:
                break
    if parent is not None:
        n_q = getattr(parent, "num_attention_heads", None)
        n_kv = getattr(parent, "num_key_value_heads", None)
        hd = getattr(parent, "head_dim", None)
        if isinstance(n_q, int) and isinstance(n_kv, int) and isinstance(hd, int):
            q_d = n_q * hd
            kv_d = n_kv * hd
            if q_d > 0 and kv_d > 0 and q_d + 2 * kv_d == out_dim:
                return (q_d, kv_d, kv_d)
    if out_dim >= 6 and out_dim % 3 == 0:
        d = out_dim // 3
        return (d, d, d)
    return None


def _unwrap_module(module: nn.Module) -> nn.Module:
    current = module
    while True:
        if hasattr(current, "_orig_mod") and isinstance(current._orig_mod, nn.Module):
            current = current._orig_mod
            continue
        if hasattr(current, "module") and isinstance(current.module, nn.Module):
            current = current.module
            continue
        return current


_MUON_DIST_BUCKET_SIZE = 4


def _is_dtensor(tensor: Any) -> bool:
    return (
        hasattr(tensor, "to_local")
        and hasattr(tensor, "device_mesh")
        and hasattr(tensor, "placements")
    )


def _to_local_tensor(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.to_local() if _is_dtensor(tensor) else tensor


def _get_dtensor_types() -> tuple[Any, Any]:
    for mod_name in ("torch.distributed.tensor", "torch.distributed._tensor"):
        try:
            mod = __import__(mod_name, fromlist=["DTensor"])
            dt_cls = getattr(mod, "DTensor", None)
            placement_mod = __import__(f"{mod_name}.placement_types", fromlist=["Replicate"])
            rep_cls = getattr(placement_mod, "Replicate", None)
            if dt_cls is not None and rep_cls is not None:
                return dt_cls, rep_cls
        except Exception:
            continue
    raise RuntimeError("PyTorch DTensor and Replicate placement are required for distributed Muon.")


def newton_schulz_5(
    grad: torch.Tensor,
    *,
    steps: int = 5,
    coefficients: tuple[float, float, float] = (3.4445, -4.7750, 2.0315),
    eps: float = 1e-7,
    compute_dtype: torch.dtype | None = torch.bfloat16,
) -> torch.Tensor:
    """Orthogonalize a 2D+ gradient tensor using 5-step pure-PyTorch Newton-Schulz."""
    if grad.ndim < 2:
        raise ValueError("Newton-Schulz orthogonalization requires at least 2 dimensions.")
    if isinstance(steps, bool) or not isinstance(steps, int) or steps < 1:
        raise ValueError("steps must be a positive integer.")
    if len(coefficients) != 3:
        raise ValueError("coefficients must contain three floats.")

    a, b, c = (float(coefficients[0]), float(coefficients[1]), float(coefficients[2]))
    x = grad.to(dtype=compute_dtype) if compute_dtype is not None else grad.clone()
    core = _ns_core
    if x.is_cuda and not _ns_compile_disabled():
        compiled = _get_compiled_ns_core()
        if compiled is not None:
            core = compiled
    return core(x, steps, a, b, c, eps)


def _ns_core(
    x: torch.Tensor, steps: int, a: float, b: float, c: float, eps: float
) -> torch.Tensor:
    transposed = x.size(-2) > x.size(-1)
    if transposed:
        x = x.mT
    x = x / (x.norm(dim=(-2, -1), keepdim=True) + eps)
    for _ in range(steps):
        gram = x @ x.mT
        poly = b * gram + c * (gram @ gram)
        x = a * x + poly @ x
    if transposed:
        x = x.mT
    return x


_NS_COMPILED: Any = None
_NS_COMPILE_FAILED = False


def _ns_compile_disabled() -> bool:
    return (
        _NS_COMPILE_FAILED
        or os.environ.get("TORCH_COMPILE_DISABLE", "") == "1"
        or os.environ.get("TRAINLM_DISABLE_NS_COMPILE", "") == "1"
    )


def _get_compiled_ns_core() -> Any:
    """Lazily compile the Newton-Schulz kernel; ``None`` -> use eager."""

    global _NS_COMPILED, _NS_COMPILE_FAILED
    if _NS_COMPILED is not None:
        return _NS_COMPILED
    if _NS_COMPILE_FAILED or not hasattr(torch, "compile"):
        return None
    try:
        # One specialization per distinct matrix shape / step count.
        dynamo_cfg = getattr(getattr(torch, "_dynamo", None), "config", None)
        if dynamo_cfg is not None:
            for name in ("cache_size_limit", "recompile_limit"):
                if hasattr(dynamo_cfg, name):
                    setattr(dynamo_cfg, name, max(int(getattr(dynamo_cfg, name)), 64))
        _NS_COMPILED = _guarded_ns(torch.compile(_ns_core, fullgraph=True, dynamic=False))
    except Exception:
        _NS_COMPILE_FAILED = True
        return None
    return _NS_COMPILED


def _guarded_ns(compiled: Any) -> Any:
    """Fall back to eager (and stop trying) if compilation fails at call time."""

    def run(x, steps, a, b, c, eps):
        global _NS_COMPILE_FAILED
        if _NS_COMPILE_FAILED:
            return _ns_core(x, steps, a, b, c, eps)
        try:
            return compiled(x, steps, a, b, c, eps)
        except Exception:
            _NS_COMPILE_FAILED = True
            return _ns_core(x, steps, a, b, c, eps)

    return run


def _muon_lr_scale(
    rows: int,
    cols: int,
    *,
    adjust_lr: str,
    rms_scale: float,
) -> float:
    if adjust_lr == "match_rms_adamw":
        return float(rms_scale) * math.sqrt(float(max(rows, cols)))
    if adjust_lr == "spectral":
        return math.sqrt(max(1.0, float(rows) / float(cols)))
    if adjust_lr == "none":
        return 1.0
    raise ValueError(f"Unsupported muon_adjust_lr: {adjust_lr!r}")


def partition_muon_adamw_parameters(
    source: nn.Module | Iterable[nn.Parameter] | Iterable[tuple[str, nn.Parameter]],
) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
    """Partition unique trainable parameters into Muon (2D hidden linear) and AdamW groups.

    Tied weights (such as ``embed_tokens.weight`` and ``lm_head.weight``) are
    deduplicated by parameter identity and routed to AdamW if any alias matches
    an embedding, output head, norm, bias, or non-2D scalar/gate.
    """
    muon_params: list[nn.Parameter] = []
    adamw_params: list[nn.Parameter] = []

    if isinstance(source, nn.Module):
        excluded_ids: set[int] = set()
        norm_types: tuple[type[nn.Module], ...] = (
            nn.LayerNorm,
            nn.BatchNorm1d,
            nn.BatchNorm2d,
            nn.BatchNorm3d,
            nn.GroupNorm,
        )
        rms_norm_cls = getattr(nn, "RMSNorm", None)
        if isinstance(rms_norm_cls, type):
            norm_types = (*norm_types, rms_norm_cls)

        for mod in source.modules():
            if isinstance(mod, (nn.Embedding, *norm_types)):
                for param in mod.parameters(recurse=False):
                    excluded_ids.add(id(param))

        base = _unwrap_module(source)
        for getter_name in ("get_input_embeddings", "get_output_embeddings"):
            getter = getattr(base, getter_name, None)
            if callable(getter):
                try:
                    emb_mod = getter()
                except Exception:
                    emb_mod = None
                if isinstance(emb_mod, nn.Module):
                    for param in emb_mod.parameters():
                        excluded_ids.add(id(param))

        aliases_by_id: dict[int, list[str]] = {}
        unique_items: list[tuple[int, nn.Parameter]] = []
        for name, param in source.named_parameters(remove_duplicate=False):
            if not isinstance(param, nn.Parameter) or not param.requires_grad:
                continue
            pid = id(param)
            if pid not in aliases_by_id:
                aliases_by_id[pid] = [name]
                unique_items.append((pid, param))
            else:
                aliases_by_id[pid].append(name)

        for pid, param in unique_items:
            names = aliases_by_id[pid]
            is_hidden_matrix = (
                param.ndim == 2
                and min(param.shape) >= 2
                and pid not in excluded_ids
                and not any(_is_muon_excluded_name(name) for name in names)
            )
            if is_hidden_matrix:
                muon_params.append(param)
            else:
                adamw_params.append(param)
        return muon_params, adamw_params

    items = list(source)
    if not items:
        return muon_params, adamw_params

    if isinstance(items[0], tuple) and len(items[0]) == 2 and isinstance(items[0][0], str):
        aliases_by_id = {}
        unique_items = []
        for name, param in items:  # type: ignore[misc]
            if not isinstance(param, nn.Parameter):
                raise TypeError("Named parameters must contain torch.nn.Parameter values.")
            if not param.requires_grad:
                continue
            pid = id(param)
            if pid not in aliases_by_id:
                aliases_by_id[pid] = [name]
                unique_items.append((pid, param))
            else:
                aliases_by_id[pid].append(name)
        for pid, param in unique_items:
            names = aliases_by_id[pid]
            is_hidden_matrix = (
                param.ndim == 2
                and min(param.shape) >= 2
                and not any(_is_muon_excluded_name(name) for name in names)
            )
            if is_hidden_matrix:
                muon_params.append(param)
            else:
                adamw_params.append(param)
        return muon_params, adamw_params

    seen_ids: set[int] = set()
    trainable_items: list[nn.Parameter] = []
    for param in items:
        if not isinstance(param, nn.Parameter):
            raise TypeError("Optimizer parameters must be torch.nn.Parameter values.")
        if param.requires_grad:
            trainable_items.append(param)
    target_items = trainable_items or items  # type: ignore[assignment]
    for param in target_items:
        pid = id(param)
        if pid in seen_ids:
            continue
        seen_ids.add(pid)
        if param.ndim == 2 and min(param.shape) >= 2:
            muon_params.append(param)
        else:
            adamw_params.append(param)
    return muon_params, adamw_params


class HybridMuonAdamW(torch.optim.Optimizer):
    """Pure-PyTorch, zero-Triton hybrid Muon + AdamW optimizer.

    Routes 2D hidden weight matrices to Newton-Schulz orthogonalized ``Muon``
    updates and embeddings, ``lm_head``, norms, biases, and scalars to decoupled
    ``AdamW``. Avoids ``.item()`` host synchronizations for XLA/TorchTPU safety.
    """

    def __init__(
        self,
        params: (
            nn.Module
            | Iterable[nn.Parameter]
            | Iterable[tuple[str, nn.Parameter]]
            | Iterable[dict[str, Any]]
        ),
        *,
        lr: float = 3e-4,
        betas: tuple[float, float] = (0.9, 0.95),
        eps: float = 1e-8,
        weight_decay: float = 0.1,
        momentum: float = 0.95,
        nesterov: bool = True,
        ns_steps: int = 5,
        ns_coefficients: tuple[float, float, float] = (3.4445, -4.7750, 2.0315),
        rms_scale: float = 0.2,
        adjust_lr: Literal["match_rms_adamw", "spectral", "none"] = "match_rms_adamw",
        ns_dtype: torch.dtype | Literal["bfloat16", "float32"] = "bfloat16",
        adamw_lr: float | None = None,
        adamw_weight_decay: float | None = None,
        cautious_weight_decay: bool = False,
        mu_dtype: torch.dtype | Literal["bfloat16", "float32"] = torch.float32,
        nu_dtype: torch.dtype | Literal["bfloat16", "float32"] = torch.float32,
    ) -> None:
        if lr <= 0:
            raise ValueError("lr must be positive.")
        if not 0 <= momentum < 1:
            raise ValueError("momentum must be in [0, 1).")
        if ns_steps < 1:
            raise ValueError("ns_steps must be positive.")
        if len(ns_coefficients) != 3:
            raise ValueError("ns_coefficients must contain three values.")
        if rms_scale <= 0:
            raise ValueError("rms_scale must be positive.")
        if adjust_lr not in {"match_rms_adamw", "spectral", "none"}:
            raise ValueError(f"Unsupported adjust_lr: {adjust_lr!r}")
        if len(betas) != 2 or any(not 0 <= beta < 1 for beta in betas):
            raise ValueError("betas must contain two values in [0, 1).")
        if eps <= 0:
            raise ValueError("eps must be positive.")
        if weight_decay < 0:
            raise ValueError("weight_decay must be non-negative.")

        ns_dtype_name = (
            "bfloat16"
            if ns_dtype in {"bfloat16", torch.bfloat16}
            else "float32"
            if ns_dtype in {"float32", torch.float32}
            else None
        )
        if ns_dtype_name is None:
            raise ValueError(f"Unsupported ns_dtype: {ns_dtype!r}")
        resolved_mu_dtype = (
            _TORCH_DTYPES[mu_dtype] if isinstance(mu_dtype, str) else mu_dtype
        )
        resolved_nu_dtype = (
            _TORCH_DTYPES[nu_dtype] if isinstance(nu_dtype, str) else nu_dtype
        )
        if adamw_lr is not None and adamw_lr <= 0:
            raise ValueError("adamw_lr must be positive when configured.")
        if adamw_weight_decay is not None and adamw_weight_decay < 0:
            raise ValueError("adamw_weight_decay must be non-negative when configured.")

        self.mu_dtype = resolved_mu_dtype
        self.nu_dtype = resolved_nu_dtype
        self._mu_dtype_name = (
            "bfloat16" if resolved_mu_dtype == torch.bfloat16 else "float32"
        )
        self._nu_dtype_name = (
            "bfloat16" if resolved_nu_dtype == torch.bfloat16 else "float32"
        )

        defaults: dict[str, Any] = {
            "lr": float(lr),
            "betas": (float(betas[0]), float(betas[1])),
            "eps": float(eps),
            "weight_decay": float(weight_decay),
            "momentum": float(momentum),
            "nesterov": bool(nesterov),
            "ns_steps": int(ns_steps),
            "ns_coefficients": (
                float(ns_coefficients[0]),
                float(ns_coefficients[1]),
                float(ns_coefficients[2]),
            ),
            "rms_scale": float(rms_scale),
            "adjust_lr": adjust_lr,
            "ns_dtype": ns_dtype_name,
            "cautious_weight_decay": bool(cautious_weight_decay),
            "use_muon": False,
        }

        self._qkv_split_sizes: dict[int, tuple[int, int, int]] = {}
        param_groups: list[dict[str, Any]]
        if isinstance(params, nn.Module):
            muon_params, adamw_params = partition_muon_adamw_parameters(params)
            no_decay_ids: set[int] = set()
            norm_types: tuple[type[nn.Module], ...] = (
                nn.LayerNorm,
                nn.BatchNorm1d,
                nn.BatchNorm2d,
                nn.BatchNorm3d,
                nn.GroupNorm,
            )
            rms_norm_cls = getattr(nn, "RMSNorm", None)
            if isinstance(rms_norm_cls, type):
                norm_types = (*norm_types, rms_norm_cls)
            for mod in params.modules():
                if isinstance(mod, (nn.Embedding, *norm_types)):
                    for p in mod.parameters(recurse=False):
                        no_decay_ids.add(id(p))
            for pname, p in params.named_parameters(remove_duplicate=False):
                if p.ndim < 2 or _is_adamw_no_decay_name(pname):
                    no_decay_ids.add(id(p))
                split_sizes = _infer_qkv_split_sizes(params, pname, p)
                if split_sizes is not None:
                    self._qkv_split_sizes[id(p)] = split_sizes
            adamw_no_decay = [p for p in adamw_params if id(p) in no_decay_ids]
            adamw_decay = [p for p in adamw_params if id(p) not in no_decay_ids]
            param_groups = self._build_groups(
                muon_params=muon_params,
                adamw_params=adamw_decay,
                adamw_no_decay_params=adamw_no_decay,
                defaults=defaults,
                adamw_lr=adamw_lr,
                adamw_weight_decay=adamw_weight_decay,
            )
        else:
            raw_items = list(params)
            if not raw_items:
                raise ValueError("HybridMuonAdamW requires at least one parameter.")
            if isinstance(raw_items[0], dict):
                param_groups = raw_items  # type: ignore[assignment]
            else:
                muon_params, adamw_params = partition_muon_adamw_parameters(raw_items)
                no_decay_ids = set()
                if isinstance(raw_items[0], tuple) and len(raw_items[0]) == 2 and isinstance(raw_items[0][0], str):
                    for pname, p in raw_items:  # type: ignore[misc]
                        if p.ndim < 2 or _is_adamw_no_decay_name(pname):
                            no_decay_ids.add(id(p))
                else:
                    for p in adamw_params:
                        if p.ndim < 2:
                            no_decay_ids.add(id(p))
                adamw_no_decay = [p for p in adamw_params if id(p) in no_decay_ids]
                adamw_decay = [p for p in adamw_params if id(p) not in no_decay_ids]
                param_groups = self._build_groups(
                    muon_params=muon_params,
                    adamw_params=adamw_decay,
                    adamw_no_decay_params=adamw_no_decay,
                    defaults=defaults,
                    adamw_lr=adamw_lr,
                    adamw_weight_decay=adamw_weight_decay,
                )

        if not param_groups:
            raise ValueError("HybridMuonAdamW requires at least one trainable parameter.")
        super().__init__(param_groups, defaults)

    @staticmethod
    def _build_groups(
        *,
        muon_params: list[nn.Parameter],
        adamw_params: list[nn.Parameter],
        defaults: Mapping[str, Any],
        adamw_lr: float | None,
        adamw_weight_decay: float | None,
        adamw_no_decay_params: list[nn.Parameter] | None = None,
    ) -> list[dict[str, Any]]:
        groups: list[dict[str, Any]] = []
        if muon_params:
            muon_group = dict(defaults)
            muon_group["params"] = muon_params
            muon_group["use_muon"] = True
            groups.append(muon_group)
        if adamw_params:
            adamw_group = dict(defaults)
            adamw_group["params"] = adamw_params
            adamw_group["use_muon"] = False
            if adamw_lr is not None:
                adamw_group["lr"] = float(adamw_lr)
            if adamw_weight_decay is not None:
                adamw_group["weight_decay"] = float(adamw_weight_decay)
            groups.append(adamw_group)
        if adamw_no_decay_params:
            no_decay_group = dict(defaults)
            no_decay_group["params"] = adamw_no_decay_params
            no_decay_group["use_muon"] = False
            no_decay_group["weight_decay"] = 0.0
            if adamw_lr is not None:
                no_decay_group["lr"] = float(adamw_lr)
            groups.append(no_decay_group)
        return groups

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        super().load_state_dict(state_dict)
        for group in self.param_groups:
            use_muon = bool(group.get("use_muon", False))
            for param in group["params"]:
                state = self.state.get(param)
                if not state:
                    continue
                step_val = state.get("step")
                if isinstance(step_val, torch.Tensor):
                    state["step"] = step_val.to(device=param.device, dtype=torch.float32)
                if use_muon:
                    buf = state.get("momentum_buffer")
                    if isinstance(buf, torch.Tensor):
                        target_dtype = (
                            self.mu_dtype if self.mu_dtype != torch.float32 else param.dtype
                        )
                        if buf.device != param.device or buf.dtype != target_dtype:
                            state["momentum_buffer"] = buf.to(
                                device=param.device, dtype=target_dtype
                            )
                else:
                    exp_avg = state.get("exp_avg")
                    if isinstance(exp_avg, torch.Tensor) and (
                        exp_avg.device != param.device or exp_avg.dtype != self.mu_dtype
                    ):
                        state["exp_avg"] = exp_avg.to(
                            device=param.device, dtype=self.mu_dtype
                        )
                    exp_avg_sq = state.get("exp_avg_sq")
                    if isinstance(exp_avg_sq, torch.Tensor) and (
                        exp_avg_sq.device != param.device
                        or exp_avg_sq.dtype != self.nu_dtype
                    ):
                        state["exp_avg_sq"] = exp_avg_sq.to(
                            device=param.device, dtype=self.nu_dtype
                        )

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            use_muon = bool(group.get("use_muon", False))
            lr = group["lr"]
            weight_decay = float(group.get("weight_decay", 0.0))
            cautious_wd = bool(group.get("cautious_weight_decay", False))

            if use_muon:
                dtensor_params = [
                    p for p in group["params"] if p.grad is not None and _is_dtensor(p)
                ]
                if dtensor_params:
                    self._step_muon_group_distributed(
                        group,
                        lr=lr,
                        weight_decay=weight_decay,
                        cautious_wd=cautious_wd,
                    )
                    continue

                momentum = float(group.get("momentum", 0.95))
                nesterov = bool(group.get("nesterov", True))
                ns_steps = int(group.get("ns_steps", 5))
                ns_coeffs = group.get("ns_coefficients", (3.4445, -4.7750, 2.0315))
                rms_scale = float(group.get("rms_scale", 0.2))
                adjust_lr = str(group.get("adjust_lr", "match_rms_adamw"))
                ns_dtype_key = str(group.get("ns_dtype", "bfloat16"))
                ns_dtype = _TORCH_DTYPES[ns_dtype_key]

                for param in group["params"]:
                    grad = param.grad
                    if grad is None:
                        continue
                    if grad.is_sparse:
                        raise RuntimeError("HybridMuonAdamW does not support sparse gradients.")

                    state = self.state[param]
                    if not state:
                        buf_dtype = (
                            self.mu_dtype if self.mu_dtype != torch.float32 else param.dtype
                        )
                        state["step"] = torch.zeros(
                            (), dtype=torch.float32, device=param.device
                        )
                        state["momentum_buffer"] = torch.zeros_like(
                            param, dtype=buf_dtype
                        )
                    state["step"].add_(1.0)
                    buf = state["momentum_buffer"]
                    grad_in = grad if grad.dtype == buf.dtype else grad.to(dtype=buf.dtype)
                    buf.lerp_(grad_in, 1.0 - momentum)
                    update_in = grad_in.lerp(buf, momentum) if nesterov else buf

                    qkv_splits = self._qkv_split_sizes.get(id(param))
                    if qkv_splits is not None:
                        orth_slices: list[torch.Tensor] = []
                        scaled_slices: list[torch.Tensor] = []
                        offset = 0
                        for slice_rows in qkv_splits:
                            upd_slice = update_in[offset : offset + slice_rows]
                            orth_slice = newton_schulz_5(
                                upd_slice,
                                steps=ns_steps,
                                coefficients=ns_coeffs,
                                compute_dtype=ns_dtype,
                            ).to(dtype=param.dtype)
                            slice_scale = _muon_lr_scale(
                                slice_rows,
                                param.size(-1),
                                adjust_lr=adjust_lr,
                                rms_scale=rms_scale,
                            )
                            orth_slices.append(orth_slice)
                            scaled_slices.append(orth_slice * slice_scale)
                            offset += slice_rows
                        orth = torch.cat(orth_slices, dim=0)
                        scaled_orth = torch.cat(scaled_slices, dim=0)
                        self._apply_decoupled_weight_decay(
                            param,
                            orth,
                            lr=lr,
                            weight_decay=weight_decay,
                            cautious=cautious_wd,
                        )
                        if isinstance(lr, torch.Tensor):
                            param.add_(scaled_orth * (-lr.to(dtype=param.dtype)))
                        else:
                            param.add_(scaled_orth, alpha=-float(lr))
                    else:
                        orth = newton_schulz_5(
                            update_in,
                            steps=ns_steps,
                            coefficients=ns_coeffs,
                            compute_dtype=ns_dtype,
                        ).to(dtype=param.dtype)

                        scale = _muon_lr_scale(
                            param.size(-2),
                            param.size(-1),
                            adjust_lr=adjust_lr,
                            rms_scale=rms_scale,
                        )
                        self._apply_decoupled_weight_decay(
                            param,
                            orth,
                            lr=lr,
                            weight_decay=weight_decay,
                            cautious=cautious_wd,
                        )
                        if isinstance(lr, torch.Tensor):
                            param.add_(orth * (-scale * lr.to(dtype=param.dtype)))
                        else:
                            param.add_(orth, alpha=-float(lr) * scale)
            else:
                self._step_adamw_group(
                    group,
                    lr=lr,
                    weight_decay=weight_decay,
                    cautious_wd=cautious_wd,
                )

        return loss

    def _step_muon_group_distributed(
        self,
        group: Mapping[str, Any],
        *,
        lr: float | torch.Tensor,
        weight_decay: float,
        cautious_wd: bool,
    ) -> None:
        """Owner-rank DMuon for DTensor-sharded 2D weights (uneven-Shard(0)-safe)."""
        dist = getattr(torch, "distributed", None)
        if dist is None or not dist.is_initialized():
            raise RuntimeError("Distributed Muon requires torch.distributed to be initialized.")
        dt_cls, rep_cls = _get_dtensor_types()

        momentum = float(group.get("momentum", 0.95))
        nesterov = bool(group.get("nesterov", True))
        ns_steps = int(group.get("ns_steps", 5))
        ns_coeffs = group.get("ns_coefficients", (3.4445, -4.7750, 2.0315))
        rms_scale = float(group.get("rms_scale", 0.2))
        adjust_lr = str(group.get("adjust_lr", "match_rms_adamw"))
        ns_dtype_key = str(group.get("ns_dtype", "bfloat16"))
        ns_dtype = _TORCH_DTYPES[ns_dtype_key]

        active_params = [p for p in group["params"] if p.grad is not None]
        for bucket_start in range(0, len(active_params), _MUON_DIST_BUCKET_SIZE):
            bucket = active_params[bucket_start : bucket_start + _MUON_DIST_BUCKET_SIZE]
            prepared: list[tuple[int, nn.Parameter, torch.Tensor]] = []
            for local_idx, param in enumerate(bucket):
                param_idx = bucket_start + local_idx
                grad = param.grad
                if grad is None:
                    continue
                if grad.is_sparse:
                    raise RuntimeError("HybridMuonAdamW does not support sparse gradients.")
                p_local = _to_local_tensor(param)
                g_local = _to_local_tensor(grad)

                state = self.state[param]
                if not state:
                    buf_dtype = self.mu_dtype if self.mu_dtype != torch.float32 else param.dtype
                    state["step"] = torch.zeros((), dtype=torch.float32, device=p_local.device)
                    state["momentum_buffer"] = torch.zeros_like(param, dtype=buf_dtype)
                state["step"].add_(1.0)
                buf_dt = state["momentum_buffer"]
                buf_local = _to_local_tensor(buf_dt)
                grad_in = g_local if g_local.dtype == buf_local.dtype else g_local.to(dtype=buf_local.dtype)
                buf_local.lerp_(grad_in, 1.0 - momentum)
                update_in_local = grad_in.lerp(buf_local, momentum) if nesterov else buf_local
                if _is_dtensor(param):
                    update_dt = dt_cls.from_local(
                        update_in_local,
                        param.device_mesh,
                        param.placements,
                        shape=param.shape,
                        stride=param.stride(),
                    )
                    prepared.append((param_idx, param, update_dt.full_tensor()))
                else:
                    prepared.append((param_idx, param, update_in_local))

            for param_idx, param, full_update in prepared:
                p_local = _to_local_tensor(param)
                if _is_dtensor(param):
                    mesh = param.device_mesh
                    mesh_ndim = int(getattr(mesh, "ndim", 1))
                    if mesh_ndim <= 1:
                        mesh_pg = mesh.get_group()
                        dp_rank = int(dist.get_rank(mesh_pg))
                        dp_world = int(dist.get_world_size(mesh_pg))
                        owner_rank = param_idx % dp_world
                        if dp_rank == owner_rank:
                            orth_full = newton_schulz_5(
                                full_update,
                                steps=ns_steps,
                                coefficients=ns_coeffs,
                                compute_dtype=ns_dtype,
                            ).to(dtype=param.dtype)
                        else:
                            orth_full = torch.empty(
                                param.shape, dtype=param.dtype, device=p_local.device
                            )
                        owner_global = (
                            int(dist.get_global_rank(mesh_pg, owner_rank))
                            if callable(getattr(dist, "get_global_rank", None))
                            else owner_rank
                        )
                        dist.broadcast(orth_full, src=owner_global, group=mesh_pg)
                        placements_rep = [rep_cls()]
                    else:
                        pgs = [mesh.get_group(dim) for dim in range(mesh_ndim)]
                        coords = [int(dist.get_rank(pg)) for pg in pgs]
                        sizes = [int(dist.get_world_size(pg)) for pg in pgs]
                        total_ranks = max(1, math.prod(sizes))
                        owner_linear = param_idx % total_ranks
                        owner_coords = [0] * mesh_ndim
                        rem = owner_linear
                        for dim in range(mesh_ndim - 1, -1, -1):
                            owner_coords[dim] = rem % sizes[dim]
                            rem //= sizes[dim]

                        if coords == owner_coords:
                            orth_full = newton_schulz_5(
                                full_update,
                                steps=ns_steps,
                                coefficients=ns_coeffs,
                                compute_dtype=ns_dtype,
                            ).to(dtype=param.dtype)
                        else:
                            orth_full = torch.empty(
                                param.shape, dtype=param.dtype, device=p_local.device
                            )

                        for dim in range(mesh_ndim):
                            if sizes[dim] > 1 and coords[dim + 1 :] == owner_coords[dim + 1 :]:
                                pg_d = pgs[dim]
                                owner_d = owner_coords[dim]
                                owner_global_d = (
                                    int(dist.get_global_rank(pg_d, owner_d))
                                    if callable(getattr(dist, "get_global_rank", None))
                                    else owner_d
                                )
                                dist.broadcast(orth_full, src=owner_global_d, group=pg_d)
                        placements_rep = [rep_cls()] * mesh_ndim

                    orth_dt = dt_cls.from_local(
                        orth_full,
                        mesh,
                        placements_rep,
                        shape=param.shape,
                        stride=param.stride(),
                    ).redistribute(mesh, param.placements)
                    orth_local = orth_dt.to_local()
                else:
                    orth_local = newton_schulz_5(
                        full_update,
                        steps=ns_steps,
                        coefficients=ns_coeffs,
                        compute_dtype=ns_dtype,
                    ).to(dtype=param.dtype)

                if p_local.numel() == 0:
                    continue
                scale = _muon_lr_scale(
                    param.size(-2),
                    param.size(-1),
                    adjust_lr=adjust_lr,
                    rms_scale=rms_scale,
                )
                self._apply_decoupled_weight_decay(
                    p_local,
                    orth_local,
                    lr=lr,
                    weight_decay=weight_decay,
                    cautious=cautious_wd,
                )
                if isinstance(lr, torch.Tensor):
                    p_local.add_(orth_local * (-scale * lr.to(device=p_local.device, dtype=p_local.dtype)))
                else:
                    p_local.add_(orth_local, alpha=-float(lr) * scale)

    @staticmethod
    def _foreach_scale_with_scalars(
        tensors: list[torch.Tensor],
        scalars: list[torch.Tensor],
        *,
        div: bool,
    ) -> list[torch.Tensor]:
        op_name = "_foreach_div" if div else "_foreach_mul"
        fn = getattr(torch, op_name, None)
        if callable(fn):
            try:
                return list(fn(tensors, scalars))
            except RuntimeError:
                pass
        if div:
            return [t / s for t, s in zip(tensors, scalars)]
        return [t * s for t, s in zip(tensors, scalars)]

    def _step_adamw_group(
        self,
        group: Mapping[str, Any],
        *,
        lr: float | torch.Tensor,
        weight_decay: float,
        cautious_wd: bool,
    ) -> None:
        beta1, beta2 = group.get("betas", (0.9, 0.95))
        eps = float(group.get("eps", 1e-8))

        buckets: dict[tuple[torch.device, torch.dtype], list[tuple[nn.Parameter, torch.Tensor]]] = {}
        for param in group["params"]:
            grad = param.grad
            if grad is None:
                continue
            if grad.is_sparse:
                raise RuntimeError("HybridMuonAdamW does not support sparse gradients.")
            key = (param.device, param.dtype)
            buckets.setdefault(key, []).append((param, grad))

        has_foreach = all(
            callable(getattr(torch, name, None))
            for name in (
                "_foreach_add_",
                "_foreach_lerp_",
                "_foreach_mul_",
                "_foreach_addcmul_",
                "_foreach_sqrt",
                "_foreach_div",
                "_foreach_mul",
            )
        )

        for (device, param_dtype), pairs in buckets.items():
            use_foreach = has_foreach and device.type in {"cuda", "cpu"}
            if not use_foreach:
                for param, grad in pairs:
                    state = self.state[param]
                    if not state:
                        state["step"] = torch.zeros(
                            (), dtype=torch.float32, device=param.device
                        )
                        state["exp_avg"] = torch.zeros_like(param, dtype=self.mu_dtype)
                        state["exp_avg_sq"] = torch.zeros_like(
                            param, dtype=self.nu_dtype
                        )
                    step_t = state["step"]
                    step_t.add_(1.0)
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]

                    g_mu = grad if grad.dtype == exp_avg.dtype else grad.to(dtype=exp_avg.dtype)
                    g_nu = grad if grad.dtype == exp_avg_sq.dtype else grad.to(dtype=exp_avg_sq.dtype)
                    exp_avg.lerp_(g_mu, 1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(g_nu, g_nu, value=1.0 - beta2)

                    bias_correction1 = 1.0 - (beta1 ** step_t)
                    bias_correction2_sqrt = torch.sqrt(1.0 - (beta2 ** step_t))
                    denom = (exp_avg_sq.float().sqrt() / bias_correction2_sqrt).add_(eps)
                    adam_dir = (exp_avg.float() / denom) / bias_correction1

                    self._apply_decoupled_weight_decay(
                        param,
                        adam_dir.to(dtype=param.dtype),
                        lr=lr,
                        weight_decay=weight_decay,
                        cautious=cautious_wd,
                    )
                    if isinstance(lr, torch.Tensor):
                        param.add_((-lr.float() * adam_dir).to(dtype=param.dtype))
                    else:
                        param.add_(adam_dir.to(dtype=param.dtype), alpha=-float(lr))
                continue

            params: list[torch.Tensor] = []
            grads: list[torch.Tensor] = []
            steps: list[torch.Tensor] = []
            exp_avgs: list[torch.Tensor] = []
            exp_avg_sqs: list[torch.Tensor] = []

            for param, grad in pairs:
                p_local = _to_local_tensor(param)
                g_local = _to_local_tensor(grad)
                state = self.state[param]
                if not state:
                    state["step"] = torch.zeros((), dtype=torch.float32, device=p_local.device)
                    state["exp_avg"] = torch.zeros_like(param, dtype=self.mu_dtype)
                    state["exp_avg_sq"] = torch.zeros_like(param, dtype=self.nu_dtype)
                if p_local.numel() == 0:
                    state["step"].add_(1.0)
                    continue
                params.append(p_local)
                grads.append(g_local)
                steps.append(state["step"])
                exp_avgs.append(_to_local_tensor(state["exp_avg"]))
                exp_avg_sqs.append(_to_local_tensor(state["exp_avg_sq"]))
            if not params:
                continue

            torch._foreach_add_(steps, 1.0)
            grads_mu = [
                g if g.dtype == self.mu_dtype else g.to(dtype=self.mu_dtype)
                for g in grads
            ]
            grads_nu = [
                g if g.dtype == self.nu_dtype else g.to(dtype=self.nu_dtype)
                for g in grads
            ]
            torch._foreach_lerp_(exp_avgs, grads_mu, 1.0 - beta1)
            torch._foreach_mul_(exp_avg_sqs, beta2)
            torch._foreach_addcmul_(exp_avg_sqs, grads_nu, grads_nu, value=1.0 - beta2)

            steps_stack = torch.stack(steps)
            bc1_list = list((1.0 - (beta1 ** steps_stack)).unbind(0))
            bc2_sqrt_list = list(torch.sqrt(1.0 - (beta2 ** steps_stack)).unbind(0))

            exp_avgs_f32 = (
                exp_avgs
                if self.mu_dtype == torch.float32
                else [m.float() for m in exp_avgs]
            )
            exp_avg_sqs_f32 = (
                exp_avg_sqs
                if self.nu_dtype == torch.float32
                else [v.float() for v in exp_avg_sqs]
            )
            sqrt_v = torch._foreach_sqrt(exp_avg_sqs_f32)
            denoms = self._foreach_scale_with_scalars(sqrt_v, bc2_sqrt_list, div=True)
            torch._foreach_add_(denoms, eps)
            raw_dirs = torch._foreach_div(exp_avgs_f32, denoms)
            adam_dirs = self._foreach_scale_with_scalars(raw_dirs, bc1_list, div=True)

            dirs_param = (
                adam_dirs
                if param_dtype == torch.float32
                else [d.to(dtype=param_dtype) for d in adam_dirs]
            )

            if weight_decay != 0.0:
                if cautious_wd:
                    prods = torch._foreach_mul(dirs_param, params)
                    if isinstance(lr, torch.Tensor):
                        lr_p = lr.to(device=device, dtype=param_dtype)
                        decay_terms = [
                            torch.where(m >= 0, p * (-weight_decay * lr_p), 0.0)
                            for m, p in zip(prods, params)
                        ]
                        torch._foreach_add_(params, decay_terms)
                    else:
                        masked_params = [
                            torch.where(m >= 0, p, 0.0)
                            for m, p in zip(prods, params)
                        ]
                        torch._foreach_add_(
                            params, masked_params, alpha=-float(lr) * weight_decay
                        )
                else:
                    if isinstance(lr, torch.Tensor):
                        decay_factor = 1.0 - weight_decay * lr.to(
                            device=device, dtype=param_dtype
                        )
                        for p in params:
                            p.mul_(decay_factor)
                    else:
                        torch._foreach_mul_(params, 1.0 - float(lr) * weight_decay)

            if isinstance(lr, torch.Tensor):
                neg_lr_f32 = -lr.to(device=device, dtype=torch.float32)
                updates = [
                    (d * neg_lr_f32)
                    if param_dtype == torch.float32
                    else (d * neg_lr_f32).to(dtype=param_dtype)
                    for d in adam_dirs
                ]
                torch._foreach_add_(params, updates)
            else:
                torch._foreach_add_(params, dirs_param, alpha=-float(lr))

    @staticmethod
    def _apply_decoupled_weight_decay(
        param: torch.Tensor,
        update_dir: torch.Tensor,
        *,
        lr: float | torch.Tensor,
        weight_decay: float,
        cautious: bool,
    ) -> None:
        if weight_decay == 0.0:
            return
        if cautious:
            aligned = (update_dir * param) >= 0
            if isinstance(lr, torch.Tensor):
                decay = param * (-weight_decay * lr.to(dtype=param.dtype))
                param.add_(torch.where(aligned, decay, 0.0))
            else:
                param.add_(
                    torch.where(aligned, param, 0.0),
                    alpha=-float(lr) * weight_decay,
                )
        else:
            if isinstance(lr, torch.Tensor):
                param.mul_(1.0 - weight_decay * lr.to(dtype=param.dtype))
            else:
                param.mul_(1.0 - float(lr) * weight_decay)


Muon = HybridMuonAdamW


@dataclass(frozen=True, slots=True)
class OptimizerStatePolicy:
    """Independent AdamW first- and second-moment dtype policy."""

    mu_dtype: torch.dtype
    nu_dtype: torch.dtype


class AdamWStateDtype(torch.optim.AdamW):
    """AdamW that keeps moment tensors in an explicit state dtype policy."""

    def __init__(self, *args: Any, state_policy: OptimizerStatePolicy, **kwargs: Any):
        self.state_policy = state_policy
        self._fast_path_verified = False
        super().__init__(*args, **kwargs)

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        self._fast_path_verified = False
        super().load_state_dict(state_dict)

    def _cast_moment_state(self) -> None:
        for state in self.state.values():
            exp_avg = state.get("exp_avg")
            if (
                isinstance(exp_avg, torch.Tensor)
                and exp_avg.dtype != self.state_policy.mu_dtype
            ):
                state["exp_avg"] = exp_avg.to(dtype=self.state_policy.mu_dtype)
            exp_avg_sq = state.get("exp_avg_sq")
            if (
                isinstance(exp_avg_sq, torch.Tensor)
                and exp_avg_sq.dtype != self.state_policy.nu_dtype
            ):
                state["exp_avg_sq"] = exp_avg_sq.to(
                    dtype=self.state_policy.nu_dtype
                )

    def _prepare_step_dtypes(self) -> None:
        """Make in-place AdamW kernels dtype-compatible with current grads.

        PyTorch/XLA's single-tensor AdamW path requires lerp_ and addcmul_
        operands to have matching dtypes. We keep the requested compact state
        policy between steps, but temporarily use each parameter's gradient
        dtype during the in-place optimizer update.
        """
        for group in self.param_groups:
            for parameter in group["params"]:
                gradient = parameter.grad
                state = self.state.get(parameter)
                if gradient is None or not state:
                    continue
                for key in ("exp_avg", "exp_avg_sq"):
                    value = state.get(key)
                    if (
                        isinstance(value, torch.Tensor)
                        and value.dtype != gradient.dtype
                    ):
                        state[key] = value.to(dtype=gradient.dtype)

    def _moments_match_grads_and_policy(self) -> bool:
        if self.state_policy.mu_dtype != self.state_policy.nu_dtype:
            return False
        target_dtype = self.state_policy.mu_dtype
        for group in self.param_groups:
            for parameter in group["params"]:
                gradient = parameter.grad
                if gradient is not None and gradient.dtype != target_dtype:
                    return False
                state = self.state.get(parameter)
                if not state:
                    continue
                for key in ("exp_avg", "exp_avg_sq"):
                    value = state.get(key)
                    if isinstance(value, torch.Tensor) and value.dtype != target_dtype:
                        return False
        return True

    def step(self, closure=None):
        if (
            self.defaults.get("fused", False)
            and self.state_policy.mu_dtype == torch.float32
            and self.state_policy.nu_dtype == torch.float32
        ):
            return super().step(closure)
        if self._fast_path_verified:
            return super().step(closure)
        if self._moments_match_grads_and_policy():
            had_state = bool(self.state)
            result = super().step(closure)
            if had_state and self.state:
                self._fast_path_verified = True
            return result
        self._cast_moment_state()
        self._prepare_step_dtypes()
        result = super().step(closure)
        self._cast_moment_state()
        return result


class OptimizerFactory:
    """Construct validated optimizers before backend preparation."""

    @staticmethod
    def create(
        parameters: Iterable[nn.Parameter] | Iterable[tuple[str, nn.Parameter]] | nn.Module,
        config: OptimizerConfig,
        *,
        model: nn.Module | None = None,
        named_parameters: Iterable[tuple[str, nn.Parameter]] | None = None,
    ) -> torch.optim.Optimizer:
        if not isinstance(config, OptimizerConfig):
            raise TypeError("config must be an OptimizerConfig.")

        if config.name == "muon":
            source: Any = (
                model
                if model is not None
                else named_parameters
                if named_parameters is not None
                else parameters
            )
            muon_params, adamw_params = partition_muon_adamw_parameters(source)
            all_params = [*muon_params, *adamw_params]
            if not all_params:
                raise ValueError("OptimizerFactory requires at least one parameter.")
            if config.parameter_dtype is not None:
                expected_dtype = _TORCH_DTYPES[config.parameter_dtype]
                if any(p.dtype != expected_dtype for p in all_params):
                    raise ValueError(
                        "Parameter dtype does not match optimizer parameter_dtype."
                    )
            opt = HybridMuonAdamW(
                source,
                lr=config.learning_rate,
                betas=config.betas,
                eps=config.eps,
                weight_decay=config.weight_decay,
                momentum=config.muon_momentum,
                nesterov=config.muon_nesterov,
                ns_steps=config.muon_ns_steps,
                ns_coefficients=config.muon_ns_coefficients,
                rms_scale=config.muon_rms_scale,
                adjust_lr=config.muon_adjust_lr,
                ns_dtype=config.muon_ns_dtype,
                adamw_lr=config.muon_adamw_lr,
                adamw_weight_decay=config.muon_adamw_weight_decay,
                cautious_weight_decay=config.cautious_weight_decay,
                mu_dtype=_TORCH_DTYPES[config.mu_dtype],
                nu_dtype=_TORCH_DTYPES[config.nu_dtype],
            )
            return opt

        raw_list = list(parameters.parameters() if isinstance(parameters, nn.Module) else parameters)
        if not raw_list:
            raise ValueError("OptimizerFactory requires at least one parameter.")
        if raw_list and isinstance(raw_list[0], tuple) and len(raw_list[0]) == 2:
            raw_list = [p for _, p in raw_list]  # type: ignore[misc]
        parameter_list: list[nn.Parameter] = raw_list  # type: ignore[assignment]
        if any(not isinstance(parameter, nn.Parameter) for parameter in parameter_list):
            raise TypeError("Optimizer parameters must be torch.nn.Parameter values.")
        trainable = [parameter for parameter in parameter_list if parameter.requires_grad]
        if trainable:
            parameter_list = trainable
        if config.parameter_dtype is not None:
            expected_dtype = _TORCH_DTYPES[config.parameter_dtype]
            mismatched = [
                parameter.dtype
                for parameter in parameter_list
                if parameter.dtype != expected_dtype
            ]
            if mismatched:
                raise ValueError(
                    "Parameter dtype does not match optimizer parameter_dtype."
                )
        if config.name in {"adamw_8bit", "paged_adamw_8bit"}:
            return _create_bnb_adamw8bit(parameter_list, config)
        if config.name == "torchao_adamw_8bit":
            return _create_torchao_adamw8bit(parameter_list, config)
        if config.name == "adamw_bf16":
            policy = OptimizerStatePolicy(
                mu_dtype=torch.bfloat16,
                nu_dtype=torch.bfloat16,
            )
        else:
            policy = OptimizerStatePolicy(
                mu_dtype=_TORCH_DTYPES[config.mu_dtype],
                nu_dtype=_TORCH_DTYPES[config.nu_dtype],
            )
        return AdamWStateDtype(
            parameter_list,
            lr=config.learning_rate,
            betas=config.betas,
            eps=config.eps,
            weight_decay=config.weight_decay,
            fused=config.fused,
            state_policy=policy,
        )


def _create_bnb_adamw8bit(
    parameters: list[nn.Parameter],
    config: OptimizerConfig,
) -> torch.optim.Optimizer:
    try:
        import bitsandbytes as bnb  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            f"optim={config.name!r} requires the 'bitsandbytes' package "
            "(pip install bitsandbytes)."
        ) from exc
    optim_cls = (
        bnb.optim.PagedAdamW8bit
        if config.name == "paged_adamw_8bit"
        else bnb.optim.AdamW8bit
    )
    return optim_cls(
        parameters,
        lr=config.learning_rate,
        betas=config.betas,
        eps=config.eps,
        weight_decay=config.weight_decay,
    )


def _create_torchao_adamw8bit(
    parameters: list[nn.Parameter],
    config: OptimizerConfig,
) -> torch.optim.Optimizer:
    optim_cls = None
    try:
        from torchao.optim import AdamW8bit  # type: ignore[import-not-found]

        optim_cls = AdamW8bit
    except ModuleNotFoundError:
        try:
            from torchao.prototype.low_bit_optim import AdamW8bit  # type: ignore[import-not-found]

            optim_cls = AdamW8bit
        except ModuleNotFoundError as exc:
            raise RuntimeError(
                "optim='torchao_adamw_8bit' requires the 'torchao' package "
                "(pip install torchao)."
            ) from exc
    return optim_cls(
        parameters,
        lr=config.learning_rate,
        betas=config.betas,
        eps=config.eps,
        weight_decay=config.weight_decay,
    )


def create_optimizer(
    parameters: Iterable[nn.Parameter] | Iterable[tuple[str, nn.Parameter]] | nn.Module,
    config: OptimizerConfig,
    *,
    model: nn.Module | None = None,
    named_parameters: Iterable[tuple[str, nn.Parameter]] | None = None,
) -> torch.optim.Optimizer:
    """Convenience wrapper for the public optimizer factory."""

    return OptimizerFactory.create(
        parameters,
        config,
        model=model,
        named_parameters=named_parameters,
    )


__all__ = [
    "AdamWStateDtype",
    "HybridMuonAdamW",
    "Muon",
    "OptimizerFactory",
    "OptimizerStatePolicy",
    "create_optimizer",
    "newton_schulz_5",
    "partition_muon_adamw_parameters",
]
