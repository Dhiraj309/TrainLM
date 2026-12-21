"""Opt-in Helion fused chunked KL/JSD loss backend with verified pure-PyTorch fallback.

Dynamically imports ``helion`` and ``helion.language as hl`` when available on CUDA.
When ``helion`` is absent (CPU, non-Helion CUDA environments, or ``backend="torch"``),
runs an exact chunked pure-PyTorch fallback matching ``trainlm.tasks.chunked_loss``:

- ``forward_kl``: ``KL(p_T || q_S) = sum_v p_T(v) * (log p_T(v) - log q_S(v))``
- ``reverse_kl``: ``KL(q_S || p_T) = sum_v q_S(v) * (log q_S(v) - log p_T(v))``
- ``jsd``: ``(1 - alpha) * KL(p_T || m) + alpha * KL(q_S || m)`` with
  ``m = (1 - alpha) * p_T + alpha * q_S`` (TRL / SDPO convention).
"""

from __future__ import annotations

from collections.abc import Mapping
import json
import os
from pathlib import Path
import re
from typing import Any, Literal

import torch
import torch.nn.functional as F

try:
    from torch.distributed.tensor import DTensor  # type: ignore[import-not-found]
except Exception:
    DTensor = None  # type: ignore[assignment]

try:
    import helion  # type: ignore[import-not-found]
    import helion.language as hl  # type: ignore[import-not-found]

    _HAS_HELION = True
except Exception:
    helion = None  # type: ignore[assignment]
    hl = None  # type: ignore[assignment]
    _HAS_HELION = False

KLMode = Literal["forward_kl", "reverse_kl", "jsd"]
LossBackend = Literal["auto", "helion", "torch"]
ReductionMode = Literal["mean", "sum", "none"]

_EPS = 1e-8
_SKU_SANITIZE_RE = re.compile(r"[^a-z0-9]+")


def is_helion_available() -> bool:
    """Return True when ``helion`` is importable and CUDA is available."""
    return bool(_HAS_HELION and torch.cuda.is_available())


def get_gpu_sku_key(device: torch.device | int | None = None) -> str:
    """Return a stable GPU SKU + SM architecture key for Helion config caching."""
    if not torch.cuda.is_available():
        return "cpu"
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return str(device.type)
        idx = device.index if device.index is not None else torch.cuda.current_device()
    elif isinstance(device, int):
        idx = device
    else:
        idx = torch.cuda.current_device()
    name = torch.cuda.get_device_name(idx).lower()
    slug = _SKU_SANITIZE_RE.sub("_", name).strip("_") or "cuda"
    major, minor = torch.cuda.get_device_capability(idx)
    return f"{slug}_sm{major}{minor}"


class HelionConfigCache:
    """In-memory and optional JSON-backed kernel autotuning cache keyed by GPU SKU."""

    def __init__(self, cache_dir: str | Path | None = None) -> None:
        env_dir = os.environ.get("TRAINLM_HELION_CACHE_DIR")
        resolved = cache_dir if cache_dir is not None else (env_dir if env_dir else None)
        self._cache_dir: Path | None = (
            Path(resolved).expanduser().resolve() if resolved is not None else None
        )
        self._store: dict[str, dict[str, Any]] = {}
        if self._cache_dir is not None:
            self._load_disk_cache()

    @property
    def cache_dir(self) -> Path | None:
        return self._cache_dir

    @staticmethod
    def make_key(
        kernel_name: str,
        vocab_size: int,
        dtype: str | torch.dtype,
        *,
        gpu_sku: str | None = None,
    ) -> str:
        sku = gpu_sku if gpu_sku is not None else get_gpu_sku_key()
        dtype_name = str(dtype).replace("torch.", "")
        return f"{kernel_name}:{sku}:v{int(vocab_size)}:{dtype_name}"

    def _disk_path(self) -> Path | None:
        if self._cache_dir is None:
            return None
        return self._cache_dir / "helion_loss_configs.json"

    def _load_disk_cache(self) -> None:
        path = self._disk_path()
        if path is None or not path.is_file():
            return
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            return
        if isinstance(payload, dict):
            for key, value in payload.items():
                if isinstance(key, str) and isinstance(value, dict):
                    self._store[key] = dict(value)

    def _flush_disk_cache(self) -> None:
        path = self._disk_path()
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(self._store, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def get(
        self,
        kernel_name: str,
        vocab_size: int,
        dtype: str | torch.dtype,
        *,
        gpu_sku: str | None = None,
    ) -> dict[str, Any] | None:
        key = self.make_key(kernel_name, vocab_size, dtype, gpu_sku=gpu_sku)
        entry = self._store.get(key)
        return dict(entry) if entry is not None else None

    def set(
        self,
        kernel_name: str,
        vocab_size: int,
        dtype: str | torch.dtype,
        config: Mapping[str, Any],
        *,
        gpu_sku: str | None = None,
    ) -> str:
        key = self.make_key(kernel_name, vocab_size, dtype, gpu_sku=gpu_sku)
        self._store[key] = dict(config)
        self._flush_disk_cache()
        return key

    def clear(self) -> None:
        self._store.clear()
        self._flush_disk_cache()

    def __len__(self) -> int:
        return len(self._store)

    def __contains__(self, key: str) -> bool:
        return key in self._store


_DEFAULT_CONFIG_CACHE = HelionConfigCache()


def get_default_config_cache() -> HelionConfigCache:
    """Return the process-wide default :class:`HelionConfigCache`."""
    return _DEFAULT_CONFIG_CACHE


if _HAS_HELION:

    @helion.kernel()
    def _helion_fused_forward_kl_kernel(
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        inv_temp: float,
    ) -> torch.Tensor:
        """Tiled online-softmax Forward-KL ``KL(p_T || q_S)`` kernel in Helion."""
        n_tokens, vocab = student_logits.size()
        out = torch.empty((n_tokens,), device=student_logits.device, dtype=torch.float32)
        for tile_n in hl.tile(n_tokens):
            s_max = hl.full([tile_n], float("-inf"), dtype=torch.float32)
            t_max = hl.full([tile_n], float("-inf"), dtype=torch.float32)
            for tile_v in hl.tile(vocab):
                s_val = student_logits[tile_n, tile_v].to(torch.float32) * inv_temp
                t_val = teacher_logits[tile_n, tile_v].to(torch.float32) * inv_temp
                s_max = torch.maximum(s_max, s_val.amax(dim=-1))
                t_max = torch.maximum(t_max, t_val.amax(dim=-1))

            s_sum = hl.zeros([tile_n], dtype=torch.float32)
            t_sum = hl.zeros([tile_n], dtype=torch.float32)
            for tile_v in hl.tile(vocab):
                s_val = student_logits[tile_n, tile_v].to(torch.float32) * inv_temp
                t_val = teacher_logits[tile_n, tile_v].to(torch.float32) * inv_temp
                s_sum = s_sum + torch.exp(s_val - s_max[:, None]).sum(dim=-1)
                t_sum = t_sum + torch.exp(t_val - t_max[:, None]).sum(dim=-1)

            s_lse = s_max + torch.log(s_sum)
            t_lse = t_max + torch.log(t_sum)
            div_acc = hl.zeros([tile_n], dtype=torch.float32)
            for tile_v in hl.tile(vocab):
                s_lp = student_logits[tile_n, tile_v].to(torch.float32) * inv_temp - s_lse[:, None]
                t_lp = teacher_logits[tile_n, tile_v].to(torch.float32) * inv_temp - t_lse[:, None]
                p_t = torch.exp(t_lp)
                div_acc = div_acc + (p_t * (t_lp - s_lp)).sum(dim=-1)
            out[tile_n] = div_acc
        return out

    @helion.kernel()
    def _helion_fused_reverse_kl_kernel(
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        inv_temp: float,
    ) -> torch.Tensor:
        """Tiled online-softmax Reverse-KL ``KL(q_S || p_T)`` kernel in Helion."""
        n_tokens, vocab = student_logits.size()
        out = torch.empty((n_tokens,), device=student_logits.device, dtype=torch.float32)
        for tile_n in hl.tile(n_tokens):
            s_max = hl.full([tile_n], float("-inf"), dtype=torch.float32)
            t_max = hl.full([tile_n], float("-inf"), dtype=torch.float32)
            for tile_v in hl.tile(vocab):
                s_val = student_logits[tile_n, tile_v].to(torch.float32) * inv_temp
                t_val = teacher_logits[tile_n, tile_v].to(torch.float32) * inv_temp
                s_max = torch.maximum(s_max, s_val.amax(dim=-1))
                t_max = torch.maximum(t_max, t_val.amax(dim=-1))

            s_sum = hl.zeros([tile_n], dtype=torch.float32)
            t_sum = hl.zeros([tile_n], dtype=torch.float32)
            for tile_v in hl.tile(vocab):
                s_val = student_logits[tile_n, tile_v].to(torch.float32) * inv_temp
                t_val = teacher_logits[tile_n, tile_v].to(torch.float32) * inv_temp
                s_sum = s_sum + torch.exp(s_val - s_max[:, None]).sum(dim=-1)
                t_sum = t_sum + torch.exp(t_val - t_max[:, None]).sum(dim=-1)

            s_lse = s_max + torch.log(s_sum)
            t_lse = t_max + torch.log(t_sum)
            div_acc = hl.zeros([tile_n], dtype=torch.float32)
            for tile_v in hl.tile(vocab):
                s_lp = student_logits[tile_n, tile_v].to(torch.float32) * inv_temp - s_lse[:, None]
                t_lp = teacher_logits[tile_n, tile_v].to(torch.float32) * inv_temp - t_lse[:, None]
                q_s = torch.exp(s_lp)
                div_acc = div_acc + (q_s * (s_lp - t_lp)).sum(dim=-1)
            out[tile_n] = div_acc
        return out

    @helion.kernel()
    def _helion_fused_jsd_kernel(
        student_logits: torch.Tensor,
        teacher_logits: torch.Tensor,
        inv_temp: float,
        alpha: float,
    ) -> torch.Tensor:
        """Tiled online-softmax generalized JSD kernel in Helion."""
        n_tokens, vocab = student_logits.size()
        out = torch.empty((n_tokens,), device=student_logits.device, dtype=torch.float32)
        one_minus_a = 1.0 - alpha
        for tile_n in hl.tile(n_tokens):
            s_max = hl.full([tile_n], float("-inf"), dtype=torch.float32)
            t_max = hl.full([tile_n], float("-inf"), dtype=torch.float32)
            for tile_v in hl.tile(vocab):
                s_val = student_logits[tile_n, tile_v].to(torch.float32) * inv_temp
                t_val = teacher_logits[tile_n, tile_v].to(torch.float32) * inv_temp
                s_max = torch.maximum(s_max, s_val.amax(dim=-1))
                t_max = torch.maximum(t_max, t_val.amax(dim=-1))

            s_sum = hl.zeros([tile_n], dtype=torch.float32)
            t_sum = hl.zeros([tile_n], dtype=torch.float32)
            for tile_v in hl.tile(vocab):
                s_val = student_logits[tile_n, tile_v].to(torch.float32) * inv_temp
                t_val = teacher_logits[tile_n, tile_v].to(torch.float32) * inv_temp
                s_sum = s_sum + torch.exp(s_val - s_max[:, None]).sum(dim=-1)
                t_sum = t_sum + torch.exp(t_val - t_max[:, None]).sum(dim=-1)

            s_lse = s_max + torch.log(s_sum)
            t_lse = t_max + torch.log(t_sum)
            div_acc = hl.zeros([tile_n], dtype=torch.float32)
            for tile_v in hl.tile(vocab):
                s_lp = student_logits[tile_n, tile_v].to(torch.float32) * inv_temp - s_lse[:, None]
                t_lp = teacher_logits[tile_n, tile_v].to(torch.float32) * inv_temp - t_lse[:, None]
                p_t = torch.exp(t_lp)
                q_s = torch.exp(s_lp)
                m = torch.clamp(one_minus_a * p_t + alpha * q_s, min=_EPS)
                m_lp = torch.log(m)
                kl_p = (p_t * (t_lp - m_lp)).sum(dim=-1)
                kl_q = (q_s * (s_lp - m_lp)).sum(dim=-1)
                div_acc = div_acc + (one_minus_a * kl_p + alpha * kl_q)
            out[tile_n] = div_acc
        return out

    class _HelionDivergenceAutograd(torch.autograd.Function):
        @staticmethod
        def forward(  # type: ignore[override]
            ctx: Any,
            s_logits: torch.Tensor,
            t_logits: torch.Tensor,
            kl_mode: str,
            inv_temp: float,
            alpha: float,
            beta: float,
        ) -> torch.Tensor:
            ctx.save_for_backward(s_logits, t_logits)
            ctx.kl_mode = kl_mode
            ctx.inv_temp = inv_temp
            ctx.alpha = alpha
            ctx.beta = beta
            if kl_mode == "forward_kl":
                raw = _helion_fused_forward_kl_kernel(s_logits, t_logits, inv_temp)
            elif kl_mode == "reverse_kl":
                raw = _helion_fused_reverse_kl_kernel(s_logits, t_logits, inv_temp)
            else:
                raw = _helion_fused_jsd_kernel(s_logits, t_logits, inv_temp, alpha)
            return raw * float(beta)

        @staticmethod
        def backward(ctx: Any, grad_out: torch.Tensor):  # type: ignore[override]
            s_logits, t_logits = ctx.saved_tensors
            inv_temp = float(ctx.inv_temp)
            alpha = float(ctx.alpha)
            beta = float(ctx.beta)
            kl_mode = str(ctx.kl_mode)

            s_scaled = s_logits.float() * inv_temp
            t_scaled = t_logits.detach().float() * inv_temp
            q_lp = F.log_softmax(s_scaled, dim=-1)
            p_lp = F.log_softmax(t_scaled, dim=-1)
            q = q_lp.exp()
            p = p_lp.exp()

            if kl_mode == "forward_kl":
                d_s_scaled = q - p
            elif kl_mode == "reverse_kl":
                diff = q_lp - p_lp
                expected = (q * diff).sum(dim=-1, keepdim=True)
                d_s_scaled = q * (diff - expected)
            else:
                m = ((1.0 - alpha) * p + alpha * q).clamp(min=_EPS)
                m_lp = m.log()
                diff = q_lp - m_lp
                expected = (q * diff).sum(dim=-1, keepdim=True)
                d_s_scaled = alpha * q * (diff - expected)

            grad_s = (
                d_s_scaled * (grad_out.float().unsqueeze(-1) * (beta * inv_temp))
            ).to(dtype=s_logits.dtype)
            return grad_s, None, None, None, None, None


def _torch_divergence_chunk(
    s_logits: torch.Tensor,
    t_logits: torch.Tensor,
    *,
    kl_mode: KLMode,
    inv_temp: float,
    alpha: float,
    beta: float,
) -> torch.Tensor:
    """Pure-PyTorch FP32 per-token divergence matching ``trainlm.tasks.chunked_loss``."""
    s_scaled = s_logits.float() * inv_temp
    with torch.no_grad():
        t_scaled = t_logits.detach().to(device=s_logits.device).float() * inv_temp
        p_lp = F.log_softmax(t_scaled, dim=-1)
        p = p_lp.exp()

    q_lp = F.log_softmax(s_scaled, dim=-1)

    if kl_mode == "forward_kl":
        tok_div = (p * (p_lp - q_lp)).sum(dim=-1)
        return float(beta) * tok_div

    q = q_lp.exp()
    if kl_mode == "reverse_kl":
        tok_div = (q * (q_lp - p_lp)).sum(dim=-1)
        return float(beta) * tok_div

    if kl_mode == "jsd":
        a = float(alpha)
        m = ((1.0 - a) * p + a * q).clamp(min=_EPS)
        m_lp = m.log()
        kl_p_m = (p * (p_lp - m_lp)).sum(dim=-1)
        kl_q_m = (q * (q_lp - m_lp)).sum(dim=-1)
        return float(beta) * ((1.0 - a) * kl_p_m + a * kl_q_m)

    raise ValueError(
        f"Unsupported kl_mode={kl_mode!r}; expected 'forward_kl', 'reverse_kl', or 'jsd'."
    )


def _resolve_backend(backend: LossBackend, device: torch.device) -> Literal["helion", "torch"]:
    if backend not in ("auto", "helion", "torch"):
        raise ValueError(
            f"Unsupported backend={backend!r}; expected 'auto', 'helion', or 'torch'."
        )
    if backend == "torch":
        return "torch"
    if backend == "helion":
        if not is_helion_available():
            raise RuntimeError(
                "backend='helion' was requested, but 'helion' with an active CUDA device "
                "is unavailable. Install helion on a CUDA machine or pass backend='auto'/'torch'."
            )
        if device.type != "cuda":
            raise RuntimeError(
                f"backend='helion' requires CUDA tensors, got device={device!r}."
            )
        return "helion"
    # backend == "auto"
    if is_helion_available() and device.type == "cuda":
        return "helion"
    return "torch"


def fused_chunked_kl_loss(
    student_logits_or_hidden: torch.Tensor,
    teacher_logits_or_hidden: torch.Tensor,
    *,
    kl_mode: KLMode = "forward_kl",
    student_weight: torch.Tensor | None = None,
    teacher_weight: torch.Tensor | None = None,
    student_bias: torch.Tensor | None = None,
    teacher_bias: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    chunk_size: int = 1024,
    temperature: float = 1.0,
    alpha: float = 0.5,
    beta: float = 1.0,
    reduction: ReductionMode = "mean",
    backend: LossBackend = "auto",
    config_cache: HelionConfigCache | None = None,
) -> torch.Tensor:
    """Compute fused/chunked ``forward_kl``, ``reverse_kl``, or ``jsd`` loss.

    Accepts either precomputed logits ``(..., V)`` (when ``student_weight=None`` and
    ``teacher_weight=None``) or hidden states ``(..., H)`` paired with LM head weights
    ``[V, H]`` so full ``[B, T, V]`` FP32 buffers are never materialized.
    """
    mode = str(kl_mode).lower()
    if mode not in ("forward_kl", "reverse_kl", "jsd"):
        raise ValueError(
            f"Unsupported kl_mode={kl_mode!r}; expected 'forward_kl', 'reverse_kl', or 'jsd'."
        )
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}.")
    if not (0.0 <= float(alpha) <= 1.0):
        raise ValueError(f"jsd alpha must be in [0, 1], got {alpha}.")
    if reduction not in ("mean", "sum", "none"):
        raise ValueError(
            f"Unsupported reduction={reduction!r}; expected 'mean', 'sum', or 'none'."
        )
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")

    resolved_backend = _resolve_backend(backend, student_logits_or_hidden.device)

    if DTensor is not None:
        if student_weight is not None and isinstance(student_weight, DTensor):
            student_weight = student_weight.full_tensor()
        if student_bias is not None and isinstance(student_bias, DTensor):
            student_bias = student_bias.full_tensor()
        if teacher_weight is not None and isinstance(teacher_weight, DTensor):
            teacher_weight = teacher_weight.full_tensor()
        if teacher_bias is not None and isinstance(teacher_bias, DTensor):
            teacher_bias = teacher_bias.full_tensor()

    lead_shape = student_logits_or_hidden.shape[:-1]
    flat_s = student_logits_or_hidden.reshape(-1, student_logits_or_hidden.shape[-1])
    flat_t = teacher_logits_or_hidden.reshape(-1, teacher_logits_or_hidden.shape[-1])
    if flat_s.shape[0] != flat_t.shape[0]:
        raise ValueError(
            f"Student token count {flat_s.shape[0]} != teacher token count {flat_t.shape[0]}."
        )

    num_tokens = int(flat_s.shape[0])
    if num_tokens == 0:
        if reduction == "none":
            return flat_s.new_zeros(lead_shape, dtype=torch.float32)
        return flat_s.new_zeros((), dtype=torch.float32)

    if mask is not None:
        flat_mask = mask.reshape(-1).to(device=flat_s.device, dtype=torch.float32)
        if flat_mask.shape[0] != num_tokens:
            raise ValueError(
                f"Mask token count {flat_mask.shape[0]} != student token count {num_tokens}."
            )
    else:
        flat_mask = torch.ones(num_tokens, device=flat_s.device, dtype=torch.float32)

    inv_t = 1.0 / float(temperature)
    t_scale = float(temperature) ** 2 if temperature != 1.0 else 1.0
    step = max(1, int(chunk_size))

    cache = config_cache if config_cache is not None else _DEFAULT_CONFIG_CACHE
    vocab_dim = (
        int(student_weight.shape[0])
        if student_weight is not None
        else int(flat_s.shape[-1])
    )
    if resolved_backend == "helion":
        sku = get_gpu_sku_key(flat_s.device)
        if cache.get(mode, vocab_dim, flat_s.dtype, gpu_sku=sku) is None:
            cache.set(
                mode,
                vocab_dim,
                flat_s.dtype,
                {"chunk_size": step, "kernel": f"helion_{mode}"},
                gpu_sku=sku,
            )

    per_token_chunks: list[torch.Tensor] | None = [] if reduction == "none" else None
    div_sum = flat_s.new_zeros((), dtype=torch.float32)

    for start in range(0, num_tokens, step):
        stop = min(start + step, num_tokens)
        if student_weight is not None:
            s_chunk = F.linear(flat_s[start:stop], student_weight, student_bias)
        else:
            s_chunk = flat_s[start:stop]

        with torch.no_grad():
            if teacher_weight is not None:
                t_chunk = F.linear(
                    flat_t[start:stop].to(
                        device=teacher_weight.device, dtype=teacher_weight.dtype
                    ),
                    teacher_weight,
                    teacher_bias,
                ).to(device=s_chunk.device)
            else:
                t_chunk = flat_t[start:stop].to(device=s_chunk.device)

        if s_chunk.shape[-1] != t_chunk.shape[-1]:
            raise ValueError(
                f"Student vocab size {s_chunk.shape[-1]} != teacher vocab size {t_chunk.shape[-1]}."
            )

        if resolved_backend == "helion":
            tok_div = _HelionDivergenceAutograd.apply(
                s_chunk.contiguous(),
                t_chunk.contiguous(),
                mode,
                inv_t,
                float(alpha),
                float(beta),
            )
        else:
            tok_div = _torch_divergence_chunk(
                s_chunk,
                t_chunk,
                kl_mode=mode,  # type: ignore[arg-type]
                inv_temp=inv_t,
                alpha=float(alpha),
                beta=float(beta),
            )

        if per_token_chunks is not None:
            masked_chunk = tok_div * flat_mask[start:stop] if mask is not None else tok_div
            per_token_chunks.append(masked_chunk * t_scale)
        else:
            div_sum = div_sum + (tok_div * flat_mask[start:stop]).sum()

    if per_token_chunks is not None:
        return torch.cat(per_token_chunks, dim=0).reshape(lead_shape)
    if reduction == "sum":
        return div_sum * t_scale
    denom = flat_mask.sum().clamp(min=1.0)
    return (div_sum / denom) * t_scale


def fused_forward_kl(
    student_logits_or_hidden: torch.Tensor,
    teacher_logits_or_hidden: torch.Tensor,
    *,
    student_weight: torch.Tensor | None = None,
    teacher_weight: torch.Tensor | None = None,
    student_bias: torch.Tensor | None = None,
    teacher_bias: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    chunk_size: int = 1024,
    temperature: float = 1.0,
    beta: float = 1.0,
    reduction: ReductionMode = "mean",
    backend: LossBackend = "auto",
    config_cache: HelionConfigCache | None = None,
) -> torch.Tensor:
    """Compute fused/chunked Forward-KL ``KL(p_T || q_S)``."""
    return fused_chunked_kl_loss(
        student_logits_or_hidden,
        teacher_logits_or_hidden,
        kl_mode="forward_kl",
        student_weight=student_weight,
        teacher_weight=teacher_weight,
        student_bias=student_bias,
        teacher_bias=teacher_bias,
        mask=mask,
        chunk_size=chunk_size,
        temperature=temperature,
        beta=beta,
        reduction=reduction,
        backend=backend,
        config_cache=config_cache,
    )


def fused_reverse_kl(
    student_logits_or_hidden: torch.Tensor,
    teacher_logits_or_hidden: torch.Tensor,
    *,
    student_weight: torch.Tensor | None = None,
    teacher_weight: torch.Tensor | None = None,
    student_bias: torch.Tensor | None = None,
    teacher_bias: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    chunk_size: int = 1024,
    temperature: float = 1.0,
    beta: float = 1.0,
    reduction: ReductionMode = "mean",
    backend: LossBackend = "auto",
    config_cache: HelionConfigCache | None = None,
) -> torch.Tensor:
    """Compute fused/chunked Reverse-KL ``KL(q_S || p_T)``."""
    return fused_chunked_kl_loss(
        student_logits_or_hidden,
        teacher_logits_or_hidden,
        kl_mode="reverse_kl",
        student_weight=student_weight,
        teacher_weight=teacher_weight,
        student_bias=student_bias,
        teacher_bias=teacher_bias,
        mask=mask,
        chunk_size=chunk_size,
        temperature=temperature,
        beta=beta,
        reduction=reduction,
        backend=backend,
        config_cache=config_cache,
    )


def fused_jsd(
    student_logits_or_hidden: torch.Tensor,
    teacher_logits_or_hidden: torch.Tensor,
    *,
    alpha: float = 0.5,
    student_weight: torch.Tensor | None = None,
    teacher_weight: torch.Tensor | None = None,
    student_bias: torch.Tensor | None = None,
    teacher_bias: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
    chunk_size: int = 1024,
    temperature: float = 1.0,
    beta: float = 1.0,
    reduction: ReductionMode = "mean",
    backend: LossBackend = "auto",
    config_cache: HelionConfigCache | None = None,
) -> torch.Tensor:
    """Compute fused/chunked generalized JSD ``(1 - alpha) KL(p_T || m) + alpha KL(q_S || m)``."""
    return fused_chunked_kl_loss(
        student_logits_or_hidden,
        teacher_logits_or_hidden,
        kl_mode="jsd",
        student_weight=student_weight,
        teacher_weight=teacher_weight,
        student_bias=student_bias,
        teacher_bias=teacher_bias,
        mask=mask,
        chunk_size=chunk_size,
        temperature=temperature,
        alpha=alpha,
        beta=beta,
        reduction=reduction,
        backend=backend,
        config_cache=config_cache,
    )


__all__ = [
    "HelionConfigCache",
    "KLMode",
    "LossBackend",
    "ReductionMode",
    "fused_chunked_kl_loss",
    "fused_forward_kl",
    "fused_jsd",
    "fused_reverse_kl",
    "get_default_config_cache",
    "get_gpu_sku_key",
    "is_helion_available",
]
