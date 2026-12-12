"""Functional Liger-Kernel Triton dispatchers with pure-PyTorch fallbacks.

All helpers preserve exact ``nn.Module`` parameter names, ``state_dict`` keys,
and ``HybridMuonAdamW`` parameter geometry. Liger is strictly opt-in via
``set_liger_kernels_enabled(True)`` (never auto-imported inside ``torch.compile``).
"""

from __future__ import annotations

import warnings
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_LIGER_ENABLED: bool = False
_LIGER_RESOLVED: bool = False
_LIGER_RMS_NORM_FN: Any | None = None
_LIGER_SILU_MUL_FN: Any | None = None
_LIGER_ROPE_FN: Any | None = None


def _import_liger_callables() -> tuple[Any | None, Any | None, Any | None]:
    rms_fn = None
    silu_fn = None
    rope_fn = None
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*cutedsl.*")
        warnings.filterwarnings("ignore", message=".*_ascend.*")
        warnings.filterwarnings("ignore", category=ImportWarning)
        try:
            from liger_kernel.ops.rms_norm import LigerRMSNormFunction  # type: ignore[import-not-found]

            rms_fn = LigerRMSNormFunction
        except Exception:
            rms_fn = None
        try:
            from liger_kernel.ops.swiglu import LigerSiLUMulFunction  # type: ignore[import-not-found]

            silu_fn = LigerSiLUMulFunction
        except Exception:
            silu_fn = None
        try:
            from liger_kernel.transformers.rope import liger_rotary_pos_emb  # type: ignore[import-not-found]

            rope_fn = liger_rotary_pos_emb
        except Exception:
            rope_fn = None
    return rms_fn, silu_fn, rope_fn


def set_liger_kernels_enabled(enabled: bool) -> None:
    """Enable or disable opt-in Liger functional kernels, resolving once at init time."""
    global _LIGER_ENABLED, _LIGER_RESOLVED
    global _LIGER_RMS_NORM_FN, _LIGER_SILU_MUL_FN, _LIGER_ROPE_FN
    _LIGER_ENABLED = bool(enabled)
    if _LIGER_ENABLED and not _LIGER_RESOLVED:
        _LIGER_RMS_NORM_FN, _LIGER_SILU_MUL_FN, _LIGER_ROPE_FN = _import_liger_callables()
        _LIGER_RESOLVED = True


def is_liger_kernels_enabled() -> bool:
    return _LIGER_ENABLED


def resolve_liger_rms_norm_fn() -> Any | None:
    return _LIGER_RMS_NORM_FN if _LIGER_ENABLED else None


def resolve_liger_silu_mul_fn() -> Any | None:
    return _LIGER_SILU_MUL_FN if _LIGER_ENABLED else None


def resolve_liger_rotary_pos_emb() -> Any | None:
    return _LIGER_ROPE_FN if _LIGER_ENABLED else None


class TrainLMRMSNorm(nn.RMSNorm):
    """``nn.RMSNorm`` subclass that dispatches to Liger's Triton RMSNorm on CUDA when opted in."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _LIGER_ENABLED and x.device.type == "cuda":
            liger_fn = _LIGER_RMS_NORM_FN
            if liger_fn is not None:
                eps = float(self.eps) if self.eps is not None else 1e-6
                return liger_fn.apply(x, self.weight, eps)
        return F.rms_norm(x, self.normalized_shape, self.weight, self.eps)


def apply_fused_silu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Compute ``F.silu(gate) * up`` via Liger's Triton kernel on CUDA when opted in."""
    if _LIGER_ENABLED and gate.device.type == "cuda" and up.device.type == "cuda":
        liger_fn = _LIGER_SILU_MUL_FN
        if liger_fn is not None:
            return liger_fn.apply(gate, up)
    return F.silu(gate) * up
