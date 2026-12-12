"""Functional Liger-Kernel Triton dispatchers with pure-PyTorch fallbacks.

All helpers preserve exact ``nn.Module`` parameter names, ``state_dict`` keys,
and ``HybridMuonAdamW`` parameter geometry.
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F


@lru_cache(maxsize=1)
def resolve_liger_rms_norm_fn() -> Any | None:
    try:
        from liger_kernel.ops.rms_norm import LigerRMSNormFunction  # type: ignore[import-not-found]

        return LigerRMSNormFunction
    except Exception:
        return None


@lru_cache(maxsize=1)
def resolve_liger_silu_mul_fn() -> Any | None:
    try:
        from liger_kernel.ops.swiglu import LigerSiLUMulFunction  # type: ignore[import-not-found]

        return LigerSiLUMulFunction
    except Exception:
        return None


@lru_cache(maxsize=1)
def resolve_liger_rotary_pos_emb() -> Any | None:
    try:
        from liger_kernel.transformers.rope import liger_rotary_pos_emb  # type: ignore[import-not-found]

        return liger_rotary_pos_emb
    except Exception:
        return None


class TrainLMRMSNorm(nn.RMSNorm):
    """``nn.RMSNorm`` subclass that dispatches to Liger's Triton RMSNorm on CUDA when available."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.device.type == "cuda":
            liger_fn = resolve_liger_rms_norm_fn()
            if liger_fn is not None:
                eps = float(self.eps) if self.eps is not None else 1e-6
                return liger_fn.apply(x, self.weight, eps)
        return F.rms_norm(x, self.normalized_shape, self.weight, self.eps)


def apply_fused_silu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Compute ``F.silu(gate) * up`` via Liger's Triton kernel on CUDA when available."""
    if gate.device.type == "cuda" and up.device.type == "cuda":
        liger_fn = resolve_liger_silu_mul_fn()
        if liger_fn is not None:
            return liger_fn.apply(gate, up)
    return F.silu(gate) * up
