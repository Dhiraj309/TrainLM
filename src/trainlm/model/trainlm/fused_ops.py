"""Native PyTorch RMSNorm and SwiGLU ops for TrainLM."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class TrainLMRMSNorm(nn.Module):
    """RMSNorm with FP32 variance accumulation."""

    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = float(eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        x = hidden_states.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        normed = x * torch.rsqrt(variance + self.eps)
        return self.weight * normed.to(input_dtype)


def apply_fused_silu_mul(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    """Apply ``silu(gate) * up``."""
    return F.silu(gate) * up


__all__ = [
    "TrainLMRMSNorm",
    "apply_fused_silu_mul",
]
