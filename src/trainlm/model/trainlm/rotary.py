from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn

from trainlm.config import TrainLMConfig


class TrainLMRotaryEmbedding(nn.Module):
    """
    Rotary Positional Embedding (RoPE).

    This module computes the cosine and sine tensors required to apply
    Rotary Position Embeddings to query and key tensors.

    Notes
    -----
    - Implements the original RoPE formulation.
    - Computes trigonometric functions in FP32 for numerical stability.
    - Returns outputs cast back to the input dtype.
    - Recomputes inverse frequencies from the configuration each forward
      instead of storing them as a buffer.
    """

    def __init__(
        self,
        config: TrainLMConfig,
    ) -> None:
        super().__init__()

        self.head_dim = config.head_dim
        self.rope_theta = config.rope_theta
        self.max_position_embeddings = int(
            getattr(config, "max_position_embeddings", 2048) or 2048
        )
        self.register_buffer("_cos_cached", None, persistent=False)
        self.register_buffer("_sin_cached", None, persistent=False)
        self._cached_seq_len: int = 0
        self._cached_rope_theta: float | None = None

    def _build_cache(
        self,
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        target_len = max(int(seq_len), self.max_position_embeddings, 1)
        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(
                    0,
                    self.head_dim,
                    2,
                    device=device,
                    dtype=torch.float32,
                )
                / self.head_dim
            )
        )
        positions = torch.arange(target_len, device=device, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        cos = emb.cos().to(dtype=dtype)
        sin = emb.sin().to(dtype=dtype)
        self._cos_cached = cos
        self._sin_cached = sin
        self._cached_seq_len = target_len
        self._cached_rope_theta = float(self.rope_theta)
        return cos, sin

    @torch.no_grad()
    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.LongTensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Compute RoPE cosine and sine tensors.

        Parameters
        ----------
        x:
            Reference tensor used only for device and dtype.

            Shape:
                (..., head_dim)

        position_ids:
            Position indices.

            Shape:
                (batch_size, sequence_length)

        Returns
        -------
        cos:
            Shape:
                (batch_size, 1, sequence_length, head_dim)

        sin:
            Shape:
                (batch_size, 1, sequence_length, head_dim)
        """
        is_compiling = getattr(getattr(torch, "compiler", None), "is_compiling", None)
        compiling_now = bool(callable(is_compiling) and is_compiling())
        if compiling_now:
            req_len = max(int(position_ids.shape[-1]), self.max_position_embeddings)
        else:
            max_pos = int(position_ids.max().item()) + 1 if position_ids.numel() > 0 else 1
            req_len = max(max_pos, int(position_ids.shape[-1]), self.max_position_embeddings)

        if (
            self._cos_cached is None
            or self._sin_cached is None
            or req_len > self._cached_seq_len
            or self._cached_rope_theta != float(self.rope_theta)
            or self._cos_cached.device != x.device
            or self._cos_cached.dtype != x.dtype
        ):
            cos_table, sin_table = self._build_cache(req_len, x.device, x.dtype)
        else:
            cos_table, sin_table = self._cos_cached, self._sin_cached

        pos = position_ids.to(device=x.device, dtype=torch.long)
        cos = cos_table[pos].unsqueeze(1)
        sin = sin_table[pos].unsqueeze(1)
        return cos, sin
