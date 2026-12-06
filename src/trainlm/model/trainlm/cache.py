"""Static-shape, XLA/TPU-friendly KV cache for TrainLM and LaughLM-Loop models."""

from __future__ import annotations

from typing import Any

import torch

VALID_KV_CACHE_MODES = ("per_loop", "last_loop")


def _hf_cache_get_kv(
    past_key_values: Any,
    layer_idx: int,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Read cached ``(k, v)`` tensors from a Hugging Face ``Cache`` without mutating it."""
    layers = getattr(past_key_values, "layers", None)
    if isinstance(layers, (list, tuple)) and layer_idx < len(layers):
        layer = layers[layer_idx]
        k = getattr(layer, "keys", None)
        v = getattr(layer, "values", None)
        if isinstance(k, torch.Tensor) and isinstance(v, torch.Tensor):
            return k, v
    key_cache = getattr(past_key_values, "key_cache", None)
    value_cache = getattr(past_key_values, "value_cache", None)
    if (
        isinstance(key_cache, (list, tuple))
        and isinstance(value_cache, (list, tuple))
        and layer_idx < len(key_cache)
        and layer_idx < len(value_cache)
    ):
        k = key_cache[layer_idx]
        v = value_cache[layer_idx]
        if isinstance(k, torch.Tensor) and isinstance(v, torch.Tensor):
            return k, v
    return None, None


class TrainLMStaticKVCache:
    """Fixed-shape KV cache storing ``[B, H_kv, max_cache_len, head_dim]`` tensors per slot.

    Updates use static ``cache_position`` indexing (``index_copy_``) so compiled
    TPU/XLA and ``torch.compile`` decode graphs never allocate dynamic shapes or
    retrigger recompilation as sequence length grows.
    """

    def __init__(
        self,
        *,
        num_layers: int,
        batch_size: int,
        num_key_value_heads: int,
        max_cache_len: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device | str,
        kv_cache_mode: str = "per_loop",
    ) -> None:
        if isinstance(num_layers, bool) or not isinstance(num_layers, int) or num_layers <= 0:
            raise ValueError(f"num_layers must be > 0, got {num_layers!r}.")
        if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
            raise ValueError(f"batch_size must be > 0, got {batch_size!r}.")
        if (
            isinstance(num_key_value_heads, bool)
            or not isinstance(num_key_value_heads, int)
            or num_key_value_heads <= 0
        ):
            raise ValueError(
                f"num_key_value_heads must be > 0, got {num_key_value_heads!r}."
            )
        if (
            isinstance(max_cache_len, bool)
            or not isinstance(max_cache_len, int)
            or max_cache_len <= 0
        ):
            raise ValueError(f"max_cache_len must be > 0, got {max_cache_len!r}.")
        if isinstance(head_dim, bool) or not isinstance(head_dim, int) or head_dim <= 0:
            raise ValueError(f"head_dim must be > 0, got {head_dim!r}.")
        if kv_cache_mode not in VALID_KV_CACHE_MODES:
            raise ValueError(
                f"kv_cache_mode must be one of {VALID_KV_CACHE_MODES}, got {kv_cache_mode!r}."
            )

        self.num_layers = num_layers
        self.batch_size = batch_size
        self.num_key_value_heads = num_key_value_heads
        self.max_cache_len = max_cache_len
        self.head_dim = head_dim
        self.dtype = dtype
        self.device = torch.device(device)
        self.kv_cache_mode = kv_cache_mode
        self._seen_tokens = 0

        cache_shape = (batch_size, num_key_value_heads, max_cache_len, head_dim)
        self.key_cache: list[torch.Tensor] = [
            torch.zeros(cache_shape, dtype=dtype, device=self.device)
            for _ in range(num_layers)
        ]
        self.value_cache: list[torch.Tensor] = [
            torch.zeros(cache_shape, dtype=dtype, device=self.device)
            for _ in range(num_layers)
        ]

    @classmethod
    def from_config(
        cls,
        config: Any,
        *,
        batch_size: int,
        max_cache_len: int | None = None,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
        num_loops: int | None = None,
        kv_cache_mode: str = "per_loop",
    ) -> "TrainLMStaticKVCache":
        if kv_cache_mode not in VALID_KV_CACHE_MODES:
            raise ValueError(
                f"kv_cache_mode must be one of {VALID_KV_CACHE_MODES}, got {kv_cache_mode!r}."
            )
        if hasattr(config, "num_core_layers"):
            prelude = int(getattr(config, "num_prelude_layers", 0))
            core = int(getattr(config, "num_core_layers", 0))
            coda = int(getattr(config, "num_coda_layers", 0))
            if kv_cache_mode == "per_loop":
                loops = int(
                    num_loops
                    if num_loops is not None
                    else getattr(config, "num_loop_iterations", 1)
                )
                num_slots = prelude + loops * core + coda
            else:
                num_slots = prelude + core + coda
        else:
            num_slots = int(getattr(config, "num_hidden_layers"))

        resolved_max_len = int(
            max_cache_len
            if max_cache_len is not None
            else getattr(config, "max_position_embeddings", 2048)
        )
        num_kv_heads = int(
            getattr(
                config,
                "num_key_value_heads",
                getattr(config, "num_attention_heads"),
            )
        )
        head_dim = int(
            getattr(config, "head_dim", None)
            or (int(getattr(config, "hidden_size")) // int(getattr(config, "num_attention_heads")))
        )
        return cls(
            num_layers=num_slots,
            batch_size=batch_size,
            num_key_value_heads=num_kv_heads,
            max_cache_len=resolved_max_len,
            head_dim=head_dim,
            dtype=dtype if dtype is not None else torch.float32,
            device=device if device is not None else torch.device("cpu"),
            kv_cache_mode=kv_cache_mode,
        )

    def __len__(self) -> int:
        return self.num_layers

    def get_seq_length(self, layer_idx: int = 0) -> int:
        del layer_idx
        return self._seen_tokens

    def get_max_cache_shape(self) -> int:
        return self.max_cache_len

    def get_max_length(self) -> int:
        return self.max_cache_len

    def reset(self) -> None:
        for k, v in zip(self.key_cache, self.value_cache):
            k.zero_()
            v.zero_()
        self._seen_tokens = 0

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_position: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Write ``key_states`` and ``value_states`` at ``cache_position`` and return full buffers."""
        if layer_idx < 0 or layer_idx >= self.num_layers:
            raise IndexError(
                f"KV cache slot index {layer_idx} out of range for {self.num_layers} slots."
            )
        k_buf = self.key_cache[layer_idx]
        v_buf = self.value_cache[layer_idx]
        pos = cache_position.to(device=k_buf.device, dtype=torch.long)
        k_buf.index_copy_(2, pos, key_states.to(dtype=k_buf.dtype))
        v_buf.index_copy_(2, pos, value_states.to(dtype=v_buf.dtype))
        return k_buf, v_buf

    def peek_with_candidate(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_position: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return static-shape ``(k, v)`` with candidate tokens overlaid, without mutating cache."""
        if layer_idx < 0 or layer_idx >= self.num_layers:
            raise IndexError(
                f"KV cache slot index {layer_idx} out of range for {self.num_layers} slots."
            )
        k_buf = self.key_cache[layer_idx]
        v_buf = self.value_cache[layer_idx]
        pos = cache_position.to(device=k_buf.device, dtype=torch.long)
        return (
            k_buf.index_copy(2, pos, key_states.to(dtype=k_buf.dtype)),
            v_buf.index_copy(2, pos, value_states.to(dtype=v_buf.dtype)),
        )

    def mark_seen(
        self,
        sequence_length: int,
        *,
        end_position: int | None = None,
        cache_position: torch.Tensor | None = None,
    ) -> None:
        if end_position is not None:
            self._seen_tokens = max(self._seen_tokens, int(end_position))
            return
        is_compiling = getattr(getattr(torch, "compiler", None), "is_compiling", None)
        if cache_position is not None and not (callable(is_compiling) and is_compiling()):
            self._seen_tokens = max(
                self._seen_tokens,
                int(cache_position[-1].item()) + 1,
            )
            return
        self._seen_tokens += int(sequence_length)


__all__ = [
    "TrainLMStaticKVCache",
    "VALID_KV_CACHE_MODES",
    "_hf_cache_get_kv",
]
