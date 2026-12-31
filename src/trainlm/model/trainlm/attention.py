from __future__ import annotations

import inspect
import os
from typing import Any, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from trainlm.config import TrainLMConfig
from .cache import TrainLMStaticKVCache, _hf_cache_get_kv
from .fused_ops import TrainLMRMSNorm
from .rotary import TrainLMRotaryEmbedding


def _probe_sdpa_enable_gqa() -> bool:
    try:
        return "enable_gqa" in inspect.signature(F.scaled_dot_product_attention).parameters
    except (TypeError, ValueError):
        return False


def _probe_flash_attn_varlen_func() -> Any | None:
    try:
        from flash_attn.flash_attn_interface import (  # type: ignore[import-not-found]
            flash_attn_varlen_func,
        )

        return flash_attn_varlen_func
    except Exception:
        pass
    try:
        from flash_attn import flash_attn_varlen_func  # type: ignore[import-not-found]

        return flash_attn_varlen_func
    except Exception:
        return None


_TORCH_VARLEN_KWARGS_CACHE: dict[int, tuple[bool, bool, bool]] = {}


def _resolve_torch_varlen_attn() -> Any | None:
    try:
        from torch.nn.attention.varlen import varlen_attn  # type: ignore[import-not-found]

        return varlen_attn if callable(varlen_attn) else None
    except Exception:
        return None


def _probe_torch_varlen_kwargs(fn: Any) -> tuple[bool, bool, bool]:
    """Return ``(has_is_causal, has_window_size, has_enable_gqa)`` for ``varlen_attn``."""
    fn_id = id(fn)
    cached = _TORCH_VARLEN_KWARGS_CACHE.get(fn_id)
    if cached is not None:
        return cached
    try:
        params = inspect.signature(fn).parameters
        result = (
            "is_causal" in params,
            "window_size" in params,
            "enable_gqa" in params,
        )
    except (TypeError, ValueError):
        result = (False, True, False)
    _TORCH_VARLEN_KWARGS_CACHE[fn_id] = result
    return result


def _probe_flex_enable_gqa(flex_fn: Any | None) -> bool:
    if not callable(flex_fn):
        return False
    try:
        params = inspect.signature(flex_fn).parameters
        return "enable_gqa" in params or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
    except (TypeError, ValueError):
        return False


def _probe_flex_attention() -> tuple[Any | None, Any | None, bool]:
    try:
        from torch.nn.attention.flex_attention import (  # type: ignore[import-not-found]
            create_block_mask,
            flex_attention,
        )

        return flex_attention, create_block_mask, _probe_flex_enable_gqa(flex_attention)
    except Exception:
        return None, None, False


_SDPA_SUPPORTS_ENABLE_GQA: bool = _probe_sdpa_enable_gqa()
_FLASH_ATTN_VARLEN_FUNC: Any | None = _probe_flash_attn_varlen_func()
_FLEX_ATTENTION_FN, _FLEX_CREATE_BLOCK_MASK, _FLEX_SUPPORTS_ENABLE_GQA = _probe_flex_attention()
_COMPILED_FLEX_ATTENTION_FN: Any | None = None


def _sdpa_supports_enable_gqa() -> bool:
    return _SDPA_SUPPORTS_ENABLE_GQA


def _resolve_flash_attn_varlen_func() -> Any | None:
    return _FLASH_ATTN_VARLEN_FUNC


def _resolve_flex_attention() -> tuple[Any | None, Any | None]:
    return _FLEX_ATTENTION_FN, _FLEX_CREATE_BLOCK_MASK


def _is_torch_compile_disabled() -> bool:
    if os.environ.get("TORCH_COMPILE_DISABLE") == "1":
        return True
    dynamo = getattr(torch, "_dynamo", None)
    dynamo_config = getattr(dynamo, "config", None)
    return bool(getattr(dynamo_config, "disable", False))


def _supports_fused_flex_attention(device: torch.device) -> bool:
    """Return True when CUDA SM >= 8.0 / ROCm (or mocked CPU unit tests) supports fused flex_attention."""
    if _is_torch_compile_disabled():
        return False
    if getattr(device, "type", "cpu") != "cuda":
        return False
    if getattr(getattr(torch, "version", None), "hip", None):
        return True
    if not torch.cuda.is_available():
        return True
    try:
        major, _minor = torch.cuda.get_device_capability(device)
        return int(major) >= 8
    except Exception:
        return False


def _resolve_compiled_flex_attention(flex_fn: Any, *, device: torch.device) -> Any:
    """Return a compiled flex_attention callable when not already inside outer torch.compile."""
    global _COMPILED_FLEX_ATTENTION_FN
    if _is_torch_compiling() or not _supports_fused_flex_attention(device):
        return flex_fn
    if flex_fn is not _FLEX_ATTENTION_FN or _FLEX_ATTENTION_FN is None:
        return flex_fn
    if _COMPILED_FLEX_ATTENTION_FN is not None:
        return _COMPILED_FLEX_ATTENTION_FN
    compile_fn = getattr(torch, "compile", None)
    if callable(compile_fn):
        try:
            _COMPILED_FLEX_ATTENTION_FN = compile_fn(_FLEX_ATTENTION_FN, dynamic=False)
            return _COMPILED_FLEX_ATTENTION_FN
        except Exception:
            pass
    return flex_fn


def _is_torch_compiling() -> bool:
    is_compiling = getattr(getattr(torch, "compiler", None), "is_compiling", None)
    return bool(callable(is_compiling) and is_compiling())


def compute_cu_seqlens_from_doc_ids_host(
    doc_ids: Any,
    *,
    max_docs: int | None = None,
    device: torch.device | str | None = None,
) -> tuple[torch.Tensor, int]:
    """Build host-padded ``int32`` ``cu_seqlens`` from packed ``[B, S]`` doc IDs (zero ``torch.nonzero``)."""
    import numpy as np

    if isinstance(doc_ids, torch.Tensor):
        arr = doc_ids.detach().to(device="cpu").numpy()
    else:
        arr = np.asarray(doc_ids)
    if arr.ndim != 2:
        raise ValueError("doc_ids must have shape (batch_size, sequence_length).")
    batch_size, seq_len = arr.shape
    total_tokens = int(batch_size * seq_len)
    if seq_len == 0:
        out_len = (max_docs + 1) if max_docs is not None else (batch_size + 1)
        out = torch.zeros((out_len,), dtype=torch.int32)
        return (out.to(device=device) if device is not None else out), 0

    starts: list[int] = []
    max_seg = 0
    for b in range(batch_size):
        row = arr[b]
        row_offset = b * seq_len
        prev_start = 0
        for s in range(1, seq_len):
            if row[s] != row[s - 1]:
                starts.append(row_offset + prev_start)
                seg_len = s - prev_start
                if seg_len > max_seg:
                    max_seg = seg_len
                prev_start = s
        starts.append(row_offset + prev_start)
        seg_len = seq_len - prev_start
        if seg_len > max_seg:
            max_seg = seg_len

    if max_docs is not None:
        target_len = max(int(max_docs) + 1, len(starts) + 1)
        cu = starts + [total_tokens] * (target_len - len(starts))
    else:
        cu = starts + [total_tokens]
    cu_tensor = torch.tensor(cu, dtype=torch.int32)
    if device is not None:
        cu_tensor = cu_tensor.to(device=device)
    return cu_tensor, int(max_seg)


def compute_segment_cu_seqlens(segment_ids: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Convert packed 2D ``segment_ids`` ``[B, S]`` into FlashAttention varlen ``(cu_seqlens, max_seqlen)``."""
    if segment_ids.ndim != 2:
        raise ValueError("segment_ids must have shape (batch_size, sequence_length).")
    batch_size, seq_len = segment_ids.shape
    if seq_len == 0:
        return segment_ids.new_zeros((batch_size + 1,), dtype=torch.int32), 0
    if segment_ids.device.type == "cpu":
        return compute_cu_seqlens_from_doc_ids_host(segment_ids)
    cu_seqlens, max_seqlen = compute_segment_cu_seqlens_static(segment_ids)
    if not _is_torch_compiling():
        max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())
    return cu_seqlens, max_seqlen


def compute_segment_cu_seqlens_static(segment_ids: torch.Tensor) -> tuple[torch.Tensor, int]:
    """Compute host/tensor-padded ``int32`` ``cu_seqlens`` with static ``max_seqlen = seq_len`` and zero ``torch.nonzero`` / ``.item()``."""
    if segment_ids.ndim != 2:
        raise ValueError("segment_ids must have shape (batch_size, sequence_length).")
    batch_size, seq_len = segment_ids.shape
    if seq_len == 0:
        return segment_ids.new_zeros((batch_size + 1,), dtype=torch.int32), 0
    if segment_ids.device.type == "cpu":
        cu_seqlens, _ = compute_cu_seqlens_from_doc_ids_host(segment_ids)
        return cu_seqlens, int(seq_len)
    total_tokens = batch_size * seq_len
    is_start = torch.zeros_like(segment_ids, dtype=torch.bool)
    is_start[:, 0] = True
    if seq_len > 1:
        is_start[:, 1:] = segment_ids[:, 1:] != segment_ids[:, :-1]
    positions = torch.arange(total_tokens, device=segment_ids.device, dtype=torch.int32)
    sentinel = torch.full(
        (total_tokens,), total_tokens, device=segment_ids.device, dtype=torch.int32
    )
    padded_starts = torch.where(is_start.reshape(-1), positions, sentinel)
    padded_starts, _ = torch.sort(padded_starts)
    total_tensor = segment_ids.new_tensor([total_tokens], dtype=torch.int32)
    cu_seqlens = torch.cat([padded_starts, total_tensor], dim=0)
    return cu_seqlens, int(seq_len)


def _is_cuda_device(tensor: torch.Tensor) -> bool:
    return getattr(tensor.device, "type", "cpu") == "cuda"


def build_gpu_doc_mask(
    segment_ids: torch.Tensor | None,
    *,
    head_dim: int,
    dropout_p: float = 0.0,
    attn_impl: str = "auto",
) -> tuple[str, Any] | None:
    """Build a reusable CUDA/ROCm varlen or flex_attention BlockMask from packed ``segment_ids``."""
    resolved_impl = str(attn_impl or "auto").lower()
    if resolved_impl not in {"auto", "flex", "sdpa", "varlen"}:
        raise ValueError(
            f"Unsupported attn_impl {attn_impl!r}; expected 'auto', 'flex', 'sdpa', or 'varlen'."
        )
    if resolved_impl == "flex" and _is_torch_compile_disabled():
        raise RuntimeError(
            "attn_impl='flex' requires torch.compile, but torch.compile is disabled "
            "(TORCH_COMPILE_DISABLE=1 or torch._dynamo.config.disable=True)."
        )
    if resolved_impl == "sdpa":
        return None
    if segment_ids is None or not _is_cuda_device(segment_ids):
        return None
    batch_size, seq_len = segment_ids.shape
    if seq_len <= 0:
        return None

    if resolved_impl == "varlen":
        torch_varlen_fn = _resolve_torch_varlen_attn()
        if callable(torch_varlen_fn):
            cu_seqlens, max_seqlen = compute_segment_cu_seqlens_static(segment_ids)
            return ("torch_varlen", (cu_seqlens, max_seqlen))

    compiling = _is_torch_compiling()
    flex_fn, create_mask_fn = _resolve_flex_attention()

    def _try_flex_block_mask() -> tuple[str, Any] | None:
        if not (
            callable(flex_fn)
            and callable(create_mask_fn)
            and (flex_fn is not _FLEX_ATTENTION_FN or _supports_fused_flex_attention(segment_ids.device))
            and dropout_p == 0.0
            and seq_len % 128 == 0
            and head_dim in {64, 128, 256}
        ):
            return None

        def _doc_causal_mask(
            b: torch.Tensor,
            h: torch.Tensor,
            q_idx: torch.Tensor,
            kv_idx: torch.Tensor,
        ) -> torch.Tensor:
            del h
            return (q_idx >= kv_idx) & (segment_ids[b, q_idx] == segment_ids[b, kv_idx])

        try:
            try:
                block_mask = create_mask_fn(
                    _doc_causal_mask,
                    B=batch_size,
                    H=None,
                    Q_LEN=seq_len,
                    KV_LEN=seq_len,
                    device=segment_ids.device,
                    BLOCK_SIZE=128,
                    _compile=not compiling,
                )
            except TypeError:
                block_mask = create_mask_fn(
                    _doc_causal_mask,
                    B=batch_size,
                    H=None,
                    Q_LEN=seq_len,
                    KV_LEN=seq_len,
                    device=segment_ids.device,
                )
            return ("flex_attention", block_mask)
        except (RuntimeError, ValueError, TypeError, NotImplementedError):
            return None

    if resolved_impl == "flex":
        return _try_flex_block_mask()

    if compiling:
        flex_result = _try_flex_block_mask()
        if flex_result is not None:
            return flex_result

    varlen_fn = _resolve_flash_attn_varlen_func()
    if callable(varlen_fn) and head_dim <= 256:
        cu_seqlens, max_seqlen = compute_segment_cu_seqlens(segment_ids)
        return ("flash_varlen", (cu_seqlens, max_seqlen))

    return _try_flex_block_mask()


def _assert_finite(
    tensor: torch.Tensor,
    name: str,
) -> None:
    """
    Raise an error if a floating-point tensor contains non-finite values.

    Gated behind ``TRAINLM_DEBUG_FINITE=1`` to avoid GPU syncs in training.
    """
    import os

    if os.environ.get("TRAINLM_DEBUG_FINITE", "0") != "1":
        return
    is_compiling = getattr(getattr(torch, "compiler", None), "is_compiling", None)
    if callable(is_compiling) and is_compiling():
        return
    if getattr(tensor.device, "type", "cpu") == "tpu":
        return
    if not torch.is_floating_point(tensor):
        return

    mask = ~torch.isfinite(tensor)

    if mask.any():
        idx = mask.nonzero(as_tuple=False)[0].tolist()

        raise RuntimeError(
            f"{name} contains a non-finite value.\n"
            f"First bad index: {idx}\n"
            f"Value: {tensor[tuple(idx)]}\n"
            f"Shape: {tuple(tensor.shape)}\n"
            f"Dtype: {tensor.dtype}"
        )


def _repeat_kv(
    hidden_states: torch.Tensor,
    num_repeats: int,
) -> torch.Tensor:
    """
    Repeat key/value heads for Grouped Query Attention (GQA).

    Parameters
    ----------
    hidden_states:
        Tensor of shape
        (batch_size, num_key_value_heads, sequence_length, head_dim)

    num_repeats:
        Number of attention head groups per key/value head.

    Returns
    -------
    torch.Tensor
        Tensor of shape
        (batch_size, num_attention_heads, sequence_length, head_dim)
    """

    batch_size, num_key_value_heads, sequence_length, head_dim = (
        hidden_states.shape
    )

    if num_repeats == 1:
        return hidden_states

    hidden_states = hidden_states[
        :,
        :,
        None,
        :,
        :,
    ].expand(
        batch_size,
        num_key_value_heads,
        num_repeats,
        sequence_length,
        head_dim,
    )

    return hidden_states.reshape(
        batch_size,
        num_key_value_heads * num_repeats,
        sequence_length,
        head_dim,
    )


def _rotate_half(
    x: torch.Tensor,
) -> torch.Tensor:
    """
    Rotate the last dimension by half.

    [x1, x2] -> [-x2, x1]
    """

    x1 = x[..., : x.shape[-1] // 2]
    x2 = x[..., x.shape[-1] // 2 :]

    return torch.cat(
        (-x2, x1),
        dim=-1,
    )


def _apply_rotary_pos_emb(
    query: torch.Tensor,
    key: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Apply Rotary Position Embeddings to query and key tensors.

    Parameters
    ----------
    query:
        (batch_size, num_attention_heads, sequence_length, head_dim)

    key:
        (batch_size, num_key_value_heads, sequence_length, head_dim)

    cos:
        (batch_size, 1, sequence_length, head_dim)

    sin:
        (batch_size, 1, sequence_length, head_dim)

    Returns
    -------
    Tuple[torch.Tensor, torch.Tensor]
        Rotary-embedded query and key tensors.
    """


    query = (
        query * cos
        + _rotate_half(query) * sin
    )

    key = (
        key * cos
        + _rotate_half(key) * sin
    )

    return query, key


class TrainLMAttention(nn.Module):
    """
    Multi-head self-attention using Grouped Query Attention (GQA).

    Features
    --------
    - Rotary Position Embeddings (RoPE)
    - Grouped Query Attention (GQA)
    - PyTorch Scaled Dot Product Attention (SDPA)
    """

    rotary_emb: TrainLMRotaryEmbedding

    def __init__(
        self,
        config: TrainLMConfig,
        *,
        is_first_layer: bool = False,
    ) -> None:
        super().__init__()

        self.config = config
        self.hidden_size = config.hidden_size
        self.num_attention_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = config.head_dim
        self.num_key_value_groups = config.num_key_value_groups
        self.attention_dropout = config.attention_dropout
        self.attn_impl = str(getattr(config, "attn_impl", "auto") or "auto").lower()

        q_proj_size = (
            self.num_attention_heads
            * self.head_dim
        )

        kv_proj_size = (
            self.num_key_value_heads
            * self.head_dim
        )
        self._q_proj_size = q_proj_size
        self._kv_proj_size = kv_proj_size
        self.use_fused_projections = bool(
            getattr(config, "use_fused_projections", False)
        )

        if self.use_fused_projections:
            self.q_proj: nn.Linear | None = None
            self.k_proj: nn.Linear | None = None
            self.v_proj: nn.Linear | None = None
            self.qkv_proj: nn.Linear | None = nn.Linear(
                self.hidden_size,
                q_proj_size + 2 * kv_proj_size,
                bias=config.attention_bias,
            )
        else:
            self.qkv_proj = None
            self.q_proj = nn.Linear(
                self.hidden_size,
                q_proj_size,
                bias=config.attention_bias,
            )

            self.k_proj = nn.Linear(
                self.hidden_size,
                kv_proj_size,
                bias=config.attention_bias,
            )

            self.v_proj = nn.Linear(
                self.hidden_size,
                kv_proj_size,
                bias=config.attention_bias,
            )

        self.o_proj = nn.Linear(
            q_proj_size,
            self.hidden_size,
            bias=config.attention_bias,
        )

        if bool(getattr(config, "use_qk_norm", False)):
            self.q_norm: nn.RMSNorm | None = TrainLMRMSNorm(
                self.head_dim,
                eps=config.rms_norm_eps,
            )
            self.k_norm: nn.RMSNorm | None = TrainLMRMSNorm(
                self.head_dim,
                eps=config.rms_norm_eps,
            )
        else:
            self.q_norm = None
            self.k_norm = None

        if bool(getattr(config, "use_value_residual", False)) and not is_first_layer:
            self.value_residual_logit: nn.Parameter | None = nn.Parameter(
                torch.full((self.num_key_value_heads,), -2.0)
            )
        else:
            self.value_residual_logit = None

        if bool(getattr(config, "use_attn_output_gate", False)):
            self.o_gate_proj: nn.Linear | None = nn.Linear(
                self.hidden_size,
                self.num_attention_heads,
                bias=False,
            )
        else:
            self.o_gate_proj = None

        self.rotary_emb = TrainLMRotaryEmbedding(
            config,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        segment_ids: torch.Tensor | None = None,
        v_anchor: torch.Tensor | None = None,
        return_v_state: bool = False,
        gpu_doc_mask: tuple[str, Any] | None = None,
        past_key_values: Any = None,
        cache_position: torch.LongTensor | None = None,
        cache_slot_idx: int = 0,
        cache_read_only: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Apply self-attention.

        Parameters
        ----------
        hidden_states:
            Shape:
                (batch_size, sequence_length, hidden_size)

        position_ids:
            Shape:
                (batch_size, sequence_length)

        attention_mask:
            Optional attention mask accepted by
            ``torch.nn.functional.scaled_dot_product_attention``.

            Supported shapes include broadcastable boolean masks
            and additive floating-point masks.
        segment_ids:
            Optional ``(batch_size, sequence_length)`` ``int32`` packed document
            IDs restricting attention to tokens within the same document.
        v_anchor:
            Optional first-layer post-``v_proj`` tensor
            ``(batch_size, num_key_value_heads, sequence_length, head_dim)`` for
            ``V_1`` value-residual mixing.
        return_v_state:
            If True, also return this layer's raw post-``v_proj`` tensor.
        """

        batch_size, sequence_length, _ = (
            hidden_states.shape
        )

        if self.qkv_proj is not None:
            qkv = self.qkv_proj(hidden_states)
            _assert_finite(qkv, "attention.qkv_proj")
            query_states, key_states, value_states = qkv.split(
                (self._q_proj_size, self._kv_proj_size, self._kv_proj_size),
                dim=-1,
            )
        else:
            assert (
                self.q_proj is not None
                and self.k_proj is not None
                and self.v_proj is not None
            )
            query_states = self.q_proj(
                hidden_states,
            )
            _assert_finite(query_states, "attention.q_proj")

            key_states = self.k_proj(
                hidden_states,
            )
            _assert_finite(key_states, "attention.k_proj")

            value_states = self.v_proj(
                hidden_states,
            )
            _assert_finite(value_states, "attention.v_proj")

        query_states = query_states.view(
            batch_size,
            sequence_length,
            self.num_attention_heads,
            self.head_dim,
        ).transpose(1, 2)

        key_states = key_states.view(
            batch_size,
            sequence_length,
            self.num_key_value_heads,
            self.head_dim,
        ).transpose(1, 2)

        value_states = value_states.view(
            batch_size,
            sequence_length,
            self.num_key_value_heads,
            self.head_dim,
        ).transpose(1, 2)

        if self.q_norm is not None:
            query_states = self.q_norm(query_states)
        if self.k_norm is not None:
            key_states = self.k_norm(key_states)

        cos, sin = self.rotary_emb(
            query_states,
            position_ids,
        )
        _assert_finite(cos, "attention.rotary.cos")
        _assert_finite(sin, "attention.rotary.sin")

        query_states, key_states = _apply_rotary_pos_emb(
            query_states,
            key_states,
            cos,
            sin,
        )
        _assert_finite(query_states, "attention.rotary.query")
        _assert_finite(key_states, "attention.rotary.key")

        raw_value_states = value_states
        if self.value_residual_logit is not None and v_anchor is not None:
            alpha = torch.sigmoid(self.value_residual_logit).view(
                1, self.num_key_value_heads, 1, 1
            ).to(dtype=value_states.dtype)
            value_states = (1.0 - alpha) * value_states + alpha * v_anchor.to(
                dtype=value_states.dtype
            )

        if past_key_values is not None:
            if isinstance(past_key_values, TrainLMStaticKVCache):
                if cache_position is None:
                    raise ValueError(
                        "TrainLMStaticKVCache requires cache_position."
                    )
                if cache_read_only:
                    key_states, value_states = past_key_values.peek_with_candidate(
                        key_states, value_states, cache_slot_idx, cache_position
                    )
                else:
                    key_states, value_states = past_key_values.update(
                        key_states, value_states, cache_slot_idx, cache_position
                    )
            else:
                if cache_read_only:
                    past_k, past_v = _hf_cache_get_kv(
                        past_key_values, cache_slot_idx
                    )
                    if past_k is not None and past_v is not None:
                        key_states = torch.cat(
                            [past_k, key_states.to(dtype=past_k.dtype)], dim=2
                        )
                        value_states = torch.cat(
                            [past_v, value_states.to(dtype=past_v.dtype)], dim=2
                        )
                else:
                    cache_kwargs = (
                        {"cache_position": cache_position}
                        if cache_position is not None
                        else {}
                    )
                    key_states, value_states = past_key_values.update(
                        key_states,
                        value_states,
                        cache_slot_idx,
                        cache_kwargs,
                    )

        attn_impl = getattr(self.config, "_attn_implementation", None)
        custom_attn_fn = None
        if (
            past_key_values is None
            and attention_mask is None
            and isinstance(attn_impl, str)
            and attn_impl
            not in {
                "",
                "auto",
                "eager",
                "sdpa",
            }
        ):
            try:
                from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

                custom_attn_fn = ALL_ATTENTION_FUNCTIONS.get(attn_impl)
            except Exception:
                custom_attn_fn = None

        if callable(custom_attn_fn):
            custom_kwargs: dict[str, object] = {
                "attention_mask": None,
                "dropout": self.attention_dropout if self.training else 0.0,
                "scaling": None,
            }
            if segment_ids is not None:
                custom_kwargs["segment_ids"] = segment_ids
            attn_output, _ = custom_attn_fn(
                self,
                query_states,
                key_states,
                value_states,
                **custom_kwargs,
            )
            _assert_finite(attn_output, "attention.custom")
        else:
            dropout_p = self.attention_dropout if self.training else 0.0
            is_gqa = self.num_key_value_heads != self.num_attention_heads
            if self.attn_impl == "flex" and _is_torch_compile_disabled():
                raise RuntimeError(
                    "attn_impl='flex' requires torch.compile, but torch.compile is disabled "
                    "(TORCH_COMPILE_DISABLE=1 or torch._dynamo.config.disable=True)."
                )
            resolved_doc_mask = (
                None
                if (past_key_values is not None or self.attn_impl == "sdpa")
                else gpu_doc_mask
            )
            if (
                past_key_values is None
                and self.attn_impl != "sdpa"
                and resolved_doc_mask is None
                and attention_mask is None
                and segment_ids is not None
                and _is_cuda_device(query_states)
            ):
                resolved_doc_mask = build_gpu_doc_mask(
                    segment_ids,
                    head_dim=self.head_dim,
                    dropout_p=dropout_p,
                    attn_impl=self.attn_impl,
                )

            if (
                past_key_values is None
                and self.attn_impl == "varlen"
                and resolved_doc_mask is None
                and attention_mask is None
                and _is_cuda_device(query_states)
                and callable(_resolve_torch_varlen_attn())
            ):
                uniform_cu = torch.arange(
                    0,
                    (batch_size + 1) * sequence_length,
                    sequence_length,
                    device=query_states.device,
                    dtype=torch.int32,
                )
                resolved_doc_mask = ("torch_varlen", (uniform_cu, int(sequence_length)))

            dispatched_attn_output: torch.Tensor | None = None
            if (
                resolved_doc_mask is not None
                and attention_mask is None
                and _is_cuda_device(query_states)
            ):
                mask_kind, mask_payload = resolved_doc_mask
                if mask_kind == "torch_varlen":
                    torch_varlen_fn = _resolve_torch_varlen_attn()
                    if callable(torch_varlen_fn):
                        cu_seqlens, max_seqlen = mask_payload
                        q_flat = (
                            query_states.transpose(1, 2)
                            .reshape(
                                batch_size * sequence_length,
                                self.num_attention_heads,
                                self.head_dim,
                            )
                            .contiguous()
                        )
                        k_src = key_states
                        v_src = value_states
                        has_is_causal, has_window_size, has_enable_gqa = _probe_torch_varlen_kwargs(
                            torch_varlen_fn
                        )
                        k_flat = (
                            k_src.transpose(1, 2)
                            .reshape(
                                batch_size * sequence_length,
                                k_src.shape[1],
                                self.head_dim,
                            )
                            .contiguous()
                        )
                        v_flat = (
                            v_src.transpose(1, 2)
                            .reshape(
                                batch_size * sequence_length,
                                v_src.shape[1],
                                self.head_dim,
                            )
                            .contiguous()
                        )
                        varlen_kwargs: dict[str, Any] = {}
                        if has_is_causal:
                            varlen_kwargs["is_causal"] = True
                        if has_window_size:
                            varlen_kwargs["window_size"] = (-1, 0)
                        if has_enable_gqa:
                            varlen_kwargs["enable_gqa"] = is_gqa
                        varlen_out = torch_varlen_fn(
                            q_flat,
                            k_flat,
                            v_flat,
                            cu_seqlens,
                            cu_seqlens,
                            int(max_seqlen),
                            int(max_seqlen),
                            **varlen_kwargs,
                        )
                        _assert_finite(varlen_out, "attention.torch_varlen")
                        dispatched_attn_output = varlen_out.reshape(
                            batch_size,
                            sequence_length,
                            self.num_attention_heads,
                            self.head_dim,
                        )
                elif mask_kind == "flash_varlen":
                    varlen_fn = _resolve_flash_attn_varlen_func()
                    if callable(varlen_fn):
                        cu_seqlens, max_seqlen = mask_payload
                        q_flat = (
                            query_states.transpose(1, 2)
                            .reshape(
                                batch_size * sequence_length,
                                self.num_attention_heads,
                                self.head_dim,
                            )
                            .contiguous()
                        )
                        k_flat = (
                            key_states.transpose(1, 2)
                            .reshape(
                                batch_size * sequence_length,
                                self.num_key_value_heads,
                                self.head_dim,
                            )
                            .contiguous()
                        )
                        v_flat = (
                            value_states.transpose(1, 2)
                            .reshape(
                                batch_size * sequence_length,
                                self.num_key_value_heads,
                                self.head_dim,
                            )
                            .contiguous()
                        )
                        varlen_out = varlen_fn(
                            q_flat,
                            k_flat,
                            v_flat,
                            cu_seqlens_q=cu_seqlens,
                            cu_seqlens_k=cu_seqlens,
                            max_seqlen_q=max_seqlen,
                            max_seqlen_k=max_seqlen,
                            dropout_p=dropout_p,
                            causal=True,
                        )
                        _assert_finite(varlen_out, "attention.flash_varlen")
                        dispatched_attn_output = varlen_out.reshape(
                            batch_size,
                            sequence_length,
                            self.num_attention_heads,
                            self.head_dim,
                        )
                elif mask_kind == "flex_attention":
                    flex_fn, _ = _resolve_flex_attention()
                    if callable(flex_fn):
                        supports_flex_gqa = (
                            _FLEX_SUPPORTS_ENABLE_GQA
                            if flex_fn is _FLEX_ATTENTION_FN
                            else _probe_flex_enable_gqa(flex_fn)
                        )
                        flex_k = key_states
                        flex_v = value_states
                        if is_gqa and not supports_flex_gqa:
                            flex_k = _repeat_kv(flex_k, self.num_key_value_groups)
                            flex_v = _repeat_kv(flex_v, self.num_key_value_groups)
                        flex_kwargs: dict[str, Any] = {"block_mask": mask_payload}
                        if supports_flex_gqa:
                            flex_kwargs["enable_gqa"] = is_gqa
                        exec_flex_fn = _resolve_compiled_flex_attention(
                            flex_fn,
                            device=query_states.device,
                        )
                        flex_out = exec_flex_fn(query_states, flex_k, flex_v, **flex_kwargs)
                        _assert_finite(flex_out, "attention.flex")
                        dispatched_attn_output = flex_out.transpose(1, 2)

            if dispatched_attn_output is not None:
                attn_output = dispatched_attn_output
            else:
                supports_enable_gqa = _sdpa_supports_enable_gqa()
                if not supports_enable_gqa:
                    key_states = _repeat_kv(
                        key_states,
                        self.num_key_value_groups,
                    )
                    value_states = _repeat_kv(
                        value_states,
                        self.num_key_value_groups,
                    )

                if past_key_values is not None:
                    kv_len = key_states.shape[2]
                    if cache_position is not None:
                        kv_positions = torch.arange(
                            kv_len,
                            device=query_states.device,
                            dtype=cache_position.dtype,
                        )
                        causal_mask = kv_positions.unsqueeze(
                            0
                        ) <= cache_position.unsqueeze(1)
                    else:
                        past_len = kv_len - sequence_length
                        q_positions = torch.arange(
                            past_len,
                            past_len + sequence_length,
                            device=query_states.device,
                            dtype=torch.long,
                        )
                        kv_positions = torch.arange(
                            kv_len,
                            device=query_states.device,
                            dtype=torch.long,
                        )
                        causal_mask = kv_positions.unsqueeze(
                            0
                        ) <= q_positions.unsqueeze(1)

                    if attention_mask is None:
                        sdpa_mask = causal_mask[None, None, :, :]
                    elif attention_mask.ndim == 2:
                        mask_bool = attention_mask.to(dtype=torch.bool)
                        if mask_bool.shape[1] < kv_len:
                            mask_bool = F.pad(
                                mask_bool,
                                (0, kv_len - mask_bool.shape[1]),
                                value=False,
                            )
                        elif mask_bool.shape[1] > kv_len:
                            mask_bool = mask_bool[:, :kv_len]
                        sdpa_mask = (
                            causal_mask[None, None, :, :]
                            & mask_bool[:, None, None, :]
                        )
                        row_has_any = sdpa_mask.any(dim=-1, keepdim=True)
                        sdpa_mask = sdpa_mask | ~row_has_any
                    else:
                        sdpa_mask = attention_mask
                        if sdpa_mask.shape[-1] < kv_len:
                            pad_val: Any = (
                                False
                                if sdpa_mask.dtype == torch.bool
                                else torch.finfo(sdpa_mask.dtype).min
                            )
                            sdpa_mask = F.pad(
                                sdpa_mask,
                                (0, kv_len - sdpa_mask.shape[-1]),
                                value=pad_val,
                            )
                        elif sdpa_mask.shape[-1] > kv_len:
                            sdpa_mask = sdpa_mask[..., :kv_len]
                        if sdpa_mask.dtype == torch.bool:
                            sdpa_mask = sdpa_mask & causal_mask[None, None, :, :]
                            row_has_any = sdpa_mask.any(dim=-1, keepdim=True)
                            sdpa_mask = sdpa_mask | ~row_has_any
                        else:
                            sdpa_mask = sdpa_mask.masked_fill(
                                ~causal_mask[None, None, :, :],
                                torch.finfo(sdpa_mask.dtype).min,
                            )
                    is_causal_sdpa = False
                else:
                    sdpa_mask = attention_mask
                    if sdpa_mask is not None and sdpa_mask.ndim == 2:
                        causal_mask = torch.ones(
                            (sequence_length, sequence_length),
                            dtype=torch.bool,
                            device=query_states.device,
                        ).tril()
                        sdpa_mask = (
                            causal_mask[None, None, :, :]
                            & sdpa_mask.bool()[:, None, None, :]
                        )
                        row_has_any = sdpa_mask.any(dim=-1, keepdim=True)
                        sdpa_mask = sdpa_mask | ~row_has_any
                    if segment_ids is not None:
                        seg_mask = (
                            segment_ids[:, None, :, None]
                            == segment_ids[:, None, None, :]
                        )
                        if sdpa_mask is None:
                            causal_mask = torch.ones(
                                (sequence_length, sequence_length),
                                dtype=torch.bool,
                                device=query_states.device,
                            ).tril()
                            sdpa_mask = causal_mask[None, None, :, :] & seg_mask
                        elif sdpa_mask.dtype == torch.bool:
                            sdpa_mask = sdpa_mask & seg_mask
                        else:
                            sdpa_mask = sdpa_mask.masked_fill(
                                ~seg_mask, torch.finfo(sdpa_mask.dtype).min
                            )
                    is_causal_sdpa = sdpa_mask is None

                sdpa_kwargs: dict[str, Any] = {
                    "attn_mask": sdpa_mask,
                    "dropout_p": dropout_p,
                    "is_causal": is_causal_sdpa,
                }
                if supports_enable_gqa:
                    sdpa_kwargs["enable_gqa"] = is_gqa
                attn_output = F.scaled_dot_product_attention(
                    query_states,
                    key_states,
                    value_states,
                    **sdpa_kwargs,
                )
                _assert_finite(attn_output, "attention.sdpa")
                attn_output = attn_output.transpose(1, 2)

        if self.o_gate_proj is not None:
            gate = torch.sigmoid(self.o_gate_proj(hidden_states)).unsqueeze(-1)
            attn_output = attn_output.reshape(
                batch_size,
                sequence_length,
                self.num_attention_heads,
                self.head_dim,
            ) * gate.to(dtype=attn_output.dtype)

        attn_output = attn_output.reshape(
            batch_size,
            sequence_length,
            self.hidden_size,
        )

        attn_output = self.o_proj(
            attn_output,
        )
        _assert_finite(attn_output, "attention.o_proj")

        if return_v_state:
            return attn_output, raw_value_states
        return attn_output
