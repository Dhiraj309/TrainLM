from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from trainlm.config import TrainLMConfig
from .rotary import TrainLMRotaryEmbedding


def _assert_finite(
    tensor: torch.Tensor,
    name: str,
) -> None:
    """
    Raise an error if a floating-point tensor contains non-finite values.
    """
    is_compiling = getattr(getattr(torch, "compiler", None), "is_compiling", None)
    if callable(is_compiling) and is_compiling():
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
            self.q_norm: nn.RMSNorm | None = nn.RMSNorm(
                self.head_dim,
                eps=config.rms_norm_eps,
            )
            self.k_norm: nn.RMSNorm | None = nn.RMSNorm(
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

        attn_impl = getattr(self.config, "_attn_implementation", None)
        custom_attn_fn = None
        if attention_mask is None and isinstance(attn_impl, str) and attn_impl not in {
            "",
            "auto",
            "eager",
            "sdpa",
        }:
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
            key_states = _repeat_kv(
                key_states,
                self.num_key_value_groups,
            )
            value_states = _repeat_kv(
                value_states,
                self.num_key_value_groups,
            )

            sdpa_mask = attention_mask
            if sdpa_mask is not None and sdpa_mask.ndim == 2:
                causal_mask = torch.ones(
                    (sequence_length, sequence_length),
                    dtype=torch.bool,
                    device=query_states.device,
                ).tril()
                sdpa_mask = causal_mask[None, None, :, :] & sdpa_mask.bool()[:, None, None, :]
            if segment_ids is not None:
                seg_mask = (
                    segment_ids[:, None, :, None] == segment_ids[:, None, None, :]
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

            attn_output = F.scaled_dot_product_attention(
                query_states,
                key_states,
                value_states,
                attn_mask=sdpa_mask,
                dropout_p=(
                    self.attention_dropout
                    if self.training
                    else 0.0
                ),
                is_causal=sdpa_mask is None,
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
