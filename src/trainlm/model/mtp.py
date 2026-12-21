"""Soft Multi-Token Prediction (Soft-MTP) heads and chunked-CE gradient routing.

Implements configurable Multi-Token Prediction heads (DeepSeek-V3 chained style
and Meta parallel style) together with the Soft-MTP straight-through hidden-state
routing trick (``arXiv:2610.38331v2``).

In ``soft_mtp`` mode, the shared output projection ``W_theta`` preserves exact
hard cross-entropy gradients while MTP heads and the shared trunk receive the
exact recovered forward-KL self-distillation gradient ``g_KL = g_hard - g_res``
with stop-grad NTP teacher, without materializing vocabulary-sized ``[B, T, V]``
KL logit matrices. All features are strictly opt-in (``mtp_num_heads=0`` is a
zero-parameter no-op).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from trainlm.tasks.chunked_loss import chunked_linear_aligned_cross_entropy

MTPStyle = Literal["deepseek", "meta"]
MTPMode = Literal["standard", "soft_mtp"]


def _validate_positive_int(name: str, value: int, *, allow_zero: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    minimum = 0 if allow_zero else 1
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}.")
    return int(value)


def _validate_non_negative_float(name: str, value: float, *, strict_positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a finite number, got {value!r}.")
    val = float(value)
    if not math.isfinite(val):
        raise ValueError(f"{name} must be finite, got {value!r}.")
    if strict_positive and val <= 0.0:
        raise ValueError(f"{name} must be > 0, got {value}.")
    if not strict_positive and val < 0.0:
        raise ValueError(f"{name} must be >= 0, got {value}.")
    return val


@dataclass
class MTPConfig:
    """Configuration for Multi-Token Prediction heads and Soft-MTP routing."""

    hidden_size: int
    mtp_num_heads: int = 0
    mtp_loss_weight: float = 0.2
    mtp_style: MTPStyle = "deepseek"
    mtp_mode: MTPMode = "standard"
    rms_norm_eps: float = 1e-6
    intermediate_size: int | None = None
    num_attention_heads: int | None = None
    use_attention: bool = False

    def __post_init__(self) -> None:
        self.hidden_size = _validate_positive_int("hidden_size", self.hidden_size)
        self.mtp_num_heads = _validate_positive_int(
            "mtp_num_heads", self.mtp_num_heads, allow_zero=True
        )
        self.mtp_loss_weight = _validate_non_negative_float(
            "mtp_loss_weight", self.mtp_loss_weight
        )
        if self.mtp_style not in {"deepseek", "meta"}:
            raise ValueError(
                f"Unsupported mtp_style={self.mtp_style!r}; expected 'deepseek' or 'meta'."
            )
        if self.mtp_mode not in {"standard", "soft_mtp"}:
            raise ValueError(
                f"Unsupported mtp_mode={self.mtp_mode!r}; expected 'standard' or 'soft_mtp'."
            )
        self.rms_norm_eps = _validate_non_negative_float(
            "rms_norm_eps", self.rms_norm_eps, strict_positive=True
        )
        if self.intermediate_size is not None:
            self.intermediate_size = _validate_positive_int(
                "intermediate_size", self.intermediate_size
            )
        if self.use_attention:
            if self.num_attention_heads is None:
                raise ValueError(
                    "num_attention_heads must be specified when use_attention=True."
                )
            self.num_attention_heads = _validate_positive_int(
                "num_attention_heads", self.num_attention_heads
            )
            if self.hidden_size % self.num_attention_heads != 0:
                raise ValueError(
                    f"hidden_size ({self.hidden_size}) must be divisible by "
                    f"num_attention_heads ({self.num_attention_heads})."
                )
        elif self.num_attention_heads is not None:
            self.num_attention_heads = _validate_positive_int(
                "num_attention_heads", self.num_attention_heads
            )


@dataclass
class MTPLossOutput:
    """Structured output returned by :meth:`MultiTokenPredictionHead.compute_loss`."""

    total_loss: torch.Tensor
    ntp_loss: torch.Tensor
    mtp_loss: torch.Tensor | None
    per_head_losses: tuple[torch.Tensor, ...]
    mtp_hiddens: list[torch.Tensor]


class _MTPCausalAttentionBlock(nn.Module):
    """Optional lightweight pre-norm causal self-attention block for MTP heads."""

    def __init__(self, hidden_size: int, num_heads: int, rms_norm_eps: float) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.norm = nn.RMSNorm(hidden_size, eps=rms_norm_eps)
        self.qkv_proj = nn.Linear(hidden_size, 3 * hidden_size, bias=False)
        self.o_proj = nn.Linear(hidden_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, seq_len, _ = x.shape
        if seq_len == 0:
            return x
        h = self.norm(x)
        q, k, v = self.qkv_proj(h).chunk(3, dim=-1)
        q = q.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        k = k.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = v.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        attn = attn.transpose(1, 2).reshape(batch_size, seq_len, self.hidden_size)
        return x + self.o_proj(attn)


class _MTPSwiGLUBlock(nn.Module):
    """Pre-norm SwiGLU residual MLP block used inside MTP prediction heads."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        rms_norm_eps: float,
    ) -> None:
        super().__init__()
        self.norm = nn.RMSNorm(hidden_size, eps=rms_norm_eps)
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        return x + self.down_proj(F.silu(self.gate_proj(h)) * self.up_proj(h))


class _MetaMTPModule(nn.Module):
    """Independent parallel MTP head (Gloeckle et al., 2024)."""

    def __init__(self, config: MTPConfig) -> None:
        super().__init__()
        inter_size = config.intermediate_size or (2 * config.hidden_size)
        self.attn = (
            _MTPCausalAttentionBlock(
                config.hidden_size,
                int(config.num_attention_heads or 1),
                config.rms_norm_eps,
            )
            if config.use_attention
            else None
        )
        self.mlp = _MTPSwiGLUBlock(
            config.hidden_size,
            inter_size,
            config.rms_norm_eps,
        )
        self.final_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        h = hidden_states
        if self.attn is not None:
            h = self.attn(h)
        h = self.mlp(h)
        return self.final_norm(h)


class _DeepSeekMTPModule(nn.Module):
    """Sequential chained MTP module (DeepSeek-V3 style)."""

    def __init__(self, config: MTPConfig) -> None:
        super().__init__()
        inter_size = config.intermediate_size or (2 * config.hidden_size)
        self.prev_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.embed_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.concat_proj = nn.Linear(2 * config.hidden_size, config.hidden_size, bias=False)
        self.attn = (
            _MTPCausalAttentionBlock(
                config.hidden_size,
                int(config.num_attention_heads or 1),
                config.rms_norm_eps,
            )
            if config.use_attention
            else None
        )
        self.mlp = _MTPSwiGLUBlock(
            config.hidden_size,
            inter_size,
            config.rms_norm_eps,
        )
        self.final_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

    def forward(
        self,
        prev_hidden: torch.Tensor,
        next_token_embeds: torch.Tensor,
    ) -> torch.Tensor:
        fused = torch.cat(
            (self.prev_norm(prev_hidden), self.embed_norm(next_token_embeds)),
            dim=-1,
        )
        h = self.concat_proj(fused)
        if self.attn is not None:
            h = self.attn(h)
        h = self.mlp(h)
        return self.final_norm(h)


def apply_soft_mtp_gradient_routing(
    ntp_hidden: torch.Tensor,
    mtp_hiddens: Sequence[torch.Tensor],
    ntp_targets: torch.Tensor,
    mtp_targets: Sequence[torch.Tensor],
    *,
    mtp_loss_weight: float,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Apply out-of-place Soft-MTP straight-through gradient routing to ``ntp_hidden``.

    For each MTP head ``k in 1..K`` predicting ``labels[:, k+1:]`` (aligned to
    ``ntp_hidden[:, k:, :]``), adds the zero-valued straight-through term:

    ``st_k = (h_k.detach() - h_k) * active_k * s_k``

    where ``s_k = (mtp_loss_weight / K) * (N_ntp / N_k)`` matches the per-token
    normalization denominators of NTP CE and MTP-``k`` CE.

    Properties:
    - Forward value is strictly invariant: ``augmented_ntp_hidden == ntp_hidden``.
    - Each MTP head ``h_k`` receives exact forward-KL gradient ``(w_k / N_k) * g_KL``
      (cancelling noisy ``g_res``) when combined with hard CE losses on
      ``augmented_ntp_hidden`` and ``h_k``.
    - Untied shared LM head ``W_theta`` retains exact hard CE gradients.
    - Compatible with chunked/fused linear CE without materializing ``[B, T, V]``
      KL logit matrices.
    """
    if ntp_hidden.ndim != 3:
        raise ValueError(
            f"ntp_hidden must have shape [B, T-1, H], got {tuple(ntp_hidden.shape)}."
        )
    if ntp_targets.ndim != 2 or ntp_targets.shape != ntp_hidden.shape[:2]:
        raise ValueError(
            f"ntp_targets must have shape {tuple(ntp_hidden.shape[:2])}, "
            f"got {tuple(ntp_targets.shape)}."
        )
    if len(mtp_hiddens) != len(mtp_targets):
        raise ValueError(
            f"mtp_hiddens length ({len(mtp_hiddens)}) must match "
            f"mtp_targets length ({len(mtp_targets)})."
        )
    weight = _validate_non_negative_float("mtp_loss_weight", mtp_loss_weight)

    num_heads = len(mtp_hiddens)
    if num_heads == 0 or weight == 0.0:
        return ntp_hidden

    ntp_len = ntp_hidden.shape[1]
    ntp_valid = ntp_targets.ne(ignore_index)
    n_ntp = ntp_valid.sum().to(dtype=torch.float32)
    w_k = weight / float(num_heads)

    ntp_delta = torch.zeros_like(ntp_hidden)
    has_delta = False

    for k, (h_k, y_k) in enumerate(zip(mtp_hiddens, mtp_targets), start=1):
        if h_k.ndim != 3 or h_k.shape[0] != ntp_hidden.shape[0] or h_k.shape[2] != ntp_hidden.shape[2]:
            raise ValueError(
                f"mtp_hiddens[{k - 1}] must have shape [B, L_k, H] matching ntp_hidden, "
                f"got {tuple(h_k.shape)}."
            )
        if y_k.ndim != 2 or y_k.shape != h_k.shape[:2]:
            raise ValueError(
                f"mtp_targets[{k - 1}] must have shape {tuple(h_k.shape[:2])}, "
                f"got {tuple(y_k.shape)}."
            )
        expected_len = max(ntp_len - k, 0)
        if h_k.shape[1] != expected_len:
            raise ValueError(
                f"mtp_hiddens[{k - 1}] sequence length must be {expected_len} "
                f"(ntp_len - {k}), got {h_k.shape[1]}."
            )
        if expected_len == 0:
            continue

        ntp_valid_k = ntp_valid[:, k:]
        active_k = y_k.ne(ignore_index) & ntp_valid_k
        n_k = active_k.sum().to(dtype=torch.float32)

        scale_k = torch.where(
            (n_ntp > 0.0) & (n_k > 0.0),
            (w_k * n_ntp) / n_k.clamp(min=1.0),
            n_ntp.new_zeros(()),
        ).to(dtype=h_k.dtype)

        st_k = (h_k.detach() - h_k) * active_k.unsqueeze(-1).to(dtype=h_k.dtype) * scale_k
        ntp_delta = ntp_delta + F.pad(st_k, (0, 0, k, 0))
        has_delta = True

    if not has_delta:
        return ntp_hidden
    return ntp_hidden + ntp_delta


def _dense_aligned_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute reference dense aligned cross-entropy matching ``chunked_linear_aligned_cross_entropy``."""
    flat_h = hidden.reshape(-1, hidden.shape[-1])
    flat_y = labels.reshape(-1).to(dtype=torch.long)
    if flat_h.shape[0] == 0:
        return (flat_h.sum() * 0.0).to(dtype=torch.float32)

    if flat_h.device.type in {"xla", "tpu", "cuda"}:
        compute_dtype = (
            flat_h.dtype
            if flat_h.dtype in {torch.bfloat16, torch.float16}
            else weight.dtype
        )
        h_c = flat_h if flat_h.dtype == compute_dtype else flat_h.to(dtype=compute_dtype)
        w_c = weight if weight.dtype == compute_dtype else weight.to(dtype=compute_dtype)
        b_c = None if bias is None else (bias if bias.dtype == compute_dtype else bias.to(dtype=compute_dtype))
        logits = F.linear(h_c, w_c, b_c)
    else:
        logits = F.linear(
            flat_h.float(),
            weight.float(),
            None if bias is None else bias.float(),
        )

    loss_sum = F.cross_entropy(logits, flat_y, ignore_index=ignore_index, reduction="sum")
    denom = flat_y.ne(ignore_index).sum().clamp(min=1)
    return (loss_sum / denom).to(dtype=torch.float32)


def _aligned_cross_entropy(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    ignore_index: int = -100,
    use_chunked_ce: bool = True,
    chunk_size: int = 2048,
) -> torch.Tensor:
    """Compute aligned CE via TrainLM chunked CE or dense reference CE."""
    flat_h = hidden.reshape(-1, hidden.shape[-1])
    flat_y = labels.reshape(-1).to(dtype=torch.long)
    if flat_h.shape[0] == 0:
        return (flat_h.sum() * 0.0).to(dtype=torch.float32)
    if use_chunked_ce:
        loss, _ = chunked_linear_aligned_cross_entropy(
            flat_h,
            weight,
            flat_y,
            bias=bias,
            chunk_size=chunk_size,
            ignore_index=ignore_index,
            z_loss=0.0,
            require_non_empty=False,
        )
        return loss
    return _dense_aligned_cross_entropy(
        flat_h,
        weight,
        flat_y,
        bias=bias,
        ignore_index=ignore_index,
    )


class MultiTokenPredictionHead(nn.Module):
    """Configurable Multi-Token Prediction head supporting Standard and Soft-MTP modes.

    When ``config.mtp_num_heads == 0``, allocates zero parameters, ``forward``
    returns ``[]``, and ``compute_loss`` delegates directly to NTP CE with
    ``mtp_loss=None``.
    """

    def __init__(self, config: MTPConfig) -> None:
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.mtp_num_heads = config.mtp_num_heads
        self.mtp_loss_weight = config.mtp_loss_weight
        self.mtp_style: MTPStyle = config.mtp_style
        self.mtp_mode: MTPMode = config.mtp_mode

        if self.mtp_num_heads == 0:
            self.heads = nn.ModuleList()
        elif self.mtp_style == "deepseek":
            self.heads = nn.ModuleList(
                [_DeepSeekMTPModule(config) for _ in range(self.mtp_num_heads)]
            )
        else:
            self.heads = nn.ModuleList(
                [_MetaMTPModule(config) for _ in range(self.mtp_num_heads)]
            )

    def forward(
        self,
        trunk_hidden: torch.Tensor,
        *,
        token_embeds: torch.Tensor | None = None,
        input_ids: torch.Tensor | None = None,
        embed_tokens: nn.Module | None = None,
    ) -> list[torch.Tensor]:
        """Produce hidden states ``[h_1, ..., h_K]`` for MTP heads ``1..K``.

        ``h_k`` has shape ``[B, max(T - 1 - k, 0), H]`` and predicts ``labels[:, k+1:]``.
        """
        if trunk_hidden.ndim != 3:
            raise ValueError(
                f"trunk_hidden must have shape [B, T, H], got {tuple(trunk_hidden.shape)}."
            )
        if trunk_hidden.shape[-1] != self.hidden_size:
            raise ValueError(
                f"Expected hidden_size={self.hidden_size}, got {trunk_hidden.shape[-1]}."
            )
        if self.mtp_num_heads == 0:
            return []

        seq_len = trunk_hidden.shape[1]
        resolved_embeds = token_embeds
        if self.mtp_style == "deepseek":
            if resolved_embeds is None and input_ids is not None and embed_tokens is not None:
                resolved_embeds = embed_tokens(input_ids)
            if resolved_embeds is None:
                raise ValueError(
                    "mtp_style='deepseek' requires token_embeds (or both input_ids and embed_tokens)."
                )
            if resolved_embeds.shape != trunk_hidden.shape:
                raise ValueError(
                    f"token_embeds shape {tuple(resolved_embeds.shape)} must match "
                    f"trunk_hidden shape {tuple(trunk_hidden.shape)}."
                )

        outputs: list[torch.Tensor] = []
        prev_h: torch.Tensor | None = None

        for k, head in enumerate(self.heads, start=1):
            out_len = max(seq_len - 1 - k, 0)
            if out_len == 0:
                empty_h = trunk_hidden[:, :0, :]
                outputs.append(empty_h)
                prev_h = empty_h
                continue

            if self.mtp_style == "deepseek":
                assert resolved_embeds is not None
                if k == 1:
                    prev_slice = trunk_hidden[:, :out_len, :]
                else:
                    assert prev_h is not None
                    prev_slice = prev_h[:, :out_len, :]
                embed_slice = resolved_embeds[:, k : k + out_len, :]
                h_k = head(prev_slice, embed_slice)
                prev_h = h_k
            else:
                h_k = head(trunk_hidden[:, :out_len, :])

            outputs.append(h_k)

        return outputs

    def _build_aligned_targets(
        self,
        labels: torch.Tensor,
        *,
        loss_mask: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
        ignore_index: int = -100,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        if labels.ndim != 2:
            raise ValueError(f"labels must have shape [B, T], got {tuple(labels.shape)}.")
        batch_size, seq_len = labels.shape
        if seq_len < 2:
            raise ValueError(
                f"MultiTokenPredictionHead requires sequence length >= 2, got {seq_len}."
            )

        ntp_targets = labels[:, 1:].clone()

        mask_full: torch.Tensor | None = None
        mask_shifted: torch.Tensor | None = None
        if loss_mask is not None:
            if loss_mask.shape == labels.shape:
                mask_full = loss_mask.to(dtype=torch.bool)
                ntp_mask = mask_full[:, 1:]
            elif loss_mask.shape == (batch_size, seq_len - 1):
                mask_shifted = loss_mask.to(dtype=torch.bool)
                ntp_mask = mask_shifted
            else:
                raise ValueError(
                    f"loss_mask must have shape {tuple(labels.shape)} or "
                    f"{(batch_size, seq_len - 1)}, got {tuple(loss_mask.shape)}."
                )
            ntp_targets = torch.where(
                ntp_mask,
                ntp_targets,
                torch.full_like(ntp_targets, ignore_index),
            )

        if doc_ids is not None:
            if doc_ids.shape != labels.shape:
                raise ValueError(
                    f"doc_ids must have shape {tuple(labels.shape)}, got {tuple(doc_ids.shape)}."
                )
            same_doc_ntp = doc_ids[:, 1:] == doc_ids[:, :-1]
            ntp_targets = torch.where(
                same_doc_ntp,
                ntp_targets,
                torch.full_like(ntp_targets, ignore_index),
            )

        mtp_targets: list[torch.Tensor] = []
        for k in range(1, self.mtp_num_heads + 1):
            out_len = max(seq_len - 1 - k, 0)
            if out_len == 0:
                mtp_targets.append(labels[:, :0].clone())
                continue
            y_k = labels[:, k + 1 :].clone()
            if mask_full is not None:
                y_k = torch.where(
                    mask_full[:, k + 1 :],
                    y_k,
                    torch.full_like(y_k, ignore_index),
                )
            elif mask_shifted is not None:
                y_k = torch.where(
                    mask_shifted[:, k:],
                    y_k,
                    torch.full_like(y_k, ignore_index),
                )
            if doc_ids is not None:
                same_doc_k = doc_ids[:, k + 1 :] == doc_ids[:, : -(k + 1)]
                y_k = torch.where(
                    same_doc_k,
                    y_k,
                    torch.full_like(y_k, ignore_index),
                )
            if self.mtp_mode == "soft_mtp":
                # In Soft-MTP, MTP target positions must be a subset of valid NTP
                # targets so g_res from NTP CE cancels identically at every active position.
                ntp_valid_k = ntp_targets[:, k:].ne(ignore_index)
                y_k = torch.where(
                    ntp_valid_k,
                    y_k,
                    torch.full_like(y_k, ignore_index),
                )
            mtp_targets.append(y_k)

        return ntp_targets, mtp_targets

    def compute_loss(
        self,
        trunk_hidden: torch.Tensor,
        lm_head_weight: torch.Tensor,
        labels: torch.Tensor,
        *,
        lm_head_bias: torch.Tensor | None = None,
        token_embeds: torch.Tensor | None = None,
        input_ids: torch.Tensor | None = None,
        embed_tokens: nn.Module | None = None,
        loss_mask: torch.Tensor | None = None,
        doc_ids: torch.Tensor | None = None,
        ignore_index: int = -100,
        use_chunked_ce: bool = True,
        chunk_size: int = 2048,
    ) -> MTPLossOutput:
        """Compute NTP + optional Standard/Soft-MTP loss using chunked or dense CE."""
        if trunk_hidden.ndim != 3:
            raise ValueError(
                f"trunk_hidden must have shape [B, T, H], got {tuple(trunk_hidden.shape)}."
            )
        if labels.shape != trunk_hidden.shape[:2]:
            raise ValueError(
                f"labels shape {tuple(labels.shape)} must match "
                f"trunk_hidden batch/seq shape {tuple(trunk_hidden.shape[:2])}."
            )
        if lm_head_weight.ndim != 2 or lm_head_weight.shape[1] != trunk_hidden.shape[-1]:
            raise ValueError(
                f"lm_head_weight must have shape [V, {trunk_hidden.shape[-1]}], "
                f"got {tuple(lm_head_weight.shape)}."
            )

        ntp_targets, mtp_targets = self._build_aligned_targets(
            labels,
            loss_mask=loss_mask,
            doc_ids=doc_ids,
            ignore_index=ignore_index,
        )
        ntp_hidden = trunk_hidden[:, :-1, :]

        # Opt-in no-op fast path: bit-identical to standalone NTP CE.
        if self.mtp_num_heads == 0:
            ntp_loss = _aligned_cross_entropy(
                ntp_hidden,
                lm_head_weight,
                ntp_targets,
                bias=lm_head_bias,
                ignore_index=ignore_index,
                use_chunked_ce=use_chunked_ce,
                chunk_size=chunk_size,
            )
            return MTPLossOutput(
                total_loss=ntp_loss,
                ntp_loss=ntp_loss,
                mtp_loss=None,
                per_head_losses=(),
                mtp_hiddens=[],
            )

        mtp_hiddens = self.forward(
            trunk_hidden,
            token_embeds=token_embeds,
            input_ids=input_ids,
            embed_tokens=embed_tokens,
        )

        if self.mtp_mode == "soft_mtp":
            ntp_hidden_for_loss = apply_soft_mtp_gradient_routing(
                ntp_hidden,
                mtp_hiddens,
                ntp_targets,
                mtp_targets,
                mtp_loss_weight=self.mtp_loss_weight,
                ignore_index=ignore_index,
            )
        else:
            ntp_hidden_for_loss = ntp_hidden

        ntp_loss = _aligned_cross_entropy(
            ntp_hidden_for_loss,
            lm_head_weight,
            ntp_targets,
            bias=lm_head_bias,
            ignore_index=ignore_index,
            use_chunked_ce=use_chunked_ce,
            chunk_size=chunk_size,
        )

        per_head_losses: list[torch.Tensor] = []
        w_k = self.mtp_loss_weight / float(self.mtp_num_heads)
        weighted_mtp_sum = ntp_loss.new_zeros(())
        unweighted_mtp_sum = ntp_loss.new_zeros(())

        for h_k, y_k in zip(mtp_hiddens, mtp_targets):
            if h_k.shape[1] == 0:
                head_loss = (h_k.sum() * 0.0).to(dtype=torch.float32)
            else:
                head_loss = _aligned_cross_entropy(
                    h_k,
                    lm_head_weight,
                    y_k,
                    bias=lm_head_bias,
                    ignore_index=ignore_index,
                    use_chunked_ce=use_chunked_ce,
                    chunk_size=chunk_size,
                )
            per_head_losses.append(head_loss)
            unweighted_mtp_sum = unweighted_mtp_sum + head_loss
            weighted_mtp_sum = weighted_mtp_sum + w_k * head_loss

        mtp_loss_mean = unweighted_mtp_sum / float(self.mtp_num_heads)
        total_loss = ntp_loss + weighted_mtp_sum

        return MTPLossOutput(
            total_loss=total_loss,
            ntp_loss=ntp_loss,
            mtp_loss=mtp_loss_mean,
            per_head_losses=tuple(per_head_losses),
            mtp_hiddens=mtp_hiddens,
        )


__all__ = [
    "MTPConfig",
    "MTPLossOutput",
    "MTPMode",
    "MTPStyle",
    "MultiTokenPredictionHead",
    "apply_soft_mtp_gradient_routing",
]
