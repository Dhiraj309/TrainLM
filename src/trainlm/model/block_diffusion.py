"""Cache-Aligned Block Diffusion Language Model (BDLM / BD3-LM) primitives.

Provides:
- ``build_block_diffusion_mask`` & ``apply_block_diffusion_attention``:
  two-stream (``2L``) and single-stream (``L``) block-causal clean prefix +
  active-block bidirectional attention masks backed by PyTorch ``FlexAttention``
  ``mask_mod`` / ``BlockMask`` on CUDA SM >= 80 / ROCm and exact eager boolean +
  additive masks on CPU.
- ``noise_block_diffusion_tokens``: active-block masked noising with per-block
  noise levels ``t_b`` in ``[t_min, t_max]`` (optional stratified sampling) while
  leaving clean prefix tokens strictly untouched.
- ``block_diffusion_denoising_loss``: unshifted masked denoising ELBO (``1 / t``)
  and CE losses computed strictly over masked active-block tokens.
- ``BlockSizeWSDSchedule``: Warmup-Stable-Decay block-size scheduler
  (small -> full/large -> compact deployable block size such as 32).
"""

from __future__ import annotations

import inspect
import math
import os
from dataclasses import dataclass
from typing import Any, Callable, Literal

import torch
import torch.nn.functional as F

MaskBackendRequest = Literal["auto", "flex", "eager"]
MaskBackendResolved = Literal["flex_attention", "eager"]
DenoisingLossType = Literal["elbo", "ce"]
DenoisingNormBy = Literal["auto", "active_tokens", "masked_tokens"]


def _probe_sdpa_enable_gqa() -> bool:
    try:
        return "enable_gqa" in inspect.signature(F.scaled_dot_product_attention).parameters
    except (TypeError, ValueError):
        return False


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
_FLEX_ATTENTION_FN, _FLEX_CREATE_BLOCK_MASK, _FLEX_SUPPORTS_ENABLE_GQA = _probe_flex_attention()
_COMPILED_FLEX_ATTENTION_FN: Any | None = None


def _is_torch_compile_disabled() -> bool:
    if os.environ.get("TORCH_COMPILE_DISABLE") == "1":
        return True
    dynamo = getattr(torch, "_dynamo", None)
    dynamo_config = getattr(dynamo, "config", None)
    return bool(getattr(dynamo_config, "disable", False))


def _is_torch_compiling() -> bool:
    is_compiling = getattr(getattr(torch, "compiler", None), "is_compiling", None)
    return bool(callable(is_compiling) and is_compiling())


def _supports_fused_flex_attention(device: torch.device) -> bool:
    """Return True when CUDA SM >= 8.0 or ROCm supports fused FlexAttention."""
    if _is_torch_compile_disabled():
        return False
    if getattr(device, "type", "cpu") != "cuda":
        return False
    if getattr(getattr(torch, "version", None), "hip", None):
        return True
    if not torch.cuda.is_available():
        return False
    try:
        major, _minor = torch.cuda.get_device_capability(device)
        return int(major) >= 8
    except Exception:
        return False


def _resolve_compiled_flex_attention(flex_fn: Any, *, device: torch.device) -> Any:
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


def _repeat_kv(hidden_states: torch.Tensor, num_repeats: int) -> torch.Tensor:
    if num_repeats == 1:
        return hidden_states
    batch_size, num_kv_heads, seq_len, head_dim = hidden_states.shape
    return (
        hidden_states[:, :, None, :, :]
        .expand(batch_size, num_kv_heads, num_repeats, seq_len, head_dim)
        .reshape(batch_size, num_kv_heads * num_repeats, seq_len, head_dim)
    )


def _validate_positive_int(name: str, value: int, *, allow_zero: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}.")
    minimum = 0 if allow_zero else 1
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value}.")
    return int(value)


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


@dataclass
class BlockDiffusionMask:
    """Block-causal clean prefix + active-block bidirectional attention mask."""

    backend: MaskBackendResolved
    block_mask: Any | None
    bool_mask: torch.Tensor | None
    additive_mask: torch.Tensor | None
    mask_mod: Callable[[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor]
    seq_len: int
    block_size: int
    two_stream: bool
    total_len: int
    doc_ids: torch.Tensor | None = None


@dataclass
class NoisedBlockBatch:
    """Output of :func:`noise_block_diffusion_tokens`."""

    clean_input_ids: torch.Tensor
    noisy_input_ids: torch.Tensor
    mask_positions: torch.Tensor
    active_region: torch.Tensor
    noise_levels: torch.Tensor
    block_size: int
    clean_prefix_len: int
    active_block_idx: int | None


def build_block_diffusion_mask(
    seq_len: int,
    block_size: int,
    *,
    two_stream: bool = True,
    doc_ids: torch.Tensor | None = None,
    batch_size: int | None = None,
    device: torch.device | str | None = None,
    backend: MaskBackendRequest = "auto",
    dtype: torch.dtype = torch.float32,
    flex_block_size: int = 128,
) -> BlockDiffusionMask:
    """Build a cache-aligned BDLM / BD3-LM attention mask.

    Layouts:
    - ``two_stream=True`` (length ``2 * seq_len``): ``[x_clean ; x_noisy]``.
      * Clean queries attend block-causally to clean keys only (``k_blk <= q_blk``).
      * Noisy queries attend to strictly prior clean blocks (``k_blk < q_blk``)
        and bidirectionally within their own noisy block (``k_blk == q_blk``).
      * Clean tokens never attend to noisy tokens; noisy tokens never see their
        own or future clean ground-truth blocks.
    - ``two_stream=False`` (length ``seq_len``): single-stream block-causal mask
      ``(kv_idx // block_size) <= (q_idx // block_size)``.
    """
    seq_len = _validate_positive_int("seq_len", seq_len)
    block_size = _validate_positive_int("block_size", block_size)
    flex_block_size = _validate_positive_int("flex_block_size", flex_block_size)
    if backend not in {"auto", "flex", "eager"}:
        raise ValueError(
            f"Unsupported backend={backend!r}; expected 'auto', 'flex', or 'eager'."
        )

    if doc_ids is not None:
        if doc_ids.ndim != 2 or doc_ids.shape[1] != seq_len:
            raise ValueError(
                f"doc_ids must have shape [B, {seq_len}], got {tuple(doc_ids.shape)}."
            )
        resolved_device = doc_ids.device if device is None else torch.device(device)
        doc_ids_dev: torch.Tensor | None = doc_ids.to(device=resolved_device)
        resolved_batch = int(doc_ids_dev.shape[0])
    else:
        resolved_device = torch.device("cpu") if device is None else torch.device(device)
        doc_ids_dev = None
        resolved_batch = 1 if batch_size is None else _validate_positive_int("batch_size", batch_size)

    total_len = 2 * seq_len if two_stream else seq_len

    if two_stream:

        def mask_mod(
            b: torch.Tensor,
            h: torch.Tensor,
            q_idx: torch.Tensor,
            kv_idx: torch.Tensor,
        ) -> torch.Tensor:
            del h
            q_noisy = q_idx >= seq_len
            k_noisy = kv_idx >= seq_len
            q_pos = torch.where(q_noisy, q_idx - seq_len, q_idx)
            k_pos = torch.where(k_noisy, kv_idx - seq_len, kv_idx)
            q_blk = q_pos // block_size
            k_blk = k_pos // block_size
            clean_to_clean = (~q_noisy) & (~k_noisy) & (k_blk <= q_blk)
            noisy_to_clean = q_noisy & (~k_noisy) & (k_blk < q_blk)
            noisy_to_noisy = q_noisy & k_noisy & (k_blk == q_blk)
            allowed = clean_to_clean | noisy_to_clean | noisy_to_noisy
            if doc_ids_dev is not None:
                allowed = allowed & (doc_ids_dev[b, q_pos] == doc_ids_dev[b, k_pos])
            return allowed

    else:

        def mask_mod(
            b: torch.Tensor,
            h: torch.Tensor,
            q_idx: torch.Tensor,
            kv_idx: torch.Tensor,
        ) -> torch.Tensor:
            del h
            allowed = (kv_idx // block_size) <= (q_idx // block_size)
            if doc_ids_dev is not None:
                allowed = allowed & (doc_ids_dev[b, q_idx] == doc_ids_dev[b, kv_idx])
            return allowed

    use_flex = False
    if backend == "flex":
        if not callable(_FLEX_CREATE_BLOCK_MASK) or not callable(_FLEX_ATTENTION_FN):
            raise RuntimeError(
                "backend='flex' requested, but torch.nn.attention.flex_attention is unavailable."
            )
        use_flex = True
    elif backend == "auto":
        use_flex = (
            callable(_FLEX_CREATE_BLOCK_MASK)
            and callable(_FLEX_ATTENTION_FN)
            and _supports_fused_flex_attention(resolved_device)
        )

    if use_flex:
        assert callable(_FLEX_CREATE_BLOCK_MASK)
        compiling = _is_torch_compiling()
        flex_b = resolved_batch if doc_ids_dev is not None else None
        try:
            try:
                block_mask = _FLEX_CREATE_BLOCK_MASK(
                    mask_mod,
                    B=flex_b,
                    H=None,
                    Q_LEN=total_len,
                    KV_LEN=total_len,
                    device=resolved_device,
                    BLOCK_SIZE=flex_block_size,
                    _compile=not compiling and resolved_device.type == "cuda",
                )
            except TypeError:
                block_mask = _FLEX_CREATE_BLOCK_MASK(
                    mask_mod,
                    B=flex_b,
                    H=None,
                    Q_LEN=total_len,
                    KV_LEN=total_len,
                    device=resolved_device,
                )
            return BlockDiffusionMask(
                backend="flex_attention",
                block_mask=block_mask,
                bool_mask=None,
                additive_mask=None,
                mask_mod=mask_mod,
                seq_len=seq_len,
                block_size=block_size,
                two_stream=two_stream,
                total_len=total_len,
                doc_ids=doc_ids_dev,
            )
        except (RuntimeError, ValueError, TypeError, NotImplementedError):
            if backend == "flex":
                raise

    # Exact eager boolean + additive mask fallback.
    q_idx = torch.arange(total_len, device=resolved_device, dtype=torch.long)
    kv_idx = torch.arange(total_len, device=resolved_device, dtype=torch.long)
    h_zero = torch.zeros((), device=resolved_device, dtype=torch.long)

    if doc_ids_dev is None:
        b_zero = torch.zeros((), device=resolved_device, dtype=torch.long)
        bool_2d = mask_mod(b_zero, h_zero, q_idx[:, None], kv_idx[None, :])
        bool_mask = bool_2d[None, None, :, :]
    else:
        b_idx = torch.arange(resolved_batch, device=resolved_device, dtype=torch.long)
        bool_3d = mask_mod(
            b_idx[:, None, None],
            h_zero,
            q_idx[None, :, None],
            kv_idx[None, None, :],
        )
        bool_mask = bool_3d[:, None, :, :]

    additive_mask = torch.where(
        bool_mask,
        torch.zeros((), device=resolved_device, dtype=dtype),
        torch.full((), float("-inf"), device=resolved_device, dtype=dtype),
    )

    return BlockDiffusionMask(
        backend="eager",
        block_mask=None,
        bool_mask=bool_mask,
        additive_mask=additive_mask,
        mask_mod=mask_mod,
        seq_len=seq_len,
        block_size=block_size,
        two_stream=two_stream,
        total_len=total_len,
        doc_ids=doc_ids_dev,
    )


def apply_block_diffusion_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    mask: BlockDiffusionMask,
    *,
    scale: float | None = None,
    dropout_p: float = 0.0,
    enable_gqa: bool = False,
) -> torch.Tensor:
    """Apply attention using a :class:`BlockDiffusionMask` via FlexAttention or SDPA."""
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError(
            "query, key, and value must have shape [B, H, L, D], got "
            f"{tuple(query.shape)}, {tuple(key.shape)}, {tuple(value.shape)}."
        )
    if query.shape[2] != mask.total_len or key.shape[2] != mask.total_len:
        raise ValueError(
            f"Attention sequence length ({query.shape[2]}, {key.shape[2]}) must match "
            f"mask.total_len={mask.total_len}."
        )
    num_q_heads = query.shape[1]
    num_kv_heads = key.shape[1]
    if num_q_heads % num_kv_heads != 0:
        raise ValueError(
            f"num_q_heads ({num_q_heads}) must be divisible by num_kv_heads ({num_kv_heads})."
        )
    is_gqa = bool(enable_gqa or (num_q_heads != num_kv_heads))
    num_groups = num_q_heads // num_kv_heads

    if (
        mask.backend == "flex_attention"
        and mask.block_mask is not None
        and callable(_FLEX_ATTENTION_FN)
        and dropout_p == 0.0
    ):
        flex_k = key
        flex_v = value
        flex_kwargs: dict[str, Any] = {"block_mask": mask.block_mask}
        if scale is not None:
            flex_kwargs["scale"] = float(scale)
        if _FLEX_SUPPORTS_ENABLE_GQA:
            flex_kwargs["enable_gqa"] = is_gqa
        elif is_gqa:
            flex_k = _repeat_kv(flex_k, num_groups)
            flex_v = _repeat_kv(flex_v, num_groups)
        exec_flex_fn = _resolve_compiled_flex_attention(
            _FLEX_ATTENTION_FN,
            device=query.device,
        )
        return exec_flex_fn(query, flex_k, flex_v, **flex_kwargs)

    attn_mask = mask.bool_mask
    if attn_mask is None:
        eager_mask = build_block_diffusion_mask(
            mask.seq_len,
            mask.block_size,
            two_stream=mask.two_stream,
            doc_ids=mask.doc_ids,
            device=query.device,
            backend="eager",
        )
        attn_mask = eager_mask.bool_mask
    assert attn_mask is not None
    if attn_mask.device != query.device:
        attn_mask = attn_mask.to(device=query.device)

    sdpa_k = key
    sdpa_v = value
    sdpa_kwargs: dict[str, Any] = {
        "attn_mask": attn_mask,
        "dropout_p": float(dropout_p),
        "is_causal": False,
    }
    if scale is not None:
        sdpa_kwargs["scale"] = float(scale)
    if _SDPA_SUPPORTS_ENABLE_GQA:
        sdpa_kwargs["enable_gqa"] = is_gqa
    elif is_gqa:
        sdpa_k = _repeat_kv(sdpa_k, num_groups)
        sdpa_v = _repeat_kv(sdpa_v, num_groups)

    return F.scaled_dot_product_attention(query, sdpa_k, sdpa_v, **sdpa_kwargs)


def noise_block_diffusion_tokens(
    input_ids: torch.Tensor,
    mask_token_id: int,
    block_size: int,
    *,
    clean_prefix_len: int = 0,
    active_block_idx: int | None = None,
    t_min: float = 1e-3,
    t_max: float = 1.0,
    stratified: bool = True,
    generator: torch.Generator | None = None,
) -> NoisedBlockBatch:
    """Noise active block tokens with per-block ``t_b ~ Uniform[t_min, t_max]``.

    Clean prefix tokens (``pos < clean_prefix_len``, or all tokens outside
    ``active_block_idx`` when specified) are never masked and retain their
    original token IDs.
    """
    if input_ids.ndim != 2:
        raise ValueError(f"input_ids must have shape [B, L], got {tuple(input_ids.shape)}.")
    block_size = _validate_positive_int("block_size", block_size)
    clean_prefix_len = _validate_positive_int(
        "clean_prefix_len", clean_prefix_len, allow_zero=True
    )
    if isinstance(mask_token_id, bool) or not isinstance(mask_token_id, int):
        raise ValueError(f"mask_token_id must be an integer, got {mask_token_id!r}.")
    if not (math.isfinite(t_min) and math.isfinite(t_max) and 0.0 < t_min <= t_max <= 1.0):
        raise ValueError(
            f"Require 0 < t_min <= t_max <= 1.0, got t_min={t_min}, t_max={t_max}."
        )

    batch_size, seq_len = input_ids.shape
    device = input_ids.device
    num_blocks = math.ceil(seq_len / block_size) if seq_len > 0 else 0

    if active_block_idx is not None:
        active_block_idx = _validate_positive_int(
            "active_block_idx", active_block_idx, allow_zero=True
        )
        if active_block_idx >= num_blocks:
            raise ValueError(
                f"active_block_idx ({active_block_idx}) out of range for "
                f"num_blocks={num_blocks} (seq_len={seq_len}, block_size={block_size})."
            )

    if seq_len == 0:
        empty_bool = torch.zeros_like(input_ids, dtype=torch.bool)
        empty_t = torch.zeros_like(input_ids, dtype=torch.float32)
        return NoisedBlockBatch(
            clean_input_ids=input_ids,
            noisy_input_ids=input_ids.clone(),
            mask_positions=empty_bool,
            active_region=empty_bool,
            noise_levels=empty_t,
            block_size=block_size,
            clean_prefix_len=clean_prefix_len,
            active_block_idx=active_block_idx,
        )

    if stratified and num_blocks > 1:
        u_blk = torch.rand(
            (batch_size, num_blocks),
            device=device,
            dtype=torch.float32,
            generator=generator,
        )
        strata = torch.arange(num_blocks, device=device, dtype=torch.float32).unsqueeze(0)
        t_sorted = t_min + (t_max - t_min) * ((strata + u_blk) / float(num_blocks))
        # Permute strata across blocks independently per sequence so block index is unbiased.
        perm = torch.rand(
            (batch_size, num_blocks),
            device=device,
            dtype=torch.float32,
            generator=generator,
        ).argsort(dim=-1)
        t_blocks = t_sorted.gather(-1, perm)
    else:
        u_blk = torch.rand(
            (batch_size, num_blocks),
            device=device,
            dtype=torch.float32,
            generator=generator,
        )
        t_blocks = t_min + (t_max - t_min) * u_blk

    pos = torch.arange(seq_len, device=device, dtype=torch.long)
    block_ids = pos // block_size
    token_t = t_blocks[:, block_ids]

    if active_block_idx is not None:
        blk_start = active_block_idx * block_size
        blk_end = min((active_block_idx + 1) * block_size, seq_len)
        active_1d = (pos >= max(clean_prefix_len, blk_start)) & (pos < blk_end)
    else:
        active_1d = pos >= clean_prefix_len

    active_region = active_1d.unsqueeze(0).expand(batch_size, seq_len).clone()

    u_tok = torch.rand(
        (batch_size, seq_len),
        device=device,
        dtype=torch.float32,
        generator=generator,
    )
    mask_positions = active_region & (u_tok < token_t)
    noisy_input_ids = torch.where(
        mask_positions,
        torch.full_like(input_ids, mask_token_id),
        input_ids,
    )
    noise_levels = torch.where(active_region, token_t, torch.zeros_like(token_t))

    return NoisedBlockBatch(
        clean_input_ids=input_ids,
        noisy_input_ids=noisy_input_ids,
        mask_positions=mask_positions,
        active_region=active_region,
        noise_levels=noise_levels,
        block_size=block_size,
        clean_prefix_len=clean_prefix_len,
        active_block_idx=active_block_idx,
    )


def block_diffusion_denoising_loss(
    logits: torch.Tensor,
    target_ids: torch.Tensor,
    mask_positions: torch.Tensor,
    *,
    noise_levels: torch.Tensor | None = None,
    active_region: torch.Tensor | None = None,
    loss_type: DenoisingLossType = "elbo",
    normalize_by: DenoisingNormBy = "auto",
    min_t: float = 1e-3,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Compute unshifted masked denoising ELBO or CE loss strictly on masked active tokens.

    Clean prefix tokens, unmasked tokens, and ``ignore_index`` positions are
    completely excluded before cross-entropy so their gradients are identically zero.
    """
    if logits.ndim != 3:
        raise ValueError(f"logits must have shape [B, L, V], got {tuple(logits.shape)}.")
    batch_size, seq_len, vocab_size = logits.shape
    if target_ids.shape != (batch_size, seq_len):
        raise ValueError(
            f"target_ids shape {tuple(target_ids.shape)} must match {(batch_size, seq_len)}."
        )
    if mask_positions.shape != (batch_size, seq_len):
        raise ValueError(
            f"mask_positions shape {tuple(mask_positions.shape)} must match "
            f"{(batch_size, seq_len)}."
        )
    if active_region is not None and active_region.shape != (batch_size, seq_len):
        raise ValueError(
            f"active_region shape {tuple(active_region.shape)} must match "
            f"{(batch_size, seq_len)}."
        )
    if noise_levels is not None and noise_levels.shape != (batch_size, seq_len):
        raise ValueError(
            f"noise_levels shape {tuple(noise_levels.shape)} must match "
            f"{(batch_size, seq_len)}."
        )
    if loss_type not in {"elbo", "ce"}:
        raise ValueError(f"Unsupported loss_type={loss_type!r}; expected 'elbo' or 'ce'.")
    if normalize_by not in {"auto", "active_tokens", "masked_tokens"}:
        raise ValueError(
            f"Unsupported normalize_by={normalize_by!r}; "
            f"expected 'auto', 'active_tokens', or 'masked_tokens'."
        )
    if isinstance(min_t, bool) or not isinstance(min_t, (int, float)) or not math.isfinite(min_t) or min_t <= 0.0:
        raise ValueError(f"min_t must be finite and > 0, got {min_t!r}.")
    if loss_type == "elbo" and noise_levels is None:
        raise ValueError("loss_type='elbo' requires noise_levels.")

    not_ignored = target_ids.ne(ignore_index)
    if active_region is not None:
        effective_active = active_region.to(dtype=torch.bool) & not_ignored
    else:
        effective_active = not_ignored

    valid_masked = mask_positions.to(dtype=torch.bool) & effective_active
    valid_indices = torch.nonzero(valid_masked.reshape(-1), as_tuple=False).reshape(-1)

    if valid_indices.numel() == 0:
        return (logits.sum() * 0.0).to(dtype=torch.float32)

    selected_logits = logits.reshape(-1, vocab_size).index_select(0, valid_indices).float()
    selected_targets = target_ids.reshape(-1).index_select(0, valid_indices).to(dtype=torch.long)
    per_token_ce = F.cross_entropy(selected_logits, selected_targets, reduction="none")

    if loss_type == "elbo":
        assert noise_levels is not None
        selected_t = (
            noise_levels.reshape(-1)
            .index_select(0, valid_indices)
            .to(dtype=torch.float32)
            .clamp(min=float(min_t))
        )
        weighted_ce = per_token_ce / selected_t
    else:
        weighted_ce = per_token_ce

    resolved_norm = (
        ("active_tokens" if loss_type == "elbo" else "masked_tokens")
        if normalize_by == "auto"
        else normalize_by
    )
    if resolved_norm == "active_tokens":
        denom = effective_active.sum().to(dtype=torch.float32).clamp(min=1.0)
    else:
        denom = valid_masked.sum().to(dtype=torch.float32).clamp(min=1.0)

    return weighted_ce.sum() / denom


@dataclass
class BlockSizeWSDSchedule:
    """Warmup-Stable-Decay block-size schedule (small -> full -> deployable).

    - Warmup (``0 <= step < warmup_steps``): grows monotonically from
      ``min_block_size`` towards ``max_block_size``.
    - Stable (``warmup_steps <= step < warmup_steps + stable_steps``): stays at
      ``max_block_size``.
    - Decay (``step >= warmup_steps + stable_steps``): decays monotonically from
      ``max_block_size`` down to ``deploy_block_size`` (reaching
      ``deploy_block_size`` at ``total_steps - 1`` and beyond).
    """

    total_steps: int
    warmup_steps: int
    stable_steps: int
    min_block_size: int = 4
    max_block_size: int = 1024
    deploy_block_size: int = 32
    power_of_two: bool = True

    def __post_init__(self) -> None:
        self.total_steps = _validate_positive_int("total_steps", self.total_steps)
        self.warmup_steps = _validate_positive_int(
            "warmup_steps", self.warmup_steps, allow_zero=True
        )
        self.stable_steps = _validate_positive_int(
            "stable_steps", self.stable_steps, allow_zero=True
        )
        if self.warmup_steps + self.stable_steps > self.total_steps:
            raise ValueError(
                f"warmup_steps ({self.warmup_steps}) + stable_steps ({self.stable_steps}) "
                f"cannot exceed total_steps ({self.total_steps})."
            )
        self.min_block_size = _validate_positive_int("min_block_size", self.min_block_size)
        self.max_block_size = _validate_positive_int("max_block_size", self.max_block_size)
        self.deploy_block_size = _validate_positive_int(
            "deploy_block_size", self.deploy_block_size
        )
        if self.min_block_size > self.max_block_size:
            raise ValueError(
                f"min_block_size ({self.min_block_size}) cannot exceed "
                f"max_block_size ({self.max_block_size})."
            )
        if self.deploy_block_size > self.max_block_size:
            raise ValueError(
                f"deploy_block_size ({self.deploy_block_size}) cannot exceed "
                f"max_block_size ({self.max_block_size})."
            )
        if self.power_of_two:
            for field_name, val in (
                ("min_block_size", self.min_block_size),
                ("max_block_size", self.max_block_size),
                ("deploy_block_size", self.deploy_block_size),
            ):
                if not _is_power_of_two(val):
                    raise ValueError(
                        f"{field_name} ({val}) must be a power of two when power_of_two=True."
                    )

    @property
    def decay_steps(self) -> int:
        return self.total_steps - self.warmup_steps - self.stable_steps

    def _interpolate(self, start: int, end: int, progress: float) -> int:
        p = max(0.0, min(1.0, float(progress)))
        lo = min(start, end)
        hi = max(start, end)
        if self.power_of_two:
            log2_val = math.log2(start) + p * (math.log2(end) - math.log2(start))
            snapped = 1 << int(round(log2_val))
            return max(lo, min(hi, snapped))
        val = int(round(start + p * (end - start)))
        return max(lo, min(hi, val))

    def block_size_at(self, step: int) -> int:
        """Return the scheduled block size at training step ``step``."""
        if isinstance(step, bool) or not isinstance(step, int) or step < 0:
            raise ValueError(f"step must be a non-negative integer, got {step!r}.")

        if self.warmup_steps > 0 and step < self.warmup_steps:
            if step == 0:
                return self.min_block_size
            progress = step / float(self.warmup_steps)
            return self._interpolate(self.min_block_size, self.max_block_size, progress)

        stable_end = self.warmup_steps + self.stable_steps
        if step < stable_end:
            return self.max_block_size

        decay = self.decay_steps
        if decay == 0:
            return self.max_block_size
        if decay == 1 or step >= self.total_steps - 1:
            return self.deploy_block_size

        progress = (step - stable_end) / float(decay - 1)
        return self._interpolate(self.max_block_size, self.deploy_block_size, progress)

    def __call__(self, step: int) -> int:
        return self.block_size_at(step)


__all__ = [
    "BlockDiffusionMask",
    "BlockSizeWSDSchedule",
    "DenoisingLossType",
    "DenoisingNormBy",
    "MaskBackendRequest",
    "MaskBackendResolved",
    "NoisedBlockBatch",
    "apply_block_diffusion_attention",
    "block_diffusion_denoising_loss",
    "build_block_diffusion_mask",
    "noise_block_diffusion_tokens",
]
