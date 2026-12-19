"""Reference memory-bounded linear causal cross-entropy."""

from __future__ import annotations

import inspect
import math
import os
import warnings
from typing import Any, Literal

import torch
import torch.nn.functional as F
import torch.utils.checkpoint as checkpoint_utils

try:  # FSDP2 sharded parameters are DTensors.
    from torch.distributed.tensor import DTensor
except ImportError:  # pragma: no cover - torch build without DTensor
    DTensor = None  # type: ignore[assignment,misc]

RematerializationPolicy = Literal["disabled", "per_chunk"]

_LIGER_FLCE_ENABLED: bool = False
_LIGER_FLCE_RESOLVED: bool = False
_LIGER_FLCE_CLS: Any | None = None


def set_liger_flce_enabled(enabled: bool) -> None:
    global _LIGER_FLCE_ENABLED
    _LIGER_FLCE_ENABLED = bool(enabled)


def is_liger_flce_enabled() -> bool:
    return _LIGER_FLCE_ENABLED


def _resolve_liger_flce_class() -> Any | None:
    global _LIGER_FLCE_RESOLVED, _LIGER_FLCE_CLS
    if _LIGER_FLCE_RESOLVED:
        return _LIGER_FLCE_CLS
    flce_cls = None
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*cutedsl.*")
        warnings.filterwarnings("ignore", message=".*_ascend.*")
        warnings.filterwarnings("ignore", category=ImportWarning)
        try:
            from liger_kernel.transformers import (  # type: ignore[import-not-found]
                LigerFusedLinearCrossEntropyLoss,
            )

            flce_cls = LigerFusedLinearCrossEntropyLoss
        except Exception:
            try:
                from liger_kernel.transformers.fused_linear_cross_entropy import (  # type: ignore[import-not-found]
                    LigerFusedLinearCrossEntropyLoss,
                )

                flce_cls = LigerFusedLinearCrossEntropyLoss
            except Exception:
                flce_cls = None
    _LIGER_FLCE_CLS = flce_cls
    _LIGER_FLCE_RESOLVED = True
    return _LIGER_FLCE_CLS


def _build_liger_flce_loss(
    *,
    ignore_index: int,
    z_loss: float,
    logit_soft_cap: float | None,
) -> Any | None:
    flce_cls = _resolve_liger_flce_class()
    if flce_cls is None:
        return None
    try:
        params = inspect.signature(flce_cls.__init__).parameters
    except (TypeError, ValueError):
        return None

    kwargs: dict[str, Any] = {}
    if "ignore_index" in params:
        kwargs["ignore_index"] = int(ignore_index)
    elif int(ignore_index) != -100:
        return None

    if "reduction" in params:
        kwargs["reduction"] = "mean"

    if z_loss > 0.0:
        if "lse_square_scale" not in params:
            return None
        kwargs["lse_square_scale"] = float(z_loss)
    elif "lse_square_scale" in params:
        kwargs["lse_square_scale"] = 0.0

    if logit_soft_cap is not None:
        if "softcap" not in params:
            return None
        kwargs["softcap"] = float(logit_soft_cap)

    try:
        return flce_cls(**kwargs)
    except Exception:
        return None


_compiler_disable = getattr(getattr(torch, "compiler", None), "disable", None)
if not callable(_compiler_disable):
    def _compiler_disable(fn):  # type: ignore[misc]
        return fn


@_compiler_disable
def _call_liger_flce(
    liger_flce: Any,
    weight_compute: torch.Tensor,
    hidden_compute: torch.Tensor,
    shifted_labels: torch.Tensor,
) -> Any:
    with torch.autocast(device_type=hidden_compute.device.type, enabled=False):
        return liger_flce(weight_compute, hidden_compute, shifted_labels)


def _chunk_terms(
    hidden: torch.Tensor,
    weight: torch.Tensor,
    labels: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    ignore_index: int,
    include_z_loss: bool,
    logit_soft_cap: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    # Keep TPU and CUDA projections in bf16/fp16 when active. Casting the tied
    # vocabulary matrix to fp32 duplicates ~128-544 MiB and leaves Tensor Cores / MXU.
    if hidden.device.type in {"xla", "tpu", "cuda"}:
        compute_dtype = (
            hidden.dtype
            if hidden.dtype in {torch.bfloat16, torch.float16}
            else weight.dtype
        )
        if hidden.dtype != compute_dtype:
            hidden = hidden.to(dtype=compute_dtype)
        if weight.dtype != compute_dtype:
            weight = weight.to(dtype=compute_dtype)
        if bias is not None and bias.dtype != compute_dtype:
            bias = bias.to(dtype=compute_dtype)
        logits = F.linear(hidden, weight, bias)
    else:
        logits = F.linear(
            hidden.float(), weight.float(), None if bias is None else bias.float()
        )
    if logit_soft_cap is not None:
        cap = float(logit_soft_cap)
        logits = cap * torch.tanh(logits / cap)
    loss_sum = F.cross_entropy(
        logits, labels, ignore_index=ignore_index, reduction="sum"
    )
    z_sum = logits.new_zeros(())
    if include_z_loss:
        active = labels.ne(ignore_index)
        z_sum = torch.where(
            active, torch.logsumexp(logits, dim=-1).square(), 0.0
        ).sum()
    return loss_sum, z_sum


def chunked_linear_aligned_cross_entropy(
    shifted_hidden: torch.Tensor,
    output_weight: torch.Tensor,
    shifted_labels: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    chunk_size: int = 2048,
    ignore_index: int = -100,
    z_loss: float = 0.0,
    z_loss_weight: float | None = None,
    logit_soft_cap: float | None = None,
    rematerialization: RematerializationPolicy = "disabled",
    require_non_empty: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute chunked cross-entropy over already-aligned ``[N, H]`` / ``[N]`` tensors."""
    if shifted_hidden.ndim != 2:
        raise ValueError("shifted_hidden must have shape [num_tokens, hidden].")
    if shifted_labels.ndim != 1 or shifted_labels.shape[0] != shifted_hidden.shape[0]:
        raise ValueError("shifted_labels must be rank-1 matching shifted_hidden tokens.")
    if output_weight.ndim != 2 or output_weight.shape[1] != shifted_hidden.shape[-1]:
        raise ValueError("output_weight must have shape [vocabulary, hidden].")
    if bias is not None and (bias.ndim != 1 or bias.shape[0] != output_weight.shape[0]):
        raise ValueError("bias must have shape [vocabulary].")
    if isinstance(chunk_size, bool) or not isinstance(chunk_size, int) or chunk_size < 1:
        raise ValueError("chunk_size must be a positive integer.")
    if z_loss_weight is not None:
        if (
            isinstance(z_loss_weight, bool)
            or not isinstance(z_loss_weight, (int, float))
            or not math.isfinite(z_loss_weight)
            or z_loss_weight < 0
        ):
            raise ValueError("z_loss_weight must be finite and non-negative.")
        if z_loss != 0.0 and float(z_loss) != float(z_loss_weight):
            raise ValueError("Specify z_loss or z_loss_weight, not conflicting values.")
        z_loss = float(z_loss_weight)
    if isinstance(z_loss, bool) or not isinstance(z_loss, (int, float)) or not math.isfinite(z_loss) or z_loss < 0:
        raise ValueError("z_loss must be finite and non-negative.")
    if logit_soft_cap is not None and (
        isinstance(logit_soft_cap, bool)
        or not isinstance(logit_soft_cap, (int, float))
        or not math.isfinite(logit_soft_cap)
        or logit_soft_cap <= 0
    ):
        raise ValueError("logit_soft_cap must be finite and positive when configured.")
    if rematerialization not in {"disabled", "per_chunk"}:
        raise ValueError(
            "rematerialization must be 'disabled' or 'per_chunk'."
        )

    # FSDP2: the head weight is read directly (not via lm_head(...)), so no
    # pre-forward hook all-gathers it. Materialize once per call, outside the
    # chunk loop; full_tensor() is differentiable and reduce-scatters grads
    # back to the sharded parameter.
    if DTensor is not None:
        if isinstance(output_weight, DTensor):
            output_weight = output_weight.full_tensor()
        if bias is not None and isinstance(bias, DTensor):
            bias = bias.full_tensor()

    supervised = shifted_labels.ne(ignore_index)
    denominator: torch.Tensor = supervised.sum()
    is_compiling = getattr(getattr(torch, "compiler", None), "is_compiling", None)
    compiling_now = bool(callable(is_compiling) and is_compiling())
    if (
        require_non_empty
        and shifted_hidden.device.type == "cpu"
        and not compiling_now
    ):
        if not bool(denominator.item()):
            raise ValueError("Causal loss contains no supervised target tokens.")

    if shifted_hidden.device.type == "tpu" and logit_soft_cap is None:
        pallas_ce_allowed = (not compiling_now) or (
            os.environ.get("TRAINLM_ENABLE_PALLAS_CE", "") == "1"
        )
        if pallas_ce_allowed:
            from trainlm.kernels.pallas import cross_entropy as ce_mod
            from trainlm.kernels.pallas import (
                is_pallas_ce_available,
                pallas_chunked_linear_cross_entropy,
            )

            if is_pallas_ce_available():
                if compiling_now:
                    return pallas_chunked_linear_cross_entropy(
                        shifted_hidden,
                        output_weight,
                        shifted_labels,
                        bias=bias,
                        chunk_size=chunk_size,
                        ignore_index=ignore_index,
                        z_loss=float(z_loss),
                    )
                try:
                    return pallas_chunked_linear_cross_entropy(
                        shifted_hidden,
                        output_weight,
                        shifted_labels,
                        bias=bias,
                        chunk_size=chunk_size,
                        ignore_index=ignore_index,
                        z_loss=float(z_loss),
                    )
                except (RuntimeError, ValueError, TypeError, NotImplementedError):
                    ce_mod._PALLAS_CE_DISABLED = True

    if (
        (is_liger_flce_enabled() or os.environ.get("TRAINLM_ENABLE_LIGER_FLCE", "") == "1")
        and shifted_hidden.device.type == "cuda"
        and bias is None
        and os.environ.get("TRAINLM_DISABLE_LIGER_FLCE", "") != "1"
    ):
        liger_flce = _build_liger_flce_loss(
            ignore_index=ignore_index,
            z_loss=float(z_loss),
            logit_soft_cap=logit_soft_cap,
        )
        if liger_flce is not None:
            compute_dtype = (
                shifted_hidden.dtype
                if shifted_hidden.dtype in {torch.bfloat16, torch.float16}
                else output_weight.dtype
            )
            hidden_compute = (
                shifted_hidden
                if shifted_hidden.dtype == compute_dtype
                else shifted_hidden.to(dtype=compute_dtype)
            )
            weight_compute = (
                output_weight
                if output_weight.dtype == compute_dtype
                else output_weight.to(dtype=compute_dtype)
            )
            flce_out = _call_liger_flce(
                liger_flce, weight_compute, hidden_compute, shifted_labels
            )
            if isinstance(flce_out, tuple):
                return flce_out[0], (flce_out[1] if len(flce_out) > 1 else None)
            return flce_out, None

    if (
        shifted_hidden.device.type in {"tpu", "xla"}
        and shifted_hidden.shape[0] > chunk_size
        and shifted_hidden.shape[0] % chunk_size != 0
    ):
        pad_rows = (-shifted_hidden.shape[0]) % chunk_size
        shifted_hidden = F.pad(shifted_hidden, (0, 0, 0, pad_rows))
        shifted_labels = F.pad(shifted_labels, (0, pad_rows), value=ignore_index)

    loss_sum = shifted_hidden.new_zeros((), dtype=torch.float32)
    z_sum = shifted_hidden.new_zeros((), dtype=torch.float32)
    weight_compute = output_weight
    bias_compute = bias
    for start in range(0, shifted_hidden.shape[0], chunk_size):
        stop = min(start + chunk_size, shifted_hidden.shape[0])
        chunk_labels = shifted_labels[start:stop]
        chunk_hidden = shifted_hidden[start:stop]
        if rematerialization == "per_chunk":
            if bias_compute is None:
                chunk_loss, chunk_z = checkpoint_utils.checkpoint(
                    lambda hidden, weight, targets: _chunk_terms(
                        hidden, weight, targets, None,
                        ignore_index=ignore_index,
                        include_z_loss=bool(z_loss),
                        logit_soft_cap=logit_soft_cap,
                    ),
                    chunk_hidden, weight_compute, chunk_labels,
                    use_reentrant=False,
                )
            else:
                chunk_loss, chunk_z = checkpoint_utils.checkpoint(
                    lambda hidden, weight, current_bias, targets: _chunk_terms(
                        hidden, weight, targets, current_bias,
                        ignore_index=ignore_index,
                        include_z_loss=bool(z_loss),
                        logit_soft_cap=logit_soft_cap,
                    ),
                    chunk_hidden, weight_compute, bias_compute, chunk_labels,
                    use_reentrant=False,
                )
        else:
            chunk_loss, chunk_z = _chunk_terms(
                chunk_hidden,
                weight_compute,
                chunk_labels,
                bias_compute,
                ignore_index=ignore_index,
                include_z_loss=bool(z_loss),
                logit_soft_cap=logit_soft_cap,
            )
        loss_sum = loss_sum + chunk_loss
        z_sum = z_sum + chunk_z

    safe_denom = denominator if require_non_empty else denominator.clamp(min=1)
    loss = loss_sum / safe_denom
    z_loss_value = z_sum / safe_denom if z_loss else None
    if z_loss_value is not None:
        loss = loss + z_loss * z_loss_value
    return loss, z_loss_value


def chunked_linear_causal_cross_entropy(
    hidden_states: torch.Tensor,
    output_weight: torch.Tensor,
    labels: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    loss_mask: torch.Tensor | None = None,
    chunk_size: int = 2048,
    ignore_index: int = -100,
    z_loss: float = 0.0,
    z_loss_weight: float | None = None,
    logit_soft_cap: float | None = None,
    rematerialization: RematerializationPolicy = "disabled",
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute shifted causal CE without materializing full-sequence logits.

    CPU projections use FP32 for reference parity. XLA keeps the projection in
    the model dtype to avoid a large duplicate vocabulary matrix. Chunks
    partition flattened target tokens, so peak logits storage is bounded by
    ``chunk_size * vocab``. The returned z-loss is unscaled; ``z_loss`` is
    applied only to total loss.
    """

    if hidden_states.ndim < 3:
        raise ValueError("hidden_states must have shape [..., sequence, hidden].")
    if labels.shape != hidden_states.shape[:-1]:
        raise ValueError("labels must match the hidden-state batch/sequence shape.")
    if hidden_states.shape[-2] < 2:
        raise ValueError("Causal loss requires at least two sequence positions.")

    shifted_hidden = hidden_states[..., :-1, :].reshape(-1, hidden_states.shape[-1])
    shifted_labels = labels[..., 1:].reshape(-1)
    if loss_mask is not None:
        if loss_mask.shape == labels.shape:
            loss_mask = loss_mask[..., 1:]
        elif loss_mask.shape != labels[..., 1:].shape:
            raise ValueError("loss_mask must match labels or shifted labels.")
        shifted_labels = torch.where(
            loss_mask.reshape(-1).to(dtype=torch.bool),
            shifted_labels,
            torch.full_like(shifted_labels, ignore_index),
        )
    return chunked_linear_aligned_cross_entropy(
        shifted_hidden,
        output_weight,
        shifted_labels,
        bias=bias,
        chunk_size=chunk_size,
        ignore_index=ignore_index,
        z_loss=z_loss,
        z_loss_weight=z_loss_weight,
        logit_soft_cap=logit_soft_cap,
        rematerialization=rematerialization,
        require_non_empty=(loss_mask is not None),
    )


def compute_packed_doc_ids(
    input_ids: torch.Tensor,
    eos_token_id: int,
) -> torch.Tensor:
    """Compute per-token ``int32`` packed document IDs with EOS belonging to the finishing doc."""
    is_new_doc = F.pad(
        (input_ids[:, :-1] == int(eos_token_id)).to(torch.int32),
        (1, 0),
        value=0,
    )
    return torch.cumsum(is_new_doc, dim=-1, dtype=torch.int32)


def resolve_packed_doc_ids(
    config: object,
    input_ids: torch.Tensor | None,
) -> torch.Tensor | None:
    """Return packed document boundary IDs when ``pack_doc_boundary_mask`` is enabled."""
    if not bool(getattr(config, "pack_doc_boundary_mask", False)) or input_ids is None:
        return None
    eos_id = getattr(config, "doc_boundary_eos_token_id", None)
    if eos_id is None:
        eos_id = getattr(config, "eos_token_id", None)
    if eos_id is None:
        raise ValueError(
            "pack_doc_boundary_mask=True requires doc_boundary_eos_token_id or config.eos_token_id."
        )
    return compute_packed_doc_ids(input_ids, int(eos_id))


def build_mtp_targets(
    labels: torch.Tensor,
    input_ids: torch.Tensor | None,
    config: object,
    *,
    loss_mask: torch.Tensor | None = None,
    ignore_index: int = -100,
) -> torch.Tensor:
    """Build ``t+2`` MTP labels with optional loss-mask and cross-doc boundary masking."""
    mtp_labels = labels[..., 2:].clone()
    if loss_mask is not None:
        if loss_mask.shape == labels.shape:
            mtp_mask = loss_mask[..., 2:].to(dtype=torch.bool)
        elif loss_mask.shape == labels[..., 1:].shape:
            mtp_mask = loss_mask[..., 1:].to(dtype=torch.bool)
        else:
            raise ValueError("loss_mask must match labels or shifted labels.")
        mtp_labels = torch.where(
            mtp_mask,
            mtp_labels,
            torch.full_like(mtp_labels, ignore_index),
        )
    if bool(getattr(config, "pack_doc_boundary_mask", False)) and input_ids is not None:
        doc_ids = resolve_packed_doc_ids(config, input_ids)
        if doc_ids is not None:
            same_doc = doc_ids[..., 2:] == doc_ids[..., :-2]
            mtp_labels = torch.where(
                same_doc,
                mtp_labels,
                torch.full_like(mtp_labels, ignore_index),
            )
    return mtp_labels


def _topk_divergence_terms(
    p_k: torch.Tensor,
    p_lp_k: torch.Tensor,
    q_k: torch.Tensor,
    q_lp_k: torch.Tensor,
    p_tail: torch.Tensor,
    q_tail: torch.Tensor,
    *,
    kl_mode: str = "forward_kl",
    alpha: float = 0.5,
    beta: float = 1.0,
) -> torch.Tensor:
    """Compute per-token Top-K + lumped tail divergence for ``forward_kl``, ``reverse_kl``, or ``jsd``.

    Conventions (matching TRL/SDPO for ``jsd``):
    - ``forward_kl``: ``KL(p_T || q_S)`` (mode-covering, default for MoE-to-Dense KD).
    - ``reverse_kl``: ``KL(q_S || p_T)`` (mode-seeking, default for OPD).
    - ``jsd``: ``alpha * KL(q_S || m) + (1 - alpha) * KL(p_T || m)`` with
      ``m = (1 - alpha) * p_T + alpha * q_S`` (``alpha=0`` -> Forward-KL,
      ``alpha=1`` -> Reverse-KL, ``alpha=0.5`` -> symmetric JSD).
    ``beta`` scales the resulting divergence scalar (default ``1.0``).
    """
    mode = str(kl_mode).lower()
    eps = 1e-8
    p_tail_safe = p_tail.clamp(min=eps)
    q_tail_safe = q_tail.clamp(min=eps)

    if mode == "forward_kl":
        div_k = (p_k * (p_lp_k - q_lp_k)).sum(dim=-1)
        div_tail = torch.where(
            p_tail > 0.0,
            p_tail * (p_tail_safe.log() - q_tail_safe.log()),
            torch.zeros_like(p_tail),
        )
        return float(beta) * (div_k + div_tail)

    if mode == "reverse_kl":
        div_k = (q_k * (q_lp_k - p_lp_k)).sum(dim=-1)
        div_tail = torch.where(
            q_tail > 0.0,
            q_tail * (q_tail_safe.log() - p_tail_safe.log()),
            torch.zeros_like(q_tail),
        )
        return float(beta) * (div_k + div_tail)

    if mode == "jsd":
        a = float(alpha)
        if not (0.0 <= a <= 1.0):
            raise ValueError(f"jsd alpha must be in [0, 1], got {alpha}.")
        m_k = ((1.0 - a) * p_k + a * q_k).clamp(min=eps)
        m_lp_k = m_k.log()
        m_tail = ((1.0 - a) * p_tail + a * q_tail).clamp(min=eps)
        m_lp_tail = m_tail.log()

        kl_p_m = (p_k * (p_lp_k - m_lp_k)).sum(dim=-1) + torch.where(
            p_tail > 0.0,
            p_tail * (p_tail_safe.log() - m_lp_tail),
            torch.zeros_like(p_tail),
        )
        kl_q_m = (q_k * (q_lp_k - m_lp_k)).sum(dim=-1) + torch.where(
            q_tail > 0.0,
            q_tail * (q_tail_safe.log() - m_lp_tail),
            torch.zeros_like(q_tail),
        )
        return float(beta) * ((1.0 - a) * kl_p_m + a * kl_q_m)

    raise ValueError(
        f"Unsupported kl_mode={kl_mode!r}; expected 'forward_kl', 'reverse_kl', or 'jsd'."
    )


def chunked_topk_kl_loss(
    hidden_states: torch.Tensor,
    output_weight: torch.Tensor,
    top_k_ids: torch.Tensor,
    top_k_logprobs: torch.Tensor,
    tail_mass: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    chunk_size: int = 1024,
    mask: torch.Tensor | None = None,
    kl_mode: str = "forward_kl",
    alpha: float = 0.5,
    beta: float = 1.0,
    temperature: float = 1.0,
) -> torch.Tensor:
    """Compute chunked Top-K + tail-bucket divergence (``forward_kl``, ``reverse_kl``, or ``jsd``).

    Never materializes full ``[B, T, V]`` logits; only ``[chunk_size, V]`` is computed per chunk.
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}.")
    if DTensor is not None:
        if isinstance(output_weight, DTensor):
            output_weight = output_weight.full_tensor()
        if bias is not None and isinstance(bias, DTensor):
            bias = bias.full_tensor()

    flat_hidden = hidden_states.reshape(-1, hidden_states.shape[-1])
    flat_ids = top_k_ids.reshape(-1, top_k_ids.shape[-1]).to(dtype=torch.long)
    flat_lp = top_k_logprobs.reshape(-1, top_k_logprobs.shape[-1]).to(dtype=torch.float32)
    flat_tail = tail_mass.reshape(-1).to(dtype=torch.float32).clamp(min=0.0)
    flat_mask = (
        mask.reshape(-1).to(dtype=torch.float32)
        if mask is not None
        else torch.ones(flat_hidden.shape[0], device=flat_hidden.device, dtype=torch.float32)
    )

    inv_t = 1.0 / float(temperature)
    div_sum = flat_hidden.new_zeros((), dtype=torch.float32)
    denom = flat_mask.sum().clamp(min=1.0)
    step = max(1, int(chunk_size))
    for start in range(0, flat_hidden.shape[0], step):
        stop = min(start + step, flat_hidden.shape[0])
        logits_c = F.linear(flat_hidden[start:stop], output_weight, bias).float() * inv_t
        log_z = torch.logsumexp(logits_c, dim=-1, keepdim=True)
        q_lp_k = logits_c.gather(-1, flat_ids[start:stop]) - log_z
        p_lp_k = flat_lp[start:stop]
        p_k = p_lp_k.exp()
        q_k = q_lp_k.exp()
        p_tail = flat_tail[start:stop]
        q_tail = (1.0 - q_k.sum(dim=-1)).clamp(min=0.0)

        tok_div = _topk_divergence_terms(
            p_k,
            p_lp_k,
            q_k,
            q_lp_k,
            p_tail,
            q_tail,
            kl_mode=kl_mode,
            alpha=alpha,
            beta=beta,
        )
        div_sum = div_sum + (tok_div * flat_mask[start:stop]).sum()
    return (div_sum / denom) * (float(temperature) ** 2 if temperature != 1.0 else 1.0)


def chunked_teacher_student_kl_loss(
    student_hidden: torch.Tensor,
    student_weight: torch.Tensor | None,
    teacher_hidden_or_logits: torch.Tensor,
    *,
    teacher_weight: torch.Tensor | None = None,
    student_bias: torch.Tensor | None = None,
    teacher_bias: torch.Tensor | None = None,
    top_k: int | None = None,
    kl_mode: str = "forward_kl",
    alpha: float = 0.5,
    beta: float = 1.0,
    temperature: float = 1.0,
    chunk_size: int = 1024,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute online chunked divergence from teacher hidden states (or logits) without full ``[B,T,V]`` FP32 buffers.

    When ``student_weight`` is ``None``, ``student_hidden`` is treated as precomputed student logits.
    When ``top_k`` is specified (and ``< vocab_size``), extracts teacher Top-K + lumped tail
    mass per chunk on the fly so peak VRAM stays ``O(chunk_size * vocab_size)``.
    """
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}.")
    if DTensor is not None:
        if student_weight is not None and isinstance(student_weight, DTensor):
            student_weight = student_weight.full_tensor()
        if student_bias is not None and isinstance(student_bias, DTensor):
            student_bias = student_bias.full_tensor()
        if teacher_weight is not None and isinstance(teacher_weight, DTensor):
            teacher_weight = teacher_weight.full_tensor()
        if teacher_bias is not None and isinstance(teacher_bias, DTensor):
            teacher_bias = teacher_bias.full_tensor()

    flat_s = student_hidden.reshape(-1, student_hidden.shape[-1])
    flat_t = teacher_hidden_or_logits.reshape(-1, teacher_hidden_or_logits.shape[-1])
    if flat_s.shape[0] != flat_t.shape[0]:
        raise ValueError(
            f"Student token count {flat_s.shape[0]} != teacher token count {flat_t.shape[0]}."
        )
    flat_mask = (
        mask.reshape(-1).to(dtype=torch.float32)
        if mask is not None
        else torch.ones(flat_s.shape[0], device=flat_s.device, dtype=torch.float32)
    )
    denom = flat_mask.sum().clamp(min=1.0)
    inv_t = 1.0 / float(temperature)
    step = max(1, int(chunk_size))
    div_sum = flat_s.new_zeros((), dtype=torch.float32)

    for start in range(0, flat_s.shape[0], step):
        stop = min(start + step, flat_s.shape[0])
        if student_weight is not None:
            s_logits = F.linear(flat_s[start:stop], student_weight, student_bias).float() * inv_t
        else:
            s_logits = flat_s[start:stop].float() * inv_t
        with torch.no_grad():
            if teacher_weight is not None:
                t_logits = (
                    F.linear(
                        flat_t[start:stop].to(device=teacher_weight.device, dtype=teacher_weight.dtype),
                        teacher_weight,
                        teacher_bias,
                    )
                    .to(device=s_logits.device)
                    .float()
                    * inv_t
                )
            else:
                t_logits = flat_t[start:stop].to(device=s_logits.device).float() * inv_t
            t_log_probs = F.log_softmax(t_logits, dim=-1)

        s_log_probs = F.log_softmax(s_logits, dim=-1)
        vocab = int(s_logits.shape[-1])
        use_topk = top_k is not None and 0 < int(top_k) < vocab

        if use_topk:
            k = int(top_k)
            with torch.no_grad():
                p_lp_k, top_ids = torch.topk(t_log_probs, k=k, dim=-1)
                p_k = p_lp_k.exp()
                p_tail = (1.0 - p_k.sum(dim=-1)).clamp(min=0.0)
            q_lp_k = s_log_probs.gather(-1, top_ids)
            q_k = q_lp_k.exp()
            q_tail = (1.0 - q_k.sum(dim=-1)).clamp(min=0.0)
        else:
            p_lp_k = t_log_probs
            p_k = p_lp_k.exp()
            q_lp_k = s_log_probs
            q_k = q_lp_k.exp()
            p_tail = s_logits.new_zeros((stop - start,), dtype=torch.float32)
            q_tail = s_logits.new_zeros((stop - start,), dtype=torch.float32)

        tok_div = _topk_divergence_terms(
            p_k,
            p_lp_k,
            q_k,
            q_lp_k,
            p_tail,
            q_tail,
            kl_mode=kl_mode,
            alpha=alpha,
            beta=beta,
        )
        div_sum = div_sum + (tok_div * flat_mask[start:stop]).sum()
    return (div_sum / denom) * (float(temperature) ** 2 if temperature != 1.0 else 1.0)


class override_moe_teacher_top_k:
    """Context manager to temporarily expand MoE teacher routing ``k'`` (e.g. ``2k = 16``)."""

    def __init__(self, teacher_model: Any, teacher_top_k: int | None) -> None:
        self.teacher_model = teacher_model
        self.teacher_top_k = int(teacher_top_k) if teacher_top_k is not None else None
        self._saved: list[tuple[Any, str, Any]] = []

    def __enter__(self) -> Any:
        if self.teacher_top_k is None or self.teacher_top_k <= 0:
            return self.teacher_model
        cfg = getattr(self.teacher_model, "config", None)
        if cfg is not None and hasattr(cfg, "num_experts_per_tok"):
            self._saved.append((cfg, "num_experts_per_tok", getattr(cfg, "num_experts_per_tok")))
            setattr(cfg, "num_experts_per_tok", self.teacher_top_k)
        for mod in self.teacher_model.modules():
            for attr in ("top_k", "num_experts_per_tok", "top_k_experts"):
                val = getattr(mod, attr, None)
                if isinstance(val, int) and not isinstance(val, bool):
                    self._saved.append((mod, attr, val))
                    setattr(mod, attr, self.teacher_top_k)
        return self.teacher_model

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        for obj, attr, prev in reversed(self._saved):
            setattr(obj, attr, prev)
        self._saved.clear()


__all__ = [
    "RematerializationPolicy",
    "build_mtp_targets",
    "chunked_linear_aligned_cross_entropy",
    "chunked_linear_causal_cross_entropy",
    "chunked_teacher_student_kl_loss",
    "chunked_topk_kl_loss",
    "compute_packed_doc_ids",
    "override_moe_teacher_top_k",
    "resolve_packed_doc_ids",
]
