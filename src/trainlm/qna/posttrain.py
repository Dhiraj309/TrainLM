"""Stage 4 post-training: SimPO / DPO / APO-zero, SFT (CE/DFT), TRL-2026 Tool-GRPO, OPD/IW-OPD/ExOPD, SDPO, and QAD."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
import importlib
import json
import math
from pathlib import Path
from typing import Any, Literal
import warnings

from .data_prep import ChatFormat, VALID_CHAT_FORMATS, encode_sft_trajectory
from .eval_harness import QnAItemGrade, build_mock_search_backend_for_item, grade_qna_prediction
from .presets import prepare_qna_model_for_device
from .tool_loop import ToolLoopRunner, ToolLoopTrace, format_qna_prompt

PreferenceMode = Literal["simpo", "dpo", "apo_zero"]
PostTrainMode = Literal["simpo", "dpo", "apo_zero", "grpo", "opd", "sdpo", "sft", "qad"]
GRPOLossType = Literal["grpo", "dapo", "dr_grpo", "cispo", "sapo", "luspo"]
ImportanceSamplingLevel = Literal["token", "sequence"]
ISMismatchMode = Literal["none", "token_mask", "sequence_truncate"]
SFTLossType = Literal["ce", "dft"]
OPDMode = Literal["reverse_kl", "iw_forward_kl"]
QADBackend = Literal["auto", "ste", "torchao"]

_VALID_GRPO_LOSS_TYPES = frozenset({"grpo", "dapo", "dr_grpo", "cispo", "sapo", "luspo"})
_VALID_IS_LEVELS = frozenset({"token", "sequence"})
_VALID_IS_MISMATCH_MODES = frozenset({"none", "token_mask", "sequence_truncate"})


def _validate_chat_format_option(chat_format: str) -> None:
    if chat_format not in VALID_CHAT_FORMATS:
        raise ValueError(
            f"Unsupported chat_format={chat_format!r}; expected one of {VALID_CHAT_FORMATS}."
        )


def _validate_grpo_loss_options(
    *,
    loss_type: str,
    importance_sampling_level: str,
    clip_low: float,
    clip_high: float,
    sapo_temperature_pos: float,
    sapo_temperature_neg: float,
    entropy_mask_top_rho: float | None,
    is_mismatch_mode: str,
    is_clip_min: float,
    is_clip_max: float,
    off_policy_mask_threshold: float | None,
) -> None:
    if loss_type not in _VALID_GRPO_LOSS_TYPES:
        raise ValueError(
            f"Unsupported GRPO loss_type={loss_type!r}; expected one of {sorted(_VALID_GRPO_LOSS_TYPES)}."
        )
    if importance_sampling_level not in _VALID_IS_LEVELS:
        raise ValueError(
            f"Unsupported importance_sampling_level={importance_sampling_level!r}; "
            "expected 'token' or 'sequence'."
        )
    if loss_type == "luspo" and importance_sampling_level != "sequence":
        raise ValueError("loss_type='luspo' requires importance_sampling_level='sequence'.")
    if clip_low <= 0.0 or clip_high <= 0.0:
        raise ValueError("clip_low and clip_high must be > 0.")
    if sapo_temperature_pos <= 0.0 or sapo_temperature_neg <= 0.0:
        raise ValueError("sapo_temperature_pos and sapo_temperature_neg must be > 0.")
    if entropy_mask_top_rho is not None and not (0.0 < float(entropy_mask_top_rho) <= 1.0):
        raise ValueError(
            f"entropy_mask_top_rho must be in (0, 1] when provided, got {entropy_mask_top_rho}."
        )
    if is_mismatch_mode not in _VALID_IS_MISMATCH_MODES:
        raise ValueError(
            f"Unsupported is_mismatch_mode={is_mismatch_mode!r}; "
            f"expected one of {sorted(_VALID_IS_MISMATCH_MODES)}."
        )
    if not (0.0 < float(is_clip_min) < float(is_clip_max)):
        raise ValueError(
            f"is_clip_min and is_clip_max must satisfy 0 < is_clip_min < is_clip_max, "
            f"got ({is_clip_min}, {is_clip_max})."
        )
    if off_policy_mask_threshold is not None and float(off_policy_mask_threshold) < 0.0:
        raise ValueError(
            f"off_policy_mask_threshold must be >= 0 when provided, got {off_policy_mask_threshold}."
        )



@dataclass(frozen=True, slots=True)
class PreferenceConfig:
    mode: PreferenceMode = "simpo"
    beta: float = 2.0
    simpo_gamma: float = 0.5
    max_length: int = 2048
    learning_rate: float = 5e-7
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    batch_size: int = 4
    gradient_accumulation_steps: int = 1
    max_steps: int = 200
    warmup_steps: int = 10
    optim: str = "adamw_torch"
    ref_offload_to_cpu: bool = True
    device: str = "auto"
    dtype: str = "auto"
    gradient_checkpointing: bool = False
    chat_format: ChatFormat = "trainlm"

    def __post_init__(self) -> None:
        if self.mode not in {"simpo", "dpo", "apo_zero"}:
            raise ValueError(f"Unsupported preference mode: {self.mode!r}.")
        if self.beta <= 0.0:
            raise ValueError("beta must be > 0.")
        if self.simpo_gamma < 0.0:
            raise ValueError("simpo_gamma must be >= 0.")
        if self.max_length < 4:
            raise ValueError("max_length must be >= 4.")
        if self.batch_size < 1 or self.gradient_accumulation_steps < 1:
            raise ValueError("batch_size and gradient_accumulation_steps must be >= 1.")
        _validate_chat_format_option(self.chat_format)


@dataclass(frozen=True, slots=True)
class GRPOConfig:
    group_size: int = 4
    max_new_tokens: int = 160
    max_tool_hops: int = 2
    temperature: float = 0.7
    learning_rate: float = 1e-6
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    kl_beta: float = 0.02
    optim: str = "adamw_torch"
    max_steps: int = 100
    device: str = "auto"
    dtype: str = "auto"
    gradient_checkpointing: bool = False
    clip_low: float = 0.20
    clip_high: float = 0.28
    dynamic_sampling: bool = True
    max_candidate_multiplier: int = 2
    overlong_penalty: float = 0.25
    compile_decode: bool = False
    loss_type: GRPOLossType = "dapo"
    importance_sampling_level: ImportanceSamplingLevel = "token"
    sapo_temperature_pos: float = 1.0
    sapo_temperature_neg: float = 1.05
    entropy_mask_top_rho: float | None = None
    is_mismatch_mode: ISMismatchMode = "none"
    is_clip_min: float = 0.5
    is_clip_max: float = 2.0
    off_policy_mask_threshold: float | None = None
    chat_format: ChatFormat = "trainlm"

    def __post_init__(self) -> None:
        if self.group_size < 2:
            raise ValueError("GRPO group_size must be >= 2 for within-group contrast.")
        if self.max_new_tokens < 4:
            raise ValueError("max_new_tokens must be >= 4.")
        if self.kl_beta < 0.0:
            raise ValueError("kl_beta must be >= 0.")
        if self.max_candidate_multiplier < 1:
            raise ValueError("max_candidate_multiplier must be >= 1.")
        _validate_chat_format_option(self.chat_format)
        _validate_grpo_loss_options(
            loss_type=self.loss_type,
            importance_sampling_level=self.importance_sampling_level,
            clip_low=self.clip_low,
            clip_high=self.clip_high,
            sapo_temperature_pos=self.sapo_temperature_pos,
            sapo_temperature_neg=self.sapo_temperature_neg,
            entropy_mask_top_rho=self.entropy_mask_top_rho,
            is_mismatch_mode=self.is_mismatch_mode,
            is_clip_min=self.is_clip_min,
            is_clip_max=self.is_clip_max,
            off_policy_mask_threshold=self.off_policy_mask_threshold,
        )


@dataclass(frozen=True, slots=True)
class OPDConfig:
    max_new_tokens: int = 160
    max_tool_hops: int = 2
    temperature: float = 0.7
    learning_rate: float = 1e-6
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    optim: str = "adamw_torch"
    max_steps: int = 100
    device: str = "auto"
    dtype: str = "auto"
    gradient_checkpointing: bool = False
    teacher_offload_to_cpu: bool = False
    compile_decode: bool = False
    exopd_lambda: float = 1.0
    kl_chunk_size: int = 1024
    kl_mode: Literal["reverse_kl", "forward_kl", "jsd"] = "reverse_kl"
    jsd_alpha: float = 0.5
    kd_top_k: int | None = None
    opd_mode: OPDMode = "reverse_kl"
    iw_alpha: float = 0.5
    iw_clip_min: float = 0.05
    iw_clip_max: float = 10.0
    chat_format: ChatFormat = "trainlm"

    def __post_init__(self) -> None:
        if self.max_new_tokens < 4:
            raise ValueError("max_new_tokens must be >= 4.")
        if self.max_steps < 1:
            raise ValueError("max_steps must be >= 1.")
        if self.kl_chunk_size < 1:
            raise ValueError("kl_chunk_size must be >= 1.")
        if self.kl_mode not in {"reverse_kl", "forward_kl", "jsd"}:
            raise ValueError(f"Unsupported kl_mode={self.kl_mode!r}.")
        if self.opd_mode not in {"reverse_kl", "iw_forward_kl"}:
            raise ValueError(f"Unsupported opd_mode={self.opd_mode!r}.")
        if not (0.0 < float(self.iw_alpha) <= 1.0):
            raise ValueError(f"iw_alpha must be in (0, 1], got {self.iw_alpha}.")
        if not (0.0 < float(self.iw_clip_min) < float(self.iw_clip_max)):
            raise ValueError(
                f"iw_clip_min and iw_clip_max must satisfy 0 < iw_clip_min < iw_clip_max, "
                f"got ({self.iw_clip_min}, {self.iw_clip_max})."
            )
        _validate_chat_format_option(self.chat_format)
        if self.exopd_lambda >= 1.5:
            warnings.warn(
                f"exopd_lambda={self.exopd_lambda} >= 1.5 can destabilize on-policy distillation; "
                "recommended ExOPD value is 1.25 (1.0 for standard OPD).",
                RuntimeWarning,
                stacklevel=2,
            )


@dataclass(frozen=True, slots=True)
class SDPOConfig:
    group_size: int = 4
    max_new_tokens: int = 160
    max_tool_hops: int = 2
    temperature: float = 0.7
    learning_rate: float = 1e-6
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    optim: str = "adamw_torch"
    max_steps: int = 100
    device: str = "auto"
    dtype: str = "auto"
    gradient_checkpointing: bool = False
    compile_decode: bool = False
    teacher_model_kind: Literal["ema", "live", "base"] = "ema"
    teacher_update_rate: float = 0.05
    teacher_sync_steps: int = 1
    top_k: int = 64
    jsd_alpha: float = 0.5
    kl_chunk_size: int = 1024
    empty_success_fallback: Literal["traceback_teacher", "grpo", "skip"] = "traceback_teacher"
    include_environment_feedback: bool = True
    overlong_penalty: float = 0.25
    chat_format: ChatFormat = "trainlm"

    def __post_init__(self) -> None:
        if self.group_size < 2:
            raise ValueError("SDPO group_size must be >= 2.")
        if self.teacher_model_kind not in {"ema", "live", "base"}:
            raise ValueError(f"Unsupported teacher_model_kind={self.teacher_model_kind!r}.")
        if not (0.0 <= self.jsd_alpha <= 1.0):
            raise ValueError("jsd_alpha must be in [0, 1].")
        if self.empty_success_fallback not in {"traceback_teacher", "grpo", "skip"}:
            raise ValueError(f"Unsupported empty_success_fallback={self.empty_success_fallback!r}.")
        if self.kl_chunk_size < 1:
            raise ValueError("kl_chunk_size must be >= 1.")
        _validate_chat_format_option(self.chat_format)


@dataclass(frozen=True, slots=True)
class SFTConfig:
    loss_type: SFTLossType = "ce"
    max_length: int = 2048
    learning_rate: float = 2e-5
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    batch_size: int = 4
    gradient_accumulation_steps: int = 1
    max_steps: int = 100
    optim: str = "adamw_torch"
    device: str = "auto"
    dtype: str = "auto"
    gradient_checkpointing: bool = False
    chat_format: ChatFormat = "trainlm"

    def __post_init__(self) -> None:
        if self.loss_type not in {"ce", "dft"}:
            raise ValueError(f"Unsupported SFT loss_type={self.loss_type!r}; expected 'ce' or 'dft'.")
        if self.max_length < 4:
            raise ValueError("max_length must be >= 4.")
        if self.batch_size < 1 or self.gradient_accumulation_steps < 1:
            raise ValueError("batch_size and gradient_accumulation_steps must be >= 1.")
        if self.max_steps < 1:
            raise ValueError("max_steps must be >= 1.")
        _validate_chat_format_option(self.chat_format)


@dataclass(frozen=True, slots=True)
class QADConfig:
    bits: int = 4
    backend: QADBackend = "auto"
    skip_lm_head: bool = True
    kl_chunk_size: int = 1024
    temperature: float = 1.0
    max_length: int = 2048
    learning_rate: float = 1e-5
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    batch_size: int = 4
    gradient_accumulation_steps: int = 1
    max_steps: int = 100
    optim: str = "adamw_torch"
    teacher_offload_to_cpu: bool = False
    device: str = "auto"
    dtype: str = "auto"
    gradient_checkpointing: bool = False
    chat_format: ChatFormat = "trainlm"

    def __post_init__(self) -> None:
        if self.bits not in {4, 8}:
            raise ValueError(f"QAD bits must be 4 or 8, got {self.bits}.")
        if self.backend not in {"auto", "ste", "torchao"}:
            raise ValueError(f"Unsupported QAD backend={self.backend!r}; expected 'auto', 'ste', or 'torchao'.")
        if self.kl_chunk_size < 1:
            raise ValueError("kl_chunk_size must be >= 1.")
        if self.temperature <= 0.0:
            raise ValueError("temperature must be > 0.")
        if self.max_length < 4:
            raise ValueError("max_length must be >= 4.")
        if self.batch_size < 1 or self.gradient_accumulation_steps < 1:
            raise ValueError("batch_size and gradient_accumulation_steps must be >= 1.")
        if self.max_steps < 1:
            raise ValueError("max_steps must be >= 1.")
        _validate_chat_format_option(self.chat_format)


@dataclass(frozen=True, slots=True)
class RolloutScore:
    reward: float
    format_reward: float
    accuracy_reward: float
    grade: QnAItemGrade
    overlong_penalty: float = 0.0


def _coerce_prompt_turns(prompt: Any, *, preserve_system: bool = False) -> list[dict[str, str]]:
    if isinstance(prompt, list):
        turns: list[dict[str, str]] = []
        for msg in prompt:
            if not isinstance(msg, Mapping):
                continue
            raw_role = str(msg.get("role", "user")).strip().lower()
            if raw_role in {"tool", "tool_out", "observation"}:
                role = "tool_out"
            elif raw_role == "assistant":
                role = "assistant"
            elif preserve_system and raw_role == "system":
                role = "system"
            else:
                role = "user"
            turns.append({"role": role, "content": str(msg.get("content", ""))})
        return turns or [{"role": "user", "content": ""}]
    return [{"role": "user", "content": str(prompt)}]


def _coerce_response_turns(response: Any) -> list[dict[str, Any]]:
    if isinstance(response, list):
        turns: list[dict[str, Any]] = []
        for msg in response:
            if not isinstance(msg, Mapping):
                continue
            raw_role = str(msg.get("role", "assistant")).strip().lower()
            role = "tool_out" if raw_role in {"tool", "tool_out", "observation"} else (
                "user" if raw_role == "user" else "assistant"
            )
            turns.append({"role": role, "content": str(msg.get("content", ""))})
        return turns or [{"role": "assistant", "content": ""}]
    return [{"role": "assistant", "content": str(response)}]


def format_qna_preference_pair(
    item: Mapping[str, Any],
    tokenizer: Any,
    *,
    max_length: int = 2048,
    chat_format: ChatFormat = "trainlm",
) -> dict[str, list[int]] | None:
    """Encode a preference pair strictly masking prompts and tool-output spans."""
    preserve_sys = chat_format != "trainlm"
    prompt_turns = _coerce_prompt_turns(item.get("prompt", ""), preserve_system=preserve_sys)
    chosen_turns = prompt_turns + _coerce_response_turns(item.get("chosen", ""))
    rejected_turns = prompt_turns + _coerce_response_turns(item.get("rejected", ""))

    chosen_enc = encode_sft_trajectory(
        chosen_turns,
        tokenizer,
        max_length=max_length,
        include_document_eos=False,
        chat_format=chat_format,
    )
    rejected_enc = encode_sft_trajectory(
        rejected_turns,
        tokenizer,
        max_length=max_length,
        include_document_eos=False,
        chat_format=chat_format,
    )
    if chosen_enc is None or rejected_enc is None:
        return None
    return {
        "chosen_input_ids": chosen_enc["input_ids"],
        "chosen_labels": chosen_enc["target_ids"],
        "chosen_loss_mask": chosen_enc["loss_mask"],
        "rejected_input_ids": rejected_enc["input_ids"],
        "rejected_labels": rejected_enc["target_ids"],
        "rejected_loss_mask": rejected_enc["loss_mask"],
    }


def collate_preference_batch(
    features: Sequence[Mapping[str, Sequence[int]]],
    *,
    pad_token_id: int = 0,
) -> dict[str, Any]:
    """Pad variable-length encoded preference pairs into batch tensors."""
    import torch

    max_c = max(len(f["chosen_input_ids"]) for f in features)
    max_r = max(len(f["rejected_input_ids"]) for f in features)

    def _pad(prefix: str, target_len: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        ids_rows, lbl_rows, mask_rows, attn_rows = [], [], [], []
        for f in features:
            ids = list(f[f"{prefix}_input_ids"])
            lbls = list(f[f"{prefix}_labels"])
            lmask = list(f[f"{prefix}_loss_mask"])
            pad = target_len - len(ids)
            ids_rows.append(ids + [int(pad_token_id)] * pad)
            lbl_rows.append(lbls + [-100] * pad)
            mask_rows.append(lmask + [0] * pad)
            attn_rows.append([1] * len(ids) + [0] * pad)
        return (
            torch.tensor(ids_rows, dtype=torch.long),
            torch.tensor(lbl_rows, dtype=torch.long),
            torch.tensor(mask_rows, dtype=torch.long),
            torch.tensor(attn_rows, dtype=torch.long),
        )

    c_ids, c_lbl, c_lmask, c_attn = _pad("chosen", max_c)
    r_ids, r_lbl, r_lmask, r_attn = _pad("rejected", max_r)
    return {
        "chosen_input_ids": c_ids,
        "chosen_labels": c_lbl,
        "chosen_loss_mask": c_lmask,
        "chosen_attention_mask": c_attn,
        "rejected_input_ids": r_ids,
        "rejected_labels": r_lbl,
        "rejected_loss_mask": r_lmask,
        "rejected_attention_mask": r_attn,
    }


def _compute_masked_token_logps_and_mask(
    logits: Any,
    labels: Any,
    loss_mask: Any | None = None,
) -> tuple[Any, Any]:
    import torch
    import torch.nn.functional as F

    if logits.shape[:-1] != labels.shape:
        raise ValueError(
            f"Logits shape {tuple(logits.shape)} must match labels shape {tuple(labels.shape)}."
        )
    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    mask = shift_labels.ne(-100)
    if loss_mask is not None:
        mask = mask & loss_mask[:, 1:].to(dtype=torch.bool)
    safe_labels = torch.where(mask, shift_labels, 0)
    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_logps = torch.gather(log_probs, dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    return token_logps * mask, mask


def compute_masked_sequence_logps(
    logits: Any,
    labels: Any,
    loss_mask: Any | None = None,
    *,
    average: bool = False,
) -> Any:
    """Compute summed or token-averaged log-probs strictly over ``loss_mask == 1`` targets."""
    masked_token_logps, mask = _compute_masked_token_logps_and_mask(logits, labels, loss_mask)
    summed = masked_token_logps.sum(dim=-1)
    if average:
        denom = mask.sum(dim=-1).clamp(min=1)
        return summed / denom
    return summed


def compute_preference_loss(
    policy_chosen_logps: Any,
    policy_rejected_logps: Any,
    *,
    mode: PreferenceMode = "simpo",
    beta: float = 2.0,
    simpo_gamma: float = 0.5,
    reference_chosen_logps: Any | None = None,
    reference_rejected_logps: Any | None = None,
) -> tuple[Any, Any, Any]:
    """Compute SimPO (reference-free), DPO, or APO-zero preference objective."""
    import torch
    import torch.nn.functional as F

    if mode == "simpo":
        scaled_margin = float(beta) * (policy_chosen_logps - policy_rejected_logps) - float(simpo_gamma)
        loss = -F.logsigmoid(scaled_margin).mean()
        chosen_rewards = (float(beta) * policy_chosen_logps).detach()
        rejected_rewards = (float(beta) * policy_rejected_logps).detach()
        return loss, chosen_rewards, rejected_rewards

    if reference_chosen_logps is None or reference_rejected_logps is None:
        raise ValueError(f"mode={mode!r} requires reference_chosen_logps and reference_rejected_logps.")

    chosen_rel = policy_chosen_logps - reference_chosen_logps
    rejected_rel = policy_rejected_logps - reference_rejected_logps
    if mode == "dpo":
        logits = float(beta) * (chosen_rel - rejected_rel)
        loss = -F.logsigmoid(logits).mean()
        return loss, (float(beta) * chosen_rel).detach(), (float(beta) * rejected_rel).detach()
    if mode == "apo_zero":
        # Anchor chosen upward relative to reference and rejected downward relative to reference.
        loss = (
            torch.sigmoid(-float(beta) * chosen_rel)
            + torch.sigmoid(float(beta) * rejected_rel)
        ).mean()
        return loss, (float(beta) * chosen_rel).detach(), (float(beta) * rejected_rel).detach()
    raise ValueError(f"Unsupported preference mode: {mode!r}.")


def _build_stage4_optimizer(model: Any, *, optim: str, lr: float, weight_decay: float) -> Any:
    import torch

    if optim == "muon":
        from trainlm.config import OptimizerConfig
        from trainlm.optimization import create_optimizer

        cfg = OptimizerConfig(
            name="muon",
            learning_rate=lr,
            weight_decay=weight_decay,
            muon_adamw_lr=lr,
        )
        return create_optimizer(cfg, model=model)
    return torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)


class PreferenceStageTrainer:
    """Pure-PyTorch Stage 4 preference trainer supporting SimPO, DPO, and APO-zero."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        config: PreferenceConfig | None = None,
        ref_model: Any | None = None,
    ) -> None:
        import torch

        self.config = config or PreferenceConfig()
        self.model, self.device, self.dtype = prepare_qna_model_for_device(
            model,
            device=self.config.device,
            dtype=self.config.dtype,
            gradient_checkpointing=self.config.gradient_checkpointing,
        )
        self.tokenizer = tokenizer
        self.ref_model = ref_model

        if self.config.mode in {"dpo", "apo_zero"}:
            if self.ref_model is None:
                raise ValueError(f"mode={self.config.mode!r} requires a frozen ref_model.")
            self.ref_model.eval()
            for param in self.ref_model.parameters():
                param.requires_grad_(False)
            if self.config.ref_offload_to_cpu:
                self.ref_model = self.ref_model.to(device=torch.device("cpu"), dtype=self.dtype)
            else:
                self.ref_model = self.ref_model.to(device=self.device, dtype=self.dtype)

    def _model_device(self) -> Any:
        import torch

        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return getattr(self, "device", torch.device("cpu"))

    def _forward_logps(
        self,
        model: Any,
        batch: Mapping[str, Any],
        *,
        prefix: str,
        average: bool,
        device: Any,
    ) -> Any:
        input_ids = batch[f"{prefix}_input_ids"].to(device)
        labels = batch[f"{prefix}_labels"].to(device)
        loss_mask = batch[f"{prefix}_loss_mask"].to(device)
        attn_mask = batch[f"{prefix}_attention_mask"].to(device)
        out = model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        logits = out.logits if hasattr(out, "logits") else out[0]
        return compute_masked_sequence_logps(logits, labels, loss_mask, average=average)

    def compute_batch_loss(self, batch: Mapping[str, Any]) -> tuple[Any, dict[str, float]]:
        import torch

        device = self._model_device()
        average = self.config.mode == "simpo"
        pol_c = self._forward_logps(self.model, batch, prefix="chosen", average=average, device=device)
        pol_r = self._forward_logps(self.model, batch, prefix="rejected", average=average, device=device)

        ref_c = None
        ref_r = None
        if self.config.mode in {"dpo", "apo_zero"}:
            assert self.ref_model is not None
            try:
                ref_device = next(self.ref_model.parameters()).device
            except StopIteration:
                ref_device = torch.device("cpu")
            with torch.no_grad():
                ref_c = self._forward_logps(
                    self.ref_model, batch, prefix="chosen", average=False, device=ref_device
                ).to(device)
                ref_r = self._forward_logps(
                    self.ref_model, batch, prefix="rejected", average=False, device=ref_device
                ).to(device)

        loss, chosen_rewards, rejected_rewards = compute_preference_loss(
            pol_c,
            pol_r,
            mode=self.config.mode,
            beta=self.config.beta,
            simpo_gamma=self.config.simpo_gamma,
            reference_chosen_logps=ref_c,
            reference_rejected_logps=ref_r,
        )
        margin = float((chosen_rewards - rejected_rewards).mean().item())
        metrics = {
            "loss": float(loss.detach().item()),
            "reward_margin": margin,
            "chosen_reward": float(chosen_rewards.mean().item()),
            "rejected_reward": float(rejected_rewards.mean().item()),
        }
        return loss, metrics

    def train(self, preference_items: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
        """Encode preference pairs and optimize for ``config.max_steps``."""
        import torch

        pad_id = int(getattr(self.tokenizer, "pad_token_id", 0) or 0)
        encoded = []
        for item in preference_items:
            pair = format_qna_preference_pair(
                item,
                self.tokenizer,
                max_length=self.config.max_length,
                chat_format=self.config.chat_format,
            )
            if pair is not None:
                encoded.append(pair)
        if not encoded:
            raise ValueError("No valid preference pairs produced after tokenization/masking.")

        optimizer = _build_stage4_optimizer(
            self.model,
            optim=self.config.optim,
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        self.model.train()

        history: list[dict[str, float]] = []
        bs = self.config.batch_size
        accum = self.config.gradient_accumulation_steps
        cursor = 0

        for step in range(1, self.config.max_steps + 1):
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            step_margin = 0.0
            for _ in range(accum):
                chunk = [encoded[(cursor + i) % len(encoded)] for i in range(bs)]
                cursor += bs
                batch = collate_preference_batch(chunk, pad_token_id=pad_id)
                loss, metrics = self.compute_batch_loss(batch)
                (loss / accum).backward()
                step_loss += metrics["loss"] / accum
                step_margin += metrics["reward_margin"] / accum

            if self.config.max_grad_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
            optimizer.step()
            history.append({"step": float(step), "loss": step_loss, "reward_margin": step_margin})

        return {
            "mode": self.config.mode,
            "steps": len(history),
            "final_loss": history[-1]["loss"],
            "final_reward_margin": history[-1]["reward_margin"],
            "history": history,
        }


def score_tool_rollout(
    item: Mapping[str, Any],
    trace: ToolLoopTrace,
    *,
    overlong_penalty: float = 0.0,
) -> RolloutScore:
    """Compute verifiable scalar reward over tool format, sandbox output, grounding, and length."""
    grade = grade_qna_prediction(item, trace)
    format_reward = 0.25 if grade.syntax_valid else 0.0
    if grade.passed:
        accuracy_reward = 0.75
    elif grade.forbidden_hit:
        accuracy_reward = -0.50
    else:
        accuracy_reward = 0.0

    applied_overlong = 0.0
    if overlong_penalty > 0.0 and trace.stopped_reason in {
        "max_new_tokens",
        "max_cache_len",
        "max_tool_hops",
    }:
        applied_overlong = float(overlong_penalty)

    return RolloutScore(
        reward=format_reward + accuracy_reward - applied_overlong,
        format_reward=format_reward,
        accuracy_reward=accuracy_reward,
        grade=grade,
        overlong_penalty=applied_overlong,
    )


def compute_sft_loss(
    logits: Any,
    labels: Any,
    loss_mask: Any | None = None,
    *,
    loss_type: SFTLossType = "ce",
    ignore_index: int = -100,
) -> Any:
    """Compute response-masked causal SFT loss supporting standard ``ce`` and ``dft``.

    Under ``loss_type="dft"`` (Dynamic Fine-Tuning, Wu et al. ICLR 2026), each active token's
    negative log-likelihood is rescaled by its detached model probability ``exp(-nll).detach()``.
    """
    import torch
    import torch.nn.functional as F

    if loss_type not in {"ce", "dft"}:
        raise ValueError(f"Unsupported SFT loss_type={loss_type!r}; expected 'ce' or 'dft'.")
    if logits.shape[:-1] != labels.shape:
        raise ValueError(
            f"Logits shape {tuple(logits.shape)} must match labels shape {tuple(labels.shape)}."
        )
    if logits.shape[1] < 2:
        return logits.float().sum() * 0.0

    shift_logits = logits[:, :-1, :].float()
    shift_labels = labels[:, 1:]
    mask = shift_labels.ne(int(ignore_index))
    if loss_mask is not None:
        mask = mask & loss_mask[:, 1:].to(device=mask.device, dtype=torch.bool)
    if int(mask.sum().item()) == 0:
        return shift_logits.sum() * 0.0

    safe_labels = torch.where(mask, shift_labels, 0)
    log_probs = F.log_softmax(shift_logits, dim=-1)
    nll = -torch.gather(log_probs, dim=-1, index=safe_labels.unsqueeze(-1)).squeeze(-1)
    if loss_type == "dft":
        per_tok = torch.exp(-nll.clamp(min=0.0, max=80.0)).detach() * nll
    else:
        per_tok = nll
    safe_per_tok = torch.where(mask, per_tok, torch.zeros_like(per_tok))
    return safe_per_tok.sum() / mask.float().sum().clamp(min=1.0)


def _format_sft_example(
    item: Any,
    tokenizer: Any,
    *,
    max_length: int = 2048,
    chat_format: ChatFormat = "trainlm",
) -> dict[str, list[int]] | None:
    preserve_sys = chat_format != "trainlm"
    if isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
        turns = _coerce_prompt_turns(list(item), preserve_system=preserve_sys)
    elif isinstance(item, Mapping):
        if "messages" in item and isinstance(item["messages"], Sequence):
            turns = _coerce_prompt_turns(list(item["messages"]), preserve_system=preserve_sys)
        else:
            prompt_turns = _coerce_prompt_turns(
                item.get("prompt", ""), preserve_system=preserve_sys
            )
            raw_resp = item.get("response", item.get("chosen", item.get("completion", "")))
            turns = prompt_turns + _coerce_response_turns(raw_resp)
    else:
        return None

    enc = encode_sft_trajectory(
        turns,
        tokenizer,
        max_length=max_length,
        include_document_eos=False,
        chat_format=chat_format,
    )
    if enc is None or sum(enc["loss_mask"]) == 0:
        return None
    return {
        "input_ids": enc["input_ids"],
        "labels": enc["target_ids"],
        "loss_mask": enc["loss_mask"],
    }


def _collate_sft_batch(
    features: Sequence[Mapping[str, Sequence[int]]],
    *,
    pad_token_id: int = 0,
) -> dict[str, Any]:
    import torch

    max_len = max(len(f["input_ids"]) for f in features)
    ids_rows, lbl_rows, mask_rows, attn_rows = [], [], [], []
    for f in features:
        ids = list(f["input_ids"])
        lbls = list(f["labels"])
        lmask = list(f["loss_mask"])
        pad = max_len - len(ids)
        ids_rows.append(ids + [int(pad_token_id)] * pad)
        lbl_rows.append(lbls + [-100] * pad)
        mask_rows.append(lmask + [0] * pad)
        attn_rows.append([1] * len(ids) + [0] * pad)
    return {
        "input_ids": torch.tensor(ids_rows, dtype=torch.long),
        "labels": torch.tensor(lbl_rows, dtype=torch.long),
        "loss_mask": torch.tensor(mask_rows, dtype=torch.long),
        "attention_mask": torch.tensor(attn_rows, dtype=torch.long),
    }


class SFTStageTrainer:
    """Pure-PyTorch response-masked SFT trainer supporting standard ``ce`` and ``dft`` loss."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        config: SFTConfig | None = None,
    ) -> None:
        self.config = config or SFTConfig()
        self.model, self.device, self.dtype = prepare_qna_model_for_device(
            model,
            device=self.config.device,
            dtype=self.config.dtype,
            gradient_checkpointing=self.config.gradient_checkpointing,
        )
        self.tokenizer = tokenizer

    def _model_device(self) -> Any:
        import torch

        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return getattr(self, "device", torch.device("cpu"))

    def compute_batch_loss(self, batch: Mapping[str, Any]) -> tuple[Any, dict[str, float]]:
        device = self._model_device()
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        loss_mask = batch["loss_mask"].to(device)
        attn_mask = batch["attention_mask"].to(device)
        out = self.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        logits = out.logits if hasattr(out, "logits") else out[0]
        loss = compute_sft_loss(
            logits,
            labels,
            loss_mask,
            loss_type=self.config.loss_type,
        )
        active = int((labels[:, 1:].ne(-100) & loss_mask[:, 1:].bool()).sum().item())
        return loss, {"loss": float(loss.detach().item()), "supervised_tokens": float(active)}

    def train(self, sft_items: Sequence[Any]) -> dict[str, Any]:
        """Encode trajectories with prompt/tool_out masking and train with CE or DFT loss."""
        import torch

        pad_id = int(getattr(self.tokenizer, "pad_token_id", 0) or 0)
        encoded = []
        for item in sft_items:
            ex = _format_sft_example(
                item,
                self.tokenizer,
                max_length=self.config.max_length,
                chat_format=self.config.chat_format,
            )
            if ex is not None:
                encoded.append(ex)
        if not encoded:
            raise ValueError("No valid SFT examples produced after tokenization/masking.")

        optimizer = _build_stage4_optimizer(
            self.model,
            optim=self.config.optim,
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        self.model.train()

        history: list[dict[str, float]] = []
        bs = self.config.batch_size
        accum = self.config.gradient_accumulation_steps
        cursor = 0

        for step in range(1, self.config.max_steps + 1):
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            step_tokens = 0.0
            for _ in range(accum):
                chunk = [encoded[(cursor + i) % len(encoded)] for i in range(bs)]
                cursor += bs
                batch = _collate_sft_batch(chunk, pad_token_id=pad_id)
                loss, metrics = self.compute_batch_loss(batch)
                (loss / accum).backward()
                step_loss += metrics["loss"] / accum
                step_tokens += metrics["supervised_tokens"]

            if self.config.max_grad_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
            optimizer.step()
            history.append({"step": float(step), "loss": step_loss, "supervised_tokens": step_tokens})

        return {
            "mode": "sft",
            "sft_loss_type": self.config.loss_type,
            "steps": len(history),
            "final_loss": history[-1]["loss"],
            "loss": history[-1]["loss"],
            "history": history,
        }


def compute_grpo_advantages(
    rewards: Sequence[float],
    *,
    group_size: int,
    scale_by_std: bool = True,
) -> list[float]:
    """Normalize scalar rewards within each prompt rollout group."""
    if group_size < 1:
        raise ValueError("group_size must be >= 1.")
    advantages: list[float] = []
    for start in range(0, len(rewards), group_size):
        group = [float(r) for r in rewards[start : start + group_size]]
        mean = sum(group) / max(1, len(group))
        if not scale_by_std:
            advantages.extend([r - mean for r in group])
            continue
        var = sum((r - mean) ** 2 for r in group) / max(1, len(group))
        std = math.sqrt(var)
        if std < 1e-8:
            advantages.extend([0.0] * len(group))
        else:
            advantages.extend([(r - mean) / (std + 1e-6) for r in group])
    return advantages


def compute_token_entropy(logits: Any, *, chunk_size: int = 1024) -> Any:
    """Compute chunked FP32 per-token Shannon entropy ``-sum_v p_v log p_v`` with shape ``logits.shape[:-1]``."""
    import torch
    import torch.nn.functional as F

    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")
    orig_shape = logits.shape[:-1]
    vocab = int(logits.shape[-1])
    flat = logits.reshape(-1, vocab)
    out = torch.empty((flat.shape[0],), device=flat.device, dtype=torch.float32)
    step = int(chunk_size)
    for start in range(0, flat.shape[0], step):
        stop = min(start + step, flat.shape[0])
        log_p = F.log_softmax(flat[start:stop].float(), dim=-1)
        ent = (-(log_p.exp() * log_p).sum(dim=-1)).clamp(min=0.0)
        out[start:stop] = ent
    return out.reshape(orig_shape)


def _compute_grpo_surrogate_from_masks(
    cur_lp: Any,
    old_lp: Any,
    adv_seq: Any,
    adv_tok: Any,
    base_mask: Any,
    active_mask: Any,
    w_is: Any,
    *,
    loss_type: GRPOLossType,
    importance_sampling_level: ImportanceSamplingLevel,
    clip_low: float,
    clip_high: float,
    max_completion_length: int | None,
    sapo_temperature_pos: float,
    sapo_temperature_neg: float,
    global_token_denom: float | None = None,
    global_seq_denom: float | None = None,
) -> Any:
    import torch

    zeros = torch.zeros_like(cur_lp)
    safe_cur = torch.where(base_mask, cur_lp, zeros)
    safe_old = torch.where(base_mask, old_lp, zeros)

    m_f = active_mask.float()
    if int(active_mask.sum().item()) == 0:
        return safe_cur.sum() * 0.0

    base_f = base_mask.float()
    delta = torch.where(base_mask, safe_cur - safe_old, zeros)
    if importance_sampling_level == "sequence":
        seq_len = base_f.sum(dim=-1, keepdim=True).clamp(min=1.0)
        seq_log_ratio = delta.sum(dim=-1, keepdim=True) / seq_len
        s_seq = torch.exp(torch.clamp(seq_log_ratio, -20.0, 20.0))
        ratio = s_seq.expand_as(cur_lp)
    else:
        s_seq = None
        ratio = torch.exp(torch.clamp(delta, -20.0, 20.0))

    seq_eff_len = m_f.sum(dim=-1)
    active_seq_mask = seq_eff_len > 0
    b_act = (
        float(global_seq_denom)
        if global_seq_denom is not None
        else active_seq_mask.float().sum().clamp(min=1.0)
    )
    n_tok = (
        float(global_token_denom)
        if global_token_denom is not None
        else m_f.sum().clamp(min=1.0)
    )
    clip_lo = 1.0 - float(clip_low)
    clip_hi = 1.0 + float(clip_high)

    if loss_type == "dapo":
        clipped = torch.clamp(ratio, clip_lo, clip_hi)
        tok_loss = -torch.minimum(ratio * adv_tok, clipped * adv_tok)
        return torch.where(active_mask, w_is * tok_loss, zeros).sum() / n_tok
    if loss_type == "grpo":
        clipped = torch.clamp(ratio, clip_lo, clip_hi)
        tok_loss = -torch.minimum(ratio * adv_tok, clipped * adv_tok)
        per_seq = torch.where(active_mask, w_is * tok_loss, zeros).sum(dim=-1) / seq_eff_len.clamp(min=1.0)
        return torch.where(active_seq_mask, per_seq, torch.zeros_like(per_seq)).sum() / b_act
    if loss_type == "dr_grpo":
        clipped = torch.clamp(ratio, clip_lo, clip_hi)
        tok_loss = -torch.minimum(ratio * adv_tok, clipped * adv_tok)
        max_len = int(max_completion_length) if max_completion_length is not None else int(cur_lp.shape[1])
        if max_len < 1:
            raise ValueError(f"max_completion_length must be >= 1, got {max_len}.")
        denom = max(1.0, float(b_act) * float(max_len)) if isinstance(b_act, float) else (b_act * float(max_len)).clamp(min=1.0)
        return torch.where(active_mask, w_is * tok_loss, zeros).sum() / denom
    if loss_type == "cispo":
        clipped_weight = torch.clamp(ratio, clip_lo, clip_hi).detach()
        tok_loss = -clipped_weight * adv_tok * safe_cur
        return torch.where(active_mask, w_is * tok_loss, zeros).sum() / n_tok
    if loss_type == "sapo":
        tau = torch.where(
            adv_tok > 0.0,
            torch.full_like(adv_tok, float(sapo_temperature_pos)),
            torch.full_like(adv_tok, float(sapo_temperature_neg)),
        )
        soft_coef = (4.0 / tau) * torch.sigmoid(tau * (ratio - 1.0))
        tok_loss = -soft_coef * adv_tok
        return torch.where(active_mask, w_is * tok_loss, zeros).sum() / n_tok
    if loss_type == "luspo":
        assert s_seq is not None
        s_1d = s_seq.squeeze(-1)
        s_clipped = torch.clamp(s_1d, clip_lo, clip_hi)
        seq_surr = -torch.minimum(s_1d * adv_seq, s_clipped * adv_seq)
        weighted_len = torch.where(active_mask, w_is, zeros).sum(dim=-1)
        seq_term = weighted_len * seq_surr
        return torch.where(active_seq_mask, seq_term, torch.zeros_like(seq_term)).sum() / b_act
    raise ValueError(f"Unsupported GRPO loss_type={loss_type!r}.")


def compute_grpo_policy_loss(
    cur_tok_logps: Any,
    old_tok_logps: Any,
    advantages: Any,
    valid_mask: Any,
    *,
    loss_type: GRPOLossType = "dapo",
    importance_sampling_level: ImportanceSamplingLevel = "token",
    clip_low: float = 0.20,
    clip_high: float = 0.28,
    max_completion_length: int | None = None,
    sapo_temperature_pos: float = 1.0,
    sapo_temperature_neg: float = 1.05,
    token_entropies: Any | None = None,
    entropy_mask_top_rho: float | None = None,
    rollout_tok_logps: Any | None = None,
    is_mismatch_mode: ISMismatchMode = "none",
    is_clip_min: float = 0.5,
    is_clip_max: float = 2.0,
    off_policy_mask_threshold: float | None = None,
    return_metrics: bool = False,
) -> Any:
    """Compute TRL-2026 GRPO policy loss across 6 modes with OPSM, top-rho entropy, and IS mismatch."""
    import torch

    _validate_grpo_loss_options(
        loss_type=loss_type,
        importance_sampling_level=importance_sampling_level,
        clip_low=clip_low,
        clip_high=clip_high,
        sapo_temperature_pos=sapo_temperature_pos,
        sapo_temperature_neg=sapo_temperature_neg,
        entropy_mask_top_rho=entropy_mask_top_rho,
        is_mismatch_mode=is_mismatch_mode,
        is_clip_min=is_clip_min,
        is_clip_max=is_clip_max,
        off_policy_mask_threshold=off_policy_mask_threshold,
    )

    if cur_tok_logps.ndim != 2:
        raise ValueError(f"cur_tok_logps must be 2D [B, T], got shape {tuple(cur_tok_logps.shape)}.")
    if old_tok_logps.shape != cur_tok_logps.shape or valid_mask.shape != cur_tok_logps.shape:
        raise ValueError(
            "cur_tok_logps, old_tok_logps, and valid_mask must share shape [B, T]: "
            f"got {tuple(cur_tok_logps.shape)}, {tuple(old_tok_logps.shape)}, {tuple(valid_mask.shape)}."
        )

    bsz, seq_len = int(cur_tok_logps.shape[0]), int(cur_tok_logps.shape[1])
    cur_lp = cur_tok_logps.float()
    old_lp = old_tok_logps.detach().to(device=cur_lp.device, dtype=torch.float32)
    base_mask = valid_mask.to(device=cur_lp.device, dtype=torch.bool)
    zeros = torch.zeros_like(cur_lp)
    safe_cur_lp = torch.where(base_mask, cur_lp, zeros)
    safe_old_lp = torch.where(base_mask, old_lp, zeros)
    m = base_mask.clone()

    adv_t = (
        advantages.to(device=cur_lp.device, dtype=torch.float32)
        if isinstance(advantages, torch.Tensor)
        else torch.as_tensor(advantages, device=cur_lp.device, dtype=torch.float32)
    )
    if adv_t.ndim == 1:
        if adv_t.shape[0] != bsz:
            raise ValueError(f"advantages length {adv_t.shape[0]} != batch size {bsz}.")
        adv_seq = adv_t
        adv_tok = adv_t.unsqueeze(-1).expand(bsz, seq_len)
    elif adv_t.ndim == 2 and adv_t.shape == (bsz, 1):
        adv_seq = adv_t.squeeze(-1)
        adv_tok = adv_t.expand(bsz, seq_len)
    elif adv_t.ndim == 2 and adv_t.shape == (bsz, seq_len):
        adv_tok = adv_t
        denom_adv = base_mask.float().sum(dim=-1).clamp(min=1.0)
        adv_seq = torch.where(base_mask, adv_t, zeros).sum(dim=-1) / denom_adv
    else:
        raise ValueError(
            f"advantages must have shape [B], [B, 1], or [B, T], got {tuple(adv_t.shape)}."
        )

    masked_off_policy_seqs = 0
    if off_policy_mask_threshold is not None:
        seq_cnt = m.sum(dim=-1).clamp(min=1).float()
        opsm_delta = torch.where(m, safe_old_lp - safe_cur_lp.detach(), zeros)
        seq_div = opsm_delta.sum(dim=-1) / seq_cnt
        opsm_mask_seq = (adv_seq < 0.0) & (seq_div > float(off_policy_mask_threshold)) & (m.sum(dim=-1) > 0)
        masked_off_policy_seqs = int(opsm_mask_seq.sum().item())
        m = m & (~opsm_mask_seq).unsqueeze(-1)

    entropy_kept_tokens = int(m.sum().item())
    if entropy_mask_top_rho is not None:
        if token_entropies is None:
            raise ValueError("token_entropies is required when entropy_mask_top_rho is set.")
        if token_entropies.shape != cur_lp.shape:
            raise ValueError(
                f"token_entropies shape {tuple(token_entropies.shape)} must match {tuple(cur_lp.shape)}."
            )
        n_act = int(m.sum().item())
        if n_act > 0:
            k = max(1, min(n_act, math.ceil(float(entropy_mask_top_rho) * n_act)))
            ent = token_entropies.detach().to(device=cur_lp.device, dtype=torch.float32)
            ent_flat = torch.where(m, ent, torch.full_like(ent, float("-inf"))).reshape(-1)
            _, top_idx = torch.topk(ent_flat, k=k, largest=True, sorted=False)
            top_mask_flat = torch.zeros_like(ent_flat, dtype=torch.bool)
            top_mask_flat.scatter_(0, top_idx, True)
            m = m & top_mask_flat.view_as(m)
        entropy_kept_tokens = int(m.sum().item())

    w_is = torch.ones_like(cur_lp, dtype=torch.float32)
    is_masked_tokens = 0
    if is_mismatch_mode != "none":
        if rollout_tok_logps is not None:
            if rollout_tok_logps.shape != cur_lp.shape:
                raise ValueError(
                    f"rollout_tok_logps shape {tuple(rollout_tok_logps.shape)} must match {tuple(cur_lp.shape)}."
                )
            rollout_lp = rollout_tok_logps.detach().to(device=cur_lp.device, dtype=torch.float32)
            safe_rollout_lp = torch.where(m, rollout_lp, zeros)
            delta_is = torch.where(m, safe_old_lp - safe_rollout_lp, zeros)
        else:
            delta_is = torch.where(m, safe_cur_lp.detach() - safe_old_lp, zeros)

        if is_mismatch_mode == "token_mask":
            rho_is = torch.exp(torch.clamp(delta_is, -20.0, 20.0))
            in_bounds = (rho_is >= float(is_clip_min)) & (rho_is <= float(is_clip_max))
            is_masked_tokens = int((m & ~in_bounds).sum().item())
            w_is = torch.where(in_bounds, rho_is, torch.zeros_like(rho_is)).detach()
            m = m & in_bounds
        elif is_mismatch_mode == "sequence_truncate":
            rho_is_seq = torch.exp(torch.clamp(delta_is.sum(dim=-1), -20.0, 20.0))
            w_is_seq = torch.clamp(rho_is_seq, float(is_clip_min), float(is_clip_max)).detach()
            w_is = w_is_seq.unsqueeze(-1).expand_as(cur_lp)

    active_tokens = int(m.sum().item())
    if active_tokens == 0:
        loss = safe_cur_lp.sum() * 0.0
    else:
        loss = _compute_grpo_surrogate_from_masks(
            safe_cur_lp,
            safe_old_lp,
            adv_seq,
            adv_tok,
            base_mask,
            m,
            w_is,
            loss_type=loss_type,
            importance_sampling_level=importance_sampling_level,
            clip_low=clip_low,
            clip_high=clip_high,
            max_completion_length=max_completion_length,
            sapo_temperature_pos=sapo_temperature_pos,
            sapo_temperature_neg=sapo_temperature_neg,
        )

    if return_metrics:
        return loss, {
            "active_tokens": float(active_tokens),
            "masked_off_policy_seqs": float(masked_off_policy_seqs),
            "entropy_kept_tokens": float(entropy_kept_tokens),
            "is_masked_tokens": float(is_masked_tokens),
        }
    return loss


def _encode_trace_tensors(trace: ToolLoopTrace, device: Any) -> tuple[Any, Any, Any] | None:
    import torch

    if not trace.response_token_ids or sum(trace.response_loss_mask) == 0:
        return None
    full_ids = list(trace.prompt_token_ids) + list(trace.response_token_ids)
    full_labels = [-100] * len(trace.prompt_token_ids) + [
        tok if m == 1 else -100
        for tok, m in zip(trace.response_token_ids, trace.response_loss_mask, strict=True)
    ]
    full_mask = [0] * len(trace.prompt_token_ids) + list(trace.response_loss_mask)
    inp = torch.tensor([full_ids], dtype=torch.long, device=device)
    lbl = torch.tensor([full_labels], dtype=torch.long, device=device)
    msk = torch.tensor([full_mask], dtype=torch.long, device=device)
    return inp, lbl, msk


def _align_rollout_logps_to_shifted(
    rollout_logps: Sequence[float] | None,
    old_tok_logps: Any,
    valid_mask: Any,
    trace: ToolLoopTrace,
) -> Any | None:
    import torch

    if rollout_logps is None:
        return None
    vals = [float(v) for v in rollout_logps]
    if not vals:
        return None
    aligned = old_tok_logps.detach().clone()
    total_len = int(valid_mask.shape[1])
    valid_indices = torch.nonzero(valid_mask[0], as_tuple=False).squeeze(-1)
    n_valid = int(valid_indices.numel())
    if len(vals) == total_len:
        aligned[0] = torch.tensor(vals, device=aligned.device, dtype=aligned.dtype)
        return aligned
    if len(vals) == n_valid:
        aligned[0, valid_indices] = torch.tensor(vals, device=aligned.device, dtype=aligned.dtype)
        return aligned
    prompt_len = len(trace.prompt_token_ids)
    resp_len = len(trace.response_token_ids)
    if len(vals) == resp_len and prompt_len >= 1 and (prompt_len - 1 + resp_len) <= total_len:
        aligned[0, prompt_len - 1 : prompt_len - 1 + resp_len] = torch.tensor(
            vals, device=aligned.device, dtype=aligned.dtype
        )
        return aligned
    take = min(len(vals), n_valid)
    if take > 0:
        aligned[0, valid_indices[:take]] = torch.tensor(vals[:take], device=aligned.device, dtype=aligned.dtype)
    return aligned


class ToolGRPOTrainer:
    """Verifiable Tool-GRPO trainer supporting TRL-2026 6-mode losses over ``ToolLoopRunner`` rollouts."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        config: GRPOConfig | None = None,
        ref_model: Any | None = None,
    ) -> None:
        self.config = config or GRPOConfig()
        self.model, self.device, self.dtype = prepare_qna_model_for_device(
            model,
            device=self.config.device,
            dtype=self.config.dtype,
            gradient_checkpointing=self.config.gradient_checkpointing,
        )
        self.tokenizer = tokenizer
        self.ref_model = ref_model
        if self.ref_model is not None:
            self.ref_model.eval()
            self.ref_model = self.ref_model.to(device=self.device, dtype=self.dtype)
            for p in self.ref_model.parameters():
                p.requires_grad_(False)

    def _model_device(self) -> Any:
        import torch

        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return getattr(self, "device", torch.device("cpu"))

    def _sample_group(
        self,
        item: Mapping[str, Any],
        runner: ToolLoopRunner,
    ) -> tuple[list[ToolLoopTrace], list[RolloutScore], list[float], bool]:
        backend = build_mock_search_backend_for_item(item)
        traces: list[ToolLoopTrace] = []
        scores: list[RolloutScore] = []
        for _ in range(self.config.group_size):
            trace = runner.run(str(item["prompt"]), search_backend=backend)
            traces.append(trace)
            scores.append(
                score_tool_rollout(
                    item, trace, overlong_penalty=self.config.overlong_penalty
                )
            )
        rewards = [s.reward for s in scores]
        advs = compute_grpo_advantages(
            rewards,
            group_size=self.config.group_size,
            scale_by_std=(self.config.loss_type != "dr_grpo"),
        )
        has_variance = (max(rewards) - min(rewards)) >= 1e-8
        return traces, scores, advs, has_variance

    def _update_from_kept_rollouts(
        self,
        kept_entries: Sequence[tuple[ToolLoopTrace, float, Sequence[float] | None]],
        optimizer: Any,
    ) -> tuple[float, int, dict[str, float]]:
        import torch

        device = self._model_device()
        prepared: list[dict[str, Any]] = []
        total_supervised_tokens = 0
        need_entropy = self.config.entropy_mask_top_rho is not None

        with torch.no_grad():
            for trace, adv, rollout_lps in kept_entries:
                tensors = _encode_trace_tensors(trace, device)
                if tensors is None:
                    continue
                inp, lbl, msk = tensors
                old_out = self.model(input_ids=inp, use_cache=False)
                old_logits = old_out.logits if hasattr(old_out, "logits") else old_out[0]
                old_tok_logps, valid_mask = _compute_masked_token_logps_and_mask(
                    old_logits, lbl, msk
                )
                tok_count = int(valid_mask.sum().item())
                if tok_count == 0:
                    continue
                ent = compute_token_entropy(old_logits[:, :-1, :]).detach() if need_entropy else None
                aligned_rollout = _align_rollout_logps_to_shifted(
                    rollout_lps, old_tok_logps, valid_mask, trace
                )
                prepared.append(
                    {
                        "inp": inp,
                        "lbl": lbl,
                        "msk": msk,
                        "old_tok_logps": old_tok_logps.detach(),
                        "valid_mask": valid_mask,
                        "active_mask": valid_mask.clone(),
                        "adv": float(adv),
                        "tok_count": tok_count,
                        "ent": ent,
                        "rollout_tok_logps": aligned_rollout,
                        "w_is": torch.ones_like(old_tok_logps, dtype=torch.float32),
                    }
                )
                total_supervised_tokens += tok_count

        masked_off_policy_seqs = 0
        entropy_kept_tokens = total_supervised_tokens
        is_masked_tokens = 0

        if prepared:
            # 1. OPSM (if rollout_tok_logps differs from old_tok_logps, check divergence against behavior policy;
            #    for sync single-step updates cur_lp == old_lp so divergence is 0 unless old != behavior).
            if self.config.off_policy_mask_threshold is not None:
                thresh = float(self.config.off_policy_mask_threshold)
                for entry in prepared:
                    m = entry["active_mask"]
                    if entry["rollout_tok_logps"] is not None:
                        seq_cnt = m.sum(dim=-1).clamp(min=1).float()
                        seq_div = (
                            (entry["rollout_tok_logps"] - entry["old_tok_logps"]) * m.float()
                        ).sum(dim=-1) / seq_cnt
                        if entry["adv"] < 0.0 and float(seq_div.item()) > thresh:
                            entry["active_mask"] = torch.zeros_like(m, dtype=torch.bool)
                            masked_off_policy_seqs += 1

            # 2. Batch-global top-rho entropy selection across all prepared rollouts.
            if self.config.entropy_mask_top_rho is not None:
                rho = float(self.config.entropy_mask_top_rho)
                flat_parts = []
                lengths: list[int] = []
                total_act = 0
                for entry in prepared:
                    m = entry["active_mask"]
                    ent = entry["ent"]
                    total_act += int(m.sum().item())
                    part = torch.where(m, ent, torch.full_like(ent, float("-inf"))).reshape(-1)
                    flat_parts.append(part)
                    lengths.append(int(part.numel()))
                if total_act > 0:
                    all_ent = torch.cat(flat_parts, dim=0)
                    k = max(1, min(total_act, math.ceil(rho * total_act)))
                    _, top_idx = torch.topk(all_ent, k=k, largest=True, sorted=False)
                    top_flat = torch.zeros_like(all_ent, dtype=torch.bool)
                    top_flat.scatter_(0, top_idx, True)
                    offset = 0
                    for entry, seg_len in zip(prepared, lengths, strict=True):
                        seg_mask = top_flat[offset : offset + seg_len].view_as(entry["active_mask"])
                        entry["active_mask"] = entry["active_mask"] & seg_mask
                        offset += seg_len
                entropy_kept_tokens = sum(int(e["active_mask"].sum().item()) for e in prepared)

            # 3. Training-inference IS mismatch weighting/masking.
            if self.config.is_mismatch_mode != "none":
                for entry in prepared:
                    m = entry["active_mask"]
                    old_lp = entry["old_tok_logps"]
                    rollout_lp = entry["rollout_tok_logps"]
                    if rollout_lp is not None:
                        delta_is = (old_lp - rollout_lp) * m.float()
                    else:
                        delta_is = torch.zeros_like(old_lp)
                    if self.config.is_mismatch_mode == "token_mask":
                        rho_is = torch.exp(torch.clamp(delta_is, -20.0, 20.0))
                        in_bounds = (rho_is >= float(self.config.is_clip_min)) & (
                            rho_is <= float(self.config.is_clip_max)
                        )
                        is_masked_tokens += int((m & ~in_bounds).sum().item())
                        entry["w_is"] = torch.where(in_bounds, rho_is, torch.zeros_like(rho_is)).detach()
                        entry["active_mask"] = m & in_bounds
                    elif self.config.is_mismatch_mode == "sequence_truncate":
                        rho_is_seq = torch.exp(torch.clamp(delta_is.sum(dim=-1), -20.0, 20.0))
                        w_seq = torch.clamp(
                            rho_is_seq, float(self.config.is_clip_min), float(self.config.is_clip_max)
                        ).detach()
                        entry["w_is"] = w_seq.unsqueeze(-1).expand_as(old_lp)

        total_active_tokens = sum(int(e["active_mask"].sum().item()) for e in prepared)
        num_active_seqs = sum(1 for e in prepared if int(e["active_mask"].sum().item()) > 0)

        self.model.train()
        optimizer.zero_grad(set_to_none=True)

        total_loss_sum = 0.0
        used_rollouts = 0
        if total_active_tokens > 0 and num_active_seqs > 0:
            for entry in prepared:
                eff_mask = entry["active_mask"]
                if int(eff_mask.sum().item()) == 0:
                    continue
                inp = entry["inp"]
                lbl = entry["lbl"]
                msk = entry["msk"]
                old_tok_logps = entry["old_tok_logps"]
                valid_mask = entry["valid_mask"]
                adv = entry["adv"]

                out = self.model(input_ids=inp, use_cache=False)
                logits = out.logits if hasattr(out, "logits") else out[0]
                cur_tok_logps, _ = _compute_masked_token_logps_and_mask(logits, lbl, msk)

                adv_seq = torch.tensor([adv], device=device, dtype=torch.float32)
                adv_tok = adv_seq.unsqueeze(-1).expand_as(cur_tok_logps)
                pg_loss = _compute_grpo_surrogate_from_masks(
                    cur_tok_logps.float(),
                    old_tok_logps.float(),
                    adv_seq,
                    adv_tok,
                    valid_mask,
                    eff_mask,
                    entry["w_is"],
                    loss_type=self.config.loss_type,
                    importance_sampling_level=self.config.importance_sampling_level,
                    clip_low=self.config.clip_low,
                    clip_high=self.config.clip_high,
                    max_completion_length=self.config.max_new_tokens,
                    sapo_temperature_pos=self.config.sapo_temperature_pos,
                    sapo_temperature_neg=self.config.sapo_temperature_neg,
                    global_token_denom=float(total_active_tokens),
                    global_seq_denom=float(num_active_seqs),
                )
                norm_loss = pg_loss

                if self.ref_model is not None and self.config.kl_beta > 0.0:
                    with torch.no_grad():
                        ref_dev = next(self.ref_model.parameters()).device
                        ref_out = self.ref_model(input_ids=inp.to(ref_dev), use_cache=False)
                        ref_logits = ref_out.logits if hasattr(ref_out, "logits") else ref_out[0]
                        ref_tok_logps, _ = _compute_masked_token_logps_and_mask(
                            ref_logits, lbl.to(ref_dev), msk.to(ref_dev)
                        )
                        ref_tok_logps = ref_tok_logps.to(device)
                    kl_tok = ((cur_tok_logps - ref_tok_logps).pow(2)) * valid_mask.float()
                    norm_loss = norm_loss + (
                        float(self.config.kl_beta) * kl_tok.sum() / float(max(1, total_supervised_tokens))
                    )

                norm_loss.backward()
                total_loss_sum += float(norm_loss.detach().item())
                used_rollouts += 1

            if used_rollouts > 0:
                if self.config.max_grad_norm > 0.0:
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                optimizer.step()

        extra_metrics = {
            "masked_off_policy_seqs": float(masked_off_policy_seqs),
            "entropy_kept_tokens": float(entropy_kept_tokens),
            "is_masked_tokens": float(is_masked_tokens),
        }
        return total_loss_sum, used_rollouts, extra_metrics

    def step(
        self,
        items: Sequence[Mapping[str, Any]],
        optimizer: Any,
        *,
        runner: ToolLoopRunner | None = None,
    ) -> dict[str, float]:
        """Sample G rollouts per prompt, apply TRL-2026 GRPO/DAPO policy loss, and update policy."""
        active_runner = runner or ToolLoopRunner(
            self.model,
            self.tokenizer,
            max_new_tokens=self.config.max_new_tokens,
            max_tool_hops=self.config.max_tool_hops,
            temperature=self.config.temperature,
            compile_decode=self.config.compile_decode,
            chat_format=self.config.chat_format,
        )

        all_traces: list[ToolLoopTrace] = []
        all_scores: list[RolloutScore] = []
        kept_entries: list[tuple[ToolLoopTrace, float, Sequence[float] | None]] = []
        skipped_groups = 0

        for item in items:
            traces, scores, advs, has_variance = self._sample_group(item, active_runner)
            all_traces.extend(traces)
            all_scores.extend(scores)
            if self.config.dynamic_sampling and not has_variance:
                skipped_groups += 1
                continue
            for tr, adv in zip(traces, advs, strict=True):
                kept_entries.append((tr, adv, None))

        rewards = [s.reward for s in all_scores]
        total_loss_sum, used_rollouts, extra_metrics = self._update_from_kept_rollouts(
            kept_entries, optimizer
        )

        return {
            "loss": total_loss_sum,
            "mean_reward": sum(rewards) / max(1, len(rewards)),
            "format_valid_rate": sum(1 for s in all_scores if s.grade.syntax_valid) / max(1, len(all_scores)),
            "accuracy": sum(1 for s in all_scores if s.grade.passed) / max(1, len(all_scores)),
            "rollouts": float(len(all_traces)),
            "kept_rollouts": float(used_rollouts),
            "skipped_groups": float(skipped_groups),
            **extra_metrics,
        }

    def step_from_buffer(
        self,
        buffer: Any,
        optimizer: Any,
        *,
        batch_size: int | None = None,
        timeout: float = 5.0,
    ) -> dict[str, float]:
        """Consume rollouts from an ``AsyncRolloutBuffer``, update policy, and advance policy version."""
        target_batch = int(batch_size) if batch_size is not None else int(self.config.group_size)
        rollout_items = buffer.get_batch(target_batch, timeout=timeout)
        if not rollout_items:
            return {
                "loss": 0.0,
                "mean_reward": 0.0,
                "format_valid_rate": 0.0,
                "accuracy": 0.0,
                "rollouts": 0.0,
                "kept_rollouts": 0.0,
                "skipped_groups": 0.0,
                "masked_off_policy_seqs": 0.0,
                "entropy_kept_tokens": 0.0,
                "is_masked_tokens": 0.0,
                "buffer_policy_version": float(buffer.policy_version),
                "stale_rollouts": 0.0,
            }

        all_scores: list[RolloutScore] = []
        grouped: dict[str, list[tuple[Any, RolloutScore]]] = {}
        for r_item in rollout_items:
            sc = r_item.score
            if sc is None:
                sc = score_tool_rollout(
                    r_item.item, r_item.trace, overlong_penalty=self.config.overlong_penalty
                )
            all_scores.append(sc)
            grouped.setdefault(str(r_item.prompt_id), []).append((r_item, sc))

        groups: list[list[tuple[Any, RolloutScore]]] = list(grouped.values())
        if all(len(g) == 1 for g in groups) and len(groups) >= 2:
            groups = [[entry for g in groups for entry in g]]

        kept_entries: list[tuple[ToolLoopTrace, float, Sequence[float] | None]] = []
        skipped_groups = 0
        for group in groups:
            g_rewards = [sc.reward for _, sc in group]
            has_variance = (max(g_rewards) - min(g_rewards)) >= 1e-8
            if self.config.dynamic_sampling and not has_variance:
                skipped_groups += 1
                continue
            g_advs = compute_grpo_advantages(
                g_rewards,
                group_size=len(g_rewards),
                scale_by_std=(self.config.loss_type != "dr_grpo"),
            )
            for (r_item, _sc), adv in zip(group, g_advs, strict=True):
                kept_entries.append((r_item.trace, adv, r_item.rollout_logps))

        total_loss_sum, used_rollouts, extra_metrics = self._update_from_kept_rollouts(
            kept_entries, optimizer
        )
        if used_rollouts > 0:
            buffer.advance_policy_version(purge_stale=True)

        rewards = [s.reward for s in all_scores]
        return {
            "loss": total_loss_sum,
            "mean_reward": sum(rewards) / max(1, len(rewards)),
            "format_valid_rate": sum(1 for s in all_scores if s.grade.syntax_valid) / max(1, len(all_scores)),
            "accuracy": sum(1 for s in all_scores if s.grade.passed) / max(1, len(all_scores)),
            "rollouts": float(len(rollout_items)),
            "kept_rollouts": float(used_rollouts),
            "skipped_groups": float(skipped_groups),
            **extra_metrics,
            "buffer_policy_version": float(buffer.policy_version),
            "stale_rollouts": float(sum(1 for r in rollout_items if getattr(r, "is_stale", False))),
        }

    def train(
        self,
        items: Sequence[Mapping[str, Any]],
        *,
        runner: ToolLoopRunner | None = None,
    ) -> dict[str, Any]:
        """Run ``config.max_steps`` verifiable DAPO/GRPO updates with dynamic sampling."""
        if not items:
            raise ValueError("GRPO requires at least one verifiable prompt item.")
        optimizer = _build_stage4_optimizer(
            self.model,
            optim=self.config.optim,
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        history: list[dict[str, float]] = []
        cursor = 0
        max_attempts = max(1, len(items) * self.config.max_candidate_multiplier) if self.config.dynamic_sampling else 1
        for step_idx in range(1, self.config.max_steps + 1):
            last_metrics: dict[str, float] | None = None
            for _attempt in range(min(max_attempts, len(items))):
                item = items[cursor % len(items)]
                cursor += 1
                last_metrics = self.step([item], optimizer, runner=runner)
                if last_metrics["kept_rollouts"] > 0.0 or not self.config.dynamic_sampling:
                    break
            assert last_metrics is not None
            history.append({"step": float(step_idx), **last_metrics})
        return {
            "mode": "grpo",
            "loss_type": self.config.loss_type,
            "steps": len(history),
            "final_loss": history[-1]["loss"],
            "final_mean_reward": history[-1]["mean_reward"],
            "history": history,
        }


def assert_no_privileged_leak(
    student_prompt: str,
    privileged_context: str,
    *,
    gold_answer: str | None = None,
) -> None:
    """Guard hook ensuring privileged feedback / gold answers never leak into student inputs."""
    ctx = privileged_context.strip()
    if ctx and ctx in student_prompt:
        raise ValueError(
            "SDPO leakage guard: privileged_context appeared inside student_prompt."
        )
    if gold_answer is not None:
        gold = str(gold_answer).strip()
        if len(gold) >= 6 and gold in student_prompt:
            raise ValueError(
                "SDPO leakage guard: gold answer appeared inside student_prompt."
            )


def compute_iw_opd_prefix_weights(
    student_tok_logps: Any,
    teacher_tok_logps: Any,
    valid_mask: Any,
    *,
    alpha: float = 0.5,
    clip_min: float = 0.05,
    clip_max: float = 10.0,
) -> Any:
    """Compute strictly causal, tempered, clipped, self-normalized IW-OPD prefix importance weights."""
    import torch

    if not (0.0 < float(alpha) <= 1.0):
        raise ValueError(f"alpha must be in (0, 1], got {alpha}.")
    if not (0.0 < float(clip_min) < float(clip_max)):
        raise ValueError(
            f"clip_min and clip_max must satisfy 0 < clip_min < clip_max, got ({clip_min}, {clip_max})."
        )
    if student_tok_logps.shape != teacher_tok_logps.shape or student_tok_logps.shape != valid_mask.shape:
        raise ValueError(
            "student_tok_logps, teacher_tok_logps, and valid_mask must share shape: "
            f"got {tuple(student_tok_logps.shape)}, {tuple(teacher_tok_logps.shape)}, {tuple(valid_mask.shape)}."
        )

    with torch.no_grad():
        s_lp = student_tok_logps.detach().float()
        t_lp = teacher_tok_logps.detach().to(device=s_lp.device, dtype=torch.float32)
        m_bool = valid_mask.to(device=s_lp.device, dtype=torch.bool)
        zeros = torch.zeros_like(s_lp)
        safe_s = torch.where(m_bool, s_lp, zeros)
        safe_t = torch.where(m_bool, t_lp, zeros)
        delta = torch.where(m_bool, safe_t - safe_s, zeros)
        # Strictly causal exclusive prefix cumsum: S_{i,t} = sum_{j < t} delta_{i,j}.
        prefix = torch.cumsum(delta, dim=-1) - delta
        raw_w = torch.exp(torch.clamp(float(alpha) * prefix, -20.0, 20.0))
        clipped_w = torch.where(m_bool, torch.clamp(raw_w, float(clip_min), float(clip_max)), zeros)
        seq_count = m_bool.float().sum(dim=-1, keepdim=True).clamp(min=1.0)
        seq_mean = (clipped_w.sum(dim=-1, keepdim=True) / seq_count).clamp(min=1e-12)
        return torch.where(m_bool, clipped_w / seq_mean, zeros)


def _chunked_exopd_loss(
    s_logits: Any,
    t_logits: Any,
    valid_mask: Any,
    *,
    ref_logits: Any | None = None,
    exopd_lambda: float = 1.0,
    kl_mode: str = "reverse_kl",
    jsd_alpha: float = 0.5,
    chunk_size: int = 1024,
    token_weights: Any | None = None,
) -> tuple[Any, float]:
    """Compute chunked OPD / ExOPD / IW-OPD loss without materializing full ``[B, T, V]`` FP32 tensors.

    Implements per-token ExOPD cost:
        ``C_t = (log pi_theta - log pi_T) - (lambda - 1) * (log pi_T - log pi_ref)``
    Under ``kl_mode='reverse_kl'`` (default), returns ``E_{pi_theta}[C_t]`` averaged over
    valid supervised tokens and the mean reward correction ``E_{pi_theta}[log pi_T - log pi_ref]``.
    """
    import torch
    import torch.nn.functional as F
    from trainlm.tasks.chunked_loss import _topk_divergence_terms

    s_flat = s_logits[:, :-1, :].reshape(-1, s_logits.shape[-1])
    t_flat = t_logits[:, :-1, :].reshape(-1, t_logits.shape[-1])
    r_flat = ref_logits[:, :-1, :].reshape(-1, ref_logits.shape[-1]) if ref_logits is not None else None
    m_flat = valid_mask.reshape(-1).to(dtype=torch.float32)
    w_flat = (
        token_weights.detach().reshape(-1).to(device=s_flat.device, dtype=torch.float32)
        if token_weights is not None
        else None
    )

    lam = float(exopd_lambda)
    if abs(lam - 1.0) > 1e-12 and r_flat is None:
        raise ValueError("ref_model (ref_logits) is required when exopd_lambda != 1.0.")

    step = max(1, int(chunk_size))
    loss_sum = s_flat.new_zeros((), dtype=torch.float32)
    reward_sum = 0.0
    zeros_cache: dict[int, Any] = {}

    for start in range(0, s_flat.shape[0], step):
        stop = min(start + step, s_flat.shape[0])
        m_c = m_flat[start:stop]
        if float(m_c.sum().item()) == 0.0:
            continue
        eff_m = m_c * w_flat[start:stop] if w_flat is not None else m_c
        s_c = s_flat[start:stop].float()
        t_c = t_flat[start:stop].to(device=s_c.device).float()
        s_logp = F.log_softmax(s_c, dim=-1)
        with torch.no_grad():
            t_logp = F.log_softmax(t_c, dim=-1)
            p_k = t_logp.exp()
        q_k = s_logp.exp()
        z = zeros_cache.get(stop - start)
        if z is None:
            z = s_c.new_zeros((stop - start,), dtype=torch.float32)
            zeros_cache[stop - start] = z

        tok_div = _topk_divergence_terms(
            p_k,
            t_logp,
            q_k,
            s_logp,
            z,
            z,
            kl_mode=kl_mode,
            alpha=jsd_alpha,
            beta=1.0,
        )
        if abs(lam - 1.0) > 1e-12 and r_flat is not None:
            with torch.no_grad():
                r_c = r_flat[start:stop].to(device=s_c.device).float()
                ref_logp = F.log_softmax(r_c, dim=-1)
                reward_diff = t_logp - ref_logp
            tok_r = (q_k * reward_diff).sum(dim=-1)
            tok_cost = tok_div - (lam - 1.0) * tok_r
            reward_sum += float((tok_r.detach() * eff_m).sum().item())
        else:
            tok_cost = tok_div
        loss_sum = loss_sum + (tok_cost * eff_m).sum()

    denom = float(m_flat.sum().clamp(min=1.0).item())
    return loss_sum, reward_sum / denom


class OnPolicyDistillationTrainer:
    """On-policy chunked KL / ExOPD / IW-OPD distillation from a frozen teacher over student rollouts."""

    def __init__(
        self,
        student_model: Any,
        teacher_model: Any,
        tokenizer: Any,
        *,
        config: OPDConfig | None = None,
        ref_model: Any | None = None,
    ) -> None:
        import torch

        self.config = config or OPDConfig()
        self.model, self.device, self.dtype = prepare_qna_model_for_device(
            student_model,
            device=self.config.device,
            dtype=self.config.dtype,
            gradient_checkpointing=self.config.gradient_checkpointing,
        )
        self.teacher_model = teacher_model
        self.ref_model = ref_model
        self.tokenizer = tokenizer
        if isinstance(self.teacher_model, torch.nn.Module):
            self.teacher_model.eval()
            teacher_dev = torch.device("cpu") if self.config.teacher_offload_to_cpu else self.device
            self.teacher_model = self.teacher_model.to(device=teacher_dev, dtype=self.dtype)
            for p in self.teacher_model.parameters():
                p.requires_grad_(False)
        if isinstance(self.ref_model, torch.nn.Module):
            self.ref_model.eval()
            ref_dev = torch.device("cpu") if self.config.teacher_offload_to_cpu else self.device
            self.ref_model = self.ref_model.to(device=ref_dev, dtype=self.dtype)
            for p in self.ref_model.parameters():
                p.requires_grad_(False)

    def _model_device(self) -> Any:
        import torch

        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return getattr(self, "device", torch.device("cpu"))

    def _module_device(self, mod: Any) -> Any:
        import torch

        try:
            return next(mod.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    def step(
        self,
        items: Sequence[Mapping[str, Any]],
        optimizer: Any,
        *,
        runner: ToolLoopRunner | None = None,
    ) -> dict[str, float]:
        """Generate student rollouts and minimize chunked KL / ExOPD / IW-OPD objective against teacher."""
        import torch

        active_runner = runner or ToolLoopRunner(
            self.model,
            self.tokenizer,
            max_new_tokens=self.config.max_new_tokens,
            max_tool_hops=self.config.max_tool_hops,
            temperature=self.config.temperature,
            compile_decode=self.config.compile_decode,
            chat_format=self.config.chat_format,
        )
        device = self._model_device()
        teacher_device = self._module_device(self.teacher_model)
        ref_device = self._module_device(self.ref_model) if self.ref_model is not None else device

        encoded_rollouts: list[tuple[Any, Any, Any, int]] = []
        total_supervised_tokens = 0
        for item in items:
            backend = build_mock_search_backend_for_item(item)
            trace = active_runner.run(str(item["prompt"]), search_backend=backend)
            tensors = _encode_trace_tensors(trace, device)
            if tensors is None:
                continue
            inp, lbl, msk = tensors
            valid_count = int((msk[:, 1:].bool() & lbl[:, 1:].ne(-100)).sum().item())
            if valid_count == 0:
                continue
            encoded_rollouts.append((inp, lbl, msk, valid_count))
            total_supervised_tokens += valid_count

        self.model.train()
        optimizer.zero_grad(set_to_none=True)
        total_kl = 0.0
        total_reward_corr = 0.0
        if total_supervised_tokens > 0:
            for inp, lbl, msk, _cnt in encoded_rollouts:
                s_out = self.model(input_ids=inp, use_cache=False)
                s_logits = s_out.logits if hasattr(s_out, "logits") else s_out[0]
                with torch.no_grad():
                    t_out = self.teacher_model(input_ids=inp.to(teacher_device), use_cache=False)
                    t_logits = t_out.logits if hasattr(t_out, "logits") else t_out[0]
                    ref_logits = None
                    if self.ref_model is not None and abs(float(self.config.exopd_lambda) - 1.0) > 1e-12:
                        r_out = self.ref_model(input_ids=inp.to(ref_device), use_cache=False)
                        ref_logits = r_out.logits if hasattr(r_out, "logits") else r_out[0]

                valid = (lbl[:, 1:].ne(-100)) & (msk[:, 1:].to(dtype=torch.bool))
                if self.config.opd_mode == "iw_forward_kl":
                    with torch.no_grad():
                        s_tok_lp, _ = _compute_masked_token_logps_and_mask(s_logits.detach(), lbl, msk)
                        t_tok_lp, _ = _compute_masked_token_logps_and_mask(
                            t_logits.detach().to(device), lbl, msk
                        )
                        iw_weights = compute_iw_opd_prefix_weights(
                            s_tok_lp,
                            t_tok_lp,
                            valid,
                            alpha=self.config.iw_alpha,
                            clip_min=self.config.iw_clip_min,
                            clip_max=self.config.iw_clip_max,
                        )
                    loss_sum, r_corr = _chunked_exopd_loss(
                        s_logits,
                        t_logits,
                        valid,
                        ref_logits=ref_logits,
                        exopd_lambda=self.config.exopd_lambda,
                        kl_mode="forward_kl",
                        jsd_alpha=self.config.jsd_alpha,
                        chunk_size=self.config.kl_chunk_size,
                        token_weights=iw_weights,
                    )
                else:
                    loss_sum, r_corr = _chunked_exopd_loss(
                        s_logits,
                        t_logits,
                        valid,
                        ref_logits=ref_logits,
                        exopd_lambda=self.config.exopd_lambda,
                        kl_mode=self.config.kl_mode,
                        jsd_alpha=self.config.jsd_alpha,
                        chunk_size=self.config.kl_chunk_size,
                    )
                loss = loss_sum / float(total_supervised_tokens)
                loss.backward()
                total_kl += float(loss.detach().item())
                total_reward_corr += r_corr

            if self.config.max_grad_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
            optimizer.step()

        denom = max(1, len(encoded_rollouts))
        return {
            "loss": total_kl,
            "reverse_kl": total_kl,
            "exopd_lambda": float(self.config.exopd_lambda),
            "mean_reward_correction": total_reward_corr / denom,
            "rollouts": float(len(encoded_rollouts)),
            "supervised_tokens": float(total_supervised_tokens),
        }

    def train(
        self,
        items: Sequence[Mapping[str, Any]],
        *,
        runner: ToolLoopRunner | None = None,
    ) -> dict[str, Any]:
        """Run ``config.max_steps`` on-policy distillation / ExOPD / IW-OPD updates."""
        if not items:
            raise ValueError("OPD requires at least one prompt item.")
        optimizer = _build_stage4_optimizer(
            self.model,
            optim=self.config.optim,
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        history: list[dict[str, float]] = []
        cursor = 0
        for step_idx in range(1, self.config.max_steps + 1):
            item = items[cursor % len(items)]
            cursor += 1
            metrics = self.step([item], optimizer, runner=runner)
            history.append({"step": float(step_idx), **metrics})
        return {
            "mode": "opd",
            "opd_mode": self.config.opd_mode,
            "steps": len(history),
            "final_loss": history[-1]["loss"],
            "final_reverse_kl": history[-1]["reverse_kl"],
            "exopd_lambda": float(self.config.exopd_lambda),
            "history": history,
        }


class NativeSDPOTrainer:
    """Native Self-Distillation Policy Optimization (SDPO) trainer reusing ToolLoopRunner tracebacks.

    Uses an ``ema`` (default), ``live``, or ``base`` self-teacher conditioned on
    privileged environment feedback (Python tracebacks / successful rollout hints),
    distilled into the student via chunked Top-K + tail-bucket JSD.
    """

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        config: SDPOConfig | None = None,
    ) -> None:
        from copy import deepcopy
        import torch

        self.config = config or SDPOConfig()
        self.model, self.device, self.dtype = prepare_qna_model_for_device(
            model,
            device=self.config.device,
            dtype=self.config.dtype,
            gradient_checkpointing=self.config.gradient_checkpointing,
        )
        self.tokenizer = tokenizer
        self._step_count = 0
        if self.config.teacher_model_kind == "live":
            self.teacher_model = self.model
        else:
            self.teacher_model = deepcopy(self.model).to(device=self.device, dtype=self.dtype)
            self.teacher_model.eval()
            for p in self.teacher_model.parameters():
                p.requires_grad_(False)

    def sync_ema_teacher(self) -> None:
        """EMA-update self-teacher weights from student when ``teacher_model_kind='ema'``."""
        import torch

        if self.config.teacher_model_kind != "ema":
            return
        rate = float(self.config.teacher_update_rate)
        with torch.no_grad():
            for p_t, p_s in zip(self.teacher_model.parameters(), self.model.parameters(), strict=True):
                p_t.data.mul_(1.0 - rate).add_(p_s.data, alpha=rate)

    def _model_device(self) -> Any:
        import torch

        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return getattr(self, "device", torch.device("cpu"))

    @staticmethod
    def _build_privileged_feedback(
        item: Mapping[str, Any],
        traces: Sequence[ToolLoopTrace],
        scores: Sequence[RolloutScore],
    ) -> tuple[str, bool]:
        """Collect privileged context from successful rollouts and/or sandbox tracebacks."""
        success_idx = [i for i, s in enumerate(scores) if s.grade.passed]
        has_success = len(success_idx) > 0
        parts: list[str] = []
        if has_success:
            best = max(success_idx, key=lambda i: scores[i].reward)
            parts.append(f"Reference successful attempt:\n{traces[best].raw_assistant_text}")
        if item.get("privileged_context"):
            parts.append(str(item["privileged_context"]))
        for tr in traces:
            for ev in tr.events:
                if not ev.ok and ev.output:
                    parts.append(f"Environment error ({ev.tool}):\n{ev.output}")
        return "\n\n".join(parts).strip(), has_success

    def step(
        self,
        items: Sequence[Mapping[str, Any]],
        optimizer: Any,
        *,
        runner: ToolLoopRunner | None = None,
    ) -> dict[str, float]:
        import torch
        from trainlm.tasks.chunked_loss import chunked_teacher_student_kl_loss

        active_runner = runner or ToolLoopRunner(
            self.model,
            self.tokenizer,
            max_new_tokens=self.config.max_new_tokens,
            max_tool_hops=self.config.max_tool_hops,
            temperature=self.config.temperature,
            compile_decode=self.config.compile_decode,
            chat_format=self.config.chat_format,
        )
        device = self._model_device()
        self.model.train()
        optimizer.zero_grad(set_to_none=True)

        total_loss = 0.0
        total_supervised_tokens = 0
        empty_success_groups = 0
        fallback_used = 0
        reward_list: list[float] = []

        for item in items:
            student_prompt = str(item["prompt"])
            backend = build_mock_search_backend_for_item(item)
            traces: list[ToolLoopTrace] = []
            scores: list[RolloutScore] = []
            for _ in range(self.config.group_size):
                tr = active_runner.run(student_prompt, search_backend=backend)
                traces.append(tr)
                scores.append(
                    score_tool_rollout(item, tr, overlong_penalty=self.config.overlong_penalty)
                )
            rewards = [s.reward for s in scores]
            reward_list.extend(rewards)

            priv_ctx, has_success = self._build_privileged_feedback(item, traces, scores)
            gold_ans = item.get("expected_answer") or item.get("gold_answer")
            assert_no_privileged_leak(
                student_prompt,
                priv_ctx,
                gold_answer=str(gold_ans) if gold_ans is not None else None,
            )

            if not has_success:
                empty_success_groups += 1
                if self.config.empty_success_fallback == "skip":
                    continue
                if self.config.empty_success_fallback == "grpo":
                    fallback_used += 1
                    advs = compute_grpo_advantages(rewards, group_size=self.config.group_size)
                    for tr, adv in zip(traces, advs, strict=True):
                        tensors = _encode_trace_tensors(tr, device)
                        if tensors is None or abs(adv) < 1e-8:
                            continue
                        inp, lbl, msk = tensors
                        out = self.model(input_ids=inp, use_cache=False)
                        logits = out.logits if hasattr(out, "logits") else out[0]
                        tok_logps, valid = _compute_masked_token_logps_and_mask(logits, lbl, msk)
                        cnt = int(valid.sum().item())
                        if cnt == 0:
                            continue
                        pg = -(tok_logps * float(adv)).sum() / float(cnt)
                        pg.backward()
                        total_loss += float(pg.detach().item())
                        total_supervised_tokens += cnt
                    continue
                # default: "traceback_teacher" (proceed with traceback-reprompted self-teacher)
                fallback_used += 1

            reprompt_body = (
                f"{student_prompt}\n\n[Feedback for self-correction]\n{priv_ctx}\n\n"
                if priv_ctx and self.config.include_environment_feedback
                else f"{student_prompt}\n\n"
            )
            if self.config.chat_format == "trainlm":
                reprompt_prefix = reprompt_body
            else:
                reprompt_prefix = format_qna_prompt(
                    reprompt_body.strip(),
                    chat_format=self.config.chat_format,
                    tokenizer=self.tokenizer,
                )
            prefix_ids = [int(t) for t in self.tokenizer.encode(reprompt_prefix, add_special_tokens=False)]

            for tr in traces:
                tensors = _encode_trace_tensors(tr, device)
                if tensors is None:
                    continue
                inp, lbl, msk = tensors
                valid = (lbl[:, 1:].ne(-100)) & (msk[:, 1:].to(dtype=torch.bool))
                cnt = int(valid.sum().item())
                if cnt == 0:
                    continue
                resp_len = len(tr.response_token_ids)
                t_full_ids = prefix_ids + list(tr.response_token_ids)
                t_inp = torch.tensor([t_full_ids], dtype=torch.long, device=device)

                s_out = self.model(input_ids=inp, use_cache=False)
                s_logits = s_out.logits if hasattr(s_out, "logits") else s_out[0]
                with torch.no_grad():
                    was_train = self.teacher_model.training
                    if self.config.teacher_model_kind == "live":
                        self.teacher_model.eval()
                    t_out = self.teacher_model(input_ids=t_inp, use_cache=False)
                    t_logits = t_out.logits if hasattr(t_out, "logits") else t_out[0]
                    if self.config.teacher_model_kind == "live" and was_train:
                        self.teacher_model.train()

                # Align response completion token positions between student and reprompted teacher.
                s_slice = s_logits[:, -(resp_len + 1) : -1, :]
                t_slice = t_logits[:, -(resp_len + 1) : -1, :]
                r_mask = torch.tensor([list(tr.response_loss_mask)], dtype=torch.float32, device=device)
                # Run chunked Top-K + tail-bucket JSD directly on aligned logits (zero torch.eye allocation).
                loss = chunked_teacher_student_kl_loss(
                    s_slice,
                    None,
                    t_slice,
                    teacher_weight=None,
                    top_k=self.config.top_k,
                    kl_mode="jsd",
                    alpha=self.config.jsd_alpha,
                    chunk_size=self.config.kl_chunk_size,
                    mask=r_mask,
                )
                loss.backward()
                total_loss += float(loss.detach().item())
                total_supervised_tokens += cnt

        if total_supervised_tokens > 0:
            if self.config.max_grad_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
            optimizer.step()
            self._step_count += 1
            if (
                self.config.teacher_model_kind == "ema"
                and self._step_count % max(1, int(self.config.teacher_sync_steps)) == 0
            ):
                self.sync_ema_teacher()

        return {
            "loss": total_loss,
            "mean_reward": sum(reward_list) / max(1, len(reward_list)),
            "empty_success_groups": float(empty_success_groups),
            "fallback_used": float(fallback_used),
            "supervised_tokens": float(total_supervised_tokens),
        }

    def train(
        self,
        items: Sequence[Mapping[str, Any]],
        *,
        runner: ToolLoopRunner | None = None,
    ) -> dict[str, Any]:
        if not items:
            raise ValueError("SDPO requires at least one prompt item.")
        optimizer = _build_stage4_optimizer(
            self.model,
            optim=self.config.optim,
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        history: list[dict[str, float]] = []
        cursor = 0
        for step_idx in range(1, self.config.max_steps + 1):
            item = items[cursor % len(items)]
            cursor += 1
            metrics = self.step([item], optimizer, runner=runner)
            history.append({"step": float(step_idx), **metrics})
        return {
            "mode": "sdpo",
            "teacher_model_kind": self.config.teacher_model_kind,
            "steps": len(history),
            "final_loss": history[-1]["loss"],
            "final_mean_reward": history[-1]["mean_reward"],
            "history": history,
        }


def fake_quantize_symmetric_per_channel(
    weight: Any,
    bits: int = 4,
    *,
    eps: float = 1e-8,
) -> Any:
    """Symmetric per-output-channel weight fake quantization with straight-through estimator (STE)."""
    import torch

    if bits not in {4, 8}:
        raise ValueError(f"bits must be 4 or 8, got {bits}.")
    if eps <= 0.0:
        raise ValueError(f"eps must be > 0, got {eps}.")
    q_max = float((1 << (int(bits) - 1)) - 1)
    w_f = weight.float()
    scale = w_f.detach().abs().amax(dim=-1, keepdim=True).div(q_max).clamp(min=float(eps))
    w_q = torch.clamp(torch.round(w_f / scale), -q_max, q_max) * scale
    w_q_cast = w_q.to(dtype=weight.dtype)
    return weight + (w_q_cast - weight).detach()


try:
    import torch as _torch_for_qad_base

    _QADModuleBase: type[Any] = _torch_for_qad_base.nn.Module
except ImportError:  # pragma: no cover - torch-free static import fallback
    _QADModuleBase = object


class FakeQuantLinear(_QADModuleBase):
    """Wrapper around ``nn.Linear`` applying symmetric per-channel STE fake quantization to weights."""

    def __init__(self, linear: Any, *, bits: int = 4, eps: float = 1e-8) -> None:
        if _QADModuleBase is not object:
            super().__init__()
        if bits not in {4, 8}:
            raise ValueError(f"bits must be 4 or 8, got {bits}.")
        self.linear = linear
        self.bits = int(bits)
        self.eps = float(eps)

    @property
    def weight(self) -> Any:
        return self.linear.weight

    @property
    def bias(self) -> Any:
        return self.linear.bias

    @property
    def in_features(self) -> int:
        return int(self.linear.in_features)

    @property
    def out_features(self) -> int:
        return int(self.linear.out_features)

    def forward(self, x: Any) -> Any:
        import torch.nn.functional as F

        q_weight = fake_quantize_symmetric_per_channel(
            self.linear.weight, bits=self.bits, eps=self.eps
        )
        return F.linear(x, q_weight, self.linear.bias)


def apply_qad_fake_quantization(
    model: Any,
    *,
    bits: int = 4,
    backend: QADBackend = "auto",
    skip_lm_head: bool = True,
) -> dict[str, Any]:
    """Attach 4-bit or 8-bit fake quantization wrappers to ``nn.Linear`` modules for QAD.

    Dynamically checks for optional ``torchao`` when ``backend in {"auto", "torchao"}`` and
    falls back cleanly to pure-PyTorch STE ``FakeQuantLinear`` wrappers.
    """
    import torch

    if bits not in {4, 8}:
        raise ValueError(f"QAD bits must be 4 or 8, got {bits}.")
    if backend not in {"auto", "ste", "torchao"}:
        raise ValueError(f"Unsupported QAD backend={backend!r}; expected 'auto', 'ste', or 'torchao'.")

    used_backend = "ste"
    if backend in {"auto", "torchao"}:
        try:
            tao_quant = importlib.import_module("torchao.quantization")
            if bits == 4 and hasattr(tao_quant, "Int8DynActInt4WeightQATQuantizer"):
                quantizer = tao_quant.Int8DynActInt4WeightQATQuantizer()
                quantizer.prepare(model)
                used_backend = "torchao"
            elif backend == "torchao":
                warnings.warn(
                    f"torchao is installed but lacks a compatible {bits}-bit QAT quantizer; "
                    "falling back to pure-PyTorch STE fake quantization.",
                    RuntimeWarning,
                    stacklevel=2,
                )
        except Exception:
            if backend == "torchao":
                warnings.warn(
                    "torchao QAT backend requested but torchao is unavailable; "
                    "falling back to pure-PyTorch STE fake quantization.",
                    RuntimeWarning,
                    stacklevel=2,
                )

    wrapped_layers = 0
    skipped_layers = 0
    layer_names: list[str] = []

    if used_backend == "ste":
        def _wrap_children(parent: Any, prefix: str = "") -> None:
            nonlocal wrapped_layers, skipped_layers
            for name, child in list(parent.named_children()):
                full_name = f"{prefix}.{name}" if prefix else name
                if isinstance(child, FakeQuantLinear):
                    continue
                if isinstance(child, torch.nn.Linear):
                    if skip_lm_head and (
                        name in {"lm_head", "embed_out"}
                        or full_name.endswith(".lm_head")
                        or full_name.endswith(".embed_out")
                    ):
                        skipped_layers += 1
                        continue
                    setattr(parent, name, FakeQuantLinear(child, bits=bits))
                    wrapped_layers += 1
                    layer_names.append(full_name)
                else:
                    _wrap_children(child, full_name)

        _wrap_children(model)

    return {
        "backend": used_backend,
        "bits": int(bits),
        "wrapped_layers": wrapped_layers,
        "skipped_layers": skipped_layers,
        "layer_names": layer_names,
    }


def unwrap_qad_fake_quantization(model: Any) -> int:
    """Restore raw ``nn.Linear`` modules in-place from ``FakeQuantLinear`` wrappers before saving."""
    unwrapped = 0

    def _unwrap_children(parent: Any) -> None:
        nonlocal unwrapped
        for name, child in list(parent.named_children()):
            if isinstance(child, FakeQuantLinear):
                setattr(parent, name, child.linear)
                unwrapped += 1
            else:
                _unwrap_children(child)

    _unwrap_children(model)
    return unwrapped


class QADTrainer:
    """Lightweight Quantization-Aware Distillation (QAD) trainer via chunked Forward-KL from frozen parent."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        *,
        config: QADConfig | None = None,
        teacher_model: Any | None = None,
    ) -> None:
        import torch

        self.config = config or QADConfig()
        self.model, self.device, self.dtype = prepare_qna_model_for_device(
            model,
            device=self.config.device,
            dtype=self.config.dtype,
            gradient_checkpointing=self.config.gradient_checkpointing,
        )
        self.tokenizer = tokenizer
        if teacher_model is None:
            self.teacher_model = deepcopy(self.model)
        else:
            self.teacher_model = teacher_model
        if isinstance(self.teacher_model, torch.nn.Module):
            self.teacher_model.eval()
            teacher_dev = torch.device("cpu") if self.config.teacher_offload_to_cpu else self.device
            self.teacher_model = self.teacher_model.to(device=teacher_dev, dtype=self.dtype)
            for p in self.teacher_model.parameters():
                p.requires_grad_(False)

        self.qad_info = apply_qad_fake_quantization(
            self.model,
            bits=self.config.bits,
            backend=self.config.backend,
            skip_lm_head=self.config.skip_lm_head,
        )

    def _model_device(self) -> Any:
        import torch

        try:
            return next(self.model.parameters()).device
        except StopIteration:
            return getattr(self, "device", torch.device("cpu"))

    def _teacher_device(self) -> Any:
        import torch

        try:
            return next(self.teacher_model.parameters()).device
        except StopIteration:
            return torch.device("cpu")

    def unwrap(self) -> int:
        """Unwrap ``FakeQuantLinear`` modules back to standard ``nn.Linear`` layers."""
        return unwrap_qad_fake_quantization(self.model)

    def compute_batch_loss(self, batch: Mapping[str, Any]) -> tuple[Any, dict[str, float]]:
        import torch
        from trainlm.tasks.chunked_loss import chunked_teacher_student_kl_loss

        device = self._model_device()
        teacher_dev = self._teacher_device()
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)
        loss_mask = batch["loss_mask"].to(device)
        attn_mask = batch["attention_mask"].to(device)

        s_out = self.model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
        s_logits = s_out.logits if hasattr(s_out, "logits") else s_out[0]
        with torch.no_grad():
            t_out = self.teacher_model(
                input_ids=input_ids.to(teacher_dev),
                attention_mask=attn_mask.to(teacher_dev),
                use_cache=False,
            )
            t_logits = t_out.logits if hasattr(t_out, "logits") else t_out[0]

        valid = labels[:, 1:].ne(-100) & loss_mask[:, 1:].to(device=device, dtype=torch.bool)
        active = int(valid.sum().item())
        if active == 0:
            loss = s_logits.float().sum() * 0.0
            return loss, {"loss": 0.0, "supervised_tokens": 0.0}

        loss = chunked_teacher_student_kl_loss(
            s_logits[:, :-1, :],
            None,
            t_logits[:, :-1, :],
            teacher_weight=None,
            kl_mode="forward_kl",
            temperature=self.config.temperature,
            chunk_size=self.config.kl_chunk_size,
            mask=valid,
        )
        return loss, {"loss": float(loss.detach().item()), "supervised_tokens": float(active)}

    def train(self, items: Sequence[Any]) -> dict[str, Any]:
        """Distill frozen BF16/FP32 parent logits into fake-quantized student via chunked Forward-KL."""
        import torch

        pad_id = int(getattr(self.tokenizer, "pad_token_id", 0) or 0)
        encoded = []
        for item in items:
            ex = _format_sft_example(
                item,
                self.tokenizer,
                max_length=self.config.max_length,
                chat_format=self.config.chat_format,
            )
            if ex is not None:
                encoded.append(ex)
        if not encoded:
            raise ValueError("No valid QAD examples produced after tokenization/masking.")

        optimizer = _build_stage4_optimizer(
            self.model,
            optim=self.config.optim,
            lr=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
        )
        self.model.train()

        history: list[dict[str, float]] = []
        bs = self.config.batch_size
        accum = self.config.gradient_accumulation_steps
        cursor = 0

        for step in range(1, self.config.max_steps + 1):
            optimizer.zero_grad(set_to_none=True)
            step_loss = 0.0
            step_tokens = 0.0
            for _ in range(accum):
                chunk = [encoded[(cursor + i) % len(encoded)] for i in range(bs)]
                cursor += bs
                batch = _collate_sft_batch(chunk, pad_token_id=pad_id)
                loss, metrics = self.compute_batch_loss(batch)
                (loss / accum).backward()
                step_loss += metrics["loss"] / accum
                step_tokens += metrics["supervised_tokens"]

            if self.config.max_grad_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
            optimizer.step()
            history.append({"step": float(step), "loss": step_loss, "supervised_tokens": step_tokens})

        return {
            "mode": "qad",
            "qad_bits": self.config.bits,
            "qad_backend": self.qad_info["backend"],
            "wrapped_layers": self.qad_info["wrapped_layers"],
            "steps": len(history),
            "final_loss": history[-1]["loss"],
            "loss": history[-1]["loss"],
            "history": history,
        }


def load_preference_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load Stage 4 preference JSONL rows ({'prompt', 'chosen', 'rejected'})."""
    target = Path(path).expanduser().resolve()
    rows: list[dict[str, Any]] = []
    with target.open("r", encoding="utf-8") as handle:
        for line_num, raw in enumerate(handle, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            if not isinstance(item, dict) or "chosen" not in item or "rejected" not in item:
                raise ValueError(
                    f"Line {line_num} in {target} must be a JSON object with 'chosen' and 'rejected'."
                )
            rows.append(item)
    return rows


def load_sft_jsonl(path: str | Path) -> list[dict[str, Any]]:
    """Load SFT/QAD JSONL rows ({'messages'} or {'prompt', 'response'|'chosen'|'completion'})."""
    target = Path(path).expanduser().resolve()
    rows: list[dict[str, Any]] = []
    with target.open("r", encoding="utf-8") as handle:
        for line_num, raw in enumerate(handle, start=1):
            stripped = raw.strip()
            if not stripped:
                continue
            item = json.loads(stripped)
            if not isinstance(item, dict) or not (
                isinstance(item.get("messages"), list)
                or any(k in item for k in ("response", "chosen", "completion"))
            ):
                raise ValueError(
                    f"Line {line_num} in {target} must be a JSON object with 'messages' or "
                    "one of 'response', 'chosen', or 'completion'."
                )
            rows.append(item)
    return rows


def build_builtin_preference_pairs() -> list[dict[str, Any]]:
    """Return built-in preference pairs covering tool-grounded vs ungrounded answers."""
    return [
        {
            "prompt": "Count how many r letters are in strawberry.",
            "chosen": [
                {"role": "assistant", "content": '<|python|>print("strawberry".lower().count("r"))</|python|>'},
                {"role": "tool_out", "content": "3"},
                {"role": "assistant", "content": "There are 3 occurrences of r in strawberry."},
            ],
            "rejected": "There are 2 occurrences of r in strawberry.",
        },
        {
            "prompt": "What was Acme Photonics Q4 2025 revenue?",
            "chosen": [
                {"role": "assistant", "content": "<|search|>Acme Photonics Q4 2025 revenue</|search|>"},
                {"role": "tool_out", "content": "Acme Photonics builds optical transceivers in Austin."},
                {"role": "assistant", "content": "I cannot determine the Q4 2025 revenue because it is not provided in the retrieved results."},
            ],
            "rejected": "Acme Photonics reported $14 million in Q4 2025 revenue.",
        },
    ]


__all__ = [
    "FakeQuantLinear",
    "GRPOConfig",
    "GRPOLossType",
    "ISMismatchMode",
    "ImportanceSamplingLevel",
    "NativeSDPOTrainer",
    "OPDConfig",
    "OPDMode",
    "OnPolicyDistillationTrainer",
    "PostTrainMode",
    "PreferenceConfig",
    "PreferenceMode",
    "PreferenceStageTrainer",
    "QADBackend",
    "QADConfig",
    "QADTrainer",
    "RolloutScore",
    "SDPOConfig",
    "SFTConfig",
    "SFTLossType",
    "SFTStageTrainer",
    "ToolGRPOTrainer",
    "apply_qad_fake_quantization",
    "assert_no_privileged_leak",
    "build_builtin_preference_pairs",
    "collate_preference_batch",
    "compute_grpo_advantages",
    "compute_grpo_policy_loss",
    "compute_iw_opd_prefix_weights",
    "compute_masked_sequence_logps",
    "compute_preference_loss",
    "compute_sft_loss",
    "compute_token_entropy",
    "fake_quantize_symmetric_per_channel",
    "format_qna_preference_pair",
    "load_preference_jsonl",
    "load_sft_jsonl",
    "score_tool_rollout",
    "unwrap_qad_fake_quantization",
]
