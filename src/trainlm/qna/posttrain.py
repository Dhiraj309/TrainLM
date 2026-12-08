"""Stage 4 post-training: SimPO / DPO / APO-zero preference alignment and verifiable Tool-GRPO."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Literal

from .data_prep import encode_sft_trajectory
from .eval_harness import QnAItemGrade, build_mock_search_backend_for_item, grade_qna_prediction
from .presets import prepare_qna_model_for_device
from .tool_loop import ToolLoopRunner, ToolLoopTrace

PreferenceMode = Literal["simpo", "dpo", "apo_zero"]
PostTrainMode = Literal["simpo", "dpo", "apo_zero", "grpo", "opd"]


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

    def __post_init__(self) -> None:
        if self.group_size < 2:
            raise ValueError("GRPO group_size must be >= 2 for within-group contrast.")
        if self.max_new_tokens < 4:
            raise ValueError("max_new_tokens must be >= 4.")
        if self.kl_beta < 0.0:
            raise ValueError("kl_beta must be >= 0.")
        if self.clip_low <= 0.0 or self.clip_high <= 0.0:
            raise ValueError("clip_low and clip_high must be > 0.")
        if self.max_candidate_multiplier < 1:
            raise ValueError("max_candidate_multiplier must be >= 1.")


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

    def __post_init__(self) -> None:
        if self.max_new_tokens < 4:
            raise ValueError("max_new_tokens must be >= 4.")
        if self.max_steps < 1:
            raise ValueError("max_steps must be >= 1.")


@dataclass(frozen=True, slots=True)
class RolloutScore:
    reward: float
    format_reward: float
    accuracy_reward: float
    grade: QnAItemGrade
    overlong_penalty: float = 0.0


def _coerce_prompt_turns(prompt: Any) -> list[dict[str, str]]:
    if isinstance(prompt, list):
        turns: list[dict[str, str]] = []
        for msg in prompt:
            if not isinstance(msg, Mapping):
                continue
            raw_role = str(msg.get("role", "user")).strip().lower()
            role = "tool_out" if raw_role in {"tool", "tool_out", "observation"} else (
                "assistant" if raw_role == "assistant" else "user"
            )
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
) -> dict[str, list[int]] | None:
    """Encode a preference pair strictly masking prompts and ``<|tool_out|>`` spans."""
    prompt_turns = _coerce_prompt_turns(item.get("prompt", ""))
    chosen_turns = prompt_turns + _coerce_response_turns(item.get("chosen", ""))
    rejected_turns = prompt_turns + _coerce_response_turns(item.get("rejected", ""))

    chosen_enc = encode_sft_trajectory(
        chosen_turns, tokenizer, max_length=max_length, include_document_eos=False
    )
    rejected_enc = encode_sft_trajectory(
        rejected_turns, tokenizer, max_length=max_length, include_document_eos=False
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
                item, self.tokenizer, max_length=self.config.max_length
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


def compute_grpo_advantages(rewards: Sequence[float], *, group_size: int) -> list[float]:
    """Normalize scalar rewards within each prompt rollout group."""
    import math

    if group_size < 1:
        raise ValueError("group_size must be >= 1.")
    advantages: list[float] = []
    for start in range(0, len(rewards), group_size):
        group = [float(r) for r in rewards[start : start + group_size]]
        mean = sum(group) / max(1, len(group))
        var = sum((r - mean) ** 2 for r in group) / max(1, len(group))
        std = math.sqrt(var)
        if std < 1e-8:
            advantages.extend([0.0] * len(group))
        else:
            advantages.extend([(r - mean) / (std + 1e-6) for r in group])
    return advantages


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


class ToolGRPOTrainer:
    """Verifiable Tool-GRPO/DAPO trainer over KV-cached ``ToolLoopRunner`` rollouts."""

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
        advs = compute_grpo_advantages(rewards, group_size=self.config.group_size)
        has_variance = (max(rewards) - min(rewards)) >= 1e-8
        return traces, scores, advs, has_variance

    def step(
        self,
        items: Sequence[Mapping[str, Any]],
        optimizer: Any,
        *,
        runner: ToolLoopRunner | None = None,
    ) -> dict[str, float]:
        """Sample G rollouts per prompt, apply DAPO Clip-Higher & token norm, and update policy."""
        import torch

        active_runner = runner or ToolLoopRunner(
            self.model,
            self.tokenizer,
            max_new_tokens=self.config.max_new_tokens,
            max_tool_hops=self.config.max_tool_hops,
            temperature=self.config.temperature,
            compile_decode=self.config.compile_decode,
        )

        all_traces: list[ToolLoopTrace] = []
        all_scores: list[RolloutScore] = []
        kept_pairs: list[tuple[ToolLoopTrace, float]] = []
        skipped_groups = 0

        for item in items:
            traces, scores, advs, has_variance = self._sample_group(item, active_runner)
            all_traces.extend(traces)
            all_scores.extend(scores)
            if self.config.dynamic_sampling and not has_variance:
                skipped_groups += 1
                continue
            for tr, adv in zip(traces, advs, strict=True):
                kept_pairs.append((tr, adv))

        rewards = [s.reward for s in all_scores]
        device = self._model_device()
        prepared: list[tuple[Any, Any, Any, Any, float, int]] = []
        total_supervised_tokens = 0
        with torch.no_grad():
            for trace, adv in kept_pairs:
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
                prepared.append((inp, lbl, msk, old_tok_logps.detach(), adv, tok_count))
                total_supervised_tokens += tok_count

        self.model.train()
        optimizer.zero_grad(set_to_none=True)

        total_loss_sum = 0.0
        used_rollouts = 0
        if total_supervised_tokens > 0:
            for inp, lbl, msk, old_tok_logps, adv, tok_count in prepared:
                out = self.model(input_ids=inp, use_cache=False)
                logits = out.logits if hasattr(out, "logits") else out[0]
                cur_tok_logps, valid_mask = _compute_masked_token_logps_and_mask(
                    logits, lbl, msk
                )
                log_ratio = (cur_tok_logps - old_tok_logps) * valid_mask
                ratio = torch.exp(torch.clamp(log_ratio, -20.0, 20.0))
                clipped = torch.clamp(
                    ratio,
                    1.0 - float(self.config.clip_low),
                    1.0 + float(self.config.clip_high),
                )
                surr1 = ratio * float(adv)
                surr2 = clipped * float(adv)
                pg_tok_loss = -torch.minimum(surr1, surr2) * valid_mask
                loss_sum = pg_tok_loss.sum()

                if self.ref_model is not None and self.config.kl_beta > 0.0:
                    with torch.no_grad():
                        ref_dev = next(self.ref_model.parameters()).device
                        ref_out = self.ref_model(input_ids=inp.to(ref_dev), use_cache=False)
                        ref_logits = ref_out.logits if hasattr(ref_out, "logits") else ref_out[0]
                        ref_tok_logps, _ = _compute_masked_token_logps_and_mask(
                            ref_logits, lbl.to(ref_dev), msk.to(ref_dev)
                        )
                        ref_tok_logps = ref_tok_logps.to(device)
                    kl_tok = ((cur_tok_logps - ref_tok_logps).pow(2)) * valid_mask
                    loss_sum = loss_sum + float(self.config.kl_beta) * kl_tok.sum()

                norm_loss = loss_sum / float(total_supervised_tokens)
                norm_loss.backward()
                total_loss_sum += float(norm_loss.detach().item())
                used_rollouts += 1

            if self.config.max_grad_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
            optimizer.step()

        return {
            "loss": total_loss_sum,
            "mean_reward": sum(rewards) / max(1, len(rewards)),
            "format_valid_rate": sum(1 for s in all_scores if s.grade.syntax_valid) / max(1, len(all_scores)),
            "accuracy": sum(1 for s in all_scores if s.grade.passed) / max(1, len(all_scores)),
            "rollouts": float(len(all_traces)),
            "kept_rollouts": float(used_rollouts),
            "skipped_groups": float(skipped_groups),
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
            "steps": len(history),
            "final_loss": history[-1]["loss"],
            "final_mean_reward": history[-1]["mean_reward"],
            "history": history,
        }


class OnPolicyDistillationTrainer:
    """On-policy reverse-KL distillation from a frozen teacher over student ToolLoopRunner rollouts."""

    def __init__(
        self,
        student_model: Any,
        teacher_model: Any,
        tokenizer: Any,
        *,
        config: OPDConfig | None = None,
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
        self.tokenizer = tokenizer
        if isinstance(self.teacher_model, torch.nn.Module):
            self.teacher_model.eval()
            teacher_dev = torch.device("cpu") if self.config.teacher_offload_to_cpu else self.device
            self.teacher_model = self.teacher_model.to(device=teacher_dev, dtype=self.dtype)
            for p in self.teacher_model.parameters():
                p.requires_grad_(False)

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

    def step(
        self,
        items: Sequence[Mapping[str, Any]],
        optimizer: Any,
        *,
        runner: ToolLoopRunner | None = None,
    ) -> dict[str, float]:
        """Generate student rollouts and minimize token-level reverse KL against frozen teacher."""
        import torch
        import torch.nn.functional as F

        active_runner = runner or ToolLoopRunner(
            self.model,
            self.tokenizer,
            max_new_tokens=self.config.max_new_tokens,
            max_tool_hops=self.config.max_tool_hops,
            temperature=self.config.temperature,
            compile_decode=self.config.compile_decode,
        )
        device = self._model_device()
        teacher_device = self._teacher_device()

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
        if total_supervised_tokens > 0:
            for inp, lbl, msk, _cnt in encoded_rollouts:
                s_out = self.model(input_ids=inp, use_cache=False)
                s_logits = s_out.logits if hasattr(s_out, "logits") else s_out[0]
                with torch.no_grad():
                    t_out = self.teacher_model(input_ids=inp.to(teacher_device), use_cache=False)
                    t_logits = (t_out.logits if hasattr(t_out, "logits") else t_out[0]).to(device)

                s_shift = s_logits[:, :-1, :].float()
                t_shift = t_logits[:, :-1, :].float()
                valid = (lbl[:, 1:].ne(-100)) & (msk[:, 1:].to(dtype=torch.bool))
                s_logp = F.log_softmax(s_shift, dim=-1)
                t_logp = F.log_softmax(t_shift, dim=-1)
                s_prob = s_logp.exp()
                tok_rkl = (s_prob * (s_logp - t_logp)).sum(dim=-1) * valid
                loss = tok_rkl.sum() / float(total_supervised_tokens)
                loss.backward()
                total_kl += float(loss.detach().item())

            if self.config.max_grad_norm > 0.0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
            optimizer.step()

        return {
            "loss": total_kl,
            "reverse_kl": total_kl,
            "rollouts": float(len(encoded_rollouts)),
            "supervised_tokens": float(total_supervised_tokens),
        }

    def train(
        self,
        items: Sequence[Mapping[str, Any]],
        *,
        runner: ToolLoopRunner | None = None,
    ) -> dict[str, Any]:
        """Run ``config.max_steps`` on-policy distillation updates."""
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
            "steps": len(history),
            "final_loss": history[-1]["loss"],
            "final_reverse_kl": history[-1]["reverse_kl"],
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
    "GRPOConfig",
    "OPDConfig",
    "OnPolicyDistillationTrainer",
    "PostTrainMode",
    "PreferenceConfig",
    "PreferenceMode",
    "PreferenceStageTrainer",
    "RolloutScore",
    "ToolGRPOTrainer",
    "build_builtin_preference_pairs",
    "collate_preference_batch",
    "compute_grpo_advantages",
    "compute_masked_sequence_logps",
    "compute_preference_loss",
    "format_qna_preference_pair",
    "load_preference_jsonl",
    "score_tool_rollout",
]
