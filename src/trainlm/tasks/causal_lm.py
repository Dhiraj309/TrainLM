"""Canonical dense autoregressive causal-language-model task."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Literal

import torch
import torch.nn.functional as F
from torch import nn

from trainlm.model.dispatch import ForwardBatchDispatcher
from trainlm.model.outputs import normalize_causal_lm_output
from trainlm.runtime import ExecutionBackend

from .base import TaskResult, TokenCounts
from .chunked_loss import RematerializationPolicy
from .training_view import LinearCausalLMTrainingView


class CausalLMTask:
    """Compute consistent next-token loss for HF-style causal LMs."""

    name = "causal_lm"

    def __init__(
        self,
        *,
        ignore_index: int = -100,
        normalization: Literal["supervised_tokens", "batch"] = (
            "supervised_tokens"
        ),
        z_loss: float = 0.0,
        z_loss_weight: float | None = None,
        logit_soft_cap: float | None = None,
        loss_implementation: Literal[
            "auto", "causal_lm", "model", "chunked_linear"
        ] = "auto",
        assume_all_supervised: bool = False,
        training_view: LinearCausalLMTrainingView | None = None,
        logits_chunk_size: int = 2048,
        rematerialization: RematerializationPolicy = "disabled",
    ) -> None:
        if normalization not in {"supervised_tokens", "batch"}:
            raise ValueError(f"Unsupported loss normalization: {normalization}")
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
            raise ValueError("z_loss must be non-negative.")
        if logit_soft_cap is not None and (
            isinstance(logit_soft_cap, bool)
            or not isinstance(logit_soft_cap, (int, float))
            or not math.isfinite(logit_soft_cap)
            or logit_soft_cap <= 0
        ):
            raise ValueError("logit_soft_cap must be finite and positive when configured.")
        if loss_implementation not in {
            "auto", "causal_lm", "model", "chunked_linear"
        }:
            raise ValueError(
                f"Unsupported loss implementation: {loss_implementation}"
            )
        self.ignore_index = ignore_index
        self.normalization = normalization
        self.z_loss = float(z_loss)
        self.logit_soft_cap = float(logit_soft_cap) if logit_soft_cap is not None else None
        self.loss_implementation = loss_implementation
        if loss_implementation == "chunked_linear" and training_view is None:
            raise ValueError(
                "chunked_linear loss requires an explicit LinearCausalLMTrainingView."
            )
        if isinstance(logits_chunk_size, bool) or not isinstance(logits_chunk_size, int) or logits_chunk_size < 1:
            raise ValueError("logits_chunk_size must be a positive integer.")
        if rematerialization not in {"disabled", "per_chunk"}:
            raise ValueError("Unsupported loss rematerialization policy.")
        self.training_view = training_view
        self.logits_chunk_size = logits_chunk_size
        self.rematerialization = rematerialization
        if not isinstance(assume_all_supervised, bool):
            raise ValueError("assume_all_supervised must be boolean.")
        self.assume_all_supervised = assume_all_supervised
        if loss_implementation == "model" and not self._model_loss_compatible:
            raise ValueError(
                "Model loss requires ignore_index=-100, supervised-token "
                "normalization, z_loss=0, and logit_soft_cap=None."
            )
        self._dispatcher_model: nn.Module | None = None
        self._dispatcher: ForwardBatchDispatcher | None = None
        self._compiled_hidden_key: tuple[Any, ...] | None = None
        self._compiled_hidden_fn: Any = None
        self._compiled_hidden_fns: dict[tuple[Any, ...], Any] = {}
        self._compiled_loss_key: tuple[Any, ...] | None = None
        self._compiled_loss_fn: Any = None

    @property
    def z_loss_weight(self) -> float:
        return self.z_loss

    def training_step(
        self,
        model: nn.Module,
        batch: Any,
        backend: ExecutionBackend,
        *,
        num_loops: int | None = None,
    ) -> TaskResult:
        return self._step(model, batch, backend, num_loops=num_loops)

    def evaluation_step(
        self,
        model: nn.Module,
        batch: Any,
        backend: ExecutionBackend,
    ) -> TaskResult:
        return self._step(model, batch, backend)

    def aggregate_evaluation(
        self,
        results: Sequence[TaskResult],
    ) -> dict[str, float]:
        return self.aggregate_evaluation_stream(results)

    def aggregate_evaluation_stream(
        self,
        results: Iterable[TaskResult],
    ) -> dict[str, float]:

        weight_name = (
            "supervised_tokens"
            if self.normalization == "supervised_tokens"
            else "sequences"
        )
        weighted_loss: torch.Tensor | None = None
        total_weight = 0
        for result in results:
            weight = getattr(result.tokens, weight_name)
            contribution = result.loss.detach() * weight
            weighted_loss = (
                contribution
                if weighted_loss is None
                else weighted_loss + contribution
            )
            total_weight += weight

        if total_weight == 0 or weighted_loss is None:
            raise ValueError("Evaluation contains no normalization units.")
        eval_loss = (weighted_loss / total_weight).item()
        try:
            perplexity = math.exp(eval_loss)
        except OverflowError:
            perplexity = float("inf")
        return {
            "eval_loss": eval_loss,
            "eval_perplexity": perplexity,
        }

    def aggregate_distributed_evaluation_stream(
        self,
        results: Iterable[TaskResult],
        backend: ExecutionBackend,
    ) -> dict[str, float]:
        """Reduce the loss numerator and denominator across all replicas."""

        weight_name = (
            "supervised_tokens"
            if self.normalization == "supervised_tokens"
            else "sequences"
        )
        totals: torch.Tensor | None = None
        for result in results:
            weight = getattr(result.tokens, weight_name)
            contribution = result.loss.detach().to(torch.float32) * weight
            current = torch.stack(
                (contribution, contribution.new_tensor(float(weight)))
            )
            totals = current if totals is None else totals + current
        if totals is None:
            raise ValueError("Evaluation contains no normalization units.")
        totals = backend.reduce_sum(totals)
        if totals[1].item() <= 0:
            raise ValueError("Evaluation contains no normalization units.")
        eval_loss = (totals[0] / totals[1]).item()
        try:
            perplexity = math.exp(eval_loss)
        except OverflowError:
            perplexity = float("inf")
        return {"eval_loss": eval_loss, "eval_perplexity": perplexity}

    def _step(
        self,
        model: nn.Module,
        batch: Any,
        backend: ExecutionBackend,
        *,
        num_loops: int | None = None,
    ) -> TaskResult:
        task_batch, counts = self._prepare_task_batch(batch)
        return self.training_step_prepared(
            model, task_batch, counts, backend, num_loops=num_loops
        )

    def prepare_batch_on_host(self, batch: Any) -> tuple[dict[str, Any], TokenCounts]:
        """Apply masks and count tokens before asynchronous device transfer."""
        if not isinstance(batch, Mapping):
            raise TypeError("Causal LM batches must be mappings.")
        for key in ("input_ids", "labels", "attention_mask", "loss_mask"):
            value = batch.get(key)
            if isinstance(value, torch.Tensor) and value.device.type != "cpu":
                raise ValueError("Host preparation requires CPU tensors.")
        return self._prepare_task_batch(batch)

    def training_step_prepared(
        self,
        model: nn.Module,
        task_batch: Mapping[str, Any],
        counts: TokenCounts,
        backend: ExecutionBackend,
        *,
        num_loops: int | None = None,
    ) -> TaskResult:
        """Consume this task's prepared tensors and unchanged host counts."""
        if not isinstance(counts, TokenCounts) or not counts.exact:
            raise ValueError("Prepared batches require exact TokenCounts.")
        if counts.supervised_tokens <= 0:
            raise ValueError("Prepared batches require supervised tokens.")
        skip_chunk_loss_mask = (
            self.loss_implementation == "chunked_linear"
            and counts.ignored_tokens == 0
        )
        if skip_chunk_loss_mask and "loss_mask" in task_batch:
            task_batch = {
                key: value
                for key, value in task_batch.items()
                if key != "loss_mask"
            }
        task_batch = backend.prepare_batch(task_batch)

        model_labels = task_batch["labels"]
        labels = model_labels[..., 1:]
        loss_mask = task_batch.get("loss_mask")
        model_inputs: dict[str, Any] = {
            key: value
            for key, value in task_batch.items()
            if key not in {"labels", "loss_mask"}
        }
        if num_loops is not None:
            model_inputs["num_loops"] = int(num_loops)
        if self.loss_implementation == "chunked_linear":
            assert self.training_view is not None
            # When host preparation already proved ignored_tokens == 0, omit the
            # mask tensor transfer, device torch.where, and denominator sync.
            chunk_loss_mask = None if skip_chunk_loss_mask else loss_mask
            hidden_state_fn = self._resolve_compiled_hidden_fn(
                model, backend, num_loops=num_loops
            )
            compiled_loss_fn = self._resolve_compiled_chunked_loss_fn(model, backend)
            base_model = getattr(model, "_orig_mod", model)
            base_model = getattr(base_model, "module", base_model)
            has_mtp = (
                getattr(base_model, "mtp_proj", None) is not None
                and getattr(base_model, "mtp_norm", None) is not None
                and int(getattr(getattr(base_model, "config", None), "mtp_num_heads", 0) or 0) == 1
            )
            mtp_loss_value: torch.Tensor | None = None
            with backend.autocast():
                hidden = self.training_view.hidden_states(
                    model_inputs, hidden_state_fn=hidden_state_fn
                )
                weight, bias = self.training_view.output_projection()
                if compiled_loss_fn is not None:
                    loss, z_loss_value = compiled_loss_fn(
                        hidden, weight, model_labels, bias, chunk_loss_mask
                    )
                else:
                    from .chunked_loss import chunked_linear_causal_cross_entropy

                    loss, z_loss_value = chunked_linear_causal_cross_entropy(
                        hidden,
                        weight,
                        model_labels,
                        bias=bias,
                        loss_mask=chunk_loss_mask,
                        chunk_size=self.logits_chunk_size,
                        ignore_index=self.ignore_index,
                        z_loss=self.z_loss,
                        logit_soft_cap=self.logit_soft_cap,
                        rematerialization=self.rematerialization,
                    )
                if has_mtp and hidden.shape[-2] > 2:
                    from .chunked_loss import build_mtp_targets, chunked_linear_aligned_cross_entropy

                    mtp_hidden = base_model.mtp_norm(
                        base_model.mtp_proj(hidden[..., :-2, :])
                    )
                    mtp_targets = build_mtp_targets(
                        model_labels,
                        model_inputs.get("input_ids"),
                        base_model.config,
                        loss_mask=chunk_loss_mask,
                        ignore_index=self.ignore_index,
                    )
                    mtp_loss_value, _ = chunked_linear_aligned_cross_entropy(
                        mtp_hidden.reshape(-1, mtp_hidden.shape[-1]),
                        weight,
                        mtp_targets.reshape(-1),
                        bias=bias,
                        chunk_size=self.logits_chunk_size,
                        ignore_index=self.ignore_index,
                        z_loss=0.0,
                        logit_soft_cap=self.logit_soft_cap,
                        rematerialization=self.rematerialization,
                        require_non_empty=False,
                    )
                    mtp_weight = float(
                        getattr(base_model.config, "mtp_loss_weight", 0.2)
                    )
                    loss = loss + mtp_weight * mtp_loss_value
            metrics: dict[str, torch.Tensor | float] = {}
            if z_loss_value is not None:
                metrics["z_loss"] = z_loss_value.detach()
            if mtp_loss_value is not None:
                metrics["mtp_loss"] = mtp_loss_value.detach()
            return TaskResult(
                loss=loss,
                tokens=counts,
                metrics=metrics,
                loss_source="trainlm_chunked_linear",
            )
        assert loss_mask is not None
        if self._dispatcher is None or self._dispatcher_model is not model:
            self._dispatcher = ForwardBatchDispatcher.from_model(model)
            self._dispatcher_model = model
        labels_supported = "labels" in self._dispatcher.signature.keyword_parameters
        request_model_loss = (
            self.loss_implementation in {"auto", "model"}
            and self._model_loss_compatible
        )
        if request_model_loss and labels_supported:
            model_inputs["labels"] = model_labels
        elif self.loss_implementation == "model":
            raise TypeError(
                "Model-owned loss was requested but forward does not declare labels."
            )
        dispatch = self._dispatcher.dispatch(model_inputs)

        with backend.autocast():
            outputs = model(**dispatch.inputs)
            normalized_output = normalize_causal_lm_output(outputs)
            if request_model_loss and labels_supported:
                if normalized_output.loss is None:
                    if self.loss_implementation == "model":
                        raise TypeError(
                            "Model-owned loss was requested but output has no loss."
                        )
                    loss, z_loss_value = self._loss(
                        normalized_output.logits, labels, loss_mask
                    )
                    loss_source = "trainlm_cross_entropy"
                else:
                    loss = normalized_output.loss
                    z_loss_value = None
                    loss_source = "model"
            else:
                loss, z_loss_value = self._loss(
                    normalized_output.logits, labels, loss_mask
                )
                loss_source = "trainlm_cross_entropy"

        metrics: dict[str, torch.Tensor | float] = {}
        if z_loss_value is not None:
            metrics["z_loss"] = z_loss_value.detach()

        return TaskResult(
            loss=loss,
            tokens=counts,
            metrics=metrics,
            loss_source=loss_source,
        )

    def _resolve_compiled_hidden_fn(
        self,
        model: nn.Module,
        backend: ExecutionBackend | None = None,
        *,
        num_loops: int | None = None,
    ):
        if self.training_view is None:
            return None
        if getattr(model, "_orig_mod", None) is None:
            return None
        dev_type = getattr(getattr(backend, "device", None), "type", None)
        static_loops = int(num_loops) if num_loops is not None else None
        key = (id(model), id(self.training_view), dev_type, static_loops)
        cached = self._compiled_hidden_fns.get(key)
        if cached is None:
            provider = self.training_view.hidden_state_provider
            if static_loops is None:
                fn = lambda cur, inputs: provider(cur, inputs)
            else:
                fn = lambda cur, inputs, _nl=static_loops: provider(
                    cur, {**inputs, "num_loops": _nl}
                )
            if dev_type == "tpu":
                cached = torch.compile(fn, backend="tpu", dynamic=False)
            else:
                cached = torch.compile(fn)
            self._compiled_hidden_fns[key] = cached
        self._compiled_hidden_key = key
        self._compiled_hidden_fn = cached
        return cached

    def _resolve_compiled_chunked_loss_fn(
        self, model: nn.Module, backend: ExecutionBackend | None = None
    ):
        if self.rematerialization != "disabled":
            return None
        if getattr(model, "_orig_mod", None) is None:
            return None
        dev_type = getattr(getattr(backend, "device", None), "type", None)
        if dev_type != "cuda":
            return None
        is_compiling = getattr(getattr(torch, "compiler", None), "is_compiling", None)
        if callable(is_compiling) and is_compiling():
            return None
        from .chunked_loss import chunked_linear_causal_cross_entropy

        key = (
            id(model),
            dev_type,
            self.logits_chunk_size,
            self.ignore_index,
            float(self.z_loss),
            self.logit_soft_cap,
        )
        if self._compiled_loss_key != key:
            chunk_size = self.logits_chunk_size
            ignore_index = self.ignore_index
            z_loss = float(self.z_loss)
            logit_soft_cap = self.logit_soft_cap

            def _loss_step(hidden, weight, labels, bias, mask):
                return chunked_linear_causal_cross_entropy(
                    hidden,
                    weight,
                    labels,
                    bias=bias,
                    loss_mask=mask,
                    chunk_size=chunk_size,
                    ignore_index=ignore_index,
                    z_loss=z_loss,
                    logit_soft_cap=logit_soft_cap,
                    rematerialization="disabled",
                )

            self._compiled_loss_fn = torch.compile(_loss_step)
            self._compiled_loss_key = key
        return self._compiled_loss_fn

    @property
    def _model_loss_compatible(self) -> bool:
        return (
            self.ignore_index == -100
            and self.normalization == "supervised_tokens"
            and self.z_loss == 0.0
            and self.logit_soft_cap is None
        )

    def _prepare_task_batch(
        self,
        batch: Any,
    ) -> tuple[dict[str, Any], TokenCounts]:
        if not isinstance(batch, Mapping):
            raise TypeError("Causal LM batches must be mappings.")
        if "input_ids" not in batch:
            raise ValueError("Causal LM batches require 'input_ids'.")

        input_ids = batch["input_ids"]
        if not isinstance(input_ids, torch.Tensor) or input_ids.ndim < 2:
            raise ValueError("'input_ids' must be a rank-2-or-greater tensor.")
        if input_ids.shape[-1] < 2:
            raise ValueError("Causal LM sequences require at least two tokens.")

        labels = batch.get("labels", input_ids)
        if not isinstance(labels, torch.Tensor) or labels.shape != input_ids.shape:
            raise ValueError("'labels' must be a tensor matching 'input_ids'.")

        attention_mask = batch.get("attention_mask")
        loss_mask = batch.get("loss_mask")
        if attention_mask is None and loss_mask is None:
            model_labels = labels
            effective_labels = model_labels[..., 1:]
            targets = effective_labels.numel()
            if self.assume_all_supervised:
                supervised = targets
                target_mask: torch.Tensor | None = None
            else:
                target_mask = effective_labels.ne(self.ignore_index)
                supervised = int(target_mask.sum().item())
        elif attention_mask is None and loss_mask is not None:
            if not isinstance(loss_mask, torch.Tensor):
                raise ValueError("'loss_mask' must be a tensor.")
            if loss_mask.shape != input_ids.shape:
                raise ValueError("'loss_mask' must match 'input_ids'.")
            effective_labels = labels[..., 1:]
            target_mask = loss_mask[..., 1:].to(dtype=torch.bool)
            if not self.assume_all_supervised:
                target_mask = target_mask & effective_labels.ne(self.ignore_index)
            targets = effective_labels.numel()
            supervised = int(target_mask.sum().item())
            if supervised == targets:
                model_labels = labels
            else:
                ignore_scalar = labels.new_full((), self.ignore_index)
                masked_shifted = torch.where(target_mask, effective_labels, ignore_scalar)
                model_labels = torch.cat((labels[..., :1], masked_shifted), dim=-1)
        else:
            model_labels = labels.clone()
            effective_labels = model_labels[..., 1:]
            target_mask = torch.ones_like(effective_labels, dtype=torch.bool)

            if attention_mask is not None:
                if not isinstance(attention_mask, torch.Tensor):
                    raise ValueError("'attention_mask' must be a tensor.")
                if attention_mask.shape != input_ids.shape:
                    raise ValueError("'attention_mask' must match 'input_ids'.")
                attention_mask = attention_mask.to(dtype=torch.bool)
                # A target needs both a real target token and a real preceding
                # token. The latter matters for left-padded batches: otherwise the
                # first real token would be trained as a continuation of padding.
                target_mask &= attention_mask[..., 1:]
                target_mask &= attention_mask[..., :-1]

            if loss_mask is not None:
                if not isinstance(loss_mask, torch.Tensor):
                    raise ValueError("'loss_mask' must be a tensor.")
                if loss_mask.shape != input_ids.shape:
                    raise ValueError("'loss_mask' must match 'input_ids'.")
                target_mask &= loss_mask[..., 1:].to(dtype=torch.bool)

            if not self.assume_all_supervised:
                target_mask &= effective_labels.ne(self.ignore_index)
            # Keep labels handed to models that own their causal loss consistent
            # with the same shifted target mask used by TrainLM's loss path.
            effective_labels.masked_fill_(~target_mask, self.ignore_index)

            targets = effective_labels.numel()
            supervised = int(target_mask.sum().item())

        counts = TokenCounts(
            sequences=input_ids.numel() // input_ids.shape[-1],
            input_tokens=input_ids.numel(),
            target_tokens=targets,
            supervised_tokens=supervised,
            ignored_tokens=targets - supervised,
        )
        if supervised == 0:
            raise ValueError("Causal LM batch contains no supervised tokens.")

        task_batch = dict(batch)
        task_batch["labels"] = model_labels
        if (
            self.loss_implementation == "chunked_linear"
            and counts.ignored_tokens == 0
        ):
            task_batch.pop("loss_mask", None)
        else:
            if target_mask is None:
                target_mask = torch.ones_like(effective_labels, dtype=torch.bool)
            task_batch["loss_mask"] = target_mask
        return task_batch, counts

    def _loss(
        self,
        logits: torch.Tensor,
        labels: torch.Tensor,
        loss_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if logits.ndim != labels.ndim + 1:
            raise ValueError("Causal LM logits must add one vocabulary dimension.")
        if logits.shape[:-1] != (*labels.shape[:-1], labels.shape[-1] + 1):
            raise ValueError("Causal LM logits and shifted labels are misaligned.")

        shifted_logits = logits[..., :-1, :].float()
        if self.logit_soft_cap is not None:
            cap = float(self.logit_soft_cap)
            shifted_logits = cap * torch.tanh(shifted_logits / cap)
        flat_logits = shifted_logits.reshape(-1, shifted_logits.shape[-1])
        flat_labels = labels.reshape(-1)
        loss_sum = F.cross_entropy(
            flat_logits,
            flat_labels,
            ignore_index=self.ignore_index,
            reduction="sum",
        )

        if self.normalization == "supervised_tokens":
            denominator = loss_mask.sum()
        else:
            denominator = labels.numel() // labels.shape[-1]
        loss = loss_sum / denominator

        z_loss_value = None
        if self.z_loss:
            log_z = torch.logsumexp(shifted_logits, dim=-1)
            z_loss_value = (
                torch.where(loss_mask, log_z.square(), 0.0).sum()
                / loss_mask.sum()
            )
            loss = loss + self.z_loss * z_loss_value

        return loss, z_loss_value
