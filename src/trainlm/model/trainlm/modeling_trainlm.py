from __future__ import annotations

import functools
import math
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.utils.checkpoint
from transformers import GenerationMixin, PreTrainedModel
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
)

from trainlm.config import TrainLMConfig

from .attention import build_gpu_doc_mask
from .cache import TrainLMStaticKVCache
from .decoder import TrainLMDecoderLayer
from .fused_ops import TrainLMRMSNorm


from trainlm.tasks.chunked_loss import (
    build_mtp_targets,
    compute_packed_doc_ids,
    resolve_packed_doc_ids,
)


def _safe_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    *,
    ignore_index: int = -100,
) -> torch.Tensor:
    denom = targets.ne(ignore_index).sum().clamp(min=1)
    return F.cross_entropy(
        logits,
        targets,
        ignore_index=ignore_index,
        reduction="sum",
    ) / denom


def _assert_finite(
    tensor: torch.Tensor,
    name: str,
) -> None:
    """
    Raise an error if a floating-point tensor contains non-finite values.

    Gated behind ``TRAINLM_DEBUG_FINITE=1`` so steady-state CUDA training does
    not incur device-to-host synchronization per layer.
    """
    import os

    if os.environ.get("TRAINLM_DEBUG_FINITE", "0") != "1":
        return
    is_compiling = getattr(getattr(torch, "compiler", None), "is_compiling", None)
    if callable(is_compiling) and is_compiling():
        return
    if getattr(tensor.device, "type", "cpu") == "tpu":
        return
    if torch.is_floating_point(tensor) and not torch.isfinite(tensor).all():
        raise RuntimeError(f"Non-finite values detected in {name}.")


def _build_selective_op_save_set() -> set[Any]:
    """Defensively collect aten GEMM, FP8, and attention ops to save during selective_op SAC."""
    aten = getattr(getattr(torch, "ops", None), "aten", None)
    if aten is None:
        return set()
    ops: set[Any] = set()
    for name in (
        "mm",
        "addmm",
        "bmm",
        "_scaled_mm",
        "_scaled_dot_product_flash_attention",
        "_scaled_dot_product_efficient_attention",
        "_scaled_dot_product_cudnn_attention",
        "_scaled_dot_product_attention_math",
        "scaled_dot_product_attention",
        "_flash_attention_forward",
    ):
        op = getattr(aten, name, None)
        if op is not None:
            default_overload = getattr(op, "default", None)
            ops.add(default_overload if default_overload is not None else op)
    for ns_name, op_names in (
        ("higher_order", ("flex_attention",)),
        ("_flash_attn", ("varlen_attn", "_flash_attn_varlen_forward")),
        ("flash_attn", ("_flash_attn_varlen_forward",)),
    ):
        ns = getattr(torch.ops, ns_name, None)
        if ns is None:
            continue
        for op_name in op_names:
            op = getattr(ns, op_name, None)
            if op is not None:
                default_overload = getattr(op, "default", None)
                ops.add(default_overload if default_overload is not None else op)
    return ops


def build_selective_op_context_fn() -> Any | None:
    """Return a selective-op checkpoint ``context_fn`` or ``None`` if unsupported."""
    create_ctx = getattr(torch.utils.checkpoint, "create_selective_checkpoint_contexts", None)
    policy_enum = getattr(torch.utils.checkpoint, "CheckpointPolicy", None)
    if not callable(create_ctx) or policy_enum is None:
        return None
    save_ops = _build_selective_op_save_set()

    def _policy_fn(ctx: Any, op: Any, *args: Any, **kwargs: Any) -> Any:
        del ctx, args, kwargs
        if op in save_ops:
            return policy_enum.MUST_SAVE
        return policy_enum.PREFER_RECOMPUTE

    return functools.partial(create_ctx, _policy_fn)


def configure_activation_checkpointing(
    model: nn.Module,
    mode: str = "none",
    *,
    every_n_layers: int = 2,
) -> None:
    """Configure ``none``, ``selective_op``, ``selective_layer``, or ``full`` checkpointing."""
    resolved = str(mode or "none").lower()
    if resolved not in {"none", "selective_op", "selective_layer", "full"}:
        raise ValueError(
            f"Unsupported activation_checkpointing {mode!r}; expected 'none', 'selective_op', 'selective_layer', or 'full'."
        )
    if resolved == "none":
        if hasattr(model, "_set_gradient_checkpointing"):
            model._set_gradient_checkpointing(enable=False)
        if hasattr(model, "gradient_checkpointing"):
            model.gradient_checkpointing = False
        return
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        model.config.use_cache = False
    if resolved == "selective_op":
        ctx_fn = build_selective_op_context_fn()
        ckpt_fn = (
            functools.partial(
                torch.utils.checkpoint.checkpoint,
                use_reentrant=False,
                context_fn=ctx_fn,
            )
            if ctx_fn is not None
            else functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=False)
        )
        model._set_gradient_checkpointing(enable=True, gradient_checkpointing_func=ckpt_fn)
        return
    if resolved == "selective_layer":
        stride = max(1, int(every_n_layers))
        ckpt_fn = functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=False)
        model._set_gradient_checkpointing(
            enable=True,
            gradient_checkpointing_func=ckpt_fn,
            every_n_layers=stride,
        )
        return
    # "full"
    ckpt_fn = functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=False)
    model._set_gradient_checkpointing(enable=True, gradient_checkpointing_func=ckpt_fn)


class TrainLMPreTrainedModel(PreTrainedModel):
    """
    Base class for all TrainLM models.

    Provides Hugging Face integration including:

    - configuration handling
    - serialization
    - weight initialization
    - future gradient checkpointing support

    Architecture-specific implementations belong in subclasses.
    """

    config_class = TrainLMConfig
    base_model_prefix = "model"

    supports_gradient_checkpointing = True
    _no_split_modules: list[str] = ["TrainLMDecoderLayer"]
    _supports_flash_attn_2 = False
    _supports_sdpa = True

    def _init_weights(self, module: nn.Module) -> None:
        """
        Initialize module weights.

        Follows the standard Transformer initialization scheme.
        """
        if hasattr(module, "_deep_init_scaled"):
            module._deep_init_scaled = False

        if isinstance(module, nn.Linear):
            module.weight.data.normal_(
                mean=0.0,
                std=self.config.initializer_range,
            )

            if module.bias is not None:
                module.bias.data.zero_()

        elif isinstance(module, nn.Embedding):
            module.weight.data.normal_(
                mean=0.0,
                std=self.config.initializer_range,
            )

            if module.padding_idx is not None:
                module.weight.data[module.padding_idx].zero_()

    def _set_gradient_checkpointing(
        self,
        module: nn.Module | bool | None = None,
        enable: bool = False,
        *,
        gradient_checkpointing_func: Any = None,
        every_n_layers: int | None = None,
        **kwargs: Any,
    ) -> None:
        """
        Enable/disable gradient checkpointing across transformers 4.x and 5.x.
        """
        del kwargs
        if isinstance(module, nn.Module):
            is_enabled = bool(enable)
            if hasattr(module, "gradient_checkpointing"):
                module.gradient_checkpointing = is_enabled
            if gradient_checkpointing_func is not None:
                module._gradient_checkpointing_func = gradient_checkpointing_func
            return

        is_enabled = bool(module) if isinstance(module, bool) else bool(enable)
        ckpt_func = (
            gradient_checkpointing_func
            if gradient_checkpointing_func is not None
            else functools.partial(torch.utils.checkpoint.checkpoint, use_reentrant=False)
        )
        stride = int(every_n_layers) if every_n_layers is not None else None
        if stride is not None and stride < 1:
            raise ValueError(f"every_n_layers must be >= 1, got {every_n_layers!r}.")

        for mod in self.modules():
            if hasattr(mod, "gradient_checkpointing"):
                mod.gradient_checkpointing = is_enabled
            if hasattr(mod, "layers") or hasattr(mod, "prelude_layers"):
                mod._gradient_checkpointing_func = ckpt_func

        if stride is not None:
            for mod in self.modules():
                layers = getattr(mod, "layers", None)
                if isinstance(layers, nn.ModuleList):
                    for idx, layer in enumerate(layers):
                        layer.gradient_checkpointing = bool(is_enabled and (idx % stride == 0))
        else:
            for mod in self.modules():
                layers = getattr(mod, "layers", None)
                if isinstance(layers, nn.ModuleList):
                    for layer in layers:
                        layer.gradient_checkpointing = is_enabled

    def get_input_embeddings(self) -> Optional[nn.Module]:
        """
        Must be implemented by subclasses.
        """
        raise NotImplementedError

    def set_input_embeddings(
        self,
        value: nn.Module,
    ) -> None:
        """
        Must be implemented by subclasses.
        """
        raise NotImplementedError

    def get_output_embeddings(self) -> Optional[nn.Module]:
        """
        Decoder-only base model has no output embeddings.

        TrainLMForCausalLM overrides this.
        """
        return None

    def set_output_embeddings(
        self,
        new_embeddings: nn.Module,
    ) -> None:
        """
        TrainLMForCausalLM overrides this.
        """
        raise NotImplementedError


class TrainLMModel(TrainLMPreTrainedModel):
    """
    Bare TrainLM decoder.

    This class contains the decoder backbone without a language modeling
    head. It is analogous to `LlamaModel` in the Transformers library.

    Returns hidden states only.
    """

    embed_tokens: nn.Embedding
    layers: nn.ModuleList
    norm: nn.RMSNorm

    def __init__(self, config: TrainLMConfig):
        super().__init__(config)

        self.padding_idx = getattr(config, "pad_token_id", None)
        self.vocab_size = config.vocab_size
        self.hidden_size = config.hidden_size
        self.num_hidden_layers = config.num_hidden_layers

        self.embed_tokens = nn.Embedding(
            num_embeddings=self.vocab_size,
            embedding_dim=self.hidden_size,
            padding_idx=self.padding_idx,
        )

        self.layers = nn.ModuleList(
            TrainLMDecoderLayer(config, is_first_layer=(layer_idx == 0))
            for layer_idx in range(self.num_hidden_layers)
        )

        self.norm = TrainLMRMSNorm(
            self.hidden_size,
            eps=config.rms_norm_eps,
        )

        self.gradient_checkpointing = False

        self.post_init()

    def _apply_deep_init_scale(self) -> None:
        if not bool(getattr(self.config, "deep_init_scale", False)):
            return
        scale = 1.0 / math.sqrt(2.0 * max(1, int(self.num_hidden_layers)))
        with torch.no_grad():
            for layer in self.layers:
                if getattr(layer, "_deep_init_scaled", False):
                    continue
                layer.self_attn.o_proj.weight.mul_(scale)
                layer.mlp.down_proj.weight.mul_(scale)
                layer._deep_init_scaled = True

    def init_weights(self) -> None:
        super().init_weights()
        self._apply_deep_init_scale()

    #
    # Embedding API
    #

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def set_input_embeddings(
        self,
        value: nn.Module,
    ) -> None:
        self.embed_tokens = value

    def allocate_kv_cache(
        self,
        batch_size: int,
        max_cache_len: int | None = None,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> TrainLMStaticKVCache:
        ref_param = self.embed_tokens.weight
        return TrainLMStaticKVCache.from_config(
            self.config,
            batch_size=batch_size,
            max_cache_len=max_cache_len,
            dtype=dtype if dtype is not None else ref_param.dtype,
            device=device if device is not None else ref_param.device,
        )

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values=None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs,
    ):
        """
        Forward pass with optional static-shape or Hugging Face KV caching.
        """

        del (
            output_attentions,
            output_hidden_states,
            kwargs,
        )

        return_dict = (
            return_dict
            if return_dict is not None
            else getattr(self.config, "return_dict", True)
        )

        if input_ids is not None and inputs_embeds is not None:
            raise ValueError(
                "Only one of 'input_ids' or 'inputs_embeds' may be provided."
            )

        if input_ids is None and inputs_embeds is None:
            raise ValueError(
                "Either 'input_ids' or 'inputs_embeds' must be provided."
            )

        if inputs_embeds is None:
            hidden_states = self.embed_tokens(input_ids)
        else:
            hidden_states = inputs_embeds

        _assert_finite(hidden_states, "model.embed_tokens")

        batch_size, sequence_length = hidden_states.shape[:2]
        active_use_cache = (past_key_values is not None) or (use_cache is True)
        end_pos: int | None = None

        if active_use_cache:
            if past_key_values is None:
                cfg_max = int(self.config.max_position_embeddings)
                default_max_len = max(
                    sequence_length,
                    min(cfg_max, 4096) if cfg_max > 4096 else cfg_max,
                )
                past_key_values = self.allocate_kv_cache(
                    batch_size,
                    max_cache_len=default_max_len,
                    dtype=hidden_states.dtype,
                    device=hidden_states.device,
                )
            if cache_position is None:
                start_pos = (
                    int(past_key_values.get_seq_length())
                    if hasattr(past_key_values, "get_seq_length")
                    else 0
                )
                end_pos = start_pos + sequence_length
                if (
                    isinstance(past_key_values, TrainLMStaticKVCache)
                    and end_pos > past_key_values.max_cache_len
                ):
                    raise ValueError(
                        f"Sequence length {end_pos} exceeds static KV cache capacity {past_key_values.max_cache_len}."
                    )
                cache_position = torch.arange(
                    start_pos,
                    end_pos,
                    device=hidden_states.device,
                    dtype=torch.long,
                )
            if position_ids is None:
                position_ids = cache_position.unsqueeze(0).expand(
                    batch_size, sequence_length
                )
            segment_ids = None
            gpu_doc_mask = None
        else:
            if position_ids is None:
                position_ids = (
                    torch.arange(
                        sequence_length,
                        device=hidden_states.device,
                        dtype=torch.long,
                    )
                    .unsqueeze(0)
                    .expand(batch_size, sequence_length)
                )

            segment_ids = resolve_packed_doc_ids(self.config, input_ids)
            gpu_doc_mask = None
            if attention_mask is None and segment_ids is not None:
                head_dim = getattr(self.config, "head_dim", None) or (
                    self.config.hidden_size // self.config.num_attention_heads
                )
                attn_dropout = float(getattr(self.config, "attention_dropout", 0.0))
                gpu_doc_mask = build_gpu_doc_mask(
                    segment_ids,
                    head_dim=int(head_dim),
                    dropout_p=attn_dropout if self.training else 0.0,
                    attn_impl=str(getattr(self.config, "attn_impl", "auto")),
                )

        use_v_res = bool(getattr(self.config, "use_value_residual", False))
        v_anchor: torch.Tensor | None = None

        ckpt_fn = getattr(self, "_gradient_checkpointing_func", None) or functools.partial(
            torch.utils.checkpoint.checkpoint,
            use_reentrant=False,
        )
        grad_enabled = self.training and torch.is_grad_enabled() and not active_use_cache

        for layer_idx, layer in enumerate(self.layers):
            capture_v = use_v_res and v_anchor is None and layer_idx == 0
            layer_ckpt = bool(
                grad_enabled and getattr(layer, "gradient_checkpointing", self.gradient_checkpointing)
            )
            if layer_ckpt:
                if (
                    segment_ids is not None
                    or v_anchor is not None
                    or capture_v
                    or gpu_doc_mask is not None
                ):
                    layer_out = ckpt_fn(
                        layer.__call__,
                        hidden_states,
                        position_ids,
                        attention_mask,
                        segment_ids,
                        v_anchor,
                        capture_v,
                        gpu_doc_mask,
                    )
                else:
                    layer_out = ckpt_fn(
                        layer.__call__,
                        hidden_states,
                        position_ids,
                        attention_mask,
                    )
                if capture_v:
                    hidden_states, v_anchor = layer_out
                else:
                    hidden_states = layer_out
            elif (
                active_use_cache
                or segment_ids is not None
                or v_anchor is not None
                or capture_v
                or gpu_doc_mask is not None
            ):
                layer_kwargs: dict[str, object] = {
                    "segment_ids": segment_ids,
                    "v_anchor": v_anchor,
                    "return_v_state": capture_v,
                }
                if gpu_doc_mask is not None:
                    layer_kwargs["gpu_doc_mask"] = gpu_doc_mask
                if active_use_cache:
                    layer_kwargs["past_key_values"] = past_key_values
                    layer_kwargs["cache_position"] = cache_position
                    layer_kwargs["cache_slot_idx"] = layer_idx
                layer_out = layer(
                    hidden_states,
                    position_ids,
                    attention_mask,
                    **layer_kwargs,
                )
                if capture_v:
                    hidden_states, v_anchor = layer_out
                else:
                    hidden_states = layer_out
            else:
                hidden_states = layer(
                    hidden_states,
                    position_ids,
                    attention_mask,
                )
            _assert_finite(hidden_states, f"model.layer_{layer_idx}")

        hidden_states = self.norm(hidden_states)
        _assert_finite(hidden_states, "model.norm")

        if active_use_cache and isinstance(past_key_values, TrainLMStaticKVCache):
            past_key_values.mark_seen(
                sequence_length,
                end_position=end_pos,
                cache_position=cache_position,
            )

        out_cache = past_key_values if active_use_cache else None

        if not return_dict:
            return (hidden_states, out_cache) if out_cache is not None else (hidden_states,)

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=out_cache,
            hidden_states=None,
            attentions=None,
        )


class TrainLMForCausalLM(TrainLMPreTrainedModel, GenerationMixin):
    """
    TrainLM Model with a causal language modeling head.

    This class wraps TrainLMModel with an output projection suitable for
    autoregressive language modeling.
    """

    _tied_weights_keys = {
        "lm_head.weight": "model.embed_tokens.weight",
    }

    model: TrainLMModel
    lm_head: nn.Linear

    def __init__(self, config: TrainLMConfig):
        super().__init__(config)

        self.model = TrainLMModel(config)

        self.vocab_size = config.vocab_size

        self.lm_head = nn.Linear(
            config.hidden_size,
            config.vocab_size,
            bias=False,
        )

        if int(getattr(config, "mtp_num_heads", 0) or 0) == 1:
            self.mtp_proj: nn.Linear | None = nn.Linear(
                config.hidden_size,
                config.hidden_size,
                bias=False,
            )
            self.mtp_norm: nn.RMSNorm | None = nn.RMSNorm(
                config.hidden_size,
                eps=config.rms_norm_eps,
            )
        else:
            self.mtp_proj = None
            self.mtp_norm = None

        self.post_init()

    def init_weights(self) -> None:
        super().init_weights()
        self.model._apply_deep_init_scale()

    #
    # Backbone
    #

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

    #
    # Output head
    #

    def get_output_embeddings(self):
        return self.lm_head

    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings

    def get_decoder(self):
        return self.model

    def set_decoder(self, decoder):
        self.model = decoder

    def allocate_kv_cache(
        self,
        batch_size: int,
        max_cache_len: int | None = None,
        *,
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> TrainLMStaticKVCache:
        return self.model.allocate_kv_cache(
            batch_size,
            max_cache_len=max_cache_len,
            dtype=dtype,
            device=device,
        )

    def prepare_inputs_for_generation(
        self,
        input_ids: torch.LongTensor,
        past_key_values=None,
        attention_mask: Optional[torch.Tensor] = None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        cache_position: Optional[torch.LongTensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        **kwargs,
    ) -> dict[str, Any]:
        del kwargs
        if past_key_values is not None:
            if inputs_embeds is not None and cache_position is not None and cache_position[0] == 0:
                input_ids = None
            elif cache_position is not None and input_ids.shape[1] != cache_position.shape[0]:
                input_ids = input_ids[:, cache_position]
            else:
                past_length = (
                    past_key_values.get_seq_length()
                    if hasattr(past_key_values, "get_seq_length")
                    else 0
                )
                if past_length > 0 and input_ids.shape[1] > past_length:
                    input_ids = input_ids[:, past_length:]

        if position_ids is not None and input_ids is not None and position_ids.shape[1] != input_ids.shape[1]:
            if cache_position is not None and cache_position.shape[0] == input_ids.shape[1]:
                position_ids = position_ids[:, cache_position]
            else:
                position_ids = position_ids[:, -input_ids.shape[1] :]
        elif attention_mask is not None and position_ids is None:
            position_ids = attention_mask.long().cumsum(-1) - 1
            position_ids.masked_fill_(attention_mask == 0, 1)
            if past_key_values is not None and input_ids is not None:
                position_ids = position_ids[:, -input_ids.shape[1] :]
                if position_ids.shape[1] > 0:
                    position_ids = position_ids.clone()
        elif position_ids is None and cache_position is not None and input_ids is not None:
            position_ids = cache_position.unsqueeze(0).expand(input_ids.shape[0], -1)

        model_inputs: dict[str, Any] = {}
        if inputs_embeds is not None and (cache_position is None or cache_position[0] == 0):
            model_inputs["inputs_embeds"] = inputs_embeds
        else:
            model_inputs["input_ids"] = input_ids

        model_inputs.update(
            {
                "position_ids": position_ids,
                "past_key_values": past_key_values,
                "use_cache": use_cache,
                "attention_mask": attention_mask,
                "cache_position": cache_position,
            }
        )
        return model_inputs

    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
        cache_position=None,
        **kwargs,
    ):
        return_dict = (
            return_dict
            if return_dict is not None
            else getattr(self.config, "return_dict", True)
        )

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            cache_position=cache_position,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        _assert_finite(hidden_states, "causal_lm.hidden_states")

        logits = self.lm_head(hidden_states)
        logits = logits.float()
        _assert_finite(logits, "causal_lm.logits")

        loss = None

        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()

            loss = F.cross_entropy(
                shift_logits.view(-1, self.vocab_size),
                shift_labels.view(-1),
                ignore_index=-100,
            )
            if (
                self.mtp_proj is not None
                and self.mtp_norm is not None
                and hidden_states.shape[-2] > 2
            ):
                mtp_hidden = self.mtp_norm(self.mtp_proj(hidden_states[..., :-2, :]))
                mtp_logits = self.lm_head(mtp_hidden).float()
                mtp_targets = build_mtp_targets(
                    labels,
                    input_ids,
                    self.config,
                    ignore_index=-100,
                )
                mtp_loss = _safe_cross_entropy(
                    mtp_logits.reshape(-1, self.vocab_size),
                    mtp_targets.reshape(-1),
                    ignore_index=-100,
                )
                loss = loss + float(getattr(self.config, "mtp_loss_weight", 0.2)) * mtp_loss

        if not return_dict:
            output = (logits,) + tuple(
                v
                for v in (
                    outputs.past_key_values,
                    outputs.hidden_states,
                    outputs.attentions,
                )
                if v is not None
            )

            if loss is not None:
                return (loss,) + output

            return output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )
