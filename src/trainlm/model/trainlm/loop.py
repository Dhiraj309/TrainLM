"""LaughLM-Loop: Looped-Depth Transformer (Prelude + Shared Core + Coda)."""

from __future__ import annotations

import math
from typing import Any, Optional

import torch
import torch.nn as nn
from transformers import GenerationMixin
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
)

from trainlm.config.configuration_trainlm import LaughLMLoopConfig

from .attention import build_gpu_doc_mask
from .cache import VALID_KV_CACHE_MODES, TrainLMStaticKVCache
from .decoder import TrainLMDecoderLayer
from .modeling_trainlm import (
    TrainLMPreTrainedModel,
    _assert_finite,
    _safe_cross_entropy,
    build_mtp_targets,
    compute_packed_doc_ids,
    resolve_packed_doc_ids,
)


class LaughLMLoopModel(TrainLMPreTrainedModel):
    """Looped-depth transformer backbone with anchor injection and truncated BPTT."""

    config_class = LaughLMLoopConfig

    def __init__(self, config: LaughLMLoopConfig):
        super().__init__(config)
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(
            config.vocab_size,
            config.hidden_size,
            self.padding_idx,
        )
        self.prelude_layers = nn.ModuleList(
            [
                TrainLMDecoderLayer(config, is_first_layer=(idx == 0))
                for idx in range(config.num_prelude_layers)
            ]
        )
        self.core_layers = nn.ModuleList(
            [
                TrainLMDecoderLayer(config, is_first_layer=False)
                for _ in range(config.num_core_layers)
            ]
        )
        self.coda_layers = nn.ModuleList(
            [
                TrainLMDecoderLayer(config, is_first_layer=False)
                for _ in range(config.num_coda_layers)
            ]
        )
        self.recurrent_gate = nn.Parameter(torch.zeros(config.hidden_size))
        self.recurrent_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        if bool(getattr(config, "use_arloop", False)):
            d_k = max(16, config.hidden_size // 4)
            self.arloop_norm = nn.RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            self.arloop_q_proj = nn.Linear(config.hidden_size, d_k, bias=False)
            self.arloop_k_proj = nn.Linear(config.hidden_size, d_k, bias=False)
            self.arloop_gate = nn.Parameter(torch.zeros(1))
        else:
            self.arloop_norm = None
            self.arloop_q_proj = None
            self.arloop_k_proj = None
            self.arloop_gate = None

        if bool(getattr(config, "use_value_embeddings", False)):
            ve_mode = str(getattr(config, "value_embed_dim_mode", "kv"))
            if ve_mode == "kv":
                head_dim = int(getattr(config, "head_dim", config.hidden_size // config.num_attention_heads))
                ve_dim = int(config.num_key_value_heads) * head_dim
                self.value_embed_tokens = nn.Embedding(
                    config.vocab_size,
                    ve_dim,
                    self.padding_idx,
                )
                self.value_embed_proj: nn.Linear | None = nn.Linear(
                    ve_dim, config.hidden_size, bias=False
                )
            else:
                self.value_embed_tokens = nn.Embedding(
                    config.vocab_size,
                    config.hidden_size,
                    self.padding_idx,
                )
                self.value_embed_proj = None
            self.value_embed_gate = nn.Parameter(torch.zeros(1))
        else:
            self.value_embed_tokens = None
            self.value_embed_proj = None
            self.value_embed_gate = None

        self.gradient_checkpointing = False
        self.post_init()

    def _apply_deep_init_scale(self) -> None:
        if not bool(getattr(self.config, "deep_init_scale", False)):
            return
        effective_layers = max(1, int(self.config.effective_num_layers()))
        scale = 1.0 / math.sqrt(2.0 * effective_layers)
        with torch.no_grad():
            for block_list in (self.prelude_layers, self.core_layers, self.coda_layers):
                for layer in block_list:
                    if getattr(layer, "_deep_init_scaled", False):
                        continue
                    layer.self_attn.o_proj.weight.mul_(scale)
                    layer.mlp.down_proj.weight.mul_(scale)
                    layer._deep_init_scaled = True

    def _init_weights(self, module: nn.Module) -> None:
        if hasattr(module, "_deep_init_scaled"):
            module._deep_init_scaled = False
        super()._init_weights(module)

    def init_weights(self) -> None:
        super().init_weights()
        self._apply_deep_init_scale()

    def get_input_embeddings(self):
        return self.embed_tokens

    def set_input_embeddings(self, value):
        self.embed_tokens = value

    def _run_decoder_layer(
        self,
        layer: TrainLMDecoderLayer,
        hidden_states: torch.Tensor,
        position_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None,
        *,
        segment_ids: torch.Tensor | None = None,
        v_anchor: torch.Tensor | None = None,
        return_v_state: bool = False,
        gpu_doc_mask: tuple[str, Any] | None = None,
        past_key_values: Any = None,
        cache_position: torch.LongTensor | None = None,
        cache_slot_idx: int = 0,
        cache_read_only: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if (
            self.gradient_checkpointing
            and self.training
            and torch.is_grad_enabled()
        ):
            if (
                segment_ids is not None
                or v_anchor is not None
                or return_v_state
                or gpu_doc_mask is not None
            ):
                def _ckpt_call(
                    h: torch.Tensor,
                    pos: torch.LongTensor,
                    mask: torch.Tensor | None,
                    seg: torch.Tensor | None,
                    va: torch.Tensor | None,
                ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
                    return layer(
                        h,
                        position_ids=pos,
                        attention_mask=mask,
                        segment_ids=seg,
                        v_anchor=va,
                        return_v_state=return_v_state,
                        gpu_doc_mask=gpu_doc_mask,
                    )

                return self._gradient_checkpointing_func(
                    _ckpt_call,
                    hidden_states,
                    position_ids,
                    attention_mask,
                    segment_ids,
                    v_anchor,
                )
            return self._gradient_checkpointing_func(
                layer.__call__,
                hidden_states,
                position_ids,
                attention_mask,
            )
        if (
            past_key_values is not None
            or segment_ids is not None
            or v_anchor is not None
            or return_v_state
            or gpu_doc_mask is not None
        ):
            layer_kwargs: dict[str, Any] = {
                "position_ids": position_ids,
                "attention_mask": attention_mask,
                "segment_ids": segment_ids,
                "v_anchor": v_anchor,
                "return_v_state": return_v_state,
            }
            if gpu_doc_mask is not None:
                layer_kwargs["gpu_doc_mask"] = gpu_doc_mask
            if past_key_values is not None:
                layer_kwargs["past_key_values"] = past_key_values
                layer_kwargs["cache_position"] = cache_position
                layer_kwargs["cache_slot_idx"] = cache_slot_idx
                layer_kwargs["cache_read_only"] = cache_read_only
            return layer(
                hidden_states,
                **layer_kwargs,
            )
        return layer(
            hidden_states,
            position_ids=position_ids,
            attention_mask=attention_mask,
        )

    def _resolve_active_loops(self, num_loops: int | None) -> int:
        if num_loops is not None:
            loops = int(num_loops)
            if loops <= 0:
                raise ValueError(f"num_loops must be > 0, got {loops}.")
            return loops
        if getattr(self.config, "loop_depth_schedule", None) is not None:
            return int(self.config.num_loop_iterations)
        is_compiling_fn = getattr(getattr(torch, "compiler", None), "is_compiling", None)
        compiling = bool(callable(is_compiling_fn) and is_compiling_fn())
        if (
            not compiling
            and self.training
            and self.config.train_min_loops < self.config.train_max_loops
        ):
            # In eager mode draw uniformly from [train_min_loops, train_max_loops]
            # without calling Tensor.item() host syncs.
            return int(
                torch.randint(
                    self.config.train_min_loops,
                    self.config.train_max_loops + 1,
                    (1,),
                    device="cpu",
                ).tolist()[0]
            )
        # Strictly static loop bound inside compiled graphs (no graph breaks).
        return int(self.config.num_loop_iterations)

    def allocate_kv_cache(
        self,
        batch_size: int,
        max_cache_len: int | None = None,
        *,
        num_loops: int | None = None,
        kv_cache_mode: str = "per_loop",
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> TrainLMStaticKVCache:
        if kv_cache_mode == "shared_last":
            kv_cache_mode = "last_loop"
        if kv_cache_mode not in VALID_KV_CACHE_MODES:
            raise ValueError(
                f"kv_cache_mode must be one of {VALID_KV_CACHE_MODES}, got {kv_cache_mode!r}."
            )
        ref_param = self.embed_tokens.weight
        loops = (
            int(num_loops)
            if num_loops is not None
            else int(self.config.num_loop_iterations)
        )
        return TrainLMStaticKVCache.from_config(
            self.config,
            batch_size=batch_size,
            max_cache_len=max_cache_len,
            dtype=dtype if dtype is not None else ref_param.dtype,
            device=device if device is not None else ref_param.device,
            num_loops=loops,
            kv_cache_mode=kv_cache_mode,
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
        cache_position=None,
        num_loops: Optional[int] = None,
        kv_cache_mode: Optional[str] = None,
        **kwargs,
    ):
        del kwargs
        return_dict = (
            return_dict if return_dict is not None else getattr(self.config, "return_dict", True)
        )
        output_hidden_states = (
            output_hidden_states
            if output_hidden_states is not None
            else self.config.output_hidden_states
        )
        if output_attentions:
            raise NotImplementedError("LaughLMLoopModel does not support output_attentions=True.")

        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError(
                "You must specify exactly one of input_ids or inputs_embeds."
            )
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        _assert_finite(inputs_embeds, "loop.embeddings")

        batch_size, sequence_length, _ = inputs_embeds.shape
        active_loops = self._resolve_active_loops(num_loops)
        active_use_cache = (past_key_values is not None) or (use_cache is True)
        resolved_kv_mode = (
            kv_cache_mode
            if kv_cache_mode is not None
            else getattr(
                past_key_values,
                "kv_cache_mode",
                getattr(self.config, "kv_cache_mode", "per_loop"),
            )
        )
        if resolved_kv_mode == "shared_last":
            resolved_kv_mode = "last_loop"
        if resolved_kv_mode not in VALID_KV_CACHE_MODES:
            raise ValueError(
                f"kv_cache_mode must be one of {VALID_KV_CACHE_MODES}, got {resolved_kv_mode!r}."
            )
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
                    num_loops=active_loops,
                    kv_cache_mode=resolved_kv_mode,
                    dtype=inputs_embeds.dtype,
                    device=inputs_embeds.device,
                )
            elif (
                isinstance(past_key_values, TrainLMStaticKVCache)
                and past_key_values.kv_cache_mode != resolved_kv_mode
            ):
                raise ValueError(
                    f"kv_cache_mode={resolved_kv_mode!r} does not match cache's "
                    f"configured kv_cache_mode={past_key_values.kv_cache_mode!r}."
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
                    dtype=torch.long,
                    device=inputs_embeds.device,
                )
            if position_ids is None:
                position_ids = cache_position.unsqueeze(0).expand(
                    batch_size, sequence_length
                )
            segment_ids = None
            gpu_doc_mask = None
        else:
            segment_ids = resolve_packed_doc_ids(self.config, input_ids)
            if position_ids is None:
                base_pos = (
                    torch.arange(
                        sequence_length,
                        dtype=torch.long,
                        device=inputs_embeds.device,
                    )
                    .unsqueeze(0)
                    .expand(batch_size, sequence_length)
                )
                if segment_ids is not None and sequence_length > 1:
                    is_doc_start = torch.zeros_like(segment_ids, dtype=torch.bool)
                    is_doc_start[:, 0] = True
                    is_doc_start[:, 1:] = segment_ids[:, 1:] != segment_ids[:, :-1]
                    doc_start_pos = torch.where(
                        is_doc_start, base_pos, torch.zeros_like(base_pos)
                    )
                    doc_offset = doc_start_pos.cummax(dim=1).values
                    position_ids = base_pos - doc_offset
                else:
                    position_ids = base_pos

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

        hidden_states = inputs_embeds
        all_hidden_states = (hidden_states,) if output_hidden_states else None
        num_prelude = len(self.prelude_layers)
        num_core = len(self.core_layers)

        # 1. Prelude layers establish initial latent representation.
        for layer_idx, layer in enumerate(self.prelude_layers):
            capture_v = use_v_res and v_anchor is None and layer_idx == 0
            layer_out = self._run_decoder_layer(
                layer,
                hidden_states,
                position_ids,
                attention_mask,
                segment_ids=segment_ids,
                v_anchor=v_anchor,
                return_v_state=capture_v,
                gpu_doc_mask=gpu_doc_mask,
                past_key_values=past_key_values if active_use_cache else None,
                cache_position=cache_position if active_use_cache else None,
                cache_slot_idx=layer_idx,
                cache_read_only=False,
            )
            if capture_v:
                hidden_states, v_anchor = layer_out
            else:
                hidden_states = layer_out
            _assert_finite(hidden_states, "loop.prelude")
            if output_hidden_states and all_hidden_states is not None:
                all_hidden_states = (*all_hidden_states, hidden_states)

        # Anchor residual injected before each recurrent iteration.
        h_0 = hidden_states
        use_input_inj = bool(getattr(self.config, "use_input_injection", True))
        stoch_depth = float(getattr(self.config, "loop_stochastic_depth", 0.0))
        use_arloop = bool(getattr(self.config, "use_arloop", False)) and self.arloop_q_proj is not None
        arloop_window = max(1, int(getattr(self.config, "arloop_window", 4)))
        depth_history: list[torch.Tensor] = [hidden_states] if use_arloop else []

        if self.value_embed_tokens is not None and input_ids is not None:
            v_tok = self.value_embed_tokens(input_ids).to(dtype=hidden_states.dtype)
            if self.value_embed_proj is not None:
                v_tok = self.value_embed_proj(v_tok)
            hidden_states = hidden_states + torch.tanh(self.value_embed_gate).to(dtype=hidden_states.dtype) * v_tok

        # 2. Shared recurrent core with truncated BPTT bound.
        k_bptt = int(self.config.truncated_bptt_steps)
        detach_cutoff = max(0, active_loops - k_bptt)
        stoch_phase = int(getattr(self, "_stoch_depth_step", 0))
        if self.training and stoch_depth > 0.0:
            self._stoch_depth_step = stoch_phase + 1
        rms_norm_fn = getattr(torch.nn.functional, "rms_norm", None)
        for step_idx in range(active_loops):
            if self.training and stoch_depth > 0.0 and step_idx > 0:
                # Host-only deterministic cyclic drop schedule (zero .item() sync,
                # CUDAGraph- and DDP-safe across ranks).
                period = max(2, int(round(1.0 / stoch_depth)))
                if ((stoch_phase + step_idx) % period) == 0:
                    continue
            if self.training and 0 < step_idx <= detach_cutoff:
                hidden_states = hidden_states.detach()
                if use_arloop:
                    depth_history = [h.detach() for h in depth_history]

            if use_input_inj and step_idx > 0:
                gate = torch.sigmoid(self.recurrent_gate).to(dtype=hidden_states.dtype)
                combined = hidden_states + gate * h_0
                if callable(rms_norm_fn):
                    hidden_states = rms_norm_fn(
                        combined,
                        (combined.shape[-1],),
                        self.recurrent_norm.weight.to(dtype=combined.dtype),
                        float(self.recurrent_norm.eps),
                    )
                else:
                    x_fp32 = combined.to(torch.float32)
                    inv_rms = torch.rsqrt(
                        x_fp32.pow(2).mean(dim=-1, keepdim=True)
                        + float(self.recurrent_norm.eps)
                    )
                    hidden_states = (x_fp32 * inv_rms).to(
                        hidden_states.dtype
                    ) * self.recurrent_norm.weight.to(dtype=hidden_states.dtype)
            if use_arloop and depth_history:
                hist_slice = depth_history[-arloop_window:]
                hist_stack = torch.stack(hist_slice, dim=0)
                q = self.arloop_q_proj(self.arloop_norm(hidden_states))
                k = self.arloop_k_proj(self.arloop_norm(hist_stack))
                scores = (q.unsqueeze(0) * k).sum(dim=-1) / math.sqrt(max(1, q.shape[-1]))
                weights = torch.softmax(scores, dim=0).unsqueeze(-1)
                mixed = (weights * hist_stack).sum(dim=0)
                hidden_states = hidden_states + torch.tanh(self.arloop_gate).to(dtype=hidden_states.dtype) * mixed
            is_last_loop_step = step_idx == (active_loops - 1)
            for layer_idx, layer in enumerate(self.core_layers):
                capture_v = use_v_res and v_anchor is None and step_idx == 0 and layer_idx == 0
                if resolved_kv_mode == "per_loop":
                    slot_idx = num_prelude + step_idx * num_core + layer_idx
                    read_only_slot = False
                else:
                    slot_idx = num_prelude + layer_idx
                    read_only_slot = not is_last_loop_step
                layer_out = self._run_decoder_layer(
                    layer,
                    hidden_states,
                    position_ids,
                    attention_mask,
                    segment_ids=segment_ids,
                    v_anchor=v_anchor,
                    return_v_state=capture_v,
                    gpu_doc_mask=gpu_doc_mask,
                    past_key_values=past_key_values if active_use_cache else None,
                    cache_position=cache_position if active_use_cache else None,
                    cache_slot_idx=slot_idx,
                    cache_read_only=read_only_slot,
                )
                if capture_v:
                    hidden_states, v_anchor = layer_out
                else:
                    hidden_states = layer_out
                _assert_finite(hidden_states, "loop.core")
            if use_arloop:
                hist_entry = (
                    hidden_states.detach()
                    if (self.training and step_idx < detach_cutoff)
                    else hidden_states
                )
                depth_history.append(hist_entry)
            if output_hidden_states and all_hidden_states is not None:
                all_hidden_states = (*all_hidden_states, hidden_states)

        # 3. Coda layers decode latent trajectory to vocabulary space.
        core_slot_span = (
            active_loops * num_core if resolved_kv_mode == "per_loop" else num_core
        )
        for layer_idx, layer in enumerate(self.coda_layers):
            hidden_states = self._run_decoder_layer(
                layer,
                hidden_states,
                position_ids,
                attention_mask,
                segment_ids=segment_ids,
                v_anchor=v_anchor,
                gpu_doc_mask=gpu_doc_mask,
                past_key_values=past_key_values if active_use_cache else None,
                cache_position=cache_position if active_use_cache else None,
                cache_slot_idx=num_prelude + core_slot_span + layer_idx,
                cache_read_only=False,
            )
            _assert_finite(hidden_states, "loop.coda")
            if output_hidden_states and all_hidden_states is not None:
                all_hidden_states = (*all_hidden_states, hidden_states)

        hidden_states = self.norm(hidden_states)
        _assert_finite(hidden_states, "loop.norm")

        if active_use_cache and isinstance(past_key_values, TrainLMStaticKVCache):
            past_key_values.mark_seen(
                sequence_length,
                end_position=end_pos,
                cache_position=cache_position,
            )

        out_cache = past_key_values if active_use_cache else None

        if not return_dict:
            return tuple(
                v for v in (hidden_states, out_cache, all_hidden_states, None) if v is not None
            )

        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=out_cache,
            hidden_states=all_hidden_states,
            attentions=None,
        )


class LaughLMLoopForCausalLM(TrainLMPreTrainedModel, GenerationMixin):
    """Causal LM wrapper around ``LaughLMLoopModel`` compatible with ``TrainLMTrainer``."""

    config_class = LaughLMLoopConfig
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config: LaughLMLoopConfig):
        super().__init__(config)
        self.model = LaughLMLoopModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        mtp_heads = int(getattr(config, "mtp_num_heads", 0) or 0)
        if mtp_heads > 1:
            raise ValueError(
                f"LaughLMLoopForCausalLM currently supports mtp_num_heads in {{0, 1}}, got {mtp_heads}."
            )
        if mtp_heads == 1:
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

    def get_input_embeddings(self):
        return self.model.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.model.set_input_embeddings(value)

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
        num_loops: int | None = None,
        kv_cache_mode: str = "per_loop",
        dtype: torch.dtype | None = None,
        device: torch.device | str | None = None,
    ) -> TrainLMStaticKVCache:
        return self.model.allocate_kv_cache(
            batch_size,
            max_cache_len=max_cache_len,
            num_loops=num_loops,
            kv_cache_mode=kv_cache_mode,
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
        for extra_key in ("num_loops", "kv_cache_mode"):
            if extra_key in kwargs and kwargs[extra_key] is not None:
                model_inputs[extra_key] = kwargs[extra_key]
        return model_inputs

    def forward(
        self,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values=None,
        inputs_embeds: Optional[torch.FloatTensor] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        cache_position=None,
        num_loops: Optional[int] = None,
        kv_cache_mode: Optional[str] = None,
        **kwargs,
    ):
        return_dict = (
            return_dict if return_dict is not None else getattr(self.config, "return_dict", True)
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
            num_loops=num_loops,
            kv_cache_mode=kv_cache_mode,
            **kwargs,
        )

        hidden_states = outputs.last_hidden_state
        _assert_finite(hidden_states, "loop_causal_lm.hidden_states")
        logits = self.lm_head(hidden_states)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(
                shift_logits.view(-1, self.config.vocab_size),
                shift_labels.view(-1),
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
                    mtp_logits.reshape(-1, self.config.vocab_size),
                    mtp_targets.reshape(-1),
                    ignore_index=-100,
                )
                loss = loss + float(getattr(self.config, "mtp_loss_weight", 0.2)) * mtp_loss

        if not return_dict:
            output = (logits,) + tuple(
                v
                for v in (outputs.past_key_values, outputs.hidden_states, outputs.attentions)
                if v is not None
            )
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


def _register_laughlm_loop_model() -> None:
    try:
        from transformers import AutoModelForCausalLM

        AutoModelForCausalLM.register(
            LaughLMLoopConfig, LaughLMLoopForCausalLM, exist_ok=True
        )
    except Exception:
        pass


_register_laughlm_loop_model()

__all__ = [
    "LaughLMLoopForCausalLM",
    "LaughLMLoopModel",
    "compute_packed_doc_ids",
]
