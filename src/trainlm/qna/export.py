"""Self-contained Hugging Face export helpers for TrainLM Q&A checkpoints."""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
from typing import Any

TOKENIZER_ARTIFACT_FILES: tuple[str, ...] = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "qna_special_tokens.json",
)

_STANDALONE_CONFIGURATION_PY = '''"""Standalone TrainLMConfig for Hugging Face AutoConfig (trust_remote_code=True)."""

from __future__ import annotations

from transformers import PretrainedConfig


class TrainLMConfig(PretrainedConfig):
    model_type = "trainlm"

    def __init__(
        self,
        vocab_size: int = 32768,
        hidden_size: int = 768,
        intermediate_size: int = 2048,
        num_hidden_layers: int = 22,
        num_attention_heads: int = 6,
        num_key_value_heads: int = 2,
        head_dim: int = 128,
        hidden_act: str = "silu",
        max_position_embeddings: int = 2048,
        initializer_range: float = 0.02,
        rms_norm_eps: float = 1e-5,
        rope_theta: float = 100000.0,
        attention_bias: bool = False,
        mlp_bias: bool = False,
        use_cache: bool = True,
        tie_word_embeddings: bool = True,
        use_qk_norm: bool = True,
        use_value_residual: bool = True,
        use_attn_output_gate: bool = True,
        deep_init_scale: bool = True,
        logit_soft_cap: float | None = None,
        pad_token_id: int = 0,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        **kwargs,
    ) -> None:
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.num_attention_heads = int(num_attention_heads)
        self.num_key_value_heads = int(num_key_value_heads)
        self.head_dim = int(head_dim)
        self.hidden_act = hidden_act
        self.max_position_embeddings = int(max_position_embeddings)
        self.initializer_range = float(initializer_range)
        self.rms_norm_eps = float(rms_norm_eps)
        self.rope_theta = float(rope_theta)
        self.attention_bias = bool(attention_bias)
        self.mlp_bias = bool(mlp_bias)
        self.use_cache = bool(use_cache)
        self.use_qk_norm = bool(use_qk_norm)
        self.use_value_residual = bool(use_value_residual)
        self.use_attn_output_gate = bool(use_attn_output_gate)
        self.deep_init_scale = bool(deep_init_scale)
        self.logit_soft_cap = logit_soft_cap
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
'''

_STANDALONE_MODELING_PY = '''"""Standalone TrainLMForCausalLM for Hugging Face AutoModelForCausalLM (trust_remote_code=True)."""

from __future__ import annotations

import math
from typing import Any, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import GenerationMixin, PreTrainedModel
from transformers.modeling_outputs import (
    BaseModelOutputWithPast,
    CausalLMOutputWithPast,
)

from .configuration_trainlm import TrainLMConfig


class TrainLMRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        x_fp32 = x.to(torch.float32)
        var = x_fp32.pow(2).mean(dim=-1, keepdim=True)
        out = x_fp32 * torch.rsqrt(var + self.eps)
        return self.weight * out.to(orig_dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    cos = cos.unsqueeze(1)
    sin = sin.unsqueeze(1)
    return (q * cos) + (_rotate_half(q) * sin), (k * cos) + (_rotate_half(k) * sin)


class TrainLMRotaryEmbedding(nn.Module):
    def __init__(self, config: TrainLMConfig) -> None:
        super().__init__()
        self.head_dim = int(config.head_dim)
        self.rope_theta = float(config.rope_theta)

    def forward(
        self,
        x: torch.Tensor,
        position_ids: torch.LongTensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = 1.0 / (
            self.rope_theta
            ** (
                torch.arange(0, self.head_dim, 2, device=x.device, dtype=torch.float32)
                / self.head_dim
            )
        )
        freqs = position_ids.to(torch.float32).unsqueeze(-1) * inv_freq.view(1, 1, -1)
        emb = torch.cat((freqs, freqs), dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


class TrainLMAttention(nn.Module):
    def __init__(self, config: TrainLMConfig, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.hidden_size = int(config.hidden_size)
        self.num_attention_heads = int(config.num_attention_heads)
        self.num_key_value_heads = int(config.num_key_value_heads)
        self.head_dim = int(config.head_dim)
        self.num_kv_groups = self.num_attention_heads // self.num_key_value_heads

        self.q_proj = nn.Linear(
            self.hidden_size,
            self.num_attention_heads * self.head_dim,
            bias=bool(config.attention_bias),
        )
        self.k_proj = nn.Linear(
            self.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=bool(config.attention_bias),
        )
        self.v_proj = nn.Linear(
            self.hidden_size,
            self.num_key_value_heads * self.head_dim,
            bias=bool(config.attention_bias),
        )
        self.o_proj = nn.Linear(
            self.num_attention_heads * self.head_dim,
            self.hidden_size,
            bias=bool(config.attention_bias),
        )

        if bool(getattr(config, "use_qk_norm", False)):
            self.q_norm: nn.Module | None = TrainLMRMSNorm(
                self.head_dim, eps=float(config.rms_norm_eps)
            )
            self.k_norm: nn.Module | None = TrainLMRMSNorm(
                self.head_dim, eps=float(config.rms_norm_eps)
            )
        else:
            self.q_norm = None
            self.k_norm = None

        if bool(getattr(config, "use_value_residual", False)) and layer_idx > 0:
            self.value_residual_logit: nn.Parameter | None = nn.Parameter(
                torch.full((self.num_key_value_heads,), -2.0)
            )
        else:
            self.value_residual_logit = None

        if bool(getattr(config, "use_attn_output_gate", False)):
            self.o_gate_proj: nn.Linear | None = nn.Linear(
                self.hidden_size, self.num_attention_heads, bias=False
            )
        else:
            self.o_gate_proj = None

        self.rotary_emb = TrainLMRotaryEmbedding(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        v_anchor: torch.Tensor | None = None,
        return_v_state: bool = False,
        past_key_values: Any = None,
        cache_position: torch.LongTensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        bsz, seq_len, _ = hidden_states.shape
        q = self.q_proj(hidden_states).view(bsz, seq_len, self.num_attention_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(hidden_states).view(bsz, seq_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(hidden_states).view(bsz, seq_len, self.num_key_value_heads, self.head_dim).transpose(1, 2)

        if self.q_norm is not None:
            q = self.q_norm(q)
        if self.k_norm is not None:
            k = self.k_norm(k)

        v_state = v if return_v_state else None
        if self.value_residual_logit is not None and v_anchor is not None:
            alpha = torch.sigmoid(self.value_residual_logit).view(1, self.num_key_value_heads, 1, 1).to(v.dtype)
            v = (1.0 - alpha) * v + alpha * v_anchor

        cos, sin = self.rotary_emb(q, position_ids)
        q, k = _apply_rotary_pos_emb(q, k, cos, sin)

        if past_key_values is not None:
            cache_kwargs = {"cache_position": cache_position} if cache_position is not None else {}
            k, v = past_key_values.update(k, v, self.layer_idx, cache_kwargs)

        if self.num_kv_groups > 1:
            k_attn = k.repeat_interleave(self.num_kv_groups, dim=1)
            v_attn = v.repeat_interleave(self.num_kv_groups, dim=1)
        else:
            k_attn, v_attn = k, v

        is_causal = attention_mask is None and seq_len > 1
        attn_mask_4d = None
        if attention_mask is not None:
            if attention_mask.ndim == 2:
                kv_len = k_attn.shape[-2]
                causal = torch.ones((seq_len, kv_len), device=q.device, dtype=torch.bool).tril(
                    diagonal=kv_len - seq_len
                )
                pad_mask = attention_mask[:, None, None, :].to(torch.bool)
                attn_mask_4d = causal.unsqueeze(0).unsqueeze(0) & pad_mask
            else:
                attn_mask_4d = attention_mask

        attn_out = F.scaled_dot_product_attention(
            q,
            k_attn,
            v_attn,
            attn_mask=attn_mask_4d,
            dropout_p=0.0,
            is_causal=is_causal,
        )
        if self.o_gate_proj is not None:
            gate = torch.sigmoid(self.o_gate_proj(hidden_states)).transpose(1, 2).unsqueeze(-1)
            attn_out = attn_out * gate

        attn_out = attn_out.transpose(1, 2).contiguous().view(bsz, seq_len, -1)
        return self.o_proj(attn_out), v_state


class TrainLMSwiGLU(nn.Module):
    def __init__(self, config: TrainLMConfig) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=bool(config.mlp_bias))
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=bool(config.mlp_bias))
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=bool(config.mlp_bias))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class TrainLMDecoderLayer(nn.Module):
    def __init__(self, config: TrainLMConfig, layer_idx: int) -> None:
        super().__init__()
        self.input_layernorm = TrainLMRMSNorm(config.hidden_size, eps=float(config.rms_norm_eps))
        self.self_attn = TrainLMAttention(config, layer_idx=layer_idx)
        self.post_attention_layernorm = TrainLMRMSNorm(config.hidden_size, eps=float(config.rms_norm_eps))
        self.mlp = TrainLMSwiGLU(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        position_ids: torch.LongTensor,
        attention_mask: torch.Tensor | None = None,
        v_anchor: torch.Tensor | None = None,
        return_v_state: bool = False,
        past_key_values: Any = None,
        cache_position: torch.LongTensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        residual = hidden_states
        attn_out, v_state = self.self_attn(
            self.input_layernorm(hidden_states),
            position_ids=position_ids,
            attention_mask=attention_mask,
            v_anchor=v_anchor,
            return_v_state=return_v_state,
            past_key_values=past_key_values,
            cache_position=cache_position,
        )
        hidden_states = residual + attn_out
        hidden_states = hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))
        return hidden_states, v_state


class TrainLMPreTrainedModel(PreTrainedModel):
    config_class = TrainLMConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["TrainLMDecoderLayer"]


class TrainLMModel(TrainLMPreTrainedModel):
    def __init__(self, config: TrainLMConfig) -> None:
        super().__init__(config)
        self.embed_tokens = nn.Embedding(
            config.vocab_size, config.hidden_size, padding_idx=config.pad_token_id
        )
        self.layers = nn.ModuleList(
            [TrainLMDecoderLayer(config, layer_idx=i) for i in range(config.num_hidden_layers)]
        )
        self.norm = TrainLMRMSNorm(config.hidden_size, eps=float(config.rms_norm_eps))
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.embed_tokens = value

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        use_cache: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        cache_position: torch.LongTensor | None = None,
    ) -> BaseModelOutputWithPast:
        use_cache = self.config.use_cache if use_cache is None else use_cache
        return_dict = True if return_dict is None else return_dict
        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        bsz, seq_len, _ = inputs_embeds.shape

        if use_cache and past_key_values is None:
            from transformers.cache_utils import DynamicCache

            past_key_values = DynamicCache()

        past_len = past_key_values.get_seq_length() if past_key_values is not None else 0
        if position_ids is None:
            position_ids = torch.arange(
                past_len, past_len + seq_len, device=inputs_embeds.device, dtype=torch.long
            ).unsqueeze(0).expand(bsz, -1)

        hidden_states = inputs_embeds
        all_hidden = () if output_hidden_states else None
        v_anchor = None
        for idx, layer in enumerate(self.layers):
            if output_hidden_states:
                all_hidden = all_hidden + (hidden_states,)
            return_v = bool(getattr(self.config, "use_value_residual", False)) and idx == 0
            hidden_states, v_state = layer(
                hidden_states,
                position_ids=position_ids,
                attention_mask=attention_mask,
                v_anchor=v_anchor,
                return_v_state=return_v,
                past_key_values=past_key_values if use_cache else None,
                cache_position=cache_position,
            )
            if idx == 0 and v_state is not None:
                v_anchor = v_state

        hidden_states = self.norm(hidden_states)
        if output_hidden_states:
            all_hidden = all_hidden + (hidden_states,)

        if not return_dict:
            return tuple(v for v in (hidden_states, past_key_values, all_hidden) if v is not None)
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
            hidden_states=all_hidden,
        )


class TrainLMForCausalLM(TrainLMPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}

    def __init__(self, config: TrainLMConfig) -> None:
        super().__init__(config)
        self.model = TrainLMModel(config)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    def get_input_embeddings(self) -> nn.Module:
        return self.model.embed_tokens

    def set_input_embeddings(self, value: nn.Module) -> None:
        self.model.embed_tokens = value

    def get_output_embeddings(self) -> nn.Module:
        return self.lm_head

    def set_output_embeddings(self, new_embeddings: nn.Module) -> None:
        self.lm_head = new_embeddings

    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        output_attentions: bool | None = None,
        output_hidden_states: bool | None = None,
        return_dict: bool | None = None,
        cache_position: torch.LongTensor | None = None,
        **kwargs,
    ) -> CausalLMOutputWithPast:
        del output_attentions, kwargs
        return_dict = True if return_dict is None else return_dict
        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            cache_position=cache_position,
        )
        logits = self.lm_head(outputs.last_hidden_state)
        if getattr(self.config, "logit_soft_cap", None) is not None:
            cap = float(self.config.logit_soft_cap)
            logits = cap * torch.tanh(logits / cap)

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1),
                ignore_index=-100,
            )

        if not return_dict:
            out = (logits, outputs.past_key_values, outputs.hidden_states)
            return ((loss,) + out) if loss is not None else out
        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
        )
'''


def _candidate_tokenizer_dirs(
    *,
    tokenizer_dir: str | Path | None = None,
    init_checkpoint: str | Path | None = None,
    data_dir: str | Path | None = None,
) -> list[Path]:
    candidates: list[Path] = []
    for raw in (tokenizer_dir, init_checkpoint, data_dir):
        if raw is None:
            continue
        p = Path(raw).expanduser()
        candidates.append(p)
        candidates.append(p.parent)
    seen: set[Path] = set()
    unique: list[Path] = []
    for cand in candidates:
        resolved = cand.resolve() if cand.exists() else cand
        if resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)
    return unique


def bundle_tokenizer_artifacts(
    final_dir: str | Path,
    *,
    tokenizer: Any | None = None,
    tokenizer_dir: str | Path | None = None,
    init_checkpoint: str | Path | None = None,
    data_dir: str | Path | None = None,
    is_native_hf: bool = False,
) -> Path:
    """Copy tokenizer JSON artifacts into ``final_dir`` and normalize ``tokenizer_config.json``."""
    target = Path(final_dir)
    target.mkdir(parents=True, exist_ok=True)

    if tokenizer is not None and callable(getattr(tokenizer, "save_pretrained", None)):
        tokenizer.save_pretrained(target)

    for cand in _candidate_tokenizer_dirs(
        tokenizer_dir=tokenizer_dir,
        init_checkpoint=init_checkpoint,
        data_dir=data_dir,
    ):
        if not cand.is_dir():
            continue
        has_tok_json = (cand / "tokenizer.json").is_file()
        has_special = (cand / "qna_special_tokens.json").is_file()
        if not (has_tok_json or has_special):
            continue
        for fname in TOKENIZER_ARTIFACT_FILES:
            src = cand / fname
            dst = target / fname
            if src.is_file() and not dst.is_file():
                shutil.copy2(src, dst)
        if (target / "tokenizer.json").is_file() and (
            target / "qna_special_tokens.json"
        ).is_file():
            break

    # Normalize tokenizer_config.json for direct AutoTokenizer.from_pretrained()
    tok_cfg_path = target / "tokenizer_config.json"
    tok_cfg: dict[str, Any] = {}
    if tok_cfg_path.is_file():
        try:
            tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
        except Exception:
            tok_cfg = {}
    if (target / "tokenizer.json").is_file() or tok_cfg:
        if not is_native_hf or not tok_cfg.get("tokenizer_class"):
            tok_cfg["tokenizer_class"] = "PreTrainedTokenizerFast"
        special_map_path = target / "special_tokens_map.json"
        special_map: dict[str, Any] = {}
        if special_map_path.is_file():
            try:
                special_map = json.loads(special_map_path.read_text(encoding="utf-8"))
            except Exception:
                special_map = {}
        fallbacks = (
            (("eos_token", None), ("pad_token", None))
            if is_native_hf
            else (("pad_token", "<|pad|>"), ("eos_token", "<|end|>"))
        )
        for key, fallback in fallbacks:
            if not tok_cfg.get(key):
                val = special_map.get(key)
                if isinstance(val, dict):
                    val = val.get("content")
                if not val and tokenizer is not None:
                    val = getattr(tokenizer, key, None)
                if val or fallback:
                    tok_cfg[key] = val or fallback
        tok_cfg_path.write_text(json.dumps(tok_cfg, indent=2) + "\n", encoding="utf-8")

    # Under transformers v5, PreTrainedTokenizerFast.save_pretrained() may omit
    # special_tokens_map.json; synthesize one defensively if missing.
    special_map_path = target / "special_tokens_map.json"
    if not special_map_path.is_file() and (
        (target / "tokenizer.json").is_file()
        or tok_cfg_path.is_file()
        or (target / "qna_special_tokens.json").is_file()
    ):
        qna_special: dict[str, Any] = {}
        qna_special_path = target / "qna_special_tokens.json"
        if qna_special_path.is_file():
            try:
                qna_special = json.loads(qna_special_path.read_text(encoding="utf-8"))
            except Exception:
                qna_special = {}
        synthesized: dict[str, Any] = {}
        for key in ("bos_token", "eos_token", "pad_token", "unk_token"):
            val = None
            if tokenizer is not None:
                val = getattr(tokenizer, key, None)
            if not val:
                val = tok_cfg.get(key) or qna_special.get(key)
            if isinstance(val, dict):
                val = val.get("content")
            if val:
                synthesized[key] = str(val)
        add_special = None
        if tokenizer is not None:
            add_special = getattr(tokenizer, "additional_special_tokens", None)
        if not add_special:
            add_special = tok_cfg.get("additional_special_tokens") or qna_special.get(
                "additional_special_tokens"
            )
        if isinstance(add_special, (list, tuple)) and add_special:
            synthesized["additional_special_tokens"] = [
                str(t.get("content") if isinstance(t, dict) else t) for t in add_special
            ]
        if synthesized:
            special_map_path.write_text(
                json.dumps(synthesized, indent=2) + "\n", encoding="utf-8"
            )

    return target


def write_generation_config(
    final_dir: str | Path,
    *,
    config: Any | None = None,
    tokenizer: Any | None = None,
) -> Path:
    """Write ``generation_config.json`` with valid token IDs and anti-loop defaults."""
    target = Path(final_dir)
    target.mkdir(parents=True, exist_ok=True)

    cfg_dict: dict[str, Any] = {}
    cfg_path = target / "config.json"
    if cfg_path.is_file():
        try:
            cfg_dict = json.loads(cfg_path.read_text(encoding="utf-8"))
        except Exception:
            cfg_dict = {}

    def _resolve_id(attr: str, default: int | None) -> int | None:
        if tokenizer is not None:
            val = getattr(tokenizer, attr, None)
            if isinstance(val, int) and not isinstance(val, bool):
                return int(val)
        if config is not None:
            val = getattr(config, attr, None)
            if isinstance(val, int) and not isinstance(val, bool):
                return int(val)
        val = cfg_dict.get(attr)
        if isinstance(val, int) and not isinstance(val, bool):
            return int(val)
        return default

    pad_id = _resolve_id("pad_token_id", 0)
    eos_id = _resolve_id("eos_token_id", 1)
    bos_id = _resolve_id("bos_token_id", None)

    gen_cfg: dict[str, Any] = {
        "pad_token_id": pad_id,
        "eos_token_id": eos_id,
        "do_sample": True,
        "temperature": 0.7,
        "top_p": 0.92,
        "repetition_penalty": 1.15,
        "no_repeat_ngram_size": 4,
        "use_cache": True,
    }
    if bos_id is not None:
        gen_cfg["bos_token_id"] = bos_id

    out_path = target / "generation_config.json"
    out_path.write_text(json.dumps(gen_cfg, indent=2) + "\n", encoding="utf-8")
    return out_path


def write_standalone_hf_files(final_dir: str | Path) -> Path:
    """Write standalone ``configuration_trainlm.py`` + ``modeling_trainlm.py`` and wire ``auto_map``."""
    target = Path(final_dir)
    target.mkdir(parents=True, exist_ok=True)
    (target / "configuration_trainlm.py").write_text(
        _STANDALONE_CONFIGURATION_PY, encoding="utf-8"
    )
    (target / "modeling_trainlm.py").write_text(
        _STANDALONE_MODELING_PY, encoding="utf-8"
    )

    cfg_path = target / "config.json"
    if cfg_path.is_file():
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg.setdefault("model_type", "trainlm")
        cfg["auto_map"] = {
            "AutoConfig": "configuration_trainlm.TrainLMConfig",
            "AutoModelForCausalLM": "modeling_trainlm.TrainLMForCausalLM",
        }
        cfg_path.write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    return target


def write_model_card(
    final_dir: str | Path,
    *,
    arch_preset: str = "trainlm_small_165m",
    stage: str = "stage1",
    step: int = 0,
    tokens_seen: int | None = None,
    loss: float | None = None,
    hf_repo_id: str | None = None,
) -> Path:
    """Write a concise ``README.md`` model card inside ``final_dir``."""
    target = Path(final_dir)
    target.mkdir(parents=True, exist_ok=True)
    repo_label = hf_repo_id or str(target)
    ppl_str = f"{math.exp(min(float(loss), 20.0)):.2f}" if loss is not None else "n/a"
    loss_str = f"{float(loss):.4f}" if loss is not None else "n/a"
    tok_str = f"{int(tokens_seen):,}" if tokens_seen is not None else "n/a"
    card = (
        f"---\n"
        f"library_name: transformers\n"
        f"tags:\n"
        f"  - trainlm\n"
        f"  - causal-lm\n"
        f"---\n\n"
        f"# {arch_preset} ({stage})\n\n"
        f"- **Step:** `{step}`\n"
        f"- **Tokens Seen:** `{tok_str}`\n"
        f"- **Final Loss:** `{loss_str}`\n"
        f"- **Approx. PPL:** `{ppl_str}`\n\n"
        f"## Quickstart\n\n"
        f"```python\n"
        f"from transformers import AutoModelForCausalLM, AutoTokenizer\n\n"
        f"tok = AutoTokenizer.from_pretrained({repo_label!r})\n"
        f"model = AutoModelForCausalLM.from_pretrained({repo_label!r}, trust_remote_code=True)\n"
        f"inputs = tok(\"The capital of France is\", return_tensors=\"pt\")\n"
        f"inputs.pop(\"token_type_ids\", None)\n"
        f"out = model.generate(**inputs, max_new_tokens=64)\n"
        f"print(tok.decode(out[0], skip_special_tokens=True))\n"
        f"```\n"
    )
    readme_path = target / "README.md"
    readme_path.write_text(card, encoding="utf-8")
    return readme_path


def finalize_hf_export_dir(
    final_dir: str | Path,
    *,
    model_config: Any | None = None,
    tokenizer: Any | None = None,
    tokenizer_dir: str | Path | None = None,
    init_checkpoint: str | Path | None = None,
    data_dir: str | Path | None = None,
    metrics_jsonl_path: str | Path | None = None,
    arch_preset: str = "trainlm_small_165m",
    stage: str = "stage1",
    step: int = 0,
    tokens_seen: int | None = None,
    loss: float | None = None,
    hf_repo_id: str | None = None,
) -> Path:
    """Make ``final_dir`` self-contained for HF Hub and ``AutoModelForCausalLM(..., trust_remote_code=True)``."""
    target = Path(final_dir)
    target.mkdir(parents=True, exist_ok=True)

    detected_model_type = str(getattr(model_config, "model_type", "") or "").strip().lower()
    if not detected_model_type and (target / "config.json").is_file():
        try:
            detected_model_type = str(
                json.loads((target / "config.json").read_text(encoding="utf-8")).get("model_type", "")
            ).strip().lower()
        except Exception:
            detected_model_type = ""
    is_native_hf = bool(detected_model_type and detected_model_type not in {"trainlm"})

    bundle_tokenizer_artifacts(
        target,
        tokenizer=tokenizer,
        tokenizer_dir=tokenizer_dir,
        init_checkpoint=init_checkpoint,
        data_dir=data_dir,
        is_native_hf=is_native_hf,
    )
    if not is_native_hf:
        write_standalone_hf_files(target)
    write_generation_config(target, config=model_config, tokenizer=tokenizer)
    if metrics_jsonl_path is not None and Path(metrics_jsonl_path).is_file():
        dst_metrics = target / "metrics.jsonl"
        if Path(metrics_jsonl_path).resolve() != dst_metrics.resolve():
            shutil.copy2(metrics_jsonl_path, dst_metrics)
    write_model_card(
        target,
        arch_preset=arch_preset,
        stage=stage,
        step=step,
        tokens_seen=tokens_seen,
        loss=loss,
        hf_repo_id=hf_repo_id,
    )
    return target


def atomic_save_model_snapshot(model: Any, tokenizer: Any | None, target_dir: Path) -> Path:
    """Save unwrapped model (+ optional tokenizer) to `.tmp` and atomically rename."""
    import os

    unwrapped = getattr(model, "_orig_mod", model)
    unwrapped = getattr(unwrapped, "module", unwrapped)
    target_dir = Path(target_dir)
    target_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = target_dir.parent / f".{target_dir.name}.tmp.{os.getpid()}"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    try:
        unwrapped.save_pretrained(tmp_dir)
        if tokenizer is not None:
            tokenizer.save_pretrained(tmp_dir)
        if target_dir.exists():
            backup = target_dir.parent / f".{target_dir.name}.bak.{os.getpid()}"
            os.replace(target_dir, backup)
            os.replace(tmp_dir, target_dir)
            shutil.rmtree(backup, ignore_errors=True)
        else:
            os.replace(tmp_dir, target_dir)
    except BaseException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise
    return target_dir


def detect_accelerator_kind() -> str:
    """Detect ``'cuda'`` or ``'cpu'``."""
    try:
        import torch

        if torch.cuda.is_available():
            return "cuda"
    except Exception:
        pass
    return "cpu"


def make_synthetic_dataset(num_examples: int, seq_len: int, *, vocab_size: int = 256) -> list[dict[str, Any]]:
    """Build a tiny deterministic synthetic dataset for --dry-run checks."""
    import torch

    gen = torch.Generator().manual_seed(0)
    rows: list[dict[str, Any]] = []
    for _ in range(int(num_examples)):
        ids = torch.randint(0, int(vocab_size), (int(seq_len),), generator=gen, dtype=torch.long)
        rows.append({"input_ids": ids, "labels": ids.clone()})
    return rows


def resolve_save_strategy_and_steps(
    *,
    save_steps_override: int | None,
    save_total_limit_override: int | None,
    cfg: dict[str, Any] | None = None,
) -> tuple[str, int, int | None]:
    """Resolve ``(save_strategy, save_steps, save_total_limit)`` cleanly."""
    cfg = cfg or {}
    steps = int(save_steps_override if save_steps_override is not None else cfg.get("save_steps", 0))
    limit = (
        int(save_total_limit_override)
        if save_total_limit_override is not None
        else (int(cfg["save_total_limit"]) if cfg.get("save_total_limit") is not None else (2 if steps > 0 else None))
    )
    strategy = "steps" if steps > 0 else "no"
    return strategy, steps, limit


def resolve_logits_chunk_size(seq_len: int, *, cfg: dict[str, Any] | None = None) -> int:
    cfg = cfg or {}
    if cfg.get("logits_chunk_size") is not None:
        return int(cfg["logits_chunk_size"])
    return 1024 if int(seq_len) >= 1024 else 256


def resolve_loss_rematerialization(*, cfg: dict[str, Any] | None = None) -> bool:
    cfg = cfg or {}
    return bool(cfg.get("rematerialize_loss", False))


__all__ = [
    "TOKENIZER_ARTIFACT_FILES",
    "atomic_save_model_snapshot",
    "bundle_tokenizer_artifacts",
    "detect_accelerator_kind",
    "finalize_hf_export_dir",
    "make_synthetic_dataset",
    "resolve_save_strategy_and_steps",
    "write_generation_config",
    "write_model_card",
    "write_standalone_hf_files",
]
