from __future__ import annotations

from transformers import PretrainedConfig


class TrainLMConfig(PretrainedConfig):
    """
    Configuration class for TrainLM.

    The default configuration represents the official TrainLM v1
    reference architecture.
    """

    model_type = "trainlm"

    head_dim: int
    num_key_value_groups: int

    def __init__(
        self,
        # ------------------------------------------------------------------
        # Vocabulary & Embeddings
        # ------------------------------------------------------------------
        vocab_size: int = 32000,
        pad_token_id: int | None = None,
        bos_token_id: int = 1,
        eos_token_id: int = 2,
        tie_word_embeddings: bool = True,
        # ------------------------------------------------------------------
        # Core Architecture
        # ------------------------------------------------------------------
        hidden_size: int = 768,
        num_hidden_layers: int = 12,
        # ------------------------------------------------------------------
        # Attention
        # ------------------------------------------------------------------
        num_attention_heads: int = 12,
        num_key_value_heads: int = 4,
        attention_bias: bool = False,
        attention_dropout: float = 0.0,
        # ------------------------------------------------------------------
        # Feed-Forward Network
        # ------------------------------------------------------------------
        intermediate_size: int = 3072,
        hidden_act: str = "silu",
        mlp_bias: bool = False,
        # ------------------------------------------------------------------
        # Normalization
        # ------------------------------------------------------------------
        rms_norm_eps: float = 1e-6,
        # ------------------------------------------------------------------
        # Positional Encoding
        # ------------------------------------------------------------------
        rope_theta: float = 10000.0,
        # ------------------------------------------------------------------
        # Initialization
        # ------------------------------------------------------------------
        initializer_range: float = 0.02,
        # ------------------------------------------------------------------
        # Sequence Limits
        # ------------------------------------------------------------------
        max_position_embeddings: int = 2048,
        # ------------------------------------------------------------------
        # Opt-in Architecture & Packed Sequence Controls (default off)
        # ------------------------------------------------------------------
        pack_doc_boundary_mask: bool = False,
        doc_boundary_eos_token_id: int | None = None,
        use_value_residual: bool = False,
        use_qk_norm: bool = False,
        use_attn_output_gate: bool = False,
        use_fused_projections: bool = False,
        deep_init_scale: bool = False,
        mtp_num_heads: int = 0,
        mtp_loss_weight: float = 0.2,
        attn_impl: str = "auto",
        use_cache: bool = True,
        **kwargs,
    ) -> None:
        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )
        self.use_cache = bool(use_cache)

        #
        # Vocabulary
        #
        self.vocab_size = vocab_size
        self.tie_word_embeddings = tie_word_embeddings

        #
        # Architecture
        #
        self.hidden_size = hidden_size
        self.num_hidden_layers = num_hidden_layers

        #
        # Attention
        #
        self.num_attention_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout

        #
        # Feed-forward
        #
        self.intermediate_size = intermediate_size
        self.hidden_act = hidden_act
        self.mlp_bias = mlp_bias

        #
        # Normalization
        #
        self.rms_norm_eps = rms_norm_eps

        #
        # RoPE
        #
        self.rope_theta = rope_theta

        #
        # Initialization
        #
        self.initializer_range = initializer_range

        #
        # Sequence length
        #
        self.max_position_embeddings = max_position_embeddings

        #
        # Opt-in architecture & packing controls
        #
        self.pack_doc_boundary_mask = pack_doc_boundary_mask
        self.doc_boundary_eos_token_id = doc_boundary_eos_token_id
        self.use_value_residual = use_value_residual
        self.use_qk_norm = use_qk_norm
        self.use_attn_output_gate = use_attn_output_gate
        self.use_fused_projections = use_fused_projections
        self.deep_init_scale = deep_init_scale
        self.mtp_num_heads = int(mtp_num_heads)
        self.mtp_loss_weight = float(mtp_loss_weight)
        self.attn_impl = str(attn_impl or "auto").lower()

        self._validate()

        self.head_dim = (
            self.hidden_size //
            self.num_attention_heads
        )

        self.num_key_value_groups = (
            self.num_attention_heads //
            self.num_key_value_heads
        )

    def _validate(self) -> None:
        """Validate configuration values."""

        integer_fields = {
            "vocab_size": self.vocab_size,
            "hidden_size": self.hidden_size,
            "num_hidden_layers": self.num_hidden_layers,
            "num_attention_heads": self.num_attention_heads,
            "num_key_value_heads": self.num_key_value_heads,
            "intermediate_size": self.intermediate_size,
            "max_position_embeddings": self.max_position_embeddings,
        }

        for name, value in integer_fields.items():
            if value <= 0:
                raise ValueError(
                    f"'{name}' must be greater than 0, got {value}."
                )

        if self.rms_norm_eps <= 0:
            raise ValueError(
                "'rms_norm_eps' must be greater than 0."
            )

        if self.rope_theta <= 0:
            raise ValueError(
                "'rope_theta' must be greater than 0."
            )

        if self.initializer_range <= 0:
            raise ValueError(
                "'initializer_range' must be greater than 0."
            )

        if not 0.0 <= self.attention_dropout <= 1.0:
            raise ValueError(
                "'attention_dropout' must be between 0.0 and 1.0."
            )

        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(
                "'hidden_size' must be divisible by "
                "'num_attention_heads'."
            )

        if (
            self.num_attention_heads
            % self.num_key_value_heads
            != 0
        ):
            raise ValueError(
                "'num_attention_heads' must be divisible by "
                "'num_key_value_heads'."
            )

        if not self.tie_word_embeddings:
            raise ValueError(
                "TrainLM v1 requires tied word embeddings."
            )

        if self.attention_bias:
            raise ValueError(
                "TrainLM v1 uses bias-free attention projections."
            )

        if self.mlp_bias:
            raise ValueError(
                "TrainLM v1 uses bias-free feed-forward projections."
            )

        if self.hidden_act != "silu":
            raise ValueError(
                "TrainLM v1 requires 'hidden_act=\"silu\"'."
            )

        for flag_name in (
            "pack_doc_boundary_mask",
            "use_value_residual",
            "use_qk_norm",
            "use_attn_output_gate",
            "use_fused_projections",
            "deep_init_scale",
        ):
            if not isinstance(getattr(self, flag_name), bool):
                raise ValueError(f"'{flag_name}' must be a boolean.")

        if isinstance(self.mtp_num_heads, bool) or self.mtp_num_heads not in (0, 1):
            raise ValueError("'mtp_num_heads' must be 0 or 1.")
        if self.mtp_loss_weight < 0.0:
            raise ValueError("'mtp_loss_weight' must be >= 0.0.")

        if self.attn_impl not in {"auto", "flex", "sdpa", "varlen"}:
            raise ValueError("'attn_impl' must be one of 'auto', 'flex', 'sdpa', or 'varlen'.")

        if self.doc_boundary_eos_token_id is not None:
            if isinstance(self.doc_boundary_eos_token_id, bool) or not isinstance(
                self.doc_boundary_eos_token_id, int
            ) or self.doc_boundary_eos_token_id < 0:
                raise ValueError("'doc_boundary_eos_token_id' must be a non-negative integer or None.")

    @classmethod
    def _build_dense_preset(cls, defaults: dict, **overrides) -> "TrainLMConfig":
        if "qk_norm" in overrides:
            qk_norm_val = overrides.pop("qk_norm")
            overrides.setdefault("use_qk_norm", qk_norm_val)
        head_dim = overrides.pop("head_dim", None)
        merged = dict(defaults)
        merged.update(overrides)
        if head_dim is not None and "num_attention_heads" not in overrides:
            hd = int(head_dim)
            if hd <= 0 or merged["hidden_size"] % hd != 0:
                raise ValueError(
                    f"'hidden_size' ({merged['hidden_size']}) must be divisible by head_dim ({hd})."
                )
            merged["num_attention_heads"] = merged["hidden_size"] // hd
        return cls(**merged)

    @classmethod
    def trainlm_qna_85m(cls, **overrides) -> "TrainLMConfig":
        """~88.1M TPU v5e-aligned dense TrainLM baseline for tool-using Q&A.

        Dimensions align with TPU MXU / Splash Attention tiles (``hidden_size=768``,
        ``num_hidden_layers=12``, ``num_attention_heads=6``, ``num_key_value_heads=2``,
        ``head_dim=128``, ``intermediate_size=2048``, ``vocab_size=16384`` default).
        """
        defaults = {
            "vocab_size": 16384,
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "tie_word_embeddings": True,
            "hidden_size": 768,
            "num_hidden_layers": 12,
            "num_attention_heads": 6,
            "num_key_value_heads": 2,
            "intermediate_size": 2048,
            "use_qk_norm": True,
            "use_value_residual": True,
            "deep_init_scale": True,
            "rms_norm_eps": 1e-5,
            "rope_theta": 100000.0,
            "max_position_embeddings": 2048,
            "use_cache": False,
        }
        return cls._build_dense_preset(defaults, **overrides)

    @classmethod
    def trainlm_small_165m(cls, **overrides) -> "TrainLMConfig":
        """~164M 128-aligned dense TrainLM preset (``vocab_size=32768`` default)."""
        defaults = {
            "vocab_size": 32768,
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "tie_word_embeddings": True,
            "hidden_size": 768,
            "num_hidden_layers": 22,
            "num_attention_heads": 6,
            "num_key_value_heads": 2,
            "intermediate_size": 2048,
            "use_qk_norm": True,
            "use_value_residual": True,
            "use_attn_output_gate": True,
            "deep_init_scale": True,
            "rms_norm_eps": 1e-5,
            "rope_theta": 100000.0,
            "max_position_embeddings": 2048,
            "use_cache": False,
        }
        return cls._build_dense_preset(defaults, **overrides)

    @classmethod
    def trainlm_medium_385m(cls, **overrides) -> "TrainLMConfig":
        """~386M 128-aligned dense TrainLM preset (``vocab_size=32768`` default)."""
        defaults = {
            "vocab_size": 32768,
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "tie_word_embeddings": True,
            "hidden_size": 1024,
            "num_hidden_layers": 28,
            "num_attention_heads": 8,
            "num_key_value_heads": 4,
            "intermediate_size": 3072,
            "use_qk_norm": True,
            "use_value_residual": True,
            "use_attn_output_gate": True,
            "deep_init_scale": True,
            "rms_norm_eps": 1e-5,
            "rope_theta": 100000.0,
            "max_position_embeddings": 2048,
            "use_cache": False,
        }
        return cls._build_dense_preset(defaults, **overrides)

    @classmethod
    def trainlm_big_1b(cls, **overrides) -> "TrainLMConfig":
        """~1.01B 128-aligned dense TrainLM preset (``vocab_size=32768`` default)."""
        defaults = {
            "vocab_size": 32768,
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "tie_word_embeddings": True,
            "hidden_size": 1536,
            "num_hidden_layers": 35,
            "num_attention_heads": 12,
            "num_key_value_heads": 4,
            "intermediate_size": 4608,
            "use_qk_norm": True,
            "use_value_residual": True,
            "use_attn_output_gate": True,
            "deep_init_scale": True,
            "rms_norm_eps": 1e-5,
            "rope_theta": 100000.0,
            "max_position_embeddings": 2048,
            "use_cache": False,
        }
        return cls._build_dense_preset(defaults, **overrides)

    @classmethod
    def trainlm_coder_4b(cls, **overrides) -> "TrainLMConfig":
        """~4.0B 128-aligned dense TrainLM coder preset (36L, H=3072, I=9216, 24Q/4KV)."""
        defaults = {
            "vocab_size": 32768,
            "pad_token_id": 0,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "tie_word_embeddings": True,
            "hidden_size": 3072,
            "num_hidden_layers": 36,
            "num_attention_heads": 24,
            "num_key_value_heads": 4,
            "head_dim": 128,
            "intermediate_size": 9216,
            "use_qk_norm": True,
            "use_value_residual": True,
            "use_attn_output_gate": True,
            "deep_init_scale": True,
            "rms_norm_eps": 1e-5,
            "rope_theta": 100000.0,
            "max_position_embeddings": 4096,
            "use_cache": False,
        }
        return cls._build_dense_preset(defaults, **overrides)


class LaughLMLoopConfig(TrainLMConfig):
    """Configuration for looped-depth Prelude + Recurrent Core + Coda Causal LM."""

    model_type = "trainlm_loop"

    def __init__(
        self,
        *,
        num_prelude_layers: int = 2,
        num_core_layers: int = 4,
        num_coda_layers: int = 2,
        num_loop_iterations: int = 4,
        train_min_loops: int = 2,
        train_max_loops: int = 4,
        truncated_bptt_steps: int = 4,
        use_pallas_recurrent_norm: bool = True,
        deep_init_scale: bool = False,
        loop_depth_schedule: tuple[int, ...] | list[int] | str | None = None,
        use_arloop: bool = False,
        arloop_window: int = 4,
        use_value_embeddings: bool = False,
        value_embed_dim_mode: str = "kv",
        value_emb_layer_indices: tuple[int, ...] | list[int] | None = None,
        mlp_activation: str = "swiglu",
        use_input_injection: bool = True,
        loop_stochastic_depth: float = 0.0,
        kv_cache_mode: str = "per_loop",
        mtp_num_heads: int = 0,
        mtp_mode: str = "soft_mtp",
        mtp_loss_weight: float = 0.0,
        **kwargs,
    ):
        self.num_prelude_layers = int(num_prelude_layers)
        self.num_core_layers = int(num_core_layers)
        self.num_coda_layers = int(num_coda_layers)
        self.num_loop_iterations = int(num_loop_iterations)
        self.train_min_loops = int(train_min_loops)
        self.train_max_loops = int(train_max_loops)
        self.truncated_bptt_steps = int(truncated_bptt_steps)
        if not isinstance(use_pallas_recurrent_norm, bool):
            raise ValueError("'use_pallas_recurrent_norm' must be a boolean.")
        self.use_pallas_recurrent_norm = use_pallas_recurrent_norm
        if isinstance(loop_depth_schedule, str):
            parts = [p.strip() for p in loop_depth_schedule.split(",") if p.strip()]
            loop_depth_schedule = tuple(int(p) for p in parts)
        elif isinstance(loop_depth_schedule, list):
            loop_depth_schedule = tuple(loop_depth_schedule)
        self.loop_depth_schedule = loop_depth_schedule
        self.use_arloop = bool(use_arloop)
        self.arloop_window = int(arloop_window)
        self.use_value_embeddings = bool(use_value_embeddings)
        if str(value_embed_dim_mode) not in {"kv", "model"}:
            raise ValueError(
                f"'value_embed_dim_mode' must be 'kv' or 'model', got {value_embed_dim_mode!r}."
            )
        self.value_embed_dim_mode = str(value_embed_dim_mode)
        self.value_emb_layer_indices = (
            list(value_emb_layer_indices) if value_emb_layer_indices is not None else None
        )
        self.mlp_activation = str(mlp_activation)
        self.use_input_injection = bool(use_input_injection)
        self.loop_stochastic_depth = float(loop_stochastic_depth)
        self.kv_cache_mode = str(kv_cache_mode)
        kwargs.setdefault(
            "num_hidden_layers",
            self.num_prelude_layers + self.num_core_layers + self.num_coda_layers,
        )
        super().__init__(deep_init_scale=deep_init_scale, **kwargs)
        self.mtp_num_heads = int(mtp_num_heads)
        self.mtp_mode = str(mtp_mode)
        self.mtp_loss_weight = float(mtp_loss_weight)

    def _validate(self) -> None:
        super()._validate()
        if self.num_prelude_layers < 0:
            raise ValueError("'num_prelude_layers' must be >= 0.")
        if self.num_core_layers <= 0:
            raise ValueError("'num_core_layers' must be > 0.")
        if self.num_coda_layers < 0:
            raise ValueError("'num_coda_layers' must be >= 0.")
        if self.num_loop_iterations <= 0:
            raise ValueError("'num_loop_iterations' must be > 0.")
        if self.train_min_loops <= 0:
            raise ValueError("'train_min_loops' must be > 0.")
        if self.train_max_loops < self.train_min_loops:
            raise ValueError("'train_max_loops' must be >= 'train_min_loops'.")
        if self.truncated_bptt_steps <= 0:
            raise ValueError("'truncated_bptt_steps' must be > 0.")
        if self.loop_depth_schedule is not None:
            if not isinstance(self.loop_depth_schedule, tuple) or not self.loop_depth_schedule:
                raise ValueError("'loop_depth_schedule' must be a non-empty sequence of positive ints.")
            if any(isinstance(v, bool) or not isinstance(v, int) or v <= 0 for v in self.loop_depth_schedule):
                raise ValueError("'loop_depth_schedule' entries must be positive integers.")
            if len(set(self.loop_depth_schedule)) > 6:
                raise ValueError(
                    "'loop_depth_schedule' supports at most 6 unique depths to bound XLA compilation cache."
                )

    def effective_num_layers(self, active_loops: int | None = None) -> int:
        """Return total executed transformer layers for ``active_loops`` recurrent passes."""
        loops = self.num_loop_iterations if active_loops is None else int(active_loops)
        return self.num_prelude_layers + loops * self.num_core_layers + self.num_coda_layers

    @classmethod
    def laughlm_loop_135m(cls, **overrides) -> "LaughLMLoopConfig":
        """111M stored / 167M non-embedding (211M total) effective-active preset for TPU v5e-1.

        All projection, intermediate, vocab, and head dimensions are multiples of
        128 (``hidden_size=896``, ``intermediate_size=2432``, ``head_dim=128``,
        ``vocab_size=49152``) to saturate v5e-1 MXUs and activate unpadded
        Pallas Splash Attention.
        """
        defaults = {
            "vocab_size": 49152,
            "hidden_size": 896,
            "intermediate_size": 2432,
            "num_attention_heads": 7,
            "num_key_value_heads": 1,
            "num_prelude_layers": 2,
            "num_core_layers": 4,
            "num_coda_layers": 2,
            "num_loop_iterations": 4,
            "train_min_loops": 2,
            "train_max_loops": 4,
            "truncated_bptt_steps": 4,
            "use_pallas_recurrent_norm": True,
            "max_position_embeddings": 2048,
            "rope_theta": 100000.0,
            "rms_norm_eps": 1e-5,
            "tie_word_embeddings": True,
            "use_cache": False,
        }
        defaults.update(overrides)
        return cls(**defaults)

    @classmethod
    def _build_v6e_tiny_preset(cls, defaults: dict, **overrides) -> "LaughLMLoopConfig":
        head_dim = overrides.pop("head_dim", None)
        merged = dict(defaults)
        merged.update(overrides)
        if head_dim is not None and "num_attention_heads" not in overrides:
            hd = int(head_dim)
            if hd <= 0 or merged["hidden_size"] % hd != 0:
                raise ValueError(
                    f"'hidden_size' ({merged['hidden_size']}) must be divisible by head_dim ({hd})."
                )
            merged["num_attention_heads"] = merged["hidden_size"] // hd
        return cls(**merged)

    @classmethod
    def laughlm_nano_31m(cls, **overrides) -> "LaughLMLoopConfig":
        """~30.7M stored / 18-effective-layer TPU v6e roofline-tuned looped preset."""
        defaults = {
            "vocab_size": 8192,
            "bos_token_id": 1,
            "eos_token_id": 0,
            "pad_token_id": 2,
            "hidden_size": 768,
            "intermediate_size": 2048,
            "num_attention_heads": 6,
            "num_key_value_heads": 1,
            "num_prelude_layers": 1,
            "num_core_layers": 2,
            "num_coda_layers": 1,
            "num_loop_iterations": 8,
            "train_min_loops": 4,
            "train_max_loops": 8,
            "truncated_bptt_steps": 8,
            "use_pallas_recurrent_norm": True,
            "max_position_embeddings": 2048,
            "rope_theta": 100000.0,
            "rms_norm_eps": 1e-5,
            "tie_word_embeddings": True,
            "use_cache": False,
        }
        return cls._build_v6e_tiny_preset(defaults, **overrides)

    @classmethod
    def laughlm_micro_44m(cls, **overrides) -> "LaughLMLoopConfig":
        """~43.0M stored / 18-effective-layer TPU v6e roofline-tuned looped preset."""
        defaults = {
            "vocab_size": 8192,
            "bos_token_id": 1,
            "eos_token_id": 0,
            "pad_token_id": 2,
            "hidden_size": 1024,
            "intermediate_size": 2048,
            "num_attention_heads": 8,
            "num_key_value_heads": 1,
            "num_prelude_layers": 1,
            "num_core_layers": 2,
            "num_coda_layers": 1,
            "num_loop_iterations": 8,
            "train_min_loops": 4,
            "train_max_loops": 8,
            "truncated_bptt_steps": 8,
            "use_pallas_recurrent_norm": True,
            "max_position_embeddings": 2048,
            "rope_theta": 100000.0,
            "rms_norm_eps": 1e-5,
            "tie_word_embeddings": True,
            "use_cache": False,
        }
        return cls._build_v6e_tiny_preset(defaults, **overrides)

    @classmethod
    def trainlm_nano_loop_47m(cls, **overrides) -> "LaughLMLoopConfig":
        """~46.5M stored / 20-effective-layer (2 + 4x4 + 2) Nano-Loop preset."""
        defaults = {
            "vocab_size": 16384,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 0,
            "hidden_size": 640,
            "intermediate_size": 1792,
            "num_attention_heads": 10,
            "num_key_value_heads": 2,
            "head_dim": 64,
            "num_prelude_layers": 2,
            "num_core_layers": 4,
            "num_coda_layers": 2,
            "num_loop_iterations": 4,
            "train_min_loops": 2,
            "train_max_loops": 4,
            "truncated_bptt_steps": 4,
            "use_pallas_recurrent_norm": True,
            "use_qk_norm": True,
            "max_position_embeddings": 4096,
            "rope_theta": 100000.0,
            "rms_norm_eps": 1e-5,
            "tie_word_embeddings": True,
            "use_cache": False,
        }
        return cls._build_v6e_tiny_preset(defaults, **overrides)

    @classmethod
    def trainlm_micro_loop_90m(cls, **overrides) -> "LaughLMLoopConfig":
        """~89.5M stored / 30-effective-layer (3 + 6x4 + 3) Micro-Loop preset."""
        defaults = {
            "vocab_size": 16384,
            "bos_token_id": 1,
            "eos_token_id": 2,
            "pad_token_id": 0,
            "hidden_size": 768,
            "intermediate_size": 2048,
            "num_attention_heads": 12,
            "num_key_value_heads": 4,
            "head_dim": 64,
            "num_prelude_layers": 3,
            "num_core_layers": 6,
            "num_coda_layers": 3,
            "num_loop_iterations": 4,
            "train_min_loops": 2,
            "train_max_loops": 4,
            "truncated_bptt_steps": 4,
            "use_pallas_recurrent_norm": True,
            "use_qk_norm": True,
            "max_position_embeddings": 4096,
            "rope_theta": 100000.0,
            "rms_norm_eps": 1e-5,
            "tie_word_embeddings": True,
            "use_cache": False,
        }
        return cls._build_v6e_tiny_preset(defaults, **overrides)


def trainlm_qna_85m(**overrides) -> TrainLMConfig:
    """Return the TPU-aligned ~88M dense TrainLM configuration for tool-using Q&A."""
    return TrainLMConfig.trainlm_qna_85m(**overrides)


def trainlm_small_165m(**overrides) -> TrainLMConfig:
    """Return the ~164M 128-aligned dense TrainLM configuration (32k default vocab)."""
    return TrainLMConfig.trainlm_small_165m(**overrides)


def trainlm_medium_385m(**overrides) -> TrainLMConfig:
    """Return the ~386M 128-aligned dense TrainLM configuration (32k default vocab)."""
    return TrainLMConfig.trainlm_medium_385m(**overrides)


def trainlm_big_1b(**overrides) -> TrainLMConfig:
    """Return the ~1.01B 128-aligned dense TrainLM configuration (32k default vocab)."""
    return TrainLMConfig.trainlm_big_1b(**overrides)


def _register_trainlm_configs() -> None:
    try:
        from transformers import AutoConfig

        AutoConfig.register(TrainLMConfig.model_type, TrainLMConfig, exist_ok=True)
        AutoConfig.register(LaughLMLoopConfig.model_type, LaughLMLoopConfig, exist_ok=True)
    except Exception:
        pass


_register_trainlm_configs()
