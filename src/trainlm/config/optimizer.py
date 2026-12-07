"""
Optimizer configuration.

This module defines the configuration required to construct a PyTorch
optimizer. The actual optimizer implementation is provided by
``torch.optim`` and is created by the OptimizerFactory.

The configuration intentionally describes *what* optimizer to construct,
not *how* parameter groups are created.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

DTypeName = Literal["float32", "float16", "bfloat16"]
DecayMode = Literal["decoupled"]


@dataclass(frozen=True, slots=True)
class OptimizerConfig:
    """
    Optimizer configuration.

    Notes
    -----
    TrainLM delegates optimizer implementations to ``torch.optim``.
    """

    name: Literal[
        "adamw",
        "adamw_bf16",
        "adamw_8bit",
        "paged_adamw_8bit",
        "torchao_adamw_8bit",
        "muon",
    ] = "adamw"

    learning_rate: float = 3e-4

    betas: tuple[float, float] = (0.9, 0.95)

    eps: float = 1e-8

    weight_decay: float = 0.1

    fused: bool = True

    parameter_dtype: DTypeName | None = None

    mu_dtype: DTypeName = "float32"

    nu_dtype: DTypeName = "float32"

    decay_mode: DecayMode = "decoupled"

    muon_momentum: float = 0.95

    muon_nesterov: bool = True

    muon_ns_steps: int = 5

    muon_ns_coefficients: tuple[float, float, float] = (3.4445, -4.7750, 2.0315)

    muon_rms_scale: float = 0.2

    muon_adjust_lr: Literal["match_rms_adamw", "spectral", "none"] = "match_rms_adamw"

    muon_ns_dtype: Literal["bfloat16", "float32"] = "bfloat16"

    muon_adamw_lr: float | None = None

    muon_adamw_weight_decay: float | None = None

    cautious_weight_decay: bool = False

    def __post_init__(self) -> None:
        if self.name not in {
            "adamw",
            "adamw_bf16",
            "adamw_8bit",
            "paged_adamw_8bit",
            "torchao_adamw_8bit",
            "muon",
        }:
            raise ValueError(f"Unsupported optimizer: {self.name}")
        if not isinstance(self.learning_rate, (int, float)) or self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if (
            len(self.betas) != 2
            or any(
                not isinstance(beta, (int, float)) or not 0 <= beta < 1
                for beta in self.betas
            )
        ):
            raise ValueError("betas must contain two values in [0, 1).")
        if not isinstance(self.eps, (int, float)) or self.eps <= 0:
            raise ValueError("eps must be positive.")
        if not isinstance(self.weight_decay, (int, float)) or self.weight_decay < 0:
            raise ValueError("weight_decay must be non-negative.")
        if not isinstance(self.fused, bool):
            raise ValueError("fused must be boolean.")
        valid_dtypes = {"float32", "float16", "bfloat16"}
        for name in ("parameter_dtype", "mu_dtype", "nu_dtype"):
            value = getattr(self, name)
            if value is not None and value not in valid_dtypes:
                raise ValueError(f"Unsupported {name}: {value}")
        if self.decay_mode != "decoupled":
            raise ValueError("Only decoupled AdamW weight decay is supported.")
        if (
            isinstance(self.muon_momentum, bool)
            or not isinstance(self.muon_momentum, (int, float))
            or not 0 <= self.muon_momentum < 1
        ):
            raise ValueError("muon_momentum must be in [0, 1).")
        if not isinstance(self.muon_nesterov, bool):
            raise ValueError("muon_nesterov must be boolean.")
        if (
            isinstance(self.muon_ns_steps, bool)
            or not isinstance(self.muon_ns_steps, int)
            or self.muon_ns_steps < 1
        ):
            raise ValueError("muon_ns_steps must be a positive integer.")
        if (
            not isinstance(self.muon_ns_coefficients, tuple)
            or len(self.muon_ns_coefficients) != 3
            or any(
                isinstance(coeff, bool) or not isinstance(coeff, (int, float))
                for coeff in self.muon_ns_coefficients
            )
        ):
            raise ValueError("muon_ns_coefficients must contain three numeric coefficients.")
        if (
            isinstance(self.muon_rms_scale, bool)
            or not isinstance(self.muon_rms_scale, (int, float))
            or self.muon_rms_scale <= 0
        ):
            raise ValueError("muon_rms_scale must be positive.")
        if self.muon_adjust_lr not in {"match_rms_adamw", "spectral", "none"}:
            raise ValueError(f"Unsupported muon_adjust_lr: {self.muon_adjust_lr}")
        if self.muon_ns_dtype not in {"bfloat16", "float32"}:
            raise ValueError(f"Unsupported muon_ns_dtype: {self.muon_ns_dtype}")
        if self.muon_adamw_lr is not None and (
            isinstance(self.muon_adamw_lr, bool)
            or not isinstance(self.muon_adamw_lr, (int, float))
            or self.muon_adamw_lr <= 0
        ):
            raise ValueError("muon_adamw_lr must be positive when configured.")
        if self.muon_adamw_weight_decay is not None and (
            isinstance(self.muon_adamw_weight_decay, bool)
            or not isinstance(self.muon_adamw_weight_decay, (int, float))
            or self.muon_adamw_weight_decay < 0
        ):
            raise ValueError("muon_adamw_weight_decay must be non-negative when configured.")
        if not isinstance(self.cautious_weight_decay, bool):
            raise ValueError("cautious_weight_decay must be boolean.")
