"""Language model loss policy."""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal


@dataclass(frozen=True, slots=True)
class LossConfig:
    """Configure loss ownership and numerically relevant behavior."""

    implementation: Literal[
        "auto", "causal_lm", "model", "chunked_linear"
    ] = "auto"
    ignore_index: int = -100
    normalization: Literal["supervised_tokens", "batch"] = "supervised_tokens"
    z_loss: float = 0.0
    logits_chunk_size: int | None = None
    logit_soft_cap: float | None = None

    @property
    def z_loss_weight(self) -> float:
        return self.z_loss

    def __post_init__(self) -> None:
        if self.implementation not in {
            "auto", "causal_lm", "model", "chunked_linear"
        }:
            raise ValueError(
                f"Unsupported loss implementation: {self.implementation}"
            )
        if self.normalization not in {"supervised_tokens", "batch"}:
            raise ValueError(
                f"Unsupported loss normalization: {self.normalization}"
            )
        if isinstance(self.z_loss, bool) or not isinstance(self.z_loss, (int, float)) or not math.isfinite(self.z_loss) or self.z_loss < 0:
            raise ValueError("'loss.z_loss' must be non-negative.")
        if self.logits_chunk_size is not None and self.logits_chunk_size <= 0:
            raise ValueError("'loss.logits_chunk_size' must be positive.")
        if self.logit_soft_cap is not None and (
            isinstance(self.logit_soft_cap, bool)
            or not isinstance(self.logit_soft_cap, (int, float))
            or not math.isfinite(self.logit_soft_cap)
            or self.logit_soft_cap <= 0
        ):
            raise ValueError("'loss.logit_soft_cap' must be finite and positive.")
        if self.implementation == "model" and (
            self.ignore_index != -100
            or self.normalization != "supervised_tokens"
            or self.z_loss != 0.0
            or self.logit_soft_cap is not None
        ):
            raise ValueError(
                "'loss.implementation: model' requires ignore_index=-100, "
                "supervised-token normalization, z_loss=0, and logit_soft_cap=None."
            )
