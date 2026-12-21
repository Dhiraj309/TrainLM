from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from trainlm.config import TrainLMConfig

from .fused_ops import apply_fused_silu_mul


class TrainLMSwiGLU(nn.Module):
    """
    SwiGLU feed-forward network.

    Applies the following transformation:

        down_proj(silu(gate_proj(x)) * up_proj(x))
    """

    gate_proj: nn.Linear | None
    up_proj: nn.Linear | None
    gate_up_proj: nn.Linear | None
    down_proj: nn.Linear

    def __init__(
        self,
        config: TrainLMConfig,
    ) -> None:
        super().__init__()

        self.hidden_size = config.hidden_size
        self.intermediate_size = config.intermediate_size
        self.mlp_activation = str(getattr(config, "mlp_activation", "swiglu"))
        self.use_fused_projections = bool(
            getattr(config, "use_fused_projections", False)
        )

        if self.mlp_activation == "relu2":
            self.gate_proj = None
            self.gate_up_proj = None
            self.up_proj = nn.Linear(
                self.hidden_size,
                self.intermediate_size,
                bias=config.mlp_bias,
            )
        elif self.use_fused_projections:
            self.gate_proj = None
            self.up_proj = None
            self.gate_up_proj = nn.Linear(
                self.hidden_size,
                2 * self.intermediate_size,
                bias=config.mlp_bias,
            )
        else:
            self.gate_up_proj = None
            self.gate_proj = nn.Linear(
                self.hidden_size,
                self.intermediate_size,
                bias=config.mlp_bias,
            )

            self.up_proj = nn.Linear(
                self.hidden_size,
                self.intermediate_size,
                bias=config.mlp_bias,
            )

        self.down_proj = nn.Linear(
            self.intermediate_size,
            self.hidden_size,
            bias=config.mlp_bias,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
    ) -> torch.Tensor:
        """
        Apply the SwiGLU feed-forward network.

        Parameters
        ----------
        hidden_states:
            Shape:
                (batch_size, sequence_length, hidden_size)

        Returns
        -------
        torch.Tensor
            Shape:
                (batch_size, sequence_length, hidden_size)
        """

        if self.mlp_activation == "relu2":
            assert self.up_proj is not None
            hidden_states = F.relu(self.up_proj(hidden_states)).square()
        elif self.gate_up_proj is not None:
            gate, up = self.gate_up_proj(hidden_states).chunk(2, dim=-1)
            hidden_states = apply_fused_silu_mul(gate, up)
        else:
            assert self.gate_proj is not None and self.up_proj is not None
            gate = self.gate_proj(hidden_states)
            up = self.up_proj(hidden_states)
            hidden_states = apply_fused_silu_mul(gate, up)

        hidden_states = self.down_proj(
            hidden_states
        )

        return hidden_states
