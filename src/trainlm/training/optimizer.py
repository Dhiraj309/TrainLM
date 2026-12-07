"""Optimizer re-exports for training modules."""

from __future__ import annotations

from trainlm.optimization.optimizers import (
    AdamWStateDtype,
    HybridMuonAdamW,
    Muon,
    OptimizerFactory,
    OptimizerStatePolicy,
    create_optimizer,
    newton_schulz_5,
    partition_muon_adamw_parameters,
)

__all__ = [
    "AdamWStateDtype",
    "HybridMuonAdamW",
    "Muon",
    "OptimizerFactory",
    "OptimizerStatePolicy",
    "create_optimizer",
    "newton_schulz_5",
    "partition_muon_adamw_parameters",
]
