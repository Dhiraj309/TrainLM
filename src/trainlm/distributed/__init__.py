"""Distributed 2D parallelism, activation offloading, VRAM estimation, and precision recipes."""

from __future__ import annotations

from .parallel_2d import (
    ContextParallelValidation,
    HARDWARE_PROFILES,
    HardwareProfile,
    Mesh2DPlan,
    Parallel2DConfig,
    VRAMEstimate,
    apply_2d_parallel,
    build_2d_mesh_plan,
    build_tp_parallelize_plan,
    cpu_activation_offload,
    estimate_training_vram_gb,
    init_2d_device_mesh,
    validate_context_parallel_config,
)
from .precision import (
    PrecisionRecipe,
    PrecisionRecipeResult,
    VALID_PRECISION_RECIPES,
    apply_precision_recipe,
)

__all__ = [
    "ContextParallelValidation",
    "HARDWARE_PROFILES",
    "HardwareProfile",
    "Mesh2DPlan",
    "Parallel2DConfig",
    "PrecisionRecipe",
    "PrecisionRecipeResult",
    "VALID_PRECISION_RECIPES",
    "VRAMEstimate",
    "apply_2d_parallel",
    "apply_precision_recipe",
    "build_2d_mesh_plan",
    "build_tp_parallelize_plan",
    "cpu_activation_offload",
    "estimate_training_vram_gb",
    "init_2d_device_mesh",
    "validate_context_parallel_config",
]
