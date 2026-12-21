"""Opt-in precision recipes (BF16 no-op and dynamic ``torchao.float8`` FP8 training).

Supports:
- ``"bf16"`` (default no-op)
- ``"fp8_tensorwise"`` (maps to ``torchao.float8`` ``tensorwise``)
- ``"fp8_rowwise"`` (maps to ``torchao.float8`` ``rowwise``)
- ``"fp8_rowwise_with_gw_hp"`` (maps to ``torchao.float8`` ``rowwise_with_gw_hp``)

Architecture guidance warnings:
- SM 12.0 (``RTX 5090`` / ``RTX PRO 6000``): ``MXFP8`` is disabled on SM 12.0.
- Ada SM 8.9 (``L40S``): FP8 is per-tensor only (``fp8_tensorwise``) and should be
  benchmarked against ``bf16`` first.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Literal
import warnings

import torch
import torch.nn as nn

PrecisionRecipe = Literal[
    "bf16",
    "fp8_tensorwise",
    "fp8_rowwise",
    "fp8_rowwise_with_gw_hp",
]

VALID_PRECISION_RECIPES: tuple[str, ...] = (
    "bf16",
    "fp8_tensorwise",
    "fp8_rowwise",
    "fp8_rowwise_with_gw_hp",
)

_TORCHAO_RECIPE_MAP: dict[str, str] = {
    "fp8_tensorwise": "tensorwise",
    "fp8_rowwise": "rowwise",
    "fp8_rowwise_with_gw_hp": "rowwise_with_gw_hp",
}


@dataclass(frozen=True, slots=True)
class PrecisionRecipeResult:
    """Record of precision recipe inspection and optional FP8 conversion."""

    recipe: str
    applied: bool
    backend: str
    converted_modules: int = 0
    excluded_modules: tuple[str, ...] = ("lm_head", "embed_tokens")
    device_capability: tuple[int, int] | None = None
    warnings: tuple[str, ...] = ()


def _resolve_device_capability(
    device_capability: tuple[int, int] | None,
) -> tuple[int, int] | None:
    if device_capability is not None:
        if (
            not isinstance(device_capability, tuple)
            or len(device_capability) != 2
            or not all(isinstance(x, int) and not isinstance(x, bool) for x in device_capability)
        ):
            raise ValueError(
                f"device_capability must be a (major, minor) int tuple, got {device_capability!r}."
            )
        return device_capability
    if torch.cuda.is_available():
        major, minor = torch.cuda.get_device_capability(0)
        return (int(major), int(minor))
    return None


def _is_eligible_fp8_linear(
    module: nn.Module,
    fqn: str,
    exclude_modules: tuple[str, ...],
    *,
    divisor: int = 16,
) -> bool:
    if not isinstance(module, nn.Linear):
        return False
    leaf = fqn.rsplit(".", 1)[-1]
    if fqn in exclude_modules or leaf in exclude_modules:
        return False
    in_features = int(getattr(module, "in_features", 0))
    out_features = int(getattr(module, "out_features", 0))
    return (
        in_features > 0
        and out_features > 0
        and (in_features % divisor == 0)
        and (out_features % divisor == 0)
    )


def apply_precision_recipe(
    model: nn.Module,
    recipe: PrecisionRecipe | str = "bf16",
    *,
    exclude_modules: tuple[str, ...] = ("lm_head", "embed_tokens"),
    device_capability: tuple[int, int] | None = None,
    enable_fsdp_float8_all_gather: bool = False,
) -> PrecisionRecipeResult:
    """Apply an opt-in precision recipe to ``model`` via dynamic ``torchao.float8`` import.

    ``recipe="bf16"`` is a clean no-op with zero external dependency requirements.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module.")

    recipe_norm = str(recipe).lower()
    cap = _resolve_device_capability(device_capability)
    excluded = tuple(exclude_modules)
    emitted_warnings: list[str] = []

    if recipe_norm == "mxfp8":
        msg = (
            "MXFP8 is disabled on SM 12.0 (RTX 5090 / RTX PRO 6000) and is not enabled "
            "in apply_precision_recipe; use 'bf16', 'fp8_tensorwise', 'fp8_rowwise', or "
            "'fp8_rowwise_with_gw_hp' instead."
        )
        warnings.warn(msg, UserWarning, stacklevel=2)
        raise ValueError(msg)

    if recipe_norm not in VALID_PRECISION_RECIPES:
        raise ValueError(
            f"Unsupported precision recipe {recipe!r}; expected one of {VALID_PRECISION_RECIPES}."
        )

    if recipe_norm == "bf16":
        return PrecisionRecipeResult(
            recipe="bf16",
            applied=False,
            backend="native",
            converted_modules=0,
            excluded_modules=excluded,
            device_capability=cap,
            warnings=(),
        )

    # Emit hardware-specific FP8 guidance warnings before conversion.
    if cap == (12, 0):
        msg = (
            f"SM 12.0 (RTX 5090 / RTX PRO 6000) detected: MXFP8 is disabled on SM 12.0; "
            f"applying standard FP8 recipe '{recipe_norm}' via torchao.float8."
        )
        warnings.warn(msg, UserWarning, stacklevel=2)
        emitted_warnings.append(msg)
    elif cap == (8, 9):
        if recipe_norm in ("fp8_rowwise", "fp8_rowwise_with_gw_hp"):
            msg = (
                f"Ada SM 8.9 (L40S) detected: Ada FP8 is per-tensor only ('fp8_tensorwise'); "
                f"requested '{recipe_norm}' may underperform or be unsupported on Ada—benchmark "
                f"against 'bf16' first."
            )
        else:
            msg = (
                "Ada SM 8.9 (L40S) detected: Ada FP8 is per-tensor only ('fp8_tensorwise') "
                "and should be benchmarked against 'bf16' first."
            )
        warnings.warn(msg, UserWarning, stacklevel=2)
        emitted_warnings.append(msg)

    try:
        from torchao.float8 import (  # type: ignore[import-not-found]
            Float8LinearConfig,
            convert_to_float8_training,
        )
    except (ModuleNotFoundError, ImportError) as exc:
        raise RuntimeError(
            f"Precision recipe {recipe_norm!r} requires optional dependency 'torchao' "
            "with torchao.float8 support (pip install torchao)."
        ) from exc

    ao_recipe = _TORCHAO_RECIPE_MAP[recipe_norm]
    config = Float8LinearConfig.from_recipe_name(ao_recipe)
    if enable_fsdp_float8_all_gather and hasattr(config, "enable_fsdp_float8_all_gather"):
        try:
            config = dataclasses.replace(config, enable_fsdp_float8_all_gather=True)
        except TypeError:
            setattr(config, "enable_fsdp_float8_all_gather", True)

    matched_fqns: set[str] = set()

    def _module_filter(module: nn.Module, fqn: str) -> bool:
        ok = _is_eligible_fp8_linear(module, fqn, excluded, divisor=16)
        if ok:
            matched_fqns.add(fqn)
        return ok

    convert_to_float8_training(model, config=config, module_filter_fn=_module_filter)
    return PrecisionRecipeResult(
        recipe=recipe_norm,
        applied=True,
        backend="torchao.float8",
        converted_modules=len(matched_fqns),
        excluded_modules=excluded,
        device_capability=cap,
        warnings=tuple(emitted_warnings),
    )


__all__ = [
    "PrecisionRecipe",
    "PrecisionRecipeResult",
    "VALID_PRECISION_RECIPES",
    "apply_precision_recipe",
]
