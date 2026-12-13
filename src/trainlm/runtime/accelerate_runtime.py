"""Hugging Face ``accelerate`` integration for multi-GPU DDP / FSDP2.

``build_accelerator`` configures an :class:`accelerate.Accelerator` with the
throughput settings measured on multi-GPU nodes. It is a standalone, opt-in
helper: the default ``TrainLMTrainer`` loop applies its own token-weighted
gradient-accumulation scaling and is not routed through ``Accelerator`` (see
``docs/IMPLEMENTATION_CONTEXT.md`` for the integration status).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

DEFAULT_DDP_BUCKET_CAP_MB = 64


@dataclass(frozen=True, slots=True)
class AcceleratorBundle:
    accelerator: Any
    strategy: str
    #: True when FP8 is applied by accelerate (AORecipeKwargs). When False and an
    #: fp8 recipe was requested, callers should use
    #: ``trainlm.optimization.apply_quantized_training`` before ``prepare``.
    fp8_via_accelerate: bool


def _mixed_precision(precision: str) -> str:
    return {"bf16": "bf16", "fp16": "fp16"}.get(str(precision).lower(), "no")


def build_accelerator(
    *,
    strategy: Literal["ddp", "fsdp2", "none"] = "ddp",
    gradient_accumulation_steps: int = 1,
    precision: str = "bf16",
    fp8_recipe: str = "none",
    bucket_cap_mb: int = DEFAULT_DDP_BUCKET_CAP_MB,
    cpu: bool = False,
) -> AcceleratorBundle:
    from accelerate import Accelerator
    from accelerate.utils import DistributedDataParallelKwargs

    kwargs_handlers: list[Any] = []
    fsdp_plugin = None
    if strategy == "ddp":
        kwargs_handlers.append(
            DistributedDataParallelKwargs(
                gradient_as_bucket_view=True,
                static_graph=True,
                bucket_cap_mb=int(bucket_cap_mb),
            )
        )
    elif strategy == "fsdp2":
        from accelerate import FullyShardedDataParallelPlugin

        fsdp_plugin = FullyShardedDataParallelPlugin(fsdp_version=2)
    elif strategy != "none":
        raise ValueError(f"Unsupported strategy: {strategy!r}")

    mixed_precision = _mixed_precision(precision)
    fp8_via_accelerate = False
    if fp8_recipe in {"tensorwise", "rowwise"}:
        try:
            from accelerate.utils import AORecipeKwargs  # type: ignore[attr-defined]
            from torchao.float8 import Float8LinearConfig  # type: ignore[import-not-found]

            def _filter(module: Any, fqn: str) -> bool:
                from trainlm.optimization.quantized_training import (
                    _default_module_filter,
                )

                return _default_module_filter(module, fqn, ("lm_head", "embed_tokens"))

            kwargs_handlers.append(
                AORecipeKwargs(
                    config=Float8LinearConfig.from_recipe_name(fp8_recipe),
                    module_filter_func=_filter,
                )
            )
            mixed_precision = "fp8"
            fp8_via_accelerate = True
        except (ImportError, ModuleNotFoundError, TypeError):
            fp8_via_accelerate = False  # fall back to apply_quantized_training

    accelerator = Accelerator(
        mixed_precision=mixed_precision,
        gradient_accumulation_steps=max(1, int(gradient_accumulation_steps)),
        kwargs_handlers=kwargs_handlers or None,
        fsdp_plugin=fsdp_plugin,
        cpu=bool(cpu),
    )
    return AcceleratorBundle(
        accelerator=accelerator,
        strategy=strategy,
        fp8_via_accelerate=fp8_via_accelerate,
    )


__all__ = ["AcceleratorBundle", "DEFAULT_DDP_BUCKET_CAP_MB", "build_accelerator"]
