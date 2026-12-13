"""Portable single-process PyTorch execution backend."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from contextlib import nullcontext
import os
from typing import Any

import torch
from torch import nn
from torch.optim import Optimizer

from .base import BackendDiagnostics, LogicalMesh, Precision


class TorchRuntime:
    """CPU/CUDA-capable baseline and torchrun SPMD implementation of ``ExecutionBackend``."""

    def __init__(
        self,
        *,
        device: str | torch.device = "cpu",
        precision: Precision = "fp32",
        compile_enabled: bool = False,
        compile_mode: str = "default",
        distributed_strategy: str = "auto",
        auto_init_distributed: bool = True,
    ) -> None:
        if precision not in {"fp32", "fp16", "bf16"}:
            raise ValueError(f"Unsupported runtime precision: {precision}")
        if not isinstance(compile_enabled, bool):
            raise ValueError("compile_enabled must be boolean.")
        if compile_mode not in {
            "default",
            "reduce-overhead",
            "max-autotune",
            "max-autotune-no-cudagraphs",
        }:
            raise ValueError(f"Unsupported compile_mode: {compile_mode}")
        self._device = torch.device(device)
        self._precision = precision
        self._compile_enabled = compile_enabled
        self._compile_mode = compile_mode
        self._distributed_strategy = distributed_strategy
        self._previous_matmul_precision: str | None = None
        self._optimizer: Optimizer | None = None
        self._unscaled_this_step = False
        self._world_size = 1
        self._rank = 0
        self._local_rank = 0
        self._owns_process_group = False
        self._cpu_group: Any | None = None
        self._dp_mesh: Any | None = None
        self._accelerator: Any | None = None
        self._init_distributed_if_needed(auto_init_distributed=auto_init_distributed)
        self._grad_scaler = _make_cuda_grad_scaler(self._device, self._precision)

    def _init_distributed_if_needed(self, *, auto_init_distributed: bool) -> None:
        dist = getattr(torch, "distributed", None)
        if dist is None or not callable(getattr(dist, "is_available", None)) or not dist.is_available():
            return
        env_world_size = int(os.environ.get("WORLD_SIZE", "1"))
        has_rendezvous = bool(os.environ.get("MASTER_ADDR"))
        already_initialized = bool(
            callable(getattr(dist, "is_initialized", None)) and dist.is_initialized()
        )
        if not already_initialized and not (auto_init_distributed and env_world_size > 1 and has_rendezvous):
            return

        if already_initialized:
            self._world_size = int(dist.get_world_size())
            self._rank = int(dist.get_rank())
            self._local_rank = int(os.environ.get("LOCAL_RANK", str(self._rank)))
            if self._device.type == "cuda" and self._device.index is None:
                self._device = torch.device("cuda", self._local_rank)
                torch.cuda.set_device(self._local_rank)
            self._owns_process_group = False
        else:
            self._world_size = env_world_size
            self._rank = int(os.environ.get("RANK", "0"))
            self._local_rank = int(os.environ.get("LOCAL_RANK", str(self._rank)))
            if self._device.type == "cuda":
                self._device = torch.device("cuda", self._local_rank)
                torch.cuda.set_device(self._local_rank)
                try:
                    dist.init_process_group(backend="cpu:gloo,cuda:nccl")
                except Exception:
                    dist.init_process_group(backend="nccl")
            else:
                dist.init_process_group(backend="gloo")
            self._owns_process_group = True

        if self._world_size > 1:
            if self._device.type == "cuda":
                try:
                    self._cpu_group = dist.new_group(backend="gloo")
                except Exception:
                    self._cpu_group = None
            else:
                self._cpu_group = getattr(getattr(dist, "group", None), "WORLD", None)
            try:
                from torch.distributed.device_mesh import init_device_mesh  # type: ignore[import-not-found]

                mesh_device_type = "cuda" if self._device.type == "cuda" else "cpu"
                self._dp_mesh = init_device_mesh(
                    mesh_device_type,
                    (self._world_size,),
                    mesh_dim_names=("dp",),
                )
            except Exception:
                self._dp_mesh = None

    @property
    def name(self) -> str:
        return "pytorch"

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def precision(self) -> Precision:
        return self._precision

    @property
    def world_size(self) -> int:
        return self._world_size

    @property
    def rank(self) -> int:
        return self._rank

    @property
    def local_rank(self) -> int:
        return self._local_rank

    @property
    def dp_world_size(self) -> int:
        return self._world_size

    @property
    def dp_rank(self) -> int:
        return self._rank

    @property
    def dp_mesh(self) -> Any | None:
        return self._dp_mesh

    @property
    def cpu_group(self) -> Any | None:
        return self._cpu_group

    @property
    def is_distributed(self) -> bool:
        return self._world_size > 1

    @property
    def is_primary_process(self) -> bool:
        return self._rank == 0

    @property
    def mean_reduces_gradients_before_clipping(self) -> bool:
        return self._world_size > 1

    def initialize(self) -> None:
        """Initialize backend resources."""

    def finalize(self) -> None:
        """Release backend resources."""
        if self._owns_process_group:
            dist = getattr(torch, "distributed", None)
            if (
                dist is not None
                and callable(getattr(dist, "is_initialized", None))
                and dist.is_initialized()
            ):
                try:
                    dist.destroy_process_group()
                except Exception:
                    pass
            self._owns_process_group = False

    def on_train_begin(self) -> None:
        """Handle the start of a training lifecycle."""
        self._previous_cuda_flags: dict[str, Any] = {}
        if self._device.type == "cuda":
            getter = getattr(torch, "get_float32_matmul_precision", None)
            setter = getattr(torch, "set_float32_matmul_precision", None)
            if callable(getter) and callable(setter):
                self._previous_matmul_precision = getter()
                setter("high")
            cuda_backends = getattr(torch.backends, "cuda", None)
            matmul_mod = getattr(cuda_backends, "matmul", None)
            if hasattr(matmul_mod, "allow_tf32"):
                self._previous_cuda_flags["cuda_matmul_tf32"] = matmul_mod.allow_tf32
                matmul_mod.allow_tf32 = True
            cudnn_mod = getattr(torch.backends, "cudnn", None)
            if hasattr(cudnn_mod, "allow_tf32"):
                self._previous_cuda_flags["cudnn_tf32"] = cudnn_mod.allow_tf32
                cudnn_mod.allow_tf32 = True
            if callable(getattr(cuda_backends, "flash_sdp_enabled", None)) and callable(
                getattr(cuda_backends, "enable_flash_sdp", None)
            ):
                self._previous_cuda_flags["flash_sdp"] = cuda_backends.flash_sdp_enabled()
                cuda_backends.enable_flash_sdp(True)
            if callable(getattr(cuda_backends, "mem_efficient_sdp_enabled", None)) and callable(
                getattr(cuda_backends, "enable_mem_efficient_sdp", None)
            ):
                self._previous_cuda_flags["mem_efficient_sdp"] = cuda_backends.mem_efficient_sdp_enabled()
                cuda_backends.enable_mem_efficient_sdp(True)
            os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
            if self._compile_enabled:
                os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
                inductor_cfg = getattr(getattr(torch, "_inductor", None), "config", None)
                if inductor_cfg is not None:
                    if hasattr(inductor_cfg, "compile_threads"):
                        self._previous_cuda_flags["compile_threads"] = inductor_cfg.compile_threads
                        inductor_cfg.compile_threads = 1
                    if hasattr(inductor_cfg, "epilogue_fusion"):
                        self._previous_cuda_flags["epilogue_fusion"] = inductor_cfg.epilogue_fusion
                        inductor_cfg.epilogue_fusion = True
                    if (
                        getattr(self, "_compile_mode", "default")
                        in {"max-autotune", "max-autotune-no-cudagraphs"}
                        and hasattr(inductor_cfg, "coordinate_descent_tuning")
                    ):
                        self._previous_cuda_flags["coord_descent"] = (
                            inductor_cfg.coordinate_descent_tuning
                        )
                        inductor_cfg.coordinate_descent_tuning = True

    def on_train_end(self) -> None:
        """Handle the end of a training lifecycle."""
        if self._previous_matmul_precision is not None:
            setter = getattr(torch, "set_float32_matmul_precision", None)
            if callable(setter):
                setter(self._previous_matmul_precision)
            self._previous_matmul_precision = None
        prev_flags = getattr(self, "_previous_cuda_flags", {})
        if prev_flags:
            cuda_backends = getattr(torch.backends, "cuda", None)
            matmul_mod = getattr(cuda_backends, "matmul", None)
            if "cuda_matmul_tf32" in prev_flags and hasattr(matmul_mod, "allow_tf32"):
                matmul_mod.allow_tf32 = prev_flags["cuda_matmul_tf32"]
            cudnn_mod = getattr(torch.backends, "cudnn", None)
            if "cudnn_tf32" in prev_flags and hasattr(cudnn_mod, "allow_tf32"):
                cudnn_mod.allow_tf32 = prev_flags["cudnn_tf32"]
            if "flash_sdp" in prev_flags and callable(
                getattr(cuda_backends, "enable_flash_sdp", None)
            ):
                cuda_backends.enable_flash_sdp(prev_flags["flash_sdp"])
            if "mem_efficient_sdp" in prev_flags and callable(
                getattr(cuda_backends, "enable_mem_efficient_sdp", None)
            ):
                cuda_backends.enable_mem_efficient_sdp(prev_flags["mem_efficient_sdp"])
            inductor_cfg = getattr(getattr(torch, "_inductor", None), "config", None)
            if "compile_threads" in prev_flags and hasattr(inductor_cfg, "compile_threads"):
                inductor_cfg.compile_threads = prev_flags["compile_threads"]
            if "epilogue_fusion" in prev_flags and hasattr(inductor_cfg, "epilogue_fusion"):
                inductor_cfg.epilogue_fusion = prev_flags["epilogue_fusion"]
            if "coord_descent" in prev_flags and hasattr(inductor_cfg, "coordinate_descent_tuning"):
                inductor_cfg.coordinate_descent_tuning = prev_flags["coord_descent"]
            self._previous_cuda_flags = {}

    def on_step_begin(self, step: int) -> None:
        del step

    def on_step_end(self, step: int) -> None:
        del step

    def prepare_model(self, model: nn.Module) -> nn.Module:
        if self._accelerator is None:
            model = model.to(self.device)
        return self.compile_model(model)

    def prepare_optimizer(self, optimizer: Optimizer) -> Optimizer:
        self._optimizer = optimizer
        return optimizer

    def prepare_dataloader(self, dataloader: Any) -> Any:
        return dataloader

    def prepare_batch(self, batch: Any) -> Any:
        if self.device.type == "cpu" or _all_tensors_on_device(batch, self.device):
            return batch
        return _move_to_device(
            batch,
            self.device,
            non_blocking=self.device.type == "cuda",
        )

    def configure_static_shapes(self, *, accumulation_steps: int) -> None:
        del accumulation_steps

    def observe_accumulation_steps(self, steps: int) -> None:
        del steps

    def autocast(self):
        if self.precision == "fp32":
            return nullcontext()
        dtype = torch.float16 if self.precision == "fp16" else torch.bfloat16
        return torch.autocast(device_type=self.device.type, dtype=dtype)

    def compile_model(self, model: nn.Module) -> nn.Module:
        if not self._compile_enabled or getattr(model, "_orig_mod", None) is not None:
            return model
        return self._compile_target(model)

    def compile_training_step(self, step_fn):
        """Compile single-microbatch step on CUDA when requested."""

        if not callable(step_fn):
            raise TypeError("step_fn must be callable.")
        if self._compile_enabled and self._device.type == "cuda":
            return self._compile_target(step_fn)
        return step_fn

    @property
    def compile_optimizer_in_step(self) -> bool:
        """Whether compile_training_step wraps clip_gradients and optimizer_step."""
        return True

    @property
    def compile_stateless_optimizer_step(self) -> bool:
        """Whether clip_gradients and AdamW update run via a compiled stateless graph."""
        return False

    def _compile_target(self, target: Any) -> Any:
        mode = getattr(self, "_compile_mode", "default")
        if mode != "default":
            try:
                return torch.compile(target, mode=mode)
            except TypeError:
                return torch.compile(target)
        return torch.compile(target)

    def create_mesh(self, mesh: LogicalMesh) -> LogicalMesh:
        if mesh.size != self.world_size:
            raise ValueError(
                f"Logical mesh size {mesh.size} does not match runtime "
                f"world size {self.world_size}."
            )
        return mesh

    def shard_model(self, model: nn.Module, mesh: Any) -> nn.Module:
        del mesh
        return model

    def shard_optimizer(self, optimizer: Optimizer, mesh: Any) -> Optimizer:
        del mesh
        return optimizer

    def backward(self, loss: torch.Tensor) -> None:
        if self._grad_scaler is not None:
            self._grad_scaler.scale(loss).backward()
            return
        loss.backward()

    def clip_gradients(
        self,
        parameters: Iterable[nn.Parameter],
        max_norm: float,
    ) -> torch.Tensor | None:
        if (
            self._grad_scaler is not None
            and self._optimizer is not None
            and not self._unscaled_this_step
        ):
            self._grad_scaler.unscale_(self._optimizer)
            self._unscaled_this_step = True
        if self._accelerator is not None:
            return self._accelerator.clip_grad_norm_(parameters, max_norm)
        return torch.nn.utils.clip_grad_norm_(parameters, max_norm)

    def scale_gradients(
        self,
        parameters: Iterable[nn.Parameter],
        scale: float | torch.Tensor,
    ) -> None:
        if isinstance(scale, torch.Tensor):
            if scale.ndim != 0 or scale.requires_grad:
                raise ValueError("Gradient scale tensor must be a detached scalar.")
        elif (
            isinstance(scale, bool)
            or not isinstance(scale, (int, float))
            or scale <= 0
        ):
            raise ValueError("Gradient scale must be positive.")
        grads = [
            parameter.grad
            for parameter in parameters
            if parameter.grad is not None
        ]
        if not grads:
            return
        foreach_mul = getattr(torch, "_foreach_mul_", None)
        if callable(foreach_mul) and not isinstance(scale, torch.Tensor):
            foreach_mul(grads, scale)
        else:
            for grad in grads:
                grad.mul_(scale)

    def needs_explicit_grad_all_reduce(
        self, *, model: nn.Module, has_training_view: bool = False
    ) -> bool:
        del model, has_training_view
        return False

    def all_reduce_gradients(self, grads: Iterable[torch.Tensor]) -> None:
        del grads

    def reduce_sum(self, value: torch.Tensor) -> torch.Tensor:
        """Return a sum reduction across all distributed ranks."""

        if not isinstance(value, torch.Tensor):
            raise TypeError("value must be a torch.Tensor.")
        if self._world_size <= 1:
            return value
        dist = getattr(torch, "distributed", None)
        if (
            dist is None
            or not callable(getattr(dist, "is_initialized", None))
            or not dist.is_initialized()
        ):
            return value
        orig_device = value.device
        out = value.detach().clone()
        if self._device.type == "cuda" and out.device.type != "cuda":
            out = out.to(self._device)
        dist.all_reduce(out, op=dist.ReduceOp.SUM)
        if out.device != orig_device:
            out = out.to(orig_device)
        return out

    def reduce_mean(self, value: torch.Tensor) -> torch.Tensor:
        """Return a mean reduction across all distributed ranks."""
        if not isinstance(value, torch.Tensor):
            raise TypeError("value must be a torch.Tensor.")
        if self._world_size <= 1:
            return value
        return self.reduce_sum(value) / float(self._world_size)

    def optimizer_step(self, optimizer: Optimizer) -> None:
        if self._grad_scaler is not None:
            self._grad_scaler.step(optimizer)
            self._grad_scaler.update()
            self._unscaled_this_step = False
            return
        optimizer.step()

    def zero_grad(self, optimizer: Optimizer) -> None:
        self._unscaled_this_step = False
        optimizer.zero_grad(set_to_none=True)

    def synchronize(self) -> None:
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def barrier(self, name: str | None = None) -> None:
        del name
        self.synchronize()
        if self._world_size > 1:
            dist = getattr(torch, "distributed", None)
            if (
                dist is not None
                and callable(getattr(dist, "is_initialized", None))
                and dist.is_initialized()
            ):
                dist.barrier()

    def before_checkpoint(self, name: str) -> None:
        self.barrier(f"before-checkpoint:{name}")

    def after_checkpoint(self, name: str, *, success: bool) -> None:
        del success
        self.barrier(f"after-checkpoint:{name}")

    def state_dict(self) -> Mapping[str, Any]:
        if self._grad_scaler is not None:
            return {"grad_scaler": self._grad_scaler.state_dict()}
        return {}

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        if self._grad_scaler is not None and "grad_scaler" in state_dict:
            self._grad_scaler.load_state_dict(state_dict["grad_scaler"])

    def diagnostics(self) -> BackendDiagnostics:
        values: dict[str, Any] = {"compile_enabled": self._compile_enabled}
        if self.device.type == "cuda" and torch.cuda.is_available():
            try:
                values["device_name"] = torch.cuda.get_device_name(self.device)
            except Exception:
                pass
        return BackendDiagnostics(
            backend=self.name,
            device_type=self.device.type,
            precision=self.precision,
            world_size=self.world_size,
            rank=self.rank,
            local_rank=self.local_rank,
            values=values,
        )


def _make_cuda_grad_scaler(device: torch.device, precision: Precision) -> Any:
    if device.type != "cuda" or precision != "fp16":
        return None
    amp = getattr(torch, "amp", None)
    scaler_cls = getattr(amp, "GradScaler", None) if amp is not None else None
    if scaler_cls is not None:
        try:
            return scaler_cls("cuda")
        except TypeError:
            return scaler_cls()
    cuda_amp = getattr(torch.cuda, "amp", None)
    legacy_cls = getattr(cuda_amp, "GradScaler", None) if cuda_amp is not None else None
    return legacy_cls() if legacy_cls is not None else None


def _all_tensors_on_device(value: Any, device: torch.device) -> bool:
    if isinstance(value, torch.Tensor):
        return value.device == device
    if isinstance(value, Mapping):
        return all(_all_tensors_on_device(item, device) for item in value.values())
    if isinstance(value, (tuple, list)):
        return all(_all_tensors_on_device(item, device) for item in value)
    return True


def _move_to_device(
    value: Any,
    device: torch.device,
    *,
    non_blocking: bool = False,
) -> Any:
    if isinstance(value, torch.Tensor):
        if value.device == device:
            return value
        return value.to(device, non_blocking=non_blocking)
    if isinstance(value, Mapping):
        return type(value)(
            (key, _move_to_device(item, device, non_blocking=non_blocking))
            for key, item in value.items()
        )
    if isinstance(value, tuple):
        return tuple(
            _move_to_device(item, device, non_blocking=non_blocking)
            for item in value
        )
    if isinstance(value, list):
        return [
            _move_to_device(item, device, non_blocking=non_blocking)
            for item in value
        ]
    return value


# Backward-compatible name for the portable default backend.
Runtime = TorchRuntime
