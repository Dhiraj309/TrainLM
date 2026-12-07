"""Zero-host-sync Tail Exponential Moving Average (EMA) parameter averaging."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from contextlib import contextmanager
import math
from typing import Any

import torch
from torch import nn


def _unwrap_model(model: nn.Module) -> nn.Module:
    current = model
    while True:
        if hasattr(current, "_orig_mod") and isinstance(current._orig_mod, nn.Module):
            current = current._orig_mod
            continue
        if hasattr(current, "module") and isinstance(current.module, nn.Module):
            current = current.module
            continue
        return current


class ExponentialMovingAverage:
    """On-device parameter EMA with zero ``.item()`` host syncs and checkpoint parity."""

    def __init__(
        self,
        model: nn.Module,
        *,
        decay: float,
        start_step: int = 0,
        update_every_steps: int = 1,
        dtype: torch.dtype | None = None,
    ) -> None:
        if isinstance(decay, bool) or not isinstance(decay, (int, float)) or not math.isfinite(decay) or not 0 < float(decay) < 1:
            raise ValueError("decay must be finite and in (0, 1).")
        if isinstance(start_step, bool) or not isinstance(start_step, int) or start_step < 0:
            raise ValueError("start_step must be non-negative.")
        if (
            isinstance(update_every_steps, bool)
            or not isinstance(update_every_steps, int)
            or update_every_steps < 1
        ):
            raise ValueError("update_every_steps must be positive.")

        self.decay = float(decay)
        self.start_step = start_step
        self.update_every_steps = update_every_steps
        self.dtype = dtype
        self.num_updates = 0
        self._shadow: dict[str, torch.Tensor] = {}
        self._param_names: tuple[str, ...] = tuple(
            name
            for name, param in self._iter_tracked_named_parameters(model)
        )
        if self.start_step == 0:
            self._init_shadow(model)

    @staticmethod
    def _iter_tracked_named_parameters(
        model: nn.Module,
    ) -> Iterator[tuple[str, nn.Parameter]]:
        base = _unwrap_model(model)
        seen_ids: set[int] = set()
        for name, param in base.named_parameters(remove_duplicate=True):
            if not isinstance(param, nn.Parameter) or not param.requires_grad:
                continue
            if not (param.is_floating_point() or param.is_complex()):
                continue
            pid = id(param)
            if pid in seen_ids:
                continue
            seen_ids.add(pid)
            yield name, param

    def _init_shadow(self, model: nn.Module) -> None:
        self._shadow.clear()
        for name, param in self._iter_tracked_named_parameters(model):
            target_dtype = self.dtype if self.dtype is not None else param.dtype
            self._shadow[name] = param.detach().to(
                device=param.device, dtype=target_dtype
            ).clone()

    @property
    def is_initialized(self) -> bool:
        return bool(self._shadow)

    @property
    def shadow_parameters(self) -> Mapping[str, torch.Tensor]:
        return self._shadow

    @torch.no_grad()
    def update(self, model: nn.Module, *, step: int | None = None) -> bool:
        """Update shadow tensors on-device without host synchronization."""
        if step is not None:
            if step < self.start_step:
                return False
            if (step - self.start_step) % self.update_every_steps != 0:
                return False

        if not self._shadow:
            self._init_shadow(model)
            self.num_updates += 1
            return True

        one_minus_decay = 1.0 - self.decay
        for name, param in self._iter_tracked_named_parameters(model):
            shadow = self._shadow.get(name)
            src = param.detach()
            if shadow is None:
                target_dtype = self.dtype if self.dtype is not None else src.dtype
                self._shadow[name] = src.to(
                    device=src.device, dtype=target_dtype
                ).clone()
                continue
            if shadow.device != src.device:
                shadow = shadow.to(device=src.device)
                self._shadow[name] = shadow
            src_typed = src if src.dtype == shadow.dtype else src.to(dtype=shadow.dtype)
            shadow.lerp_(src_typed, one_minus_decay)
        self.num_updates += 1
        return True

    @torch.no_grad()
    def apply_to(self, model: nn.Module) -> dict[str, torch.Tensor]:
        """Copy EMA weights into ``model`` and return a backup of original weights."""
        if not self._shadow:
            return {}
        backup: dict[str, torch.Tensor] = {}
        for name, param in self._iter_tracked_named_parameters(model):
            shadow = self._shadow.get(name)
            if shadow is None:
                continue
            backup[name] = param.detach().clone()
            param.copy_(shadow.to(device=param.device, dtype=param.dtype))
        return backup

    @torch.no_grad()
    def restore(self, model: nn.Module, backup: Mapping[str, torch.Tensor]) -> None:
        """Restore original training weights saved by :meth:`apply_to`."""
        if not backup:
            return
        for name, param in self._iter_tracked_named_parameters(model):
            saved = backup.get(name)
            if saved is not None:
                param.copy_(saved.to(device=param.device, dtype=param.dtype))

    @contextmanager
    def average_parameters(self, model: nn.Module) -> Iterator[None]:
        """Temporarily swap EMA weights onto ``model`` within a context block."""
        backup = self.apply_to(model)
        try:
            yield
        finally:
            self.restore(model, backup)

    def state_dict(self) -> dict[str, Any]:
        return {
            "decay": float(self.decay),
            "start_step": int(self.start_step),
            "update_every_steps": int(self.update_every_steps),
            "num_updates": int(self.num_updates),
            "shadow": {
                name: tensor.detach().clone()
                for name, tensor in self._shadow.items()
            },
        }

    def validate_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        if not isinstance(state_dict, Mapping):
            raise ValueError("EMA checkpoint state must be a mapping.")
        for key in ("decay", "start_step", "update_every_steps", "num_updates", "shadow"):
            if key not in state_dict:
                raise ValueError(f"EMA checkpoint state is missing required key {key!r}.")
        decay = state_dict["decay"]
        if isinstance(decay, bool) or not isinstance(decay, (int, float)) or not 0 < float(decay) < 1:
            raise ValueError("EMA checkpoint 'decay' must be in (0, 1).")
        for int_key, min_val in (
            ("start_step", 0),
            ("update_every_steps", 1),
            ("num_updates", 0),
        ):
            val = state_dict[int_key]
            if isinstance(val, bool) or not isinstance(val, int) or val < min_val:
                raise ValueError(f"EMA checkpoint {int_key!r} is invalid.")
        shadow = state_dict["shadow"]
        if not isinstance(shadow, Mapping):
            raise ValueError("EMA checkpoint 'shadow' must be a mapping.")
        if shadow:
            expected_names = set(self._param_names)
            if set(shadow.keys()) != expected_names:
                raise ValueError("EMA checkpoint shadow parameter names do not match model.")
            for name, tensor in shadow.items():
                if not isinstance(tensor, torch.Tensor):
                    raise ValueError(f"EMA checkpoint shadow entry {name!r} is not a tensor.")

    def load_state_dict(self, state_dict: Mapping[str, Any]) -> None:
        self.validate_state_dict(state_dict)
        self.decay = float(state_dict["decay"])
        self.start_step = int(state_dict["start_step"])
        self.update_every_steps = int(state_dict["update_every_steps"])
        self.num_updates = int(state_dict["num_updates"])
        existing_devices = {name: t.device for name, t in self._shadow.items()}
        existing_dtypes = {name: t.dtype for name, t in self._shadow.items()}
        restored: dict[str, torch.Tensor] = {}
        for name, tensor in state_dict["shadow"].items():
            target_device = existing_devices.get(name, tensor.device)
            target_dtype = existing_dtypes.get(
                name, self.dtype if self.dtype is not None else tensor.dtype
            )
            restored[name] = tensor.detach().to(
                device=target_device, dtype=target_dtype
            ).clone()
        self._shadow = restored


__all__ = ["ExponentialMovingAverage"]
