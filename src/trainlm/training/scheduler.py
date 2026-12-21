"""Token- and step-based learning-rate schedules and scheduler construction."""

from __future__ import annotations

import math
from typing import Any, Literal

from torch.optim import Optimizer
from torch.optim.lr_scheduler import CosineAnnealingLR, LRScheduler, LinearLR, LambdaLR

from trainlm.config import SchedulerConfig

DecayStyle = Literal["linear", "cosine", "1-sqrt"]
_VALID_DECAY_STYLES = frozenset({"linear", "cosine", "1-sqrt"})


def _decay_factor(progress: float, decay_style: str) -> float:
    clamped = min(1.0, max(0.0, float(progress)))
    if decay_style == "linear":
        return 1.0 - clamped
    if decay_style == "cosine":
        return 0.5 * (1.0 + math.cos(math.pi * clamped))
    if decay_style == "1-sqrt":
        return 1.0 - math.sqrt(clamped)
    raise ValueError(f"Unsupported decay_style: {decay_style!r}")


class TokenWSO(LRScheduler):
    """Warmup-stable-only (decay-free) schedule supporting token or step indexing."""

    def __init__(
        self,
        optimizer: Optimizer,
        *,
        warmup_tokens: int = 0,
        warmup_steps: int = 0,
        warmup_fraction: float = 0.0,
        horizon_tokens: int | None = None,
        last_tokens: int = 0,
    ) -> None:
        if (
            isinstance(warmup_tokens, bool)
            or not isinstance(warmup_tokens, int)
            or warmup_tokens < 0
        ):
            raise ValueError("warmup_tokens must be non-negative.")
        if (
            isinstance(warmup_steps, bool)
            or not isinstance(warmup_steps, int)
            or warmup_steps < 0
        ):
            raise ValueError("warmup_steps must be non-negative.")
        if not 0 <= warmup_fraction <= 1:
            raise ValueError("warmup_fraction must be between 0 and 1.")
        if horizon_tokens is not None and (
            isinstance(horizon_tokens, bool)
            or not isinstance(horizon_tokens, int)
            or horizon_tokens < 1
        ):
            raise ValueError("horizon_tokens must be positive when configured.")
        if (
            isinstance(last_tokens, bool)
            or not isinstance(last_tokens, int)
            or last_tokens < 0
        ):
            raise ValueError("last_tokens must be non-negative.")

        resolved_warmup_tokens = warmup_tokens
        if resolved_warmup_tokens == 0 and horizon_tokens is not None and warmup_fraction > 0:
            resolved_warmup_tokens = int(horizon_tokens * warmup_fraction)

        self.warmup_tokens = resolved_warmup_tokens
        self.warmup_steps = warmup_steps
        self.last_tokens = last_tokens
        self.is_wso = True
        self._initializing = True
        super().__init__(optimizer, last_epoch=-1)
        self._initializing = False
        self.last_tokens = last_tokens
        self._last_lr = self.get_lr()
        for group, lr in zip(self.optimizer.param_groups, self._last_lr):
            group["lr"] = lr

    def _multiplier(self) -> float:
        if self.warmup_tokens > 0:
            if self.last_tokens < self.warmup_tokens:
                return self.last_tokens / self.warmup_tokens
            return 1.0
        if self.warmup_steps > 0:
            current_step = max(0, int(self.last_epoch))
            if current_step < self.warmup_steps:
                return current_step / self.warmup_steps
            return 1.0
        return 1.0

    def get_lr(self) -> list[float]:
        multiplier = self._multiplier()
        return [base_lr * multiplier for base_lr in self.base_lrs]

    def step_tokens(self, total_tokens: int) -> None:
        if (
            isinstance(total_tokens, bool)
            or not isinstance(total_tokens, int)
            or total_tokens < self.last_tokens
        ):
            raise ValueError("total_tokens must be monotonic non-negative integer.")
        self.last_tokens = total_tokens
        self.last_epoch += 1
        self._step_count += 1
        self._last_lr = self.get_lr()
        for group, lr in zip(self.optimizer.param_groups, self._last_lr):
            group["lr"] = lr

    def step(self, tokens: int | None = None) -> None:
        if self._initializing:
            self.last_epoch = 0
            self._step_count = 1
            self._last_lr = self.get_lr()
            for group, lr in zip(self.optimizer.param_groups, self._last_lr):
                group["lr"] = lr
            return
        if tokens is not None:
            self.step_tokens(tokens)
            return
        if self.warmup_tokens > 0 and self.warmup_steps == 0:
            self.step_tokens(self.last_tokens + 1)
            return
        self.last_epoch += 1
        self._step_count += 1
        self._last_lr = self.get_lr()
        for group, lr in zip(self.optimizer.param_groups, self._last_lr):
            group["lr"] = lr

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        super().load_state_dict(state_dict)
        self._initializing = False
        self.is_wso = True
        self._last_lr = self.get_lr()
        for group, lr in zip(self.optimizer.param_groups, self._last_lr):
            group["lr"] = lr


class TokenWSD(LRScheduler):
    """Warmup-stable-decay schedule indexed by cumulative consumed tokens."""

    def __init__(
        self,
        optimizer: Optimizer,
        *,
        horizon_tokens: int,
        warmup_fraction: float = 0.0,
        stable_fraction: float = 1.0,
        min_lr_ratio: float = 0.0,
        last_tokens: int = 0,
        decay_ratio: float | None = None,
        decay_tokens: int | None = None,
        decay_style: DecayStyle = "linear",
    ) -> None:
        if horizon_tokens < 1:
            raise ValueError("horizon_tokens must be positive.")
        if not 0 <= warmup_fraction <= 1:
            raise ValueError("warmup_fraction must be between 0 and 1.")
        if not 0 <= stable_fraction <= 1:
            raise ValueError("stable_fraction must be between 0 and 1.")
        if warmup_fraction + stable_fraction > 1:
            raise ValueError("warmup_fraction + stable_fraction must be <= 1.")
        if not 0 <= min_lr_ratio <= 1:
            raise ValueError("min_lr_ratio must be between 0 and 1.")
        if decay_style not in _VALID_DECAY_STYLES:
            raise ValueError(f"Unsupported decay_style: {decay_style!r}")
        if decay_ratio is not None and decay_tokens is not None:
            raise ValueError("Specify either decay_ratio or decay_tokens, not both.")
        if decay_ratio is not None:
            if not 0 <= decay_ratio <= 1:
                raise ValueError("decay_ratio must be between 0 and 1.")
            if warmup_fraction + decay_ratio > 1:
                raise ValueError("warmup_fraction + decay_ratio must be <= 1.")
            if stable_fraction != 1.0 and abs(warmup_fraction + stable_fraction + decay_ratio - 1.0) > 1e-6:
                raise ValueError("warmup_fraction + stable_fraction + decay_ratio must equal 1.0.")
            stable_fraction = max(0.0, 1.0 - warmup_fraction - float(decay_ratio))
        if decay_tokens is not None and (
            isinstance(decay_tokens, bool)
            or not isinstance(decay_tokens, int)
            or decay_tokens < 0
        ):
            raise ValueError("decay_tokens must be non-negative.")
        if (
            isinstance(last_tokens, bool)
            or not isinstance(last_tokens, int)
            or last_tokens < 0
        ):
            raise ValueError("last_tokens must be non-negative.")
        self.horizon_tokens = horizon_tokens
        self.warmup_tokens = int(horizon_tokens * warmup_fraction)
        if decay_tokens is not None:
            if self.warmup_tokens + decay_tokens > horizon_tokens:
                raise ValueError("warmup_tokens + decay_tokens must be <= horizon_tokens.")
            self.stable_tokens = horizon_tokens - self.warmup_tokens - decay_tokens
        else:
            self.stable_tokens = int(horizon_tokens * stable_fraction)
        self.stable_end_tokens = self.warmup_tokens + self.stable_tokens
        self.min_lr_ratio = float(min_lr_ratio)
        self.decay_style = decay_style
        self.last_tokens = last_tokens
        self._initializing = True
        super().__init__(optimizer, last_epoch=-1)
        self._initializing = False
        self.last_tokens = last_tokens
        self._last_lr = self.get_lr()
        for group, lr in zip(self.optimizer.param_groups, self._last_lr):
            group["lr"] = lr

    def _multiplier(self, tokens: int) -> float:
        if self.warmup_tokens > 0 and tokens < self.warmup_tokens:
            return tokens / self.warmup_tokens
        if tokens < self.stable_end_tokens:
            return 1.0
        decay_tokens = self.horizon_tokens - self.stable_end_tokens
        if decay_tokens <= 0 or tokens >= self.horizon_tokens:
            return self.min_lr_ratio
        progress = (tokens - self.stable_end_tokens) / decay_tokens
        factor = _decay_factor(progress, self.decay_style)
        return self.min_lr_ratio + factor * (1.0 - self.min_lr_ratio)

    def get_lr(self) -> list[float]:
        multiplier = self._multiplier(self.last_tokens)
        return [base_lr * multiplier for base_lr in self.base_lrs]

    def step_tokens(self, total_tokens: int) -> None:
        if (
            isinstance(total_tokens, bool)
            or not isinstance(total_tokens, int)
            or total_tokens < self.last_tokens
        ):
            raise ValueError("total_tokens must be monotonic non-negative integer.")
        self.last_tokens = total_tokens
        self.last_epoch += 1
        self._step_count += 1
        self._last_lr = self.get_lr()
        for group, lr in zip(self.optimizer.param_groups, self._last_lr):
            group["lr"] = lr

    def step(self, tokens: int | None = None) -> None:
        """Advance by explicit cumulative tokens or one legacy step."""

        if self._initializing:
            self.last_epoch = 0
            self._step_count = 1
            self._last_lr = self.get_lr()
            for group, lr in zip(self.optimizer.param_groups, self._last_lr):
                group["lr"] = lr
            return
        self.step_tokens(self.last_tokens + 1 if tokens is None else tokens)

    def state_dict(self) -> dict[str, Any]:
        state = super().state_dict()
        # Preserve legacy state_dict keys for default linear TokenWSD checkpoints.
        if self.decay_style == "linear":
            state.pop("decay_style", None)
        return state

    def load_wso_state_dict(
        self,
        state_dict: dict[str, Any],
        *,
        decay_tokens: int | None = None,
    ) -> None:
        """Transition cleanly from a saved TokenWSO checkpoint into this WSD decay schedule."""
        last_tokens = int(state_dict.get("last_tokens", 0))
        if last_tokens < 0:
            raise ValueError("WSO checkpoint last_tokens must be non-negative.")
        self.last_tokens = last_tokens
        if "last_epoch" in state_dict:
            self.last_epoch = int(state_dict["last_epoch"])
        if "_step_count" in state_dict:
            self._step_count = int(state_dict["_step_count"])
        if "base_lrs" in state_dict:
            self.base_lrs = [float(lr) for lr in state_dict["base_lrs"]]
        if decay_tokens is not None:
            if isinstance(decay_tokens, bool) or not isinstance(decay_tokens, int) or decay_tokens < 0:
                raise ValueError("decay_tokens must be non-negative.")
            self.stable_end_tokens = max(self.last_tokens, self.warmup_tokens)
            self.stable_tokens = max(0, self.stable_end_tokens - self.warmup_tokens)
            self.horizon_tokens = max(1, self.stable_end_tokens + decay_tokens)
        self._initializing = False
        self._last_lr = self.get_lr()
        for group, lr in zip(self.optimizer.param_groups, self._last_lr):
            group["lr"] = lr

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if state_dict.get("is_wso") or "horizon_tokens" not in state_dict:
            self.load_wso_state_dict(state_dict)
            return
        super().load_state_dict(state_dict)
        if "decay_style" not in state_dict:
            self.decay_style = "linear"
        self._initializing = False
        self._last_lr = self.get_lr()
        for group, lr in zip(self.optimizer.param_groups, self._last_lr):
            group["lr"] = lr


class StepWSD(LRScheduler):
    """Step-indexed warmup-stable-decay schedule with configurable cooldown shape."""

    def __init__(
        self,
        optimizer: Optimizer,
        *,
        horizon_steps: int,
        warmup_steps: int = 0,
        decay_steps: int | None = None,
        decay_ratio: float | None = None,
        min_lr_ratio: float = 0.0,
        decay_style: DecayStyle = "linear",
        last_epoch: int = -1,
    ) -> None:
        if isinstance(horizon_steps, bool) or not isinstance(horizon_steps, int) or horizon_steps < 1:
            raise ValueError("horizon_steps must be positive.")
        if isinstance(warmup_steps, bool) or not isinstance(warmup_steps, int) or warmup_steps < 0:
            raise ValueError("warmup_steps must be non-negative.")
        if warmup_steps > horizon_steps:
            raise ValueError("warmup_steps must be <= horizon_steps.")
        if decay_steps is not None and decay_ratio is not None:
            raise ValueError("Specify either decay_steps or decay_ratio, not both.")
        if not 0 <= min_lr_ratio <= 1:
            raise ValueError("min_lr_ratio must be between 0 and 1.")
        if decay_style not in _VALID_DECAY_STYLES:
            raise ValueError(f"Unsupported decay_style: {decay_style!r}")

        if decay_steps is not None:
            if isinstance(decay_steps, bool) or not isinstance(decay_steps, int) or decay_steps < 0:
                raise ValueError("decay_steps must be non-negative.")
            resolved_decay = decay_steps
        elif decay_ratio is not None:
            if not 0 <= decay_ratio <= 1:
                raise ValueError("decay_ratio must be between 0 and 1.")
            resolved_decay = int(round(horizon_steps * float(decay_ratio)))
        else:
            resolved_decay = 0

        if warmup_steps + resolved_decay > horizon_steps:
            raise ValueError("warmup_steps + decay_steps must be <= horizon_steps.")

        self.horizon_steps = horizon_steps
        self.warmup_steps = warmup_steps
        self.decay_steps = resolved_decay
        self.stable_end_steps = horizon_steps - resolved_decay
        self.min_lr_ratio = float(min_lr_ratio)
        self.decay_style = decay_style
        self._initializing = True
        super().__init__(optimizer, last_epoch=last_epoch)
        self._initializing = False
        self._last_lr = self.get_lr()
        for group, lr in zip(self.optimizer.param_groups, self._last_lr):
            group["lr"] = lr

    def _multiplier(self, step_num: int) -> float:
        if self.warmup_steps > 0 and step_num < self.warmup_steps:
            return max(0, step_num) / self.warmup_steps
        if step_num < self.stable_end_steps:
            return 1.0
        if self.decay_steps <= 0 or step_num >= self.horizon_steps:
            return self.min_lr_ratio
        progress = (step_num - self.stable_end_steps) / self.decay_steps
        factor = _decay_factor(progress, self.decay_style)
        return self.min_lr_ratio + factor * (1.0 - self.min_lr_ratio)

    def get_lr(self) -> list[float]:
        return [base_lr * self._multiplier(max(0, int(self.last_epoch))) for base_lr in self.base_lrs]

    def load_wso_state_dict(
        self,
        state_dict: dict[str, Any],
        *,
        decay_steps: int | None = None,
    ) -> None:
        if "last_epoch" in state_dict:
            self.last_epoch = max(0, int(state_dict["last_epoch"]))
        if "_step_count" in state_dict:
            self._step_count = int(state_dict["_step_count"])
        if "base_lrs" in state_dict:
            self.base_lrs = [float(lr) for lr in state_dict["base_lrs"]]
        if decay_steps is not None:
            if isinstance(decay_steps, bool) or not isinstance(decay_steps, int) or decay_steps < 0:
                raise ValueError("decay_steps must be non-negative.")
            self.stable_end_steps = max(int(self.last_epoch), self.warmup_steps)
            self.decay_steps = decay_steps
            self.horizon_steps = max(1, self.stable_end_steps + decay_steps)
        self._initializing = False
        self._last_lr = self.get_lr()
        for group, lr in zip(self.optimizer.param_groups, self._last_lr):
            group["lr"] = lr

    def load_state_dict(self, state_dict: dict[str, Any]) -> None:
        if state_dict.get("is_wso") or "horizon_steps" not in state_dict:
            self.load_wso_state_dict(state_dict)
            return
        super().load_state_dict(state_dict)
        self._initializing = False
        self._last_lr = self.get_lr()
        for group, lr in zip(self.optimizer.param_groups, self._last_lr):
            group["lr"] = lr


class SchedulerFactory:
    """Create a scheduler from the versioned TrainLM scheduler config."""

    @staticmethod
    def create(optimizer: Optimizer, config: SchedulerConfig) -> LRScheduler:
        if not isinstance(config, SchedulerConfig):
            raise TypeError("config must be a SchedulerConfig.")
        if config.name == "wso":
            return TokenWSO(
                optimizer,
                warmup_steps=config.warmup_steps,
                warmup_fraction=config.warmup_fraction,
                horizon_tokens=config.horizon_tokens,
            )
        if config.name == "wsd":
            if config.horizon_tokens is not None:
                decay_tokens = None
                if (
                    config.decay_steps is not None
                    and config.horizon_steps is not None
                    and config.horizon_steps > 0
                    and config.decay_ratio is None
                ):
                    decay_tokens = min(
                        config.horizon_tokens,
                        int(round(config.horizon_tokens * (config.decay_steps / config.horizon_steps))),
                    )
                return TokenWSD(
                    optimizer,
                    horizon_tokens=config.horizon_tokens,
                    warmup_fraction=config.warmup_fraction,
                    stable_fraction=config.stable_fraction,
                    min_lr_ratio=config.min_lr_ratio,
                    decay_ratio=config.decay_ratio,
                    decay_tokens=decay_tokens,
                    decay_style=config.decay_style,
                )
            assert config.horizon_steps is not None
            return StepWSD(
                optimizer,
                horizon_steps=config.horizon_steps,
                warmup_steps=config.warmup_steps,
                decay_steps=config.decay_steps,
                decay_ratio=config.decay_ratio,
                min_lr_ratio=config.min_lr_ratio,
                decay_style=config.decay_style,
            )
        if config.name == "constant":
            return LambdaLR(optimizer, lr_lambda=lambda _: 1.0)
        if config.name == "linear":
            if config.horizon_steps is None:
                raise ValueError("Linear scheduler requires horizon_steps.")
            horizon = max(1, int(config.horizon_steps))
            warmup = max(0, int(config.warmup_steps))
            min_ratio = float(config.min_lr_ratio)

            def _linear_mult(step_num: int) -> float:
                if warmup > 0 and step_num < warmup:
                    return max(0, step_num) / warmup
                if horizon <= warmup or step_num >= horizon:
                    return min_ratio
                progress = (step_num - warmup) / (horizon - warmup)
                return min_ratio + (1.0 - progress) * (1.0 - min_ratio)

            return LambdaLR(optimizer, lr_lambda=_linear_mult)
        if config.horizon_steps is None:
            raise ValueError("Cosine scheduler requires horizon_steps.")
        horizon = max(1, int(config.horizon_steps))
        warmup = max(0, int(config.warmup_steps))
        min_ratio = float(config.min_lr_ratio)
        if warmup == 0 and min_ratio == 0.0:
            from torch.optim.lr_scheduler import CosineAnnealingLR

            return CosineAnnealingLR(optimizer, T_max=horizon, eta_min=0.0)

        def _cosine_mult(step_num: int) -> float:
            if warmup > 0 and step_num < warmup:
                return max(0, step_num) / warmup
            if horizon <= warmup or step_num >= horizon:
                return min_ratio
            progress = (step_num - warmup) / (horizon - warmup)
            factor = 0.5 * (1.0 + math.cos(math.pi * progress))
            return min_ratio + factor * (1.0 - min_ratio)

        return LambdaLR(optimizer, lr_lambda=_cosine_mult)


def create_scheduler(optimizer: Optimizer, config: SchedulerConfig) -> LRScheduler:
    """Convenience wrapper for the public scheduler factory."""

    return SchedulerFactory.create(optimizer, config)


__all__ = [
    "DecayStyle",
    "SchedulerFactory",
    "StepWSD",
    "TokenWSD",
    "TokenWSO",
    "create_scheduler",
]
