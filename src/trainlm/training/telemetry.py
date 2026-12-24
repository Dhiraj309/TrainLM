"""Lightweight accelerator saturation telemetry (JSONL + optional NVML)."""

from __future__ import annotations

import json
import math
from pathlib import Path
import shutil
import subprocess
import time
from typing import Any

import torch


def detect_gpu_hardware_info() -> dict[str, Any]:
    """Return detected GPU name, SM capability, VRAM GB, and dense BF16 peak TFLOPS."""
    from trainlm.training.performance import _resolve_hardware_peak

    if not torch.cuda.is_available():
        return {
            "device_type": "cpu",
            "gpu_name": "cpu",
            "sm_capability": None,
            "vram_total_gb": 0.0,
            "peak_bf16_tflops": None,
        }
    props = torch.cuda.get_device_properties(0)
    peak_flops, _ = _resolve_hardware_peak(
        device_type="cuda",
        device_name=props.name,
        precision="bf16",
    )
    return {
        "device_type": "cuda",
        "gpu_name": props.name,
        "sm_capability": f"{props.major}.{props.minor}",
        "vram_total_gb": round(props.total_memory / (1024.0**3), 2),
        "peak_bf16_tflops": round(peak_flops / 1e12, 2) if peak_flops else None,
    }


def query_nvml_snapshot() -> dict[str, Any]:
    """Best-effort NVML / nvidia-smi snapshot; returns None fields cleanly on CPU."""
    empty: dict[str, Any] = {
        "sm_util_pct": None,
        "mem_bw_util_pct": None,
        "power_w": None,
        "power_limit_w": None,
        "sm_clock_mhz": None,
        "temp_c": None,
        "throttle_reasons": None,
    }
    if not torch.cuda.is_available():
        return empty
    try:
        import pynvml  # type: ignore[import-not-found]

        pynvml.nvmlInit()
        handle = pynvml.nvmlDeviceGetHandleByIndex(0)
        util = pynvml.nvmlDeviceGetUtilizationRates(handle)
        power_w = pynvml.nvmlDeviceGetPowerUsage(handle) / 1000.0
        power_limit_w = pynvml.nvmlDeviceGetPowerManagementLimit(handle) / 1000.0
        sm_clock = pynvml.nvmlDeviceGetClockInfo(handle, pynvml.NVML_CLOCK_SM)
        temp_c = pynvml.nvmlDeviceGetTemperature(handle, pynvml.NVML_TEMPERATURE_GPU)
        throttle = None
        if hasattr(pynvml, "nvmlDeviceGetCurrentClocksThrottleReasons"):
            throttle = int(pynvml.nvmlDeviceGetCurrentClocksThrottleReasons(handle))
        return {
            "sm_util_pct": float(util.gpu),
            "mem_bw_util_pct": float(util.memory),
            "power_w": round(float(power_w), 2),
            "power_limit_w": round(float(power_limit_w), 2),
            "sm_clock_mhz": int(sm_clock),
            "temp_c": int(temp_c),
            "throttle_reasons": throttle,
        }
    except Exception:
        pass

    if shutil.which("nvidia-smi") is not None:
        try:
            out = subprocess.check_output(
                [
                    "nvidia-smi",
                    "--query-gpu=utilization.gpu,utilization.memory,power.draw,power.limit,clocks.sm,temperature.gpu",
                    "--format=csv,noheader,nounits",
                ],
                text=True,
                timeout=3.0,
            ).strip().splitlines()[0]
            parts = [p.strip() for p in out.split(",")]
            if len(parts) == 6:
                return {
                    "sm_util_pct": float(parts[0]),
                    "mem_bw_util_pct": float(parts[1]),
                    "power_w": float(parts[2]),
                    "power_limit_w": float(parts[3]),
                    "sm_clock_mhz": int(float(parts[4])),
                    "temp_c": int(float(parts[5])),
                    "throttle_reasons": None,
                }
        except Exception:
            pass
    return empty


def _percentile(values: list[float], pct: float) -> float | None:
    if not values:
        return None
    s = sorted(values)
    k = int(round((pct / 100.0) * (len(s) - 1)))
    return round(s[max(0, min(len(s) - 1, k))], 3)


class TelemetryLogger:
    """Append-only structured JSONL telemetry logger with zero hot-loop GPU syncs."""

    def __init__(
        self,
        output_path: str | Path,
        *,
        bytes_per_token: float | None = None,
    ) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.bytes_per_token = float(bytes_per_token) if bytes_per_token is not None else None
        self.step_ms_window: list[float] = []
        self.hardware = detect_gpu_hardware_info()

    def log_step(
        self,
        *,
        step: int,
        tokens_per_sec: float | None = None,
        mfu_bf16_pct: float | None = None,
        step_ms: float | None = None,
        data_ms: float | None = None,
        fwd_bwd_ms: float | None = None,
        opt_ms: float | None = None,
        eval_ms: float | None = None,
        ckpt_ms: float | None = None,
        train_loss: float | None = None,
        grad_norm: float | None = None,
        lr_groups: dict[str, float] | list[float] | None = None,
        nan_inf_count: int = 0,
        logit_max: float | None = None,
        act_max: float | None = None,
        recompile_count: int | None = None,
        query_nvml: bool = True,
    ) -> dict[str, Any]:
        if step_ms is not None:
            self.step_ms_window.append(float(step_ms))

        utf8_bps = (
            round(float(tokens_per_sec) * self.bytes_per_token, 2)
            if (tokens_per_sec is not None and self.bytes_per_token is not None)
            else None
        )
        train_bpb = (
            round(float(train_loss) / math.log(2.0) / self.bytes_per_token, 5)
            if (train_loss is not None and self.bytes_per_token and self.bytes_per_token > 0)
            else None
        )

        if torch.cuda.is_available():
            vram_alloc_gb = round(torch.cuda.memory_allocated() / (1024.0**3), 3)
            vram_reserved_gb = round(torch.cuda.memory_reserved() / (1024.0**3), 3)
            vram_peak_gb = round(torch.cuda.max_memory_allocated() / (1024.0**3), 3)
        else:
            vram_alloc_gb = 0.0
            vram_reserved_gb = 0.0
            vram_peak_gb = 0.0

        nvml = query_nvml_snapshot() if query_nvml else {
            "sm_util_pct": None,
            "mem_bw_util_pct": None,
            "power_w": None,
            "power_limit_w": None,
            "sm_clock_mhz": None,
            "temp_c": None,
            "throttle_reasons": None,
        }

        record: dict[str, Any] = {
            "timestamp": round(time.time(), 3),
            "step": int(step),
            "tokens_per_sec": tokens_per_sec,
            "utf8_bytes_per_sec": utf8_bps,
            "mfu_bf16_pct": mfu_bf16_pct,
            **nvml,
            "vram_alloc_gb": vram_alloc_gb,
            "vram_reserved_gb": vram_reserved_gb,
            "vram_peak_gb": vram_peak_gb,
            "step_ms_p50": _percentile(self.step_ms_window, 50.0),
            "step_ms_p95": _percentile(self.step_ms_window, 95.0),
            "data_ms": data_ms,
            "fwd_bwd_ms": fwd_bwd_ms,
            "opt_ms": opt_ms,
            "eval_ms": eval_ms,
            "ckpt_ms": ckpt_ms,
            "train_loss": train_loss,
            "train_bpb": train_bpb,
            "grad_norm": grad_norm,
            "lr_groups": lr_groups,
            "nan_inf_count": int(nan_inf_count),
            "logit_max": logit_max,
            "act_max": act_max,
            "recompile_count": recompile_count,
        }
        with self.output_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record) + "\n")
        return record
