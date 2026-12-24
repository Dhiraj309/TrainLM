"""Exact BPB evaluation (drop_last=False) and per-shard manifest rebuild helpers."""

from __future__ import annotations

from collections.abc import Iterable
import json
import math
from pathlib import Path
import re
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

_SHARD_INDEX_RE = re.compile(r"(\d+)\.manifest\.json$")


def _extract_shard_index(path: Path) -> int | None:
    m = _SHARD_INDEX_RE.search(path.name)
    return int(m.group(1)) if m else None


def select_and_rebuild_shard_manifests(
    train_dir: str | Path,
    *,
    shard_indices: Iterable[int] | None = None,
    manifest_pattern: str = "train_*.manifest.json",
    expected_shard_count: int | None = 20,
    min_total_tokens: int | None = None,
    max_total_tokens: int | None = None,
    write_summary_path: str | Path | None = None,
) -> dict[str, Any]:
    """Build a verified shard list from per-shard ``train_*.manifest.json`` files.

    Intentionally ignores any aggregate ``train/manifest.json`` (which may be
    truncated on remote uploads).
    """
    root = Path(train_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Shard directory does not exist: {root}")

    wanted = set(int(i) for i in shard_indices) if shard_indices is not None else None
    all_manifests = sorted(root.glob(manifest_pattern))
    if not all_manifests:
        raise FileNotFoundError(f"No manifests matching {manifest_pattern!r} in {root}")

    selected: list[dict[str, Any]] = []
    total_tokens = 0
    for mp in all_manifests:
        idx = _extract_shard_index(mp)
        if wanted is not None and (idx is None or idx not in wanted):
            continue
        data = json.loads(mp.read_text(encoding="utf-8"))
        tokens = int(
            data.get("token_count")
            or data.get("num_tokens")
            or data.get("total_tokens")
            or 0
        )
        selected.append(
            {
                "shard_index": idx,
                "manifest_path": str(mp),
                "manifest_name": mp.name,
                "data_file": data.get("data_file") or mp.name.replace(".manifest.json", ".bin"),
                "token_count": tokens,
            }
        )
        total_tokens += tokens

    if wanted is not None:
        found_indices = {s["shard_index"] for s in selected if s["shard_index"] is not None}
        missing = sorted(wanted - found_indices)
        if missing:
            raise ValueError(f"Missing requested shard indices in {root}: {missing}")

    if expected_shard_count is not None and len(selected) != int(expected_shard_count):
        raise ValueError(
            f"Expected {expected_shard_count} shards in {root}, got {len(selected)}."
        )
    if min_total_tokens is not None and total_tokens < int(min_total_tokens):
        raise ValueError(
            f"Total tokens {total_tokens:,} below minimum {int(min_total_tokens):,}."
        )
    if max_total_tokens is not None and total_tokens > int(max_total_tokens):
        raise ValueError(
            f"Total tokens {total_tokens:,} exceeds maximum {int(max_total_tokens):,}."
        )

    summary: dict[str, Any] = {
        "train_dir": str(root),
        "shard_count": len(selected),
        "shard_indices": [s["shard_index"] for s in selected],
        "total_tokens": total_tokens,
        "shards": selected,
    }
    if write_summary_path is not None:
        out = Path(write_summary_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def compute_exact_val_bpb(
    model: torch.nn.Module,
    val_bin_path: str | Path,
    *,
    val_utf8_bytes: int,
    seq_len: int = 2048,
    dtype: str = "uint16",
    device: torch.device | str | None = None,
    batch_size: int = 4,
    header_bytes: int = 0,
) -> dict[str, Any]:
    """Compute exact ``val_bpb = total_val_nats / (ln(2) * val_utf8_bytes)`` with ``drop_last=False``.

    Every token transition ``(t -> t+1)`` across the entire ``val_bin_path`` is scored,
    including the final partial tail window (padded with ``0`` and masked to ``-100``).
    """
    if int(val_utf8_bytes) <= 0:
        raise ValueError(f"val_utf8_bytes must be > 0, got {val_utf8_bytes}.")
    if int(seq_len) < 2:
        raise ValueError(f"seq_len must be >= 2, got {seq_len}.")

    path = Path(val_bin_path)
    if not path.is_file():
        raise FileNotFoundError(f"Validation shard not found: {path}")

    np_dtype = np.uint16 if dtype == "uint16" else np.uint32
    raw = np.fromfile(path, dtype=np_dtype, offset=int(header_bytes))
    total_tokens = int(raw.size)
    if total_tokens < 2:
        raise ValueError(f"Validation shard too short ({total_tokens} tokens): {path}")

    target_device = (
        torch.device(device)
        if device is not None
        else next(model.parameters()).device
    )

    # Non-overlapping windows over transitions [0..total_tokens-2] -> [1..total_tokens-1].
    # Last window is padded to seq_len with ignore_index=-100 so ZERO tokens are dropped.
    total_targets = total_tokens - 1
    stride = int(seq_len)
    windows: list[tuple[np.ndarray, np.ndarray]] = []
    pos = 0
    while pos < total_targets:
        end = min(pos + stride, total_targets)
        valid_len = end - pos
        inp = np.zeros(stride, dtype=np.int64)
        tgt = np.full(stride, -100, dtype=np.int64)
        inp[:valid_len] = raw[pos:end].astype(np.int64)
        tgt[:valid_len] = raw[pos + 1 : end + 1].astype(np.int64)
        windows.append((inp, tgt))
        pos = end

    was_training = model.training
    model.eval()
    total_nats = 0.0
    tokens_scored = 0
    try:
        with torch.no_grad():
            for i in range(0, len(windows), max(1, int(batch_size))):
                chunk = windows[i : i + max(1, int(batch_size))]
                x = torch.from_numpy(np.stack([w[0] for w in chunk], axis=0)).to(target_device)
                y = torch.from_numpy(np.stack([w[1] for w in chunk], axis=0)).to(target_device)
                out = model(input_ids=x)
                logits = out.logits if hasattr(out, "logits") else out
                loss_sum = F.cross_entropy(
                    logits.float().reshape(-1, logits.shape[-1]),
                    y.reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
                valid_count = int((y != -100).sum().item())
                total_nats += float(loss_sum.item())
                tokens_scored += valid_count
    finally:
        if was_training:
            model.train()

    if tokens_scored != total_targets:
        raise ValueError(
            f"Dropped validation tokens! scored={tokens_scored}, expected={total_targets}."
        )

    val_loss = total_nats / float(tokens_scored)
    val_bpb = total_nats / (math.log(2.0) * float(val_utf8_bytes))
    return {
        "val_loss": val_loss,
        "val_bpb": val_bpb,
        "total_val_nats": total_nats,
        "val_utf8_bytes": int(val_utf8_bytes),
        "val_tokens_total": total_tokens,
        "val_tokens_scored": tokens_scored,
        "dropped_tokens": total_targets - tokens_scored,
        "drop_last": False,
    }
