#!/usr/bin/env python3
"""Short saturation sweep for RTX PRO 6000 WE (96 GB, ~504 TFLOPS dense BF16).

Sweeps micro_batch_size (keeping global batch tokens fixed via grad_accum),
activation checkpointing (none vs selective_op), and CE loss path
(chunked_linear vs model) for ~30-50 steady-state steps.
"""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys

from trainlm.training.telemetry import detect_gpu_hardware_info


def _build_candidates(
    *,
    global_batch_tokens: int,
    seq_len: int,
    micro_batches: list[int],
    ac_modes: list[str],
    loss_impls: list[str],
) -> list[dict[str, object]]:
    candidates: list[dict[str, object]] = []
    for mb in micro_batches:
        toks_per_micro = mb * seq_len
        if global_batch_tokens % toks_per_micro != 0:
            continue
        ga = global_batch_tokens // toks_per_micro
        for ac in ac_modes:
            for loss_impl in loss_impls:
                candidates.append(
                    {
                        "name": f"mb{mb}_ga{ga}_{ac}_{loss_impl}",
                        "batch_size": mb,
                        "grad_accum": ga,
                        "ac": ac,
                        "loss_impl": loss_impl,
                    }
                )
    return candidates


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="RTX PRO 6000 WE saturation sweep.")
    p.add_argument("--config", default="configs/qna/ablations/ablation_tok_superbpe_1b.yaml")
    p.add_argument("--data-dir", default="data/nano_ablation/shards_superbpe/train")
    p.add_argument("--output-dir", type=Path, default=Path("runs/bench_saturation_pro6000"))
    p.add_argument("--global-batch-tokens", type=int, default=131072)
    p.add_argument("--seq-len", type=int, default=2048)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--micro-batches", default="16,32,64")
    p.add_argument("--ac-modes", default="none,selective_op")
    p.add_argument("--loss-impls", default="chunked_linear,model")
    p.add_argument("--check-recompiles", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    hw = detect_gpu_hardware_info()
    print(f"[bench_saturation] hardware={hw}")

    mbs = [int(x) for x in args.micro_batches.split(",") if x.strip()]
    acs = [x.strip() for x in args.ac_modes.split(",") if x.strip()]
    losses = [x.strip() for x in args.loss_impls.split(",") if x.strip()]
    candidates = _build_candidates(
        global_batch_tokens=args.global_batch_tokens,
        seq_len=args.seq_len,
        micro_batches=mbs,
        ac_modes=acs,
        loss_impls=losses,
    )
    if not candidates:
        raise ValueError("No valid (micro_batch, grad_accum) candidates matched global_batch_tokens.")

    env = dict(os.environ)
    if args.check_recompiles:
        env["TORCH_LOGS"] = "recompiles,graph_breaks"

    for c in candidates:
        out_dir = args.output_dir / str(c["name"])
        cmd = [
            sys.executable,
            "scripts/qna/train_stage.py",
            "--config",
            args.config,
            "--data-dir",
            args.data_dir,
            "--output-dir",
            str(out_dir),
            "--batch-size",
            str(c["batch_size"]),
            "--grad-accum",
            str(c["grad_accum"]),
            "--max-seq-len",
            str(args.seq_len),
            "--activation-checkpointing",
            str(c["ac"]),
            "--loss-implementation",
            str(c["loss_impl"]),
            "--compile-mode",
            "default",
            "--max-steps",
            str(args.steps),
            "--logging-steps",
            "5",
        ]
        prefix = "TORCH_LOGS=recompiles,graph_breaks " if args.check_recompiles else ""
        print(f"[bench_saturation] {prefix}{' '.join(cmd)}")
        if not args.dry_run:
            subprocess.run(cmd, env=env, check=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
