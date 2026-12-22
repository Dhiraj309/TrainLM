#!/usr/bin/env python3
"""Headless Kaggle 'Save & Run All' wrapper for Nano-Loop 16K data + tokenizers."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import subprocess
import sys


def _resolve_hf_token() -> str | None:
    token = os.environ.get("HF_TOKEN")
    if token:
        return token
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

        return UserSecretsClient().get_secret("HF_TOKEN")
    except Exception:
        return None


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Kaggle headless Nano-Loop data builder.")
    p.add_argument("--stage", default="ablation")
    p.add_argument("--vocab-size", type=int, default=16384)
    p.add_argument("--stage1-ratio", type=float, default=0.8)
    p.add_argument("--fineweb-repo", type=str, default="HuggingFaceFW/fineweb_edu_100BT")
    p.add_argument("--dclm-repo", type=str, default="HuggingFaceFW/dclm_100BT")
    p.add_argument("--cosmopedia-ratio", type=float, default=0.05)
    p.add_argument("--max-tokens", type=int, default=1_000_000_000)
    p.add_argument("--output-dir", type=Path, default=Path("/kaggle/working/nano_data"))
    p.add_argument("--hf-upload-repo", type=str, default=None)
    p.add_argument("--private", action="store_true", default=True)
    p.add_argument("--synthetic-smoke", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    cmd = [
        sys.executable,
        "scripts/qna/build_nano_data.py",
        "--stage",
        args.stage,
        "--vocab-size",
        str(args.vocab_size),
        "--stage1-ratio",
        str(args.stage1_ratio),
        "--fineweb-repo",
        args.fineweb_repo,
        "--dclm-repo",
        args.dclm_repo,
        "--cosmopedia-ratio",
        str(args.cosmopedia_ratio),
        "--max-tokens",
        str(args.max_tokens),
        "--output-dir",
        str(args.output_dir),
    ]
    if args.synthetic_smoke:
        cmd.append("--synthetic-smoke")

    print("[kaggle_build_nano_data] Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)

    summary_path = args.output_dir / "build_summary.json"
    if summary_path.is_file():
        print("[kaggle_build_nano_data] Summary:")
        print(summary_path.read_text(encoding="utf-8"))

    if args.hf_upload_repo:
        token = _resolve_hf_token()
        if not token:
            raise RuntimeError("HF_TOKEN missing from env and Kaggle Secrets.")
        try:
            from huggingface_hub import HfApi  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError("Uploading requires `huggingface_hub`.") from exc
        api = HfApi(token=token)
        api.create_repo(args.hf_upload_repo, repo_type="dataset", private=args.private, exist_ok=True)
        api.upload_folder(
            folder_path=str(args.output_dir),
            repo_id=args.hf_upload_repo,
            repo_type="dataset",
        )
        print(f"[kaggle_build_nano_data] Uploaded -> https://huggingface.co/datasets/{args.hf_upload_repo}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
