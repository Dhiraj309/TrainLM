"""Single-file headless Kaggle 'Save & Run All (Commit)' MoE recipe builder & HF uploader.

Reads ``HF_TOKEN`` from Kaggle Secrets (with fallback to ``os.environ["HF_TOKEN"]``),
runs ``scripts/qna/build_moe_recipe.py`` -> ``scripts/qna/dataclean_pipeline.py``
(13-gram decontamination & quality gate), verifies strict prompt-level SHA-1
disjointness and non-zero split counts, and uploads all 4 canonical splits
(``calib_set.jsonl``, ``kd_mix.jsonl``, ``sft_mix.jsonl``, ``rl_prompts.jsonl``)
plus ``recipe_summary.json`` to a private Hugging Face dataset repository.

Use ``--synthetic-smoke --skip-upload`` for offline CPU verification.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_QNA = REPO_ROOT / "scripts" / "qna"
for _p in (str(SCRIPTS_QNA), str(REPO_ROOT / "src"), str(REPO_ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Headless Kaggle script: build MoE recipe, run DataClean verification, and push to private HF dataset repo."
    )
    parser.add_argument(
        "--hf-dataset-repo",
        default=os.environ.get("TRAINLM_HF_DATA_REPO", "Dhiraj45/trainlm-moe-recipe-v2"),
        help="Target private Hugging Face dataset repo ID.",
    )
    parser.add_argument(
        "--profile",
        default="balanced",
        choices=("balanced", "reasoning", "agentic"),
        help="Domain mix profile passed to build_moe_recipe.py (default: balanced).",
    )
    parser.add_argument(
        "--chat-format",
        default="trainlm",
        choices=("trainlm", "olmoe_native", "qwen3_coder_xml"),
        help="Chat/FIM format passed to dataclean_pipeline.py validation (default: trainlm).",
    )
    parser.add_argument(
        "--work-dir",
        default=os.environ.get("TRAINLM_WORK_DIR", "/kaggle/working/moe_recipe_build"),
        help="Local staging directory (fits inside Kaggle 20 GB working cap).",
    )
    parser.add_argument("--max-calib", type=int, default=512)
    parser.add_argument("--max-kd", type=int, default=20000)
    parser.add_argument("--max-sft", type=int, default=10000)
    parser.add_argument("--max-rl", type=int, default=2000)
    parser.add_argument("--max-tokens-approx", type=int, default=3000)
    parser.add_argument("--eval-jsonl", default=None, help="Optional held-out eval JSONL for 13-gram/SHA-1 decontam.")
    parser.add_argument("--use-swallow-nemotron", action="store_true")
    parser.add_argument("--use-puzzle-kd", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--synthetic-smoke", action="store_true", help="Offline synthetic build (no HF downloads).")
    parser.add_argument("--mock-local-dir", default=None, help="Optional local source JSONL dir.")
    parser.add_argument("--skip-upload", action="store_true", help="Skip HF Hub upload (useful for local smoke runs).")
    parser.add_argument("--public", action="store_true", help="Create public HF repo instead of private (default: private).")
    return parser.parse_args(argv)


def resolve_hf_token() -> str | None:
    """Resolve ``HF_TOKEN`` from Kaggle Secrets first, falling back to environment variables."""
    try:
        from kaggle_secrets import UserSecretsClient  # type: ignore[import-not-found]

        token = UserSecretsClient().get_secret("HF_TOKEN")
        if token:
            return str(token).strip()
    except Exception:
        pass
    env_tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    return env_tok.strip() if env_tok else None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def verify_disjointness_and_counts(recipe_dir: Path, eval_jsonl: str | None = None) -> dict[str, Any]:
    """Assert non-empty splits and zero SHA-1 prompt overlap between rl_prompts and sft/kd/eval."""
    import build_moe_recipe  # noqa: E402

    required_files = ("calib_set.jsonl", "kd_mix.jsonl", "sft_mix.jsonl", "rl_prompts.jsonl")
    splits: dict[str, list[dict[str, Any]]] = {}
    for fname in required_files:
        fpath = recipe_dir / fname
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing expected recipe split: {fpath}")
        rows = _read_jsonl(fpath)
        if not rows:
            raise ValueError(f"Recipe split {fpath} is empty.")
        splits[fname] = rows

    rl_hashes = {
        build_moe_recipe.prompt_sha1(build_moe_recipe.extract_primary_prompt(r))
        for r in splits["rl_prompts.jsonl"]
    }
    train_hashes = {
        build_moe_recipe.prompt_sha1(build_moe_recipe.extract_primary_prompt(r))
        for r in (splits["sft_mix.jsonl"] + splits["kd_mix.jsonl"])
    }
    overlap = rl_hashes & train_hashes
    if overlap:
        raise RuntimeError(f"SHA-1 prompt overlap detected between rl_prompts and sft/kd: {len(overlap)} rows.")

    eval_hashes = build_moe_recipe._load_eval_prompt_hashes(eval_jsonl)
    eval_overlap = (rl_hashes | train_hashes) & eval_hashes
    if eval_overlap:
        raise RuntimeError(f"SHA-1 prompt overlap detected against --eval-jsonl: {len(eval_overlap)} rows.")

    return {
        "counts": {k: len(v) for k, v in splits.items()},
        "rl_unique_sha1": len(rl_hashes),
        "train_unique_sha1": len(train_hashes),
        "disjoint_verified": True,
    }


def run_dataclean_check_on_kd(
    kd_path: Path,
    cleaned_out_path: Path,
    *,
    chat_format: str,
    eval_jsonl: str | None,
    seed: int,
) -> Path:
    """Export KD text view through ``dataclean_pipeline.py`` for 13-gram decontam & syntax validation."""
    raw_view = cleaned_out_path.parent / "kd_dataclean_input.jsonl"
    rows = _read_jsonl(kd_path)
    with raw_view.open("w", encoding="utf-8") as handle:
        for r in rows:
            msgs = r.get("messages") or []
            joined = "\n".join(str(m.get("content") or "") for m in msgs if isinstance(m, dict))
            domain = "tech_docs_and_tools"
            if r.get("domain") in {"code_exec", "swe_smith"}:
                domain = "tech_docs_and_tools"
            elif r.get("domain") == "math_cot":
                domain = "math_reasoning"
            handle.write(json.dumps({"domain": domain, "text": joined}, ensure_ascii=False) + "\n")

    cmd = [
        sys.executable,
        str(SCRIPTS_QNA / "dataclean_pipeline.py"),
        "--input-jsonl",
        str(raw_view),
        "--output-jsonl",
        str(cleaned_out_path),
        "--max-records",
        str(max(1, len(rows))),
        "--seed",
        str(seed),
        "--chat-format",
        chat_format,
    ]
    if eval_jsonl:
        cmd.extend(["--benchmark-jsonl", str(eval_jsonl)])
    subprocess.run(cmd, check=True)
    return cleaned_out_path


def upload_splits_to_hf(
    recipe_dir: Path,
    *,
    repo_id: str,
    hf_token: str,
    private: bool = True,
) -> None:
    """Lazy-import ``huggingface_hub`` and upload the 4 canonical splits + summary."""
    try:
        from huggingface_hub import HfApi
    except ImportError as exc:
        raise RuntimeError(
            "Uploading to Hugging Face Hub requires 'huggingface_hub' (pip install huggingface_hub)."
        ) from exc

    api = HfApi(token=hf_token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=private, exist_ok=True)
    for fname in (
        "calib_set.jsonl",
        "kd_mix.jsonl",
        "sft_mix.jsonl",
        "rl_prompts.jsonl",
        "recipe_summary.json",
    ):
        fpath = recipe_dir / fname
        if fpath.is_file():
            api.upload_file(
                path_or_fileobj=str(fpath),
                path_in_repo=fname,
                repo_id=repo_id,
                repo_type="dataset",
                commit_message=f"Upload canonical MoE split {fname}",
            )


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    work_dir = Path(args.work_dir).expanduser().resolve()
    recipe_dir = work_dir / "canonical"
    recipe_dir.mkdir(parents=True, exist_ok=True)

    hf_token = resolve_hf_token()
    build_cmd = [
        sys.executable,
        str(SCRIPTS_QNA / "build_moe_recipe.py"),
        "--profile",
        args.profile,
        "--out-dir",
        str(recipe_dir),
        "--max-calib",
        str(args.max_calib),
        "--max-kd",
        str(args.max_kd),
        "--max-sft",
        str(args.max_sft),
        "--max-rl",
        str(args.max_rl),
        "--max-tokens-approx",
        str(args.max_tokens_approx),
        "--seed",
        str(args.seed),
    ]
    if args.synthetic_smoke:
        build_cmd.append("--synthetic-smoke")
    elif args.mock_local_dir:
        build_cmd.extend(["--mock-local-dir", str(args.mock_local_dir)])
    if args.eval_jsonl:
        build_cmd.extend(["--eval-jsonl", str(args.eval_jsonl)])
    if args.use_swallow_nemotron:
        build_cmd.append("--use-swallow-nemotron")
    if args.use_puzzle_kd:
        build_cmd.append("--use-puzzle-kd")
    if hf_token and not args.synthetic_smoke and not args.mock_local_dir:
        build_cmd.extend(["--hf-token", hf_token])

    subprocess.run(build_cmd, check=True)

    dc_out = work_dir / "kd_dataclean_checked.jsonl"
    run_dataclean_check_on_kd(
        recipe_dir / "kd_mix.jsonl",
        dc_out,
        chat_format=args.chat_format,
        eval_jsonl=args.eval_jsonl,
        seed=args.seed,
    )

    verification = verify_disjointness_and_counts(recipe_dir, eval_jsonl=args.eval_jsonl)
    print(f"[kaggle_build_moe_data] verified={json.dumps(verification)}", flush=True)

    if not args.skip_upload:
        if not hf_token:
            raise RuntimeError(
                "HF_TOKEN not found in Kaggle Secrets or environment; set HF_TOKEN or pass --skip-upload."
            )
        upload_splits_to_hf(
            recipe_dir,
            repo_id=args.hf_dataset_repo,
            hf_token=hf_token,
            private=not args.public,
        )
        print(
            f"[kaggle_build_moe_data] uploaded 4 splits -> hf://datasets/{args.hf_dataset_repo}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
