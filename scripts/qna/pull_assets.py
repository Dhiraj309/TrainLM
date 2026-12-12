"""Pull pre-packed DataClean shards, tokenizer, and Stage 4 assets from Hugging Face Hub."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

DEFAULT_ASSET_PREFIXES: dict[str, str] = {
    "tokenizer": "tokenizer_32k",
    "stage1": "stage1_21b",
    "stage2": "stage2_4b",
    "stage3": "stage3_sft",
    "stage4": "stage4_data",
}


def verify_pulled_asset_dir(asset: str, asset_dir: str | Path) -> dict[str, Any]:
    """Verify pulled DataClean outputs (explicit_v1 shards, tokenizer, or Stage 4 JSONLs)."""
    root = Path(asset_dir).expanduser().resolve()
    if not root.exists():
        raise FileNotFoundError(f"Asset directory does not exist: {root}")

    if asset == "tokenizer":
        tok_files = [root / "tokenizer.json", root / "tokenizer_config.json"]
        if not any(p.is_file() for p in tok_files):
            raise FileNotFoundError(
                f"Expected tokenizer.json or tokenizer_config.json under {root}."
            )
        return {"asset": asset, "dir": str(root), "verified_files": [p.name for p in tok_files if p.is_file()]}

    if asset == "stage4":
        jsonl_files = sorted(p.name for p in root.glob("*.jsonl") if p.is_file())
        if not jsonl_files:
            raise FileNotFoundError(f"Expected Stage 4 / GRPO JSONL files under {root}.")
        return {"asset": asset, "dir": str(root), "verified_files": jsonl_files}

    manifests = sorted(root.glob("*.manifest.json"))
    if not manifests:
        raise FileNotFoundError(f"Expected *.manifest.json shards under {root}.")

    checked_files = 0
    total_documents = 0
    for manifest_path in manifests:
        payload = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(payload, dict):
            data_rel = payload.get("data_path")
            if isinstance(data_rel, str) and data_rel:
                target = manifest_path.parent / data_rel
                if not target.is_file():
                    raise FileNotFoundError(
                        f"Manifest {manifest_path.name} references missing 'data_path' file: {target}"
                    )
                checked_files += 1
            for section_key in ("documents", "target_ids", "loss_mask"):
                section = payload.get(section_key)
                if isinstance(section, dict):
                    rel = section.get("path")
                    if isinstance(rel, str) and rel:
                        target = manifest_path.parent / rel
                        if not target.is_file():
                            raise FileNotFoundError(
                                f"Manifest {manifest_path.name} references missing '{section_key}.path' file: {target}"
                            )
                        checked_files += 1
                        if section_key == "documents":
                            doc_cnt = section.get("document_count")
                            if doc_cnt is None and target.suffix == ".u64":
                                size_bytes = target.stat().st_size
                                if size_bytes >= 16 and size_bytes % 8 == 0:
                                    doc_cnt = (size_bytes // 8) - 1
                            if isinstance(doc_cnt, int) and doc_cnt > 0:
                                total_documents += doc_cnt
        file_refs = payload.get("files") if isinstance(payload, dict) else None
        if isinstance(file_refs, dict):
            for key, rel in file_refs.items():
                if not rel:
                    continue
                target = manifest_path.parent / str(rel)
                if not target.is_file():
                    raise FileNotFoundError(
                        f"Manifest {manifest_path.name} references missing '{key}' file: {target}"
                    )
                checked_files += 1
        sidecar = payload.get("sidecar") if isinstance(payload, dict) else None
        if isinstance(sidecar, dict):
            for key, rel in sidecar.items():
                if not rel or key in {"format", "dtype", "schema"}:
                    continue
                if isinstance(rel, str) and (
                    rel.endswith((".i64", ".u8", ".u64", ".bin")) or "." in rel
                ):
                    target = manifest_path.parent / rel
                    if not target.is_file():
                        raise FileNotFoundError(
                            f"Manifest {manifest_path.name} references missing sidecar '{key}': {target}"
                        )
                    checked_files += 1

    return {
        "asset": asset,
        "dir": str(root),
        "manifest_count": len(manifests),
        "verified_files": checked_files,
        "total_documents": total_documents,
    }


def pull_asset(
    repo_id: str,
    *,
    asset: str,
    output_dir: str | Path,
    path_prefix: str | None = None,
    hf_token: str | None = None,
    keep_compressed: bool = False,
    verify_manifests: bool = True,
    snapshot_fn: Any = None,
) -> dict[str, Any]:
    from trainlm.qna.data_prep import pull_and_decompress_shards

    resolved_prefix = path_prefix if path_prefix is not None else DEFAULT_ASSET_PREFIXES[asset]
    pulled = pull_and_decompress_shards(
        repo_id,
        output_dir,
        path_prefix=resolved_prefix,
        hf_token=hf_token,
        remove_compressed=(not keep_compressed),
        snapshot_fn=snapshot_fn,
    )
    verification = (
        verify_pulled_asset_dir(asset, output_dir) if verify_manifests else None
    )
    return {
        "asset": asset,
        "prefix": resolved_prefix,
        "pulled": pulled,
        "verification": verification,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Pull pre-cleaned tokenizer, Stage 1-3 explicit_v1 shards, and Stage 4/GRPO JSONL "
            "assets produced by Dhiraj309/DataClean from Hugging Face Hub."
        )
    )
    parser.add_argument(
        "--repo",
        "--pull-shards-repo",
        dest="repo",
        required=True,
        help="Hugging Face dataset repo ID (e.g. <YOUR_HF_USER>/trainlm-qna-shards).",
    )
    parser.add_argument(
        "--asset",
        default="stage1",
        choices=("all", "tokenizer", "stage1", "stage2", "stage3", "stage4"),
        help="Asset group to pull (default: stage1; 'all' pulls into <output-dir>/<prefix>/).",
    )
    parser.add_argument(
        "--prefix",
        "--pull-path-prefix",
        dest="prefix",
        default=None,
        help="Optional override for HF path prefix (ignored when --asset all).",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        help="Local destination directory for pulled assets.",
    )
    parser.add_argument(
        "--hf-token",
        default=None,
        help="Optional HF token (or HF_TOKEN env var).",
    )
    parser.add_argument(
        "--keep-compressed",
        action="store_true",
        help="Keep .zst archives alongside decompressed files.",
    )
    parser.add_argument(
        "--verify-manifests",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Verify downloaded manifests, explicit_v1 shard/sidecar files, or JSONL/tokenizer files.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    out_root = Path(args.output_dir).expanduser().resolve()
    assets = (
        ("tokenizer", "stage1", "stage2", "stage3", "stage4")
        if args.asset == "all"
        else (args.asset,)
    )
    for asset in assets:
        prefix = DEFAULT_ASSET_PREFIXES[asset] if args.asset == "all" else args.prefix
        target_dir = out_root / prefix if args.asset == "all" else out_root
        result = pull_asset(
            args.repo,
            asset=asset,
            output_dir=target_dir,
            path_prefix=prefix,
            hf_token=args.hf_token,
            keep_compressed=args.keep_compressed,
            verify_manifests=args.verify_manifests,
        )
        pulled = result["pulled"]
        print(
            f"[qna-pull:{asset}] prefix={result['prefix']} files={pulled['downloaded_files']} "
            f"decompressed={len(pulled['decompressed_files'])} manifests={pulled['manifest_count']} -> {pulled['output_dir']}",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
