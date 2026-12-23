#!/usr/bin/env bash
set -euo pipefail

# CloudRift RTX PRO 6000 WE (96 GB, ~504 TFLOPS dense BF16, 1.792 TB/s BW)
# benchmark matrix and sequential / MPS-parallel Nano-Loop ablation launcher.
# Aligned with DataClean's artifact contract (Dhiraj45/nano-ablation-1b @ nano_1b).

MODE="bench"
DRY_RUN=0
MPS_PARALLEL=0
ARMS="a_iso_46m,c_loop_plain,d_loop_upgraded"
TOKENS=1000000000
DATA_ROOT="data/nano_ablation"
OUT_ROOT="runs/nano_ablation_pro6000"
HF_DATA_REPO="Dhiraj45/nano-ablation-1b"
HF_DATA_PREFIX="nano_1b"
HF_OUT_REPO="Dhiraj45/trainlm-nano-ablation-runs"
SKIP_DOWNLOAD=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode)
      MODE="$2"
      shift 2
      ;;
    --dry-run)
      DRY_RUN=1
      shift
      ;;
    --mps-parallel)
      MPS_PARALLEL=1
      shift
      ;;
    --arms)
      ARMS="$2"
      shift 2
      ;;
    --tokens)
      TOKENS="$2"
      shift 2
      ;;
    --data-root)
      DATA_ROOT="$2"
      shift 2
      ;;
    --out-root)
      OUT_ROOT="$2"
      shift 2
      ;;
    --hf-data-repo)
      HF_DATA_REPO="$2"
      shift 2
      ;;
    --hf-data-prefix)
      HF_DATA_PREFIX="$2"
      shift 2
      ;;
    --hf-out-repo)
      HF_OUT_REPO="$2"
      shift 2
      ;;
    --skip-download)
      SKIP_DOWNLOAD=1
      shift
      ;;
    *)
      echo "Unknown flag: $1" >&2
      exit 2
      ;;
  esac
done

run_cmd() {
  echo "[run_nano_ablation_pro6000] $*"
  if [[ "$DRY_RUN" -eq 0 ]]; then
    "$@"
  fi
}

decompress_zst_shards() {
  local root="$1"
  echo "[run_nano_ablation_pro6000] Decompressing any *.zst shards/indexes (*.bin.zst, *.documents.u64.zst) under $root (idempotent)"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[run_nano_ablation_pro6000] (dry-run) would decompress *.zst (*.bin.zst, *.documents.u64.zst) -> raw files keeping .manifest.json aligned"
    return 0
  fi
  python3 - "$root" <<'PY'
import shutil, subprocess, sys
from pathlib import Path

root = Path(sys.argv[1])
zst_files = sorted(root.rglob("*.zst"))
if not zst_files:
    print("[decompress] No *.zst files found.")
    sys.exit(0)

has_zstd_cli = shutil.which("zstd") is not None
for zf in zst_files:
    out_file = zf.with_suffix("")  # strip .zst -> .bin or .documents.u64
    if out_file.is_file() and out_file.stat().st_size > 0:
        continue
    if has_zstd_cli:
        subprocess.run(["zstd", "-d", "--keep", "-f", str(zf), "-o", str(out_file)], check=True)
    else:
        try:
            import zstandard  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                f"Found {zf} but neither 'zstd' CLI nor Python 'zstandard' is installed."
            ) from exc
        dctx = zstandard.ZstdDecompressor()
        with zf.open("rb") as src, out_file.open("wb") as dst:
            dctx.copy_stream(src, dst)
    print(f"[decompress] {zf} -> {out_file}")
PY
}

verify_val_meta() {
  local root="$1"
  if [[ "$DRY_RUN" -eq 1 ]]; then
    echo "[run_nano_ablation_pro6000] (dry-run) would verify val_bytes_match=true in $root/val_meta.json"
    return 0
  fi
  python3 - "$root" <<'PY'
import json, sys
from pathlib import Path

meta_path = Path(sys.argv[1]) / "val_meta.json"
if not meta_path.is_file():
    print(f"[val_meta] Warning: {meta_path} not found.")
    sys.exit(0)
meta = json.loads(meta_path.read_text(encoding="utf-8"))
if meta.get("val_bytes_match") is not True:
    raise RuntimeError(
        f"val_meta.json check failed: val_bytes_match={meta.get('val_bytes_match')!r} "
        f"(bpe_val_bytes={meta.get('bpe_val_bytes')}, superbpe_val_bytes={meta.get('superbpe_val_bytes')})"
    )
print(f"[val_meta] OK: val_bytes_match=True (utf8_bytes={meta.get('val_utf8_bytes')})")
PY
}

mkdir -p "$OUT_ROOT"

if [[ "$SKIP_DOWNLOAD" -eq 0 && -n "$HF_DATA_REPO" ]]; then
  echo "[run_nano_ablation_pro6000] Pulling $HF_DATA_REPO (prefix=$HF_DATA_PREFIX) -> $DATA_ROOT"
  if [[ "$DRY_RUN" -eq 0 ]]; then
    python3 - "$HF_DATA_REPO" "$HF_DATA_PREFIX" "$DATA_ROOT" <<'PY'
import shutil, sys
from pathlib import Path
from huggingface_hub import snapshot_download

repo, prefix, dest = sys.argv[1], sys.argv[2].strip("/"), Path(sys.argv[3])
patterns = [
    f"{prefix}/shards_bpe/*",
    f"{prefix}/shards_bpe/**/*",
    f"{prefix}/shards_superbpe/*",
    f"{prefix}/shards_superbpe/**/*",
    f"{prefix}/tokenizer_bpe/*",
    f"{prefix}/tokenizer_superbpe/*",
    f"{prefix}/val_meta.json",
    f"{prefix}/filter_stats.json",
    f"{prefix}/tokenizer_sweep.json",
    f"{prefix}/run_config.resolved.yaml",
] if prefix else None
local_snap = Path(snapshot_download(repo, repo_type="dataset", allow_patterns=patterns))
src_root = (local_snap / prefix) if prefix and (local_snap / prefix).is_dir() else local_snap
dest.mkdir(parents=True, exist_ok=True)
for item in src_root.iterdir():
    target = dest / item.name
    if item.is_dir():
        shutil.copytree(item, target, dirs_exist_ok=True)
    else:
        shutil.copy2(item, target)
print(f"[download] Synced {src_root} -> {dest}")
PY
  else
    echo "[run_nano_ablation_pro6000] (dry-run) snapshot_download $HF_DATA_REPO ($HF_DATA_PREFIX/{shards_bpe,shards_superbpe,tokenizer_bpe,tokenizer_superbpe,val_meta.json,filter_stats.json,tokenizer_sweep.json,run_config.resolved.yaml}) -> $DATA_ROOT"
  fi
  decompress_zst_shards "$DATA_ROOT"
fi

verify_val_meta "$DATA_ROOT"

if [[ "$MODE" == "bench" ]]; then
  BENCH_CFG="configs/qna/ablations/ablation_c_loop_plain.yaml"
  BENCH_DATA="$DATA_ROOT/shards_superbpe/train"
  echo "[run_nano_ablation_pro6000] Running 5-config timing matrix on $BENCH_CFG"

  # 1. micro=64, grad_accum=1, AC=none, compile=default (131K tok/step)
  run_cmd python3 scripts/qna/train_stage.py \
    --config "$BENCH_CFG" --data-dir "$BENCH_DATA" \
    --output-dir "$OUT_ROOT/bench_m64_none_default" \
    --batch-size 64 --grad-accum 1 --max-seq-len 2048 \
    --activation-checkpointing none --compile-mode default \
    --max-steps 20 --logging-steps 5

  # 2. micro=64, grad_accum=1, AC=none, compile=reduce-overhead (CUDA graphs)
  echo "[run_nano_ablation_pro6000] Checking TORCH_LOGS=+cudagraphs for repeated graph recaptures"
  if [[ "$DRY_RUN" -eq 0 ]]; then
    TORCH_LOGS="+cudagraphs" python3 scripts/qna/train_stage.py \
      --config "$BENCH_CFG" --data-dir "$BENCH_DATA" \
      --output-dir "$OUT_ROOT/bench_m64_none_cudagraphs" \
      --batch-size 64 --grad-accum 1 --max-seq-len 2048 \
      --activation-checkpointing none --compile-mode reduce-overhead \
      --max-steps 20 --logging-steps 5
  else
    echo "[run_nano_ablation_pro6000] TORCH_LOGS=+cudagraphs python3 scripts/qna/train_stage.py --config $BENCH_CFG --data-dir $BENCH_DATA --output-dir $OUT_ROOT/bench_m64_none_cudagraphs --batch-size 64 --grad-accum 1 --max-seq-len 2048 --activation-checkpointing none --compile-mode reduce-overhead --max-steps 20 --logging-steps 5"
  fi

  # 3. micro=64, grad_accum=1, AC=none, compile=max-autotune-no-cudagraphs
  run_cmd python3 scripts/qna/train_stage.py \
    --config "$BENCH_CFG" --data-dir "$BENCH_DATA" \
    --output-dir "$OUT_ROOT/bench_m64_none_maxauto" \
    --batch-size 64 --grad-accum 1 --max-seq-len 2048 \
    --activation-checkpointing none --compile-mode max-autotune-no-cudagraphs \
    --max-steps 20 --logging-steps 5

  # 4. micro=128, grad_accum=1, AC=selective_op (262K tok/step)
  run_cmd python3 scripts/qna/train_stage.py \
    --config "$BENCH_CFG" --data-dir "$BENCH_DATA" \
    --output-dir "$OUT_ROOT/bench_m128_sac" \
    --batch-size 128 --grad-accum 1 --max-seq-len 2048 \
    --activation-checkpointing selective_op --compile-mode default \
    --max-steps 20 --logging-steps 5

  # 5. micro=128, grad_accum=1, AC=none (262K tok/step)
  run_cmd python3 scripts/qna/train_stage.py \
    --config "$BENCH_CFG" --data-dir "$BENCH_DATA" \
    --output-dir "$OUT_ROOT/bench_m128_none" \
    --batch-size 128 --grad-accum 1 --max-seq-len 2048 \
    --activation-checkpointing none --compile-mode default \
    --max-steps 20 --logging-steps 5

  echo "[run_nano_ablation_pro6000] Bench matrix complete."
  exit 0
fi

if [[ "$MODE" != "ablation" ]]; then
  echo "Unsupported --mode '$MODE'; expected 'bench' or 'ablation'." >&2
  exit 2
fi

USE_MPS=0
if [[ "$MPS_PARALLEL" -eq 1 ]]; then
  if command -v nvidia-cuda-mps-control >/dev/null 2>&1; then
    USE_MPS=1
    if [[ "$DRY_RUN" -eq 0 ]]; then
      nvidia-cuda-mps-control -d || USE_MPS=0
    fi
  else
    echo "[run_nano_ablation_pro6000] nvidia-cuda-mps-control not found; falling back to sequential."
  fi
fi

IFS=',' read -r -a ARM_LIST <<< "$ARMS"
PIDS=()
for arm in "${ARM_LIST[@]}"; do
  cfg="configs/qna/ablations/ablation_${arm}.yaml"
  if [[ ! -f "$cfg" ]]; then
    echo "Missing ablation config: $cfg" >&2
    exit 1
  fi
  if [[ "$arm" == "a_base_bpe" ]]; then
    shard_dir="$DATA_ROOT/shards_bpe/train"
  else
    shard_dir="$DATA_ROOT/shards_superbpe/train"
  fi
  out_dir="$OUT_ROOT/ablation_${arm}"
  echo "[run_nano_ablation_pro6000] Arm=$arm ($cfg) mps=$USE_MPS -> $out_dir"
  if [[ "$USE_MPS" -eq 1 && "$DRY_RUN" -eq 0 ]]; then
    python3 scripts/qna/train_stage.py \
      --config "$cfg" --data-dir "$shard_dir" --output-dir "$out_dir" \
      --batch-size 64 --grad-accum 1 --max-seq-len 2048 \
      --activation-checkpointing none --compile-mode default \
      --max-tokens "$TOKENS" --logging-steps 25 --save-steps 2000 &
    PIDS+=("$!")
  else
    run_cmd python3 scripts/qna/train_stage.py \
      --config "$cfg" --data-dir "$shard_dir" --output-dir "$out_dir" \
      --batch-size 64 --grad-accum 1 --max-seq-len 2048 \
      --activation-checkpointing none --compile-mode default \
      --max-tokens "$TOKENS" --logging-steps 25 --save-steps 2000
  fi
done

if [[ "${#PIDS[@]}" -gt 0 ]]; then
  for pid in "${PIDS[@]}"; do
    wait "$pid"
  done
fi

if [[ -d "$OUT_ROOT/ablation_c_loop_plain/final_model" || "$DRY_RUN" -eq 1 ]]; then
  run_cmd python3 scripts/qna/export_android.py \
    --src-dir "$OUT_ROOT/ablation_c_loop_plain/final_model" \
    --dst-dir "$OUT_ROOT/export_c_qwen3" \
    --target-arch qwen3
fi

if [[ "$DRY_RUN" -eq 0 ]]; then
  PYTHONPATH=src python3 -c "
import json, math
from pathlib import Path
out_root = Path('$OUT_ROOT')
val_meta_p = Path('$DATA_ROOT/val_meta.json')
val_meta = json.loads(val_meta_p.read_text()) if val_meta_p.is_file() else {}
summary = {
    'hardware': 'RTX PRO 6000 WE (96 GB)',
    'hf_data_repo': '$HF_DATA_REPO',
    'hf_data_prefix': '$HF_DATA_PREFIX',
    'tokens_per_arm': int('$TOKENS'),
    'mps_parallel': bool(int('$USE_MPS')),
    'val_meta': val_meta,
    'arms': {},
}
for arm in '$ARMS'.split(','):
    mpath = out_root / f'ablation_{arm}' / 'metrics.jsonl'
    last = {}
    if mpath.is_file():
        lines = [l for l in mpath.read_text().splitlines() if l.strip()]
        if lines:
            last = json.loads(lines[-1])
    loss = last.get('loss')
    tok_key = 'bpe_val_bytes' if arm == 'a_base_bpe' else 'superbpe_val_bytes'
    val_bytes = val_meta.get(tok_key) or val_meta.get('val_utf8_bytes')
    tok_count_key = 'bpe_val_tokens' if arm == 'a_base_bpe' else 'superbpe_val_tokens'
    val_tokens = val_meta.get(tok_count_key)
    entry = {'last_loss': loss, 'last_step': last.get('step'), 'val_bytes': val_bytes}
    if isinstance(loss, (int, float)) and val_bytes and val_tokens:
        bpt = float(val_bytes) / float(val_tokens)
        entry['bytes_per_token'] = round(bpt, 4)
        entry['approx_bpb'] = round(float(loss) / math.log(2.0) / bpt, 4)
    summary['arms'][arm] = entry
(out_root / 'ablation_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print('[run_nano_ablation_pro6000] Wrote ablation_summary.json')
"
else
  echo "[run_nano_ablation_pro6000] (dry-run) would write $OUT_ROOT/ablation_summary.json"
fi

if [[ -n "$HF_OUT_REPO" ]]; then
  run_cmd python3 -c "from huggingface_hub import HfApi; api = HfApi(); api.create_repo('$HF_OUT_REPO', repo_type='model', private=True, exist_ok=True); api.upload_folder(folder_path='$OUT_ROOT', repo_id='$HF_OUT_REPO', repo_type='model')"
fi

echo "[run_nano_ablation_pro6000] Done."
