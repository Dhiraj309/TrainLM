#!/usr/bin/env bash
set -euo pipefail

# CloudRift RTX PRO 6000 WE (96 GB, ~504 TFLOPS dense BF16, 1.792 TB/s BW)
# benchmark matrix and sequential / MPS-parallel Nano-Loop ablation launcher.

MODE="bench"
DRY_RUN=0
MPS_PARALLEL=0
ARMS="a_iso_46m,c_loop_plain,d_loop_upgraded"
TOKENS=1000000000
DATA_ROOT="data/nano_ablation"
OUT_ROOT="runs/nano_ablation_pro6000"
HF_DATA_REPO=""
HF_OUT_REPO=""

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
    --hf-out-repo)
      HF_OUT_REPO="$2"
      shift 2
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

mkdir -p "$OUT_ROOT"

if [[ -n "$HF_DATA_REPO" ]]; then
  run_cmd python3 -c "from huggingface_hub import snapshot_download; snapshot_download('$HF_DATA_REPO', repo_type='dataset', local_dir='$DATA_ROOT')"
fi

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

# Check MPS availability if --mps-parallel requested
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

# Smoke-test Android Qwen3 export on ablation_c if trained
if [[ -d "$OUT_ROOT/ablation_c_loop_plain/final_model" || "$DRY_RUN" -eq 1 ]]; then
  run_cmd python3 scripts/qna/export_android.py \
    --src-dir "$OUT_ROOT/ablation_c_loop_plain/final_model" \
    --dst-dir "$OUT_ROOT/export_c_qwen3" \
    --target-arch qwen3
fi

if [[ "$DRY_RUN" -eq 0 ]]; then
  PYTHONPATH=src python3 -c "
import json
from pathlib import Path
out_root = Path('$OUT_ROOT')
val_meta_p = Path('$DATA_ROOT/val_meta.json')
val_meta = json.loads(val_meta_p.read_text()) if val_meta_p.is_file() else {}
summary = {'hardware': 'RTX PRO 6000 WE (96 GB)', 'tokens_per_arm': int('$TOKENS'), 'mps_parallel': bool(int('$USE_MPS')), 'val_meta': val_meta, 'arms': {}}
for arm in '$ARMS'.split(','):
    mpath = out_root / f'ablation_{arm}' / 'metrics.jsonl'
    last = {}
    if mpath.is_file():
        lines = [l for l in mpath.read_text().splitlines() if l.strip()]
        if lines:
            last = json.loads(lines[-1])
    summary['arms'][arm] = {'last_loss': last.get('loss'), 'last_step': last.get('step')}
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
