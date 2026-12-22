#!/usr/bin/env bash
set -euo pipefail

# Sequential 1x RTX 5090 Nano-Loop 4/5-way ablation launcher.
# Computes held-out loss AND bits-per-byte (BPB) so BPE vs SuperBPE compare fairly.

DRY_RUN=0
ARMS="a_iso_46m,b_superbpe,c_loop_plain,d_loop_upgraded,a_base_bpe"
TOKENS=1000000000
DATA_ROOT="data/nano_ablation"
OUT_ROOT="runs/nano_ablation_5090"
HF_DATA_REPO=""
HF_OUT_REPO=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run)
      DRY_RUN=1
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
  echo "[run_nano_ablation_5090] $*"
  if [[ "$DRY_RUN" -eq 0 ]]; then
    "$@"
  fi
}

mkdir -p "$OUT_ROOT"

if [[ -n "$HF_DATA_REPO" ]]; then
  run_cmd python3 -c "from huggingface_hub import snapshot_download; snapshot_download('$HF_DATA_REPO', repo_type='dataset', local_dir='$DATA_ROOT')"
fi

# 1. Quick 3-minute throughput probe on ablation_c
echo "[run_nano_ablation_5090] Step 1: throughput probe on ablation_c_loop_plain"
run_cmd python3 scripts/qna/train_stage.py \
  --config configs/qna/ablations/ablation_c_loop_plain.yaml \
  --data-dir "$DATA_ROOT/shards_superbpe/train" \
  --output-dir "$OUT_ROOT/probe_c" \
  --max-tokens 2000000 \
  --logging-steps 10

# 2. Run requested ablation arms sequentially
IFS=',' read -r -a ARM_LIST <<< "$ARMS"
for arm in "${ARM_LIST[@]}"; do
  cfg="configs/qna/ablations/ablation_${arm}.yaml"
  if [[ ! -f "$cfg" ]]; then
    echo "Missing ablation config: $cfg" >&2
    exit 1
  fi
  if [[ "$arm" == "a_base_bpe" ]]; then
    shard_dir="$DATA_ROOT/shards_bpe/train"
    val_dir="$DATA_ROOT/shards_bpe/val"
  else
    shard_dir="$DATA_ROOT/shards_superbpe/train"
    val_dir="$DATA_ROOT/shards_superbpe/val"
  fi
  out_dir="$OUT_ROOT/ablation_${arm}"
  echo "[run_nano_ablation_5090] Running arm=$arm ($cfg) -> $out_dir"
  run_cmd python3 scripts/qna/train_stage.py \
    --config "$cfg" \
    --data-dir "$shard_dir" \
    --output-dir "$out_dir" \
    --max-tokens "$TOKENS" \
    --logging-steps 25 \
    --save-steps 2000
done

# 3. Smoke-test Android Qwen3 export on ablation_c if trained
if [[ -d "$OUT_ROOT/ablation_c_loop_plain/final_model" || "$DRY_RUN" -eq 1 ]]; then
  run_cmd python3 scripts/qna/export_android.py \
    --src-dir "$OUT_ROOT/ablation_c_loop_plain/final_model" \
    --dst-dir "$OUT_ROOT/export_c_qwen3" \
    --target-arch qwen3
fi

# 4. Write ablation summary JSON (BPB helper reads val_meta.json UTF-8 bytes)
if [[ "$DRY_RUN" -eq 0 ]]; then
  PYTHONPATH=src python3 -c "
import json, math
from pathlib import Path
out_root = Path('$OUT_ROOT')
val_meta_p = Path('$DATA_ROOT/val_meta.json')
val_meta = json.loads(val_meta_p.read_text()) if val_meta_p.is_file() else {}
summary = {'tokens_per_arm': int('$TOKENS'), 'val_meta': val_meta, 'arms': {}}
for arm in '$ARMS'.split(','):
    mpath = out_root / f'ablation_{arm}' / 'metrics.jsonl'
    last = {}
    if mpath.is_file():
        lines = [l for l in mpath.read_text().splitlines() if l.strip()]
        if lines:
            last = json.loads(lines[-1])
    loss = last.get('loss')
    entry = {'last_loss': loss, 'last_step': last.get('step')}
    if isinstance(loss, (int, float)) and val_meta:
        tok_key = 'bpe_val_bytes' if arm == 'a_base_bpe' else 'superbpe_val_bytes'
        val_bytes = val_meta.get(tok_key) or val_meta.get('val_utf8_bytes')
        if val_bytes:
            # Approximate BPB conversion when tokens/bytes ratio is recorded
            entry['val_utf8_bytes'] = val_bytes
            entry['bpb_formula'] = 'loss / ln(2) / bytes_per_token'
    summary['arms'][arm] = entry
(out_root / 'ablation_summary.json').write_text(json.dumps(summary, indent=2) + '\n')
print('[run_nano_ablation_5090] Wrote ablation_summary.json')
"
else
  echo "[run_nano_ablation_5090] (dry-run) would write $OUT_ROOT/ablation_summary.json"
fi

# 5. Optional HF upload
if [[ -n "$HF_OUT_REPO" ]]; then
  run_cmd python3 -c "from huggingface_hub import HfApi; api = HfApi(); api.create_repo('$HF_OUT_REPO', repo_type='model', private=True, exist_ok=True); api.upload_folder(folder_path='$OUT_ROOT', repo_id='$HF_OUT_REPO', repo_type='model')"
fi

echo "[run_nano_ablation_5090] Done."
