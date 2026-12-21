#!/usr/bin/env bash
set -euo pipefail

# 15-minute tokens-per-dollar throughput probe comparing:
#   - 4x NVIDIA L40S (4 x 48 GB VRAM, FSDP2)
#   - 2x NVIDIA RTX PRO 6000 WE (2 x 96 GB VRAM, FSDP2)
# Supports --dry-run to print commands without running GPU work.

DRY_RUN=0
CONFIG_NAME="${CONFIG_NAME:-all}"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --config) CONFIG_NAME="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 [--dry-run] [--config 4x_l40s|2x_rtx_pro_6000_we|all]"
      echo "Env overrides: STUDENT_CKPT, TEACHER_CKPT, KD_SHARDS_DIR, TOKENIZER_DIR, STEPS, RATE_4X_L40S, RATE_2X_PRO6000"
      exit 0
      ;;
    *)
      echo "Unknown argument: $1" >&2
      exit 2
      ;;
  esac
done

run_cmd() {
  echo "+ $*"
  if [[ "${DRY_RUN}" -eq 0 ]]; then
    "$@"
  fi
}

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-python3}"
TORCHRUN_BIN="${TORCHRUN_BIN:-torchrun}"

STUDENT_CKPT="${STUDENT_CKPT:-./models/qwen3_coder_3b_dense_init}"
TEACHER_CKPT="${TEACHER_CKPT:-Qwen/Qwen3-Coder-30B-A3B-Instruct}"
KD_SHARDS_DIR="${KD_SHARDS_DIR:-./data/tokenized_qwen3/kd_shards}"
TOKENIZER_DIR="${TOKENIZER_DIR:-${STUDENT_CKPT}}"
OUT_ROOT="${OUT_ROOT:-./runs/bench_gpu_configs}"
STEPS="${STEPS:-40}"
SEQ_LEN="${SEQ_LEN:-2048}"

RATE_4X_L40S="${RATE_4X_L40S:-3.40}"
RATE_2X_PRO6000="${RATE_2X_PRO6000:-3.20}"

probe_config() {
  local label="$1"
  local nproc="$2"
  local bs="$3"
  local ga="$4"
  local hourly_usd="$5"
  local run_dir="${OUT_ROOT}/${label}"
  local total_tokens=$((STEPS * nproc * bs * ga * SEQ_LEN))

  echo "=== Probing ${label} (nproc=${nproc}, bs=${bs}, ga=${ga}, steps=${STEPS}, rate=\$${hourly_usd}/hr) ==="

  run_cmd env PYTHONPATH="${REPO_DIR}/src" "${PYTHON_BIN}" -c "
import json
from trainlm.distributed.parallel_2d import estimate_training_vram_gb
est = estimate_training_vram_gb(
    num_layers=48, hidden_size=2048, intermediate_size=6144, vocab_size=151936,
    num_attention_heads=32, num_key_value_heads=4, batch_size=${bs}, seq_len=${SEQ_LEN},
    hardware_profile='${label}', optimizer='hybrid_muon_adamw',
    fsdp_sharding=True, grad_checkpointing=True,
    teacher_params=30_500_000_000, teacher_sharded=True,
)
print(json.dumps(est.__dict__, indent=2))
"

  local t0 t1 elapsed
  t0="$(date +%s)"
  run_cmd env PYTHONPATH="${REPO_DIR}/src" "${TORCHRUN_BIN}" --nproc_per_node="${nproc}" \
    "${REPO_DIR}/scripts/qna/train_stage.py" \
    --stage stage1 \
    --init-from-checkpoint "${STUDENT_CKPT}" \
    --teacher-model "${TEACHER_CKPT}" \
    --teacher-top-k 16 \
    --kl-mode forward_kl \
    --kd-alpha 1.0 \
    --distributed-strategy fsdp2 \
    --fsdp-reshard-after-forward \
    --data-dir "${KD_SHARDS_DIR}" \
    --tokenizer-dir "${TOKENIZER_DIR}" \
    --output-dir "${run_dir}" \
    --max-seq-len "${SEQ_LEN}" \
    --batch-size "${bs}" \
    --grad-accum "${ga}" \
    --max-steps "${STEPS}" \
    --learning-rate 1e-4 \
    --optim adamw_torch \
    --bf16 \
    --activation-checkpointing full \
    --save-steps 0 \
    --logging-steps 5
  t1="$(date +%s)"
  elapsed=$((t1 - t0))
  if [[ "${DRY_RUN}" -eq 0 && "${elapsed}" -gt 0 ]]; then
    "${PYTHON_BIN}" -c "
tok = ${total_tokens}
sec = max(1, ${elapsed})
tps = tok / sec
usd_per_sec = float(${hourly_usd}) / 3600.0
tok_per_usd = tps / usd_per_sec
print(f'[bench:{label}] elapsed={sec}s tok/s={tps:,.1f} tok/\$={tok_per_usd:,.0f}')
"
  else
    echo "[bench:${label}] DRY_RUN planned_tokens=${total_tokens} hourly_usd=\$${hourly_usd}"
  fi
}

case "${CONFIG_NAME}" in
  4x_l40s)
    probe_config "4x_l40s" 4 1 8 "${RATE_4X_L40S}"
    ;;
  2x_rtx_pro_6000_we)
    probe_config "2x_rtx_pro_6000_we" 2 2 8 "${RATE_2X_PRO6000}"
    ;;
  all)
    probe_config "4x_l40s" 4 1 8 "${RATE_4X_L40S}"
    probe_config "2x_rtx_pro_6000_we" 2 2 8 "${RATE_2X_PRO6000}"
    ;;
  *)
    echo "Unsupported --config '${CONFIG_NAME}'; expected 4x_l40s, 2x_rtx_pro_6000_we, or all." >&2
    exit 2
    ;;
esac
