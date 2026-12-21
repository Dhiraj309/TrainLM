#!/usr/bin/env bash
set -euo pipefail

# Turnkey Model 1 launcher: allenai/OLMoE-1B-7B-0125-Instruct -> ~1.28B OlmoeForCausalLM (num_experts=1)
# Target hardware: 1x NVIDIA L40S (48 GB VRAM, 297 GB disk).
# Supports --dry-run to print all commands without downloading or running GPU jobs.

DRY_RUN=0
for arg in "$@"; do
  case "${arg}" in
    --dry-run) DRY_RUN=1 ;;
    -h|--help)
      echo "Usage: $0 [--dry-run]"
      echo "Env overrides: HF_TOKEN, HF_DATA_REPO, HF_OUT_REPO, WORK_ROOT, EXTEND_TO_1B=0|1, PYTHON_BIN"
      exit 0
      ;;
    *)
      echo "Unknown argument: ${arg}" >&2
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

REPO_URL="${REPO_URL:-https://github.com/Dhiraj309/TrainLM.git}"
BRANCH="${BRANCH:-feat/trainlm-v2-upgrades}"
WORK_ROOT="${WORK_ROOT:-$PWD/model1_olmoe_l40s}"
REPO_DIR="${REPO_DIR:-${WORK_ROOT}/TrainLM}"
PYTHON_BIN="${PYTHON_BIN:-python3}"

TEACHER_ID="${TEACHER_ID:-allenai/OLMoE-1B-7B-0125-Instruct}"
HF_DATA_REPO="${HF_DATA_REPO:-Dhiraj45/trainlm-moe-recipe-v2}"
HF_OUT_REPO="${HF_OUT_REPO:-Dhiraj45/trainlm-olmoe-1.3b-dense}"
EXTEND_TO_1B="${EXTEND_TO_1B:-0}"

RECIPE_DIR="${WORK_ROOT}/data/canonical"
TOK_DIR="${WORK_ROOT}/data/tokenized_olmoe"
MODEL_CACHE_DIR="${WORK_ROOT}/models/olmoe_teacher"
STATS_PT="${WORK_ROOT}/artifacts/olmoe_layer_stats.pt"
DENSE_INIT_DIR="${WORK_ROOT}/models/olmoe_dense_init"
KD_PROBE_DIR="${WORK_ROOT}/runs/kd_probe_5m"
KD_03B_DIR="${WORK_ROOT}/runs/kd_0p3b"
KD_1B_DIR="${WORK_ROOT}/runs/kd_1p0b"
SFT_DIR="${WORK_ROOT}/runs/stage3_sft"
EXOPD_DIR="${WORK_ROOT}/runs/stage4_exopd"
SDPO_DIR="${WORK_ROOT}/runs/stage4_sdpo"
GRPO_DIR="${WORK_ROOT}/runs/stage4_grpo"
EVAL_DIR="${WORK_ROOT}/eval"

echo "=== Model 1 (OLMoE -> 1.28B Dense) on 1x L40S [DRY_RUN=${DRY_RUN}] ==="

# 1. Clone branch and install pure-Python package without overwriting container PyTorch
run_cmd mkdir -p "${WORK_ROOT}" "${EVAL_DIR}"
if [[ "${DRY_RUN}" -eq 1 || ! -d "${REPO_DIR}/.git" ]]; then
  run_cmd git clone --branch "${BRANCH}" --single-branch "${REPO_URL}" "${REPO_DIR}"
fi
run_cmd "${PYTHON_BIN}" -m pip install -e "${REPO_DIR}" --no-deps

# 2. Pull canonical 4-split recipe from private HF dataset repo & download teacher safetensors locally
run_cmd "${PYTHON_BIN}" -c "
from huggingface_hub import snapshot_download
snapshot_download(repo_id='${HF_DATA_REPO}', repo_type='dataset', local_dir='${RECIPE_DIR}')
snapshot_download(repo_id='${TEACHER_ID}', repo_type='model', local_dir='${MODEL_CACHE_DIR}')
"

# 3. Tokenize & pack with unmodified OLMoE native tokenizer (50,304 -> auto uint16)
run_cmd env PYTHONPATH="${REPO_DIR}/src" "${PYTHON_BIN}" "${REPO_DIR}/scripts/qna/tokenize_moe_recipe.py" \
  --recipe-dir "${RECIPE_DIR}" \
  --tokenizer "${MODEL_CACHE_DIR}" \
  --chat-format olmoe_native \
  --token-dtype auto \
  --max-length 2048 \
  --calib-seq-len 2048 \
  --output-dir "${TOK_DIR}"

# 4. Collect per-layer MoE REAP + float64 Gram stats (512 samples x 2048 seq_len)
run_cmd env PYTHONPATH="${REPO_DIR}/src" "${PYTHON_BIN}" "${REPO_DIR}/scripts/qna/collect_moe_stats.py" \
  --model "${MODEL_CACHE_DIR}" \
  --tokenizer "${MODEL_CACHE_DIR}" \
  --calib-jsonl "${TOK_DIR}/calib_set.jsonl" \
  --max-samples 512 \
  --seq-len 2048 \
  --token-chunk-size 64 \
  --stats-device cpu \
  --dtype bfloat16 \
  --device auto \
  --output "${STATS_PT}"

# 5. DO-ACP (gld_reap) MoE -> Dense conversion (K=8 experts merged, output_router_logits=false persisted)
run_cmd env PYTHONPATH="${REPO_DIR}/src" "${PYTHON_BIN}" "${REPO_DIR}/scripts/qna/convert_moe_to_dense.py" \
  --model "${MODEL_CACHE_DIR}" \
  --output-dir "${DENSE_INIT_DIR}" \
  --scoring gld_reap \
  --top-k-keep 8 \
  --layer-stats-pt "${STATS_PT}" \
  --dtype bf16 \
  --tokenizer-dir "${MODEL_CACHE_DIR}"

# 6. Pre-flight VRAM check using estimate_training_vram_gb (1x L40S = 48 GB)
run_cmd env PYTHONPATH="${REPO_DIR}/src" "${PYTHON_BIN}" -c "
import json
from trainlm.distributed.parallel_2d import estimate_training_vram_gb
est = estimate_training_vram_gb(
    num_layers=16, hidden_size=2048, intermediate_size=8192, vocab_size=50304,
    num_attention_heads=16, num_key_value_heads=16, batch_size=4, seq_len=2048,
    hardware_profile='1x_l40s', optimizer='hybrid_muon_adamw',
    fsdp_sharding=False, grad_checkpointing=True, teacher_params=6_900_000_000,
)
print(json.dumps(est.__dict__, indent=2))
"

# 7. 5-minute throughput & stability probe (50 steps, teacher top-k expanded 8 -> 16)
run_cmd env PYTHONPATH="${REPO_DIR}/src" "${PYTHON_BIN}" "${REPO_DIR}/scripts/qna/train_stage.py" \
  --stage stage1 \
  --init-from-checkpoint "${DENSE_INIT_DIR}" \
  --teacher-model "${MODEL_CACHE_DIR}" \
  --teacher-top-k 16 \
  --kl-mode forward_kl \
  --kd-alpha 1.0 \
  --data-dir "${TOK_DIR}/kd_shards" \
  --tokenizer-dir "${DENSE_INIT_DIR}" \
  --output-dir "${KD_PROBE_DIR}" \
  --max-seq-len 2048 \
  --batch-size 4 \
  --grad-accum 4 \
  --max-steps 50 \
  --learning-rate 3e-4 \
  --optim adamw_torch \
  --bf16 \
  --gradient-checkpointing \
  --save-steps 50 \
  --save-total-limit 1 \
  --logging-steps 10

# 8. 0.3B Forward-KL gate (teacher-top-k=16, save-total-limit=2)
run_cmd env PYTHONPATH="${REPO_DIR}/src" "${PYTHON_BIN}" "${REPO_DIR}/scripts/qna/train_stage.py" \
  --stage stage1 \
  --init-from-checkpoint "${DENSE_INIT_DIR}" \
  --teacher-model "${MODEL_CACHE_DIR}" \
  --teacher-top-k 16 \
  --kl-mode forward_kl \
  --kd-alpha 1.0 \
  --data-dir "${TOK_DIR}/kd_shards" \
  --tokenizer-dir "${DENSE_INIT_DIR}" \
  --output-dir "${KD_03B_DIR}" \
  --max-seq-len 2048 \
  --batch-size 4 \
  --grad-accum 8 \
  --max-tokens 300000000 \
  --learning-rate 2e-4 \
  --optim adamw_torch \
  --bf16 \
  --gradient-checkpointing \
  --save-steps 500 \
  --save-total-limit 2 \
  --logging-steps 25

KD_FINAL_DIR="${KD_03B_DIR}/final_model"

# Optional extend to 1.0B Forward-KL if 0.3B gate passes
if [[ "${EXTEND_TO_1B}" -eq 1 ]]; then
  run_cmd env PYTHONPATH="${REPO_DIR}/src" "${PYTHON_BIN}" "${REPO_DIR}/scripts/qna/train_stage.py" \
    --stage stage1 \
    --init-from-checkpoint "${KD_03B_DIR}/final_model" \
    --teacher-model "${MODEL_CACHE_DIR}" \
    --teacher-top-k 16 \
    --kl-mode forward_kl \
    --kd-alpha 1.0 \
    --data-dir "${TOK_DIR}/kd_shards" \
    --tokenizer-dir "${DENSE_INIT_DIR}" \
    --output-dir "${KD_1B_DIR}" \
    --max-seq-len 2048 \
    --batch-size 4 \
    --grad-accum 8 \
    --max-tokens 700000000 \
    --learning-rate 1.5e-4 \
    --optim adamw_torch \
    --bf16 \
    --gradient-checkpointing \
    --save-steps 500 \
    --save-total-limit 2 \
    --logging-steps 25
  KD_FINAL_DIR="${KD_1B_DIR}/final_model"
fi

# 9. Stage 3 full masked SFT (--chat-format olmoe_native)
run_cmd env PYTHONPATH="${REPO_DIR}/src" "${PYTHON_BIN}" "${REPO_DIR}/scripts/qna/posttrain_stage.py" \
  --mode sft \
  --sft-loss-type ce \
  --init-from-checkpoint "${KD_FINAL_DIR}" \
  --tokenizer-dir "${DENSE_INIT_DIR}" \
  --preference-jsonl "${TOK_DIR}/sft_mix.jsonl" \
  --chat-format olmoe_native \
  --output-dir "${SFT_DIR}" \
  --max-length 2048 \
  --batch-size 2 \
  --gradient-accumulation-steps 8 \
  --max-steps 500 \
  --learning-rate 2e-5 \
  --bf16 \
  --gradient-checkpointing

# 10. Stage 4a ExOPD (lambda=1.25; ref_checkpoint=KD pre-SFT base, teacher=OLMoE Instruct)
run_cmd env PYTHONPATH="${REPO_DIR}/src" "${PYTHON_BIN}" "${REPO_DIR}/scripts/qna/posttrain_stage.py" \
  --mode opd \
  --opd-mode reverse_kl \
  --kl-mode reverse_kl \
  --exopd-lambda 1.25 \
  --init-from-checkpoint "${SFT_DIR}/final_model" \
  --teacher-checkpoint "${MODEL_CACHE_DIR}" \
  --ref-checkpoint "${KD_FINAL_DIR}" \
  --tokenizer-dir "${DENSE_INIT_DIR}" \
  --grpo-prompts-jsonl "${TOK_DIR}/rl_prompts.jsonl" \
  --chat-format olmoe_native \
  --output-dir "${EXOPD_DIR}" \
  --max-new-tokens 160 \
  --max-steps 200 \
  --learning-rate 1e-6 \
  --bf16 \
  --gradient-checkpointing

# 11a. Stage 4b Standalone SDPO (EMA self-teacher with traceback feedback)
run_cmd env PYTHONPATH="${REPO_DIR}/src" "${PYTHON_BIN}" "${REPO_DIR}/scripts/qna/posttrain_stage.py" \
  --mode sdpo \
  --teacher-model-kind ema \
  --teacher-update-rate 0.05 \
  --sdpo-top-k 64 \
  --empty-success-fallback traceback_teacher \
  --init-from-checkpoint "${EXOPD_DIR}/final_model" \
  --tokenizer-dir "${DENSE_INIT_DIR}" \
  --grpo-prompts-jsonl "${TOK_DIR}/rl_prompts.jsonl" \
  --chat-format olmoe_native \
  --output-dir "${SDPO_DIR}" \
  --group-size 4 \
  --max-new-tokens 160 \
  --max-steps 200 \
  --learning-rate 1e-6 \
  --bf16 \
  --gradient-checkpointing

# 11b. Stage 4c Standalone GRPO/DAPO comparison (from same ExOPD base)
run_cmd env PYTHONPATH="${REPO_DIR}/src" "${PYTHON_BIN}" "${REPO_DIR}/scripts/qna/posttrain_stage.py" \
  --mode grpo \
  --grpo-loss-type dapo \
  --init-from-checkpoint "${EXOPD_DIR}/final_model" \
  --tokenizer-dir "${DENSE_INIT_DIR}" \
  --grpo-prompts-jsonl "${TOK_DIR}/rl_prompts.jsonl" \
  --chat-format olmoe_native \
  --output-dir "${GRPO_DIR}" \
  --group-size 4 \
  --max-new-tokens 160 \
  --max-steps 200 \
  --learning-rate 1e-6 \
  --bf16 \
  --gradient-checkpointing

# 12. Gate 1 eval_baseline.py (converted OLMoE config.json persists output_router_logits=false)
run_cmd env PYTHONPATH="${REPO_DIR}/src" "${PYTHON_BIN}" "${REPO_DIR}/scripts/qna/eval_baseline.py" \
  --checkpoints "${DENSE_INIT_DIR}" "${KD_FINAL_DIR}" "${SFT_DIR}/final_model" "${EXOPD_DIR}/final_model" "${SDPO_DIR}/final_model" "${GRPO_DIR}/final_model" \
  --tokenizer-dir "${DENSE_INIT_DIR}" \
  --eval-jsonl "${TOK_DIR}/calib_set.jsonl" \
  --dtype bfloat16 \
  --output-json "${EVAL_DIR}/baseline_eval.json" \
  --output-md "${EVAL_DIR}/baseline_eval.md"

# 13. Standalone Agentic Diagnostics (When2Call restraint, schema validity, SDPO vs GRPO verbosity)
run_cmd env PYTHONPATH="${REPO_DIR}/src" "${PYTHON_BIN}" "${REPO_DIR}/scripts/qna/eval_agentic_diagnostics.py" \
  --checkpoint "${SDPO_DIR}/final_model" \
  --tokenizer-dir "${DENSE_INIT_DIR}" \
  --prompts-jsonl "${TOK_DIR}/rl_prompts.jsonl" \
  --chat-format olmoe_native \
  --dtype bfloat16 \
  --output-json "${EVAL_DIR}/agentic_sdpo.json" \
  --output-md "${EVAL_DIR}/agentic_sdpo.md"

run_cmd env PYTHONPATH="${REPO_DIR}/src" "${PYTHON_BIN}" "${REPO_DIR}/scripts/qna/eval_agentic_diagnostics.py" \
  --checkpoint "${GRPO_DIR}/final_model" \
  --tokenizer-dir "${DENSE_INIT_DIR}" \
  --prompts-jsonl "${TOK_DIR}/rl_prompts.jsonl" \
  --chat-format olmoe_native \
  --dtype bfloat16 \
  --output-json "${EVAL_DIR}/agentic_grpo.json" \
  --output-md "${EVAL_DIR}/agentic_grpo.md"

# 14. Verify all serving targets (H200/5090/T4/TPU-v5e-1)
run_cmd env PYTHONPATH="${REPO_DIR}/src" "${PYTHON_BIN}" "${REPO_DIR}/scripts/qna/verify_serving_targets.py" \
  --checkpoint "${SDPO_DIR}/final_model" \
  --targets all \
  --output-json "${EVAL_DIR}/serving_targets.json"

# 15. Backup winning checkpoint & eval reports to private HF Hub
run_cmd "${PYTHON_BIN}" -c "
from huggingface_hub import HfApi
api = HfApi()
api.create_repo(repo_id='${HF_OUT_REPO}', repo_type='model', private=True, exist_ok=True)
api.upload_folder(folder_path='${SDPO_DIR}/final_model', repo_id='${HF_OUT_REPO}', repo_type='model', commit_message='Backup Model 1 OLMoE dense SDPO checkpoint')
api.upload_folder(folder_path='${EVAL_DIR}', path_in_repo='eval_reports', repo_id='${HF_OUT_REPO}', repo_type='model', commit_message='Backup Model 1 eval reports')
"

echo "=================================================================="
echo "Model 1 complete! REMEMBER TO SHUT DOWN / TERMINATE YOUR CLOUDRIFT"
echo "1x L40S INSTANCE IMMEDIATELY AFTER VERIFYING HF BACKUP."
echo "=================================================================="
