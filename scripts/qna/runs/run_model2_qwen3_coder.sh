#!/usr/bin/env bash
set -euo pipefail

# Flagship Model 2 launcher: Qwen/Qwen3-Coder-30B-A3B-Instruct -> ~3.3B dense Qwen3ForCausalLM
# - Conversion & KD: 2x RTX PRO 6000 WE (96 GB VRAM each, 72 GB RAM, 794 GB disk) via safe_open shard streaming + FSDP2
# - SFT / ExOPD / SDPO vs GRPO: 2x RTX 5090 (32 GB VRAM each)
# - Unmodified 151,936 vocab -> auto uint32 packed shards + --chat-format qwen3_coder_xml
# Supports --dry-run to print all commands without downloading or executing GPU jobs.

DRY_RUN=0
PHASE="all"
while [[ $# -gt 0 ]]; do
  case "$1" in
    --dry-run) DRY_RUN=1; shift ;;
    --phase) PHASE="$2"; shift 2 ;;
    -h|--help)
      echo "Usage: $0 [--dry-run] [--phase convert_kd|posttrain_eval|all]"
      echo "Env overrides: HF_DATA_REPO, HF_OUT_REPO, KD_TOKENS (default 2000000000; set 4000000000 for 4B), WORK_ROOT, PYTHON_BIN"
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

REPO_URL="${REPO_URL:-https://github.com/Dhiraj309/TrainLM.git}"
BRANCH="${BRANCH:-feat/trainlm-v2-upgrades}"
WORK_ROOT="${WORK_ROOT:-$PWD/model2_qwen3_coder}"
REPO_DIR="${REPO_DIR:-${WORK_ROOT}/TrainLM}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
TORCHRUN_BIN="${TORCHRUN_BIN:-torchrun}"

TEACHER_ID="${TEACHER_ID:-Qwen/Qwen3-Coder-30B-A3B-Instruct}"
HF_DATA_REPO="${HF_DATA_REPO:-Dhiraj45/trainlm-moe-recipe-v2}"
HF_OUT_REPO="${HF_OUT_REPO:-Dhiraj45/trainlm-qwen3-coder-3.3b-dense}"
KD_TOKENS="${KD_TOKENS:-2000000000}"

RECIPE_DIR="${WORK_ROOT}/data/canonical"
TOK_DIR="${WORK_ROOT}/data/tokenized_qwen3"
TEACHER_DIR="${WORK_ROOT}/models/qwen3_coder_30b_teacher"
STATS_PT="${WORK_ROOT}/artifacts/qwen3_coder_layer_stats.pt"
DENSE_INIT_DIR="${WORK_ROOT}/models/qwen3_coder_3p3b_dense_init"
KD_SMOKE_DIR="${WORK_ROOT}/runs/kd_0p3b_smoke"
KD_MAIN_DIR="${WORK_ROOT}/runs/kd_main"
SFT_DIR="${WORK_ROOT}/runs/stage3_sft"
EXOPD_DIR="${WORK_ROOT}/runs/stage4_exopd"
SDPO_DIR="${WORK_ROOT}/runs/stage4_sdpo"
GRPO_DIR="${WORK_ROOT}/runs/stage4_grpo"
EVAL_DIR="${WORK_ROOT}/eval"

echo "=== Model 2 (Qwen3-Coder-30B-A3B -> 3.3B Dense) [PHASE=${PHASE}, DRY_RUN=${DRY_RUN}] ==="

run_cmd mkdir -p "${WORK_ROOT}" "${EVAL_DIR}"
if [[ "${DRY_RUN}" -eq 1 || ! -d "${REPO_DIR}/.git" ]]; then
  run_cmd git clone --branch "${BRANCH}" --single-branch "${REPO_URL}" "${REPO_DIR}"
fi
run_cmd "${PYTHON_BIN}" -m pip install -e "${REPO_DIR}" --no-deps

if [[ "${PHASE}" == "convert_kd" || "${PHASE}" == "all" ]]; then
  # 1. Pull recipe & teacher safetensors shards (host-RAM safe: streamed via safe_open, never copied twice in RAM)
  run_cmd "${PYTHON_BIN}" -c "
from huggingface_hub import snapshot_download
snapshot_download(repo_id='${HF_DATA_REPO}', repo_type='dataset', local_dir='${RECIPE_DIR}')
snapshot_download(repo_id='${TEACHER_ID}', repo_type='model', local_dir='${TEACHER_DIR}')
"

  # 2. Tokenize & pack with unmodified Qwen3-Coder tokenizer (151,936 -> auto uint32 packed shards)
  run_cmd env PYTHONPATH="${REPO_DIR}/src" "${PYTHON_BIN}" "${REPO_DIR}/scripts/qna/tokenize_moe_recipe.py" \
    --recipe-dir "${RECIPE_DIR}" \
    --tokenizer "${TEACHER_DIR}" \
    --chat-format qwen3_coder_xml \
    --token-dtype auto \
    --max-length 2048 \
    --calib-seq-len 2048 \
    --output-dir "${TOK_DIR}"

  # 3. Collect per-layer MoE stats (bounded token micro-chunking for 72 GB host RAM safety)
  run_cmd env PYTHONPATH="${REPO_DIR}/src" "${PYTHON_BIN}" "${REPO_DIR}/scripts/qna/collect_moe_stats.py" \
    --model "${TEACHER_DIR}" \
    --tokenizer "${TEACHER_DIR}" \
    --calib-jsonl "${TOK_DIR}/calib_set.jsonl" \
    --max-samples 512 \
    --seq-len 2048 \
    --token-chunk-size 32 \
    --stats-device cpu \
    --dtype bfloat16 \
    --device auto \
    --output "${STATS_PT}"

  # 4. Stream-convert Qwen3-MoE -> pure dense Qwen3ForCausalLM via safe_open (K=8 experts, gld_reap)
  run_cmd env PYTHONPATH="${REPO_DIR}/src" "${PYTHON_BIN}" "${REPO_DIR}/scripts/qna/convert_moe_to_dense.py" \
    --model "${TEACHER_DIR}" \
    --output-dir "${DENSE_INIT_DIR}" \
    --scoring gld_reap \
    --top-k-keep 8 \
    --layer-stats-pt "${STATS_PT}" \
    --dtype bf16 \
    --tokenizer-dir "${TEACHER_DIR}"

  # 5. Pre-flight VRAM check on 2x RTX PRO 6000 WE (96 GB VRAM each, FSDP2 ZeRO-3 teacher sharded)
  run_cmd env PYTHONPATH="${REPO_DIR}/src" "${PYTHON_BIN}" -c "
import json
from trainlm.distributed.parallel_2d import estimate_training_vram_gb
est = estimate_training_vram_gb(
    num_layers=48, hidden_size=2048, intermediate_size=6144, vocab_size=151936,
    num_attention_heads=32, num_key_value_heads=4, batch_size=2, seq_len=2048,
    hardware_profile='2x_rtx_pro_6000_we', optimizer='hybrid_muon_adamw',
    fsdp_sharding=True, grad_checkpointing=True,
    teacher_params=30_500_000_000, teacher_sharded=True,
)
print(json.dumps(est.__dict__, indent=2))
"

  # 6. 0.3B Forward-KL smoke gate (2x RTX PRO 6000 WE FSDP2)
  run_cmd env PYTHONPATH="${REPO_DIR}/src" "${TORCHRUN_BIN}" --nproc_per_node=2 \
    "${REPO_DIR}/scripts/qna/train_stage.py" \
    --stage stage1 \
    --init-from-checkpoint "${DENSE_INIT_DIR}" \
    --teacher-model "${TEACHER_DIR}" \
    --teacher-top-k 16 \
    --kl-mode forward_kl \
    --kd-alpha 1.0 \
    --distributed-strategy fsdp2 \
    --fsdp-reshard-after-forward \
    --data-dir "${TOK_DIR}/kd_shards" \
    --tokenizer-dir "${DENSE_INIT_DIR}" \
    --output-dir "${KD_SMOKE_DIR}" \
    --max-seq-len 2048 \
    --batch-size 2 \
    --grad-accum 8 \
    --max-tokens 300000000 \
    --learning-rate 1.5e-4 \
    --optim adamw_torch \
    --bf16 \
    --activation-checkpointing full \
    --save-steps 500 \
    --save-total-limit 2 \
    --logging-steps 25

  # 7. Main 2B / 4B Forward-KL distillation (set KD_TOKENS=4000000000 for 4B)
  run_cmd env PYTHONPATH="${REPO_DIR}/src" "${TORCHRUN_BIN}" --nproc_per_node=2 \
    "${REPO_DIR}/scripts/qna/train_stage.py" \
    --stage stage1 \
    --init-from-checkpoint "${KD_SMOKE_DIR}/final_model" \
    --teacher-model "${TEACHER_DIR}" \
    --teacher-top-k 16 \
    --kl-mode forward_kl \
    --kd-alpha 1.0 \
    --distributed-strategy fsdp2 \
    --fsdp-reshard-after-forward \
    --data-dir "${TOK_DIR}/kd_shards" \
    --tokenizer-dir "${DENSE_INIT_DIR}" \
    --output-dir "${KD_MAIN_DIR}" \
    --max-seq-len 2048 \
    --batch-size 2 \
    --grad-accum 8 \
    --max-tokens "${KD_TOKENS}" \
    --learning-rate 1e-4 \
    --optim adamw_torch \
    --bf16 \
    --activation-checkpointing full \
    --save-steps 1000 \
    --save-total-limit 2 \
    --logging-steps 25
fi

if [[ "${PHASE}" == "posttrain_eval" || "${PHASE}" == "all" ]]; then
  # 8. Stage 3 SFT on 2x RTX 5090 (keep Liger off by default; unmodified qwen3_coder_xml)
  run_cmd env PYTHONPATH="${REPO_DIR}/src" "${PYTHON_BIN}" "${REPO_DIR}/scripts/qna/posttrain_stage.py" \
    --mode sft \
    --sft-loss-type ce \
    --init-from-checkpoint "${KD_MAIN_DIR}/final_model" \
    --tokenizer-dir "${DENSE_INIT_DIR}" \
    --preference-jsonl "${TOK_DIR}/sft_mix.jsonl" \
    --chat-format qwen3_coder_xml \
    --output-dir "${SFT_DIR}" \
    --max-length 2048 \
    --batch-size 1 \
    --gradient-accumulation-steps 16 \
    --max-steps 800 \
    --learning-rate 1.5e-5 \
    --bf16 \
    --gradient-checkpointing

  # 9. Stage 4a ExOPD (lambda=1.25; teacher offloaded or resident depending on node VRAM)
  run_cmd env PYTHONPATH="${REPO_DIR}/src" "${PYTHON_BIN}" "${REPO_DIR}/scripts/qna/posttrain_stage.py" \
    --mode opd \
    --opd-mode reverse_kl \
    --kl-mode reverse_kl \
    --exopd-lambda 1.25 \
    --init-from-checkpoint "${SFT_DIR}/final_model" \
    --teacher-checkpoint "${TEACHER_DIR}" \
    --teacher-offload-cpu \
    --ref-checkpoint "${KD_MAIN_DIR}/final_model" \
    --tokenizer-dir "${DENSE_INIT_DIR}" \
    --grpo-prompts-jsonl "${TOK_DIR}/rl_prompts.jsonl" \
    --chat-format qwen3_coder_xml \
    --output-dir "${EXOPD_DIR}" \
    --max-new-tokens 192 \
    --max-steps 250 \
    --learning-rate 8e-7 \
    --bf16 \
    --gradient-checkpointing

  # 10a. Stage 4b Standalone SDPO (EMA self-teacher)
  run_cmd env PYTHONPATH="${REPO_DIR}/src" "${PYTHON_BIN}" "${REPO_DIR}/scripts/qna/posttrain_stage.py" \
    --mode sdpo \
    --teacher-model-kind ema \
    --teacher-update-rate 0.05 \
    --sdpo-top-k 64 \
    --empty-success-fallback traceback_teacher \
    --init-from-checkpoint "${EXOPD_DIR}/final_model" \
    --tokenizer-dir "${DENSE_INIT_DIR}" \
    --grpo-prompts-jsonl "${TOK_DIR}/rl_prompts.jsonl" \
    --chat-format qwen3_coder_xml \
    --output-dir "${SDPO_DIR}" \
    --group-size 4 \
    --max-new-tokens 192 \
    --max-steps 250 \
    --learning-rate 8e-7 \
    --bf16 \
    --gradient-checkpointing

  # 10b. Stage 4c Standalone GRPO/DAPO comparison
  run_cmd env PYTHONPATH="${REPO_DIR}/src" "${PYTHON_BIN}" "${REPO_DIR}/scripts/qna/posttrain_stage.py" \
    --mode grpo \
    --grpo-loss-type dapo \
    --init-from-checkpoint "${EXOPD_DIR}/final_model" \
    --tokenizer-dir "${DENSE_INIT_DIR}" \
    --grpo-prompts-jsonl "${TOK_DIR}/rl_prompts.jsonl" \
    --chat-format qwen3_coder_xml \
    --output-dir "${GRPO_DIR}" \
    --group-size 4 \
    --max-new-tokens 192 \
    --max-steps 250 \
    --learning-rate 8e-7 \
    --bf16 \
    --gradient-checkpointing

  # 11. Gate 1 eval_baseline.py + Agentic Diagnostics + Serving Targets
  run_cmd env PYTHONPATH="${REPO_DIR}/src" "${PYTHON_BIN}" "${REPO_DIR}/scripts/qna/eval_baseline.py" \
    --checkpoints "${DENSE_INIT_DIR}" "${KD_MAIN_DIR}/final_model" "${SFT_DIR}/final_model" "${EXOPD_DIR}/final_model" "${SDPO_DIR}/final_model" "${GRPO_DIR}/final_model" \
    --tokenizer-dir "${DENSE_INIT_DIR}" \
    --eval-jsonl "${TOK_DIR}/calib_set.jsonl" \
    --dtype bfloat16 \
    --output-json "${EVAL_DIR}/baseline_eval.json" \
    --output-md "${EVAL_DIR}/baseline_eval.md"

  run_cmd env PYTHONPATH="${REPO_DIR}/src" "${PYTHON_BIN}" "${REPO_DIR}/scripts/qna/eval_agentic_diagnostics.py" \
    --checkpoint "${SDPO_DIR}/final_model" \
    --tokenizer-dir "${DENSE_INIT_DIR}" \
    --prompts-jsonl "${TOK_DIR}/rl_prompts.jsonl" \
    --chat-format qwen3_coder_xml \
    --dtype bfloat16 \
    --output-json "${EVAL_DIR}/agentic_sdpo.json" \
    --output-md "${EVAL_DIR}/agentic_sdpo.md"

  run_cmd env PYTHONPATH="${REPO_DIR}/src" "${PYTHON_BIN}" "${REPO_DIR}/scripts/qna/verify_serving_targets.py" \
    --checkpoint "${SDPO_DIR}/final_model" \
    --targets all \
    --output-json "${EVAL_DIR}/serving_targets.json"

  # 12. Backup flagship model & reports to private HF Hub
  run_cmd "${PYTHON_BIN}" -c "
from huggingface_hub import HfApi
api = HfApi()
api.create_repo(repo_id='${HF_OUT_REPO}', repo_type='model', private=True, exist_ok=True)
api.upload_folder(folder_path='${SDPO_DIR}/final_model', repo_id='${HF_OUT_REPO}', repo_type='model', commit_message='Backup Model 2 Qwen3-Coder 3.3B dense SDPO checkpoint')
api.upload_folder(folder_path='${EVAL_DIR}', path_in_repo='eval_reports', repo_id='${HF_OUT_REPO}', repo_type='model', commit_message='Backup Model 2 eval reports')
"
fi

echo "=================================================================="
echo "Model 2 complete! REMEMBER TO TERMINATE YOUR CLOUDRIFT GPU NODES"
echo "IMMEDIATELY AFTER VERIFYING HF BACKUP."
echo "=================================================================="
