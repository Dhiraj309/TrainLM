#!/usr/bin/env bash
# End-to-End SLM Coding POC Runbook (Gates 1-4)
set -euo pipefail

DATA_DIR="${DATA_DIR:-./data/poc_300m_1b}"
TOKENIZER_DIR="${TOKENIZER_DIR:-./artifacts/tokenizer_32k}"

echo "=== Gate 1: Controlled Baseline (7B vs 14B) & Data Generation ==="
cat <<'EOF'
python3 scripts/qna/eval_baseline.py \
  --checkpoints Dhiraj45/trainlm-stage1-165m-7b Dhiraj45/trainlm-stage1-165m-14b \
  --output-json runs/gate1_baseline.json \
  --output-md runs/gate1_baseline.md

python3 scripts/qna/benchmark_teacher.py \
  --output-json runs/teacher_benchmark.json

python3 scripts/qna/generate_distill_data.py \
  --output-jsonl runs/poc_raw.jsonl \
  --api-base http://localhost:8000/v1 \
  --teacher-model Qwen/Qwen3-32B

python3 scripts/qna/dataclean_pipeline.py \
  --input-jsonl runs/poc_raw.jsonl \
  --output-jsonl runs/poc_cleaned.jsonl

python3 scripts/qna/prepare_data.py \
  --stage stage1 \
  --stage1-custom-dataset runs/poc_cleaned.jsonl \
  --tokenizer-dir "$TOKENIZER_DIR" \
  --output-dir "$DATA_DIR" \
  --emit-cu-seqlens
EOF

echo "=== Gate 2: Model 1 POC Training (165M Warm-Start / 385M Scratch + SFT) ==="
cat <<'EOF'
# 2a) 165M warm-start from 14B (WSD linear cooldown to 0 over final 15% of tokens)
TORCHINDUCTOR_COMPILE_THREADS=1 torchrun --nproc_per_node=4 scripts/qna/train_stage.py \
  --config configs/qna/poc_165m_warmstart.yaml \
  --init-from-checkpoint Dhiraj45/trainlm-stage1-165m-14b \
  --data-dir "$DATA_DIR" \
  --tokenizer-dir "$TOKENIZER_DIR" \
  --output-dir runs/poc_165m_warmstart

# 2b) 385M from-scratch alternative
TORCHINDUCTOR_COMPILE_THREADS=1 torchrun --nproc_per_node=4 scripts/qna/train_stage.py \
  --config configs/qna/poc_385m_scratch.yaml \
  --data-dir "$DATA_DIR" \
  --tokenizer-dir "$TOKENIZER_DIR" \
  --output-dir runs/poc_385m_scratch

# 2c) Stage 3/4 Tool-Use SFT / Preference
python3 scripts/qna/posttrain_stage.py \
  --mode simpo \
  --init-from-checkpoint runs/poc_165m_warmstart/final_model \
  --tokenizer-dir "$TOKENIZER_DIR" \
  --output-dir runs/poc_165m_sft
EOF

echo "=== Gate 3: POC Evaluation Gate & Cross-Doc Isolation ==="
cat <<'EOF'
pytest tests/qna/test_doc_isolation.py -v
python3 scripts/qna/eval_baseline.py \
  --checkpoints runs/poc_165m_sft/final_model Dhiraj45/trainlm-stage1-165m-14b \
  --output-json runs/gate3_poc_eval.json \
  --output-md runs/gate3_poc_eval.md
EOF

echo "=== Gate 4: Throughput-Calibrated Scaling & Serving Validation ==="
cat <<'EOF'
# Compute budget sizing from Gate 2 measured tok/s:
#   wall_hours = target_tokens / (measured_tok_per_s * 3600)
#   e.g. 1B @ 100B tokens or 4B (configs/qna/coder_4b_dense.yaml) @ 100B tokens

python3 scripts/qna/verify_serving_targets.py \
  --checkpoint runs/poc_165m_sft/final_model \
  --targets all \
  --output-json runs/gate4_serving_report.json

# Serving validation matrix:
# 1) 1x H200 (BF16):
python3 scripts/qna/infer.py --checkpoints runs/poc_165m_sft/final_model --suite 6domain --device cuda
# 2) RTX 5090 (BF16 / FP8):
python3 scripts/qna/infer.py --checkpoints runs/poc_165m_sft/final_model --suite 6domain --device cuda
# 3) T4 (FP16, 1-card vs 2-card; pass --dtype float16 to eval_baseline.py):
CUDA_VISIBLE_DEVICES=0 python3 scripts/qna/eval_baseline.py --checkpoints runs/poc_165m_sft/final_model --device cuda --dtype float16
CUDA_VISIBLE_DEVICES=0,1 python3 scripts/qna/infer.py --checkpoints runs/poc_165m_sft/final_model --suite 6domain --device cuda
# 4) TPU v5e-1 (BF16 static shapes):
python3 scripts/qna/eval_qna.py --checkpoint runs/poc_165m_sft/final_model --max-new-tokens 128
EOF
