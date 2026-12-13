#!/usr/bin/env bash
set -euo pipefail

ROCM_IMAGE="${ROCM_IMAGE:-rocm/pytorch:latest}"
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"

if [[ "$#" -gt 0 ]]; then
  CMD=("$@")
else
  CMD=("bash")
fi

exec docker run --rm -it \
  --device=/dev/kfd \
  --device=/dev/dri \
  --group-add video \
  --ipc=host \
  --shm-size 16G \
  -v "${REPO_ROOT}:/workspace/TrainLM" \
  -w /workspace/TrainLM \
  "${ROCM_IMAGE}" \
  "${CMD[@]}"
