#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [[ -f ".venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source ".venv/bin/activate"
fi
export DASHSCOPE_API_KEY='sk-cd7630e8582c4233801189b5941e1642'

export LMUData="${LMUData:-/storage/dataset/VLM/LMUData}"
export HF_HOME="${HF_HOME:-/storage/dataset/VLM/huggingface}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-/storage/dataset/VLM/huggingface/hub}"

if [[ -z "${DASHSCOPE_API_KEY:-}" ]]; then
  echo "ERROR: please export DASHSCOPE_API_KEY for LLM judge on MCQ benchmarks." >&2
  exit 1
fi

WORK_DIR="${WORK_DIR:-/storage/dataset/VLM/val_results}"
DATASETS="${DATASETS:-CV-Bench-2D CV-Bench-3D DA-2K EmbSpatialBench RoboSpatialHome RefSpatial ERQA Where2Place RefSpatial-Expand-Bench ShareRobot-Affordance}"

if [[ "$#" -gt 0 ]]; then
  MODELS=("$@")
else
  MODELS=(RynnBrain-2B RynnBrain-8B)
fi

for MODEL_NAME in "${MODELS[@]}"; do
  echo
  echo "============================================================"
  echo "Running local evaluation with ${MODEL_NAME}"
  echo "============================================================"

  python run.py \
    --model "$MODEL_NAME" \
    --data $DATASETS \
    --work-dir "$WORK_DIR" \
    --judge qwen-plus \
    --judge-key "$DASHSCOPE_API_KEY" \
    --judge-base-url https://dashscope.aliyuncs.com/compatible-mode/v1 \
    --judge-api-nproc 1 \
    --reuse \
    --verbose
done

# bash run_rynnbrain.sh                    # 依次跑 2B 和 8B
# bash run_rynnbrain.sh RynnBrain-2B  