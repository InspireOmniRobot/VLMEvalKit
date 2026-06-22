#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

mkdir -p /storage/dataset/VLM/{LMUData,val_results,huggingface/hub}
export DASHSCOPE_API_KEY='sk-cd7630e8582c4233801189b5941e1642'

export LMUData="${LMUData:-/storage/dataset/VLM/LMUData}"
export HF_HOME="${HF_HOME:-/storage/dataset/VLM/huggingface}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-/storage/dataset/VLM/huggingface/hub}"

if [[ -z "${DASHSCOPE_API_KEY:-}" ]]; then
  echo "ERROR: please export DASHSCOPE_API_KEY before running this script." >&2
  exit 1
fi

# Rebuild TSV indexes and verify all referenced media files exist.
python "$LMUData/data2LMUData/convert_downloaded_datasets.py" \
  --datasets where2place refspatial_expand sharerobot_affordance \
  --strict

MODEL="${MODEL:-qwen3-vl-235b-a22b-instruct}"
BASE_URL="${BASE_URL:-https://dashscope.aliyuncs.com/compatible-mode/v1}"
WORK_DIR="${WORK_DIR:-/storage/dataset/VLM/val_results}"
API_NPROC="${API_NPROC:-1}"

if [[ "$MODEL" == *thinking* ]]; then
  MAX_TOKENS="${MAX_TOKENS:-32768}"
  TEMPERATURE="${TEMPERATURE:-1}"
else
  MAX_TOKENS="${MAX_TOKENS:-16384}"
  TEMPERATURE="${TEMPERATURE:-0.7}"
fi

python run.py \
  --api-mode \
  --data Where2Place RefSpatial-Expand-Bench ShareRobot-Affordance \
  --model "$MODEL" \
  --base-url "$BASE_URL" \
  --key "$DASHSCOPE_API_KEY" \
  --custom-prompt qwen3 \
  --api-nproc "$API_NPROC" \
  --max-tokens "$MAX_TOKENS" \
  --temperature "$TEMPERATURE" \
  --work-dir "$WORK_DIR" \
  --judge exact_matching \
  --reuse \
  --verbose
