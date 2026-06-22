#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if [[ -f ".venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source ".venv/bin/activate"
fi
export DASHSCOPE_API_KEY='sk-cd7630e8582c4233801189b5941e1642'

if [[ -z "${DASHSCOPE_API_KEY:-}" ]]; then
  echo "ERROR: please export DASHSCOPE_API_KEY before running this script." >&2
  echo "Example: export DASHSCOPE_API_KEY='your_key_here'" >&2
  exit 1
fi

export API_NPROC="${API_NPROC:-1}"
export MAX_TOKENS="${MAX_TOKENS:-32768}"
export TEMPERATURE="${TEMPERATURE:-1}"

for MODEL_NAME in qwen3-vl-8b-thinking qwen3-vl-30b-a3b-thinking; do
  echo
  echo "============================================================"
  echo "Running prepared custom datasets with ${MODEL_NAME}"
  echo "============================================================"
  MODEL="$MODEL_NAME" bash run_prepared_custom_datasets.sh
done
