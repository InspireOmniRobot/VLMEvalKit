#!/usr/bin/env bash
# Re-score existing robot VLM predictions without running inference again.
#
# This is intended after evaluator/parser fixes. It uses --reuse to copy the
# latest complete prediction file, but --reuse-aux=infer so old eval caches and
# old *_acc.csv files are not reused.

set -euo pipefail

cd "$(dirname "$0")"

if [[ -f ".venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source ".venv/bin/activate"
fi

export LMUData="${LMUData:-/storage/dataset/VLM/LMUData}"
export HF_HOME="${HF_HOME:-/storage/dataset/VLM/huggingface}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-/storage/dataset/VLM/huggingface/hub}"

WORK_DIR="${WORK_DIR:-/storage/dataset/VLM/val_results}"
JUDGE="${JUDGE:-exact_matching}"

if [[ "$#" -gt 0 ]]; then
  MODELS=("$@")
else
  MODELS=(RynnBrain-2B RynnBrain-8B RoboBrain2-3B RoboBrain2-7B)
fi

DATASETS=(
  ERQA
  RefSpatial
  RoboSpatialHome
  ShareRobot-Affordance
  Where2Place
  RefSpatial-Expand-Bench
)

failed=0
for model in "${MODELS[@]}"; do
  for dataset in "${DATASETS[@]}"; do
    echo
    echo "============================================================"
    echo "Eval-only: model=${model} dataset=${dataset}"
    echo "============================================================"
    set +e
    python run.py \
      --mode eval \
      --model "${model}" \
      --data "${dataset}" \
      --work-dir "${WORK_DIR}" \
      --judge "${JUDGE}" \
      --reuse \
      --reuse-aux infer \
      --verbose
    rc=$?
    set -e
    if [[ "${rc}" -ne 0 ]]; then
      echo "WARN: eval-only failed for ${model} x ${dataset} (rc=${rc})" >&2
      failed=$((failed + 1))
    fi
  done
done

echo
echo "============================================================"
echo "Eval-only pass finished. failed=${failed}"
echo "Summarize:"
echo "  python ${WORK_DIR}/summarize_results.py ${MODELS[*]}"
echo "============================================================"

exit "${failed}"
