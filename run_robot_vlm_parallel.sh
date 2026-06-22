#!/usr/bin/env bash
# 8x A800 (80GB) schedule for RynnBrain + RoboBrain2.
#
# Default (dense): pack multiple small-model jobs on each GPU.
#   Phase 1: RynnBrain-2B + RoboBrain2-3B, 3 jobs/GPU -> 24 concurrent tasks on 8 GPUs
#   Phase 2: RynnBrain-8B + RoboBrain2-7B, 1 job/GPU  ->  8 concurrent tasks on 8 GPUs
#
# Usage:
#   bash run_robot_vlm_parallel.sh              # dense (recommended)
#   bash run_robot_vlm_parallel.sh all          # all 4 models in one queue (conservative auto)
#   bash run_robot_vlm_parallel.sh sequential   # legacy: 1 job/GPU, models one after another

set -euo pipefail
export DASHSCOPE_API_KEY='sk-cd7630e8582c4233801189b5941e1642'
export LMUData=/storage/dataset/VLM/LMUData
export HF_HOME=/storage/dataset/VLM/huggingface
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
WORKER="${SCRIPT_DIR}/run_rynnbrain_parallel.sh"
MODE="${1:-dense}"

if [[ ! -x "${WORKER}" ]]; then
  echo "ERROR: worker script not found: ${WORKER}" >&2
  exit 1
fi

ALL_MODELS=(
  RynnBrain-2B
  RynnBrain-8B
  RoboBrain2-3B
  RoboBrain2-7B
)

SMALL_MODELS=(RynnBrain-2B RoboBrain2-3B)
LARGE_MODELS=(RynnBrain-8B RoboBrain2-7B)

run_worker() {
  local jobs_per_gpu="$1"
  shift
  local -a models=("$@")

  echo
  echo ">>> Launch: JOBS_PER_GPU=${jobs_per_gpu:-auto}  models=${models[*]}"
  if [[ -n "${jobs_per_gpu}" ]]; then
    JOBS_PER_GPU="${jobs_per_gpu}" bash "${WORKER}" "${models[@]}"
  else
    bash "${WORKER}" "${models[@]}"
  fi
}

case "${MODE}" in
  dense)
    echo "============================================================"
    echo "8x A800 dense schedule"
    echo "Phase 1: 2B + 3B, 3 jobs/GPU -> 24 parallel (ShareRobot/EmbSpatial spread across cards)"
    echo "Phase 2: 8B + 7B, 1 job/GPU  ->  8 parallel"
    echo "Est. wall time: ~4-7 hours total"
    echo "============================================================"

    run_worker 5 "${SMALL_MODELS[@]}"
    run_worker 2 "${LARGE_MODELS[@]}"
    ;;

  all)
    echo "============================================================"
    echo "8x A800 all-in-one queue (auto JOBS_PER_GPU from largest model -> 1/GPU)"
    echo "Est. wall time: ~8-14 hours"
    echo "============================================================"
    run_worker "" "${ALL_MODELS[@]}"
    ;;

  sequential)
    echo "============================================================"
    echo "8x A800: 1 job/GPU, all models in one queue"
    echo "============================================================"
    JOBS_PER_GPU=1 bash "${WORKER}" "${ALL_MODELS[@]}"
    ;;

  *)
    echo "Unknown mode: ${MODE}" >&2
    echo "Usage: bash run_robot_vlm_parallel.sh [dense|all|sequential]" >&2
    exit 1
    ;;
esac

echo
echo "============================================================"
echo "All robot VLM evaluations finished."
echo "Summarize:"
echo "  python /storage/dataset/VLM/val_results/summarize_results.py ${ALL_MODELS[*]}"
echo "============================================================"
