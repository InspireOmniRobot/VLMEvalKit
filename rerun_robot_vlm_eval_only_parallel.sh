#!/usr/bin/env bash
# Parallel re-scoring for suspicious robot VLM results.
# This does not run inference. It reuses complete prediction files only and
# avoids reusing old evaluation artifacts.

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
LOG_DIR="${LOG_DIR:-${WORK_DIR}/eval_only_parallel_logs}"
JUDGE="${JUDGE:-exact_matching}"
MAX_PARALLEL="${MAX_PARALLEL:-8}"
mkdir -p "${LOG_DIR}"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -r -a GPU_LIST <<< "${CUDA_VISIBLE_DEVICES}"
else
  mapfile -t GPU_LIST < <(nvidia-smi --query-gpu=index --format=csv,noheader)
fi

if [[ "${#GPU_LIST[@]}" -eq 0 ]]; then
  GPU_LIST=(0)
fi

if [[ "$#" -gt 0 ]]; then
  MODELS=("$@")
else
  MODELS=(RynnBrain-2B RynnBrain-8B RoboBrain2-3B RoboBrain2-7B)
fi

if [[ -n "${DATASETS:-}" ]]; then
  # shellcheck disable=SC2206
  DATASETS=(${DATASETS})
else
  # Items previously found suspicious or failed at eval time.
  DATASETS=(
    ERQA
    RefSpatial
    RoboSpatialHome
    ShareRobot-Affordance
    Where2Place
    RefSpatial-Expand-Bench
  )
fi

count_active() {
  jobs -rp | wc -l
}

failed_dir="${LOG_DIR}/failed_$(date +%Y%m%d-%H%M%S)"
mkdir -p "${failed_dir}"

job_idx=0
for model in "${MODELS[@]}"; do
  for dataset in "${DATASETS[@]}"; do
    while (( "$(count_active)" >= MAX_PARALLEL )); do
      sleep 2
    done

    gpu="${GPU_LIST[$((job_idx % ${#GPU_LIST[@]}))]}"
    log_file="${LOG_DIR}/${model}_${dataset}_gpu${gpu}.log"
    echo "START gpu=${gpu} model=${model} dataset=${dataset}"

    (
      set +e
      CUDA_VISIBLE_DEVICES="${gpu}" python run.py \
        --mode eval \
        --model "${model}" \
        --data "${dataset}" \
        --work-dir "${WORK_DIR}" \
        --judge "${JUDGE}" \
        --reuse \
        --reuse-aux infer \
        --verbose \
        > "${log_file}" 2>&1
      rc=$?
      if [[ "${rc}" -ne 0 ]]; then
        echo "${model} ${dataset} rc=${rc}" > "${failed_dir}/${model}_${dataset}.failed"
      fi
      exit "${rc}"
    ) &

    job_idx=$((job_idx + 1))
    # Avoid second-resolution eval_id collisions inside run.py.
    sleep 2
  done
done

set +e
wait
rc=$?
set -e

failed_files=("${failed_dir}"/*.failed)
if [[ -e "${failed_files[0]}" ]]; then
  failed_count="${#failed_files[@]}"
else
  failed_count=0
fi
echo
echo "Parallel eval-only finished. failed=${failed_count} wait_rc=${rc}"
if (( failed_count > 0 )); then
  echo "Failed jobs:"
  for failed_file in "${failed_files[@]}"; do
    while IFS= read -r line; do
      echo "  ${line}"
    done < "${failed_file}"
  done
fi
echo
echo "Summarize:"
echo "  python ${WORK_DIR}/summarize_results.py ${MODELS[*]}"

exit 0
