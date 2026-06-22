#!/usr/bin/env bash
# Run sparse benchmark checks on MVBench and RealWorldQA.
#
# Defaults:
#   - Local models: RynnBrain-2B/8B and RoboBrain2-3B/7B
#   - API models: qwen3-vl-8b-thinking, qwen3-vl-30b-a3b-thinking, qwen3-vl-235b-a22b-instruct
#   - Datasets: MVBench_8frame RealWorldQA
#
# Examples:
#   bash run_sparse_mvbench_realworldqa.sh
#   RUN_API=0 bash run_sparse_mvbench_realworldqa.sh
#   RUN_LOCAL=0 API_MODELS="qwen3-vl-8b-thinking" bash run_sparse_mvbench_realworldqa.sh
#   DATASETS="MVBench_64frame RealWorldQA" JOBS_PER_GPU=1 bash run_sparse_mvbench_realworldqa.sh

set -euo pipefail

cd "$(dirname "$0")"

if [[ -f ".venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source ".venv/bin/activate"
fi

mkdir -p /storage/dataset/VLM/{LMUData,val_results,huggingface/hub}
export DASHSCOPE_API_KEY='sk-cd7630e8582c4233801189b5941e1642'

export LMUData="${LMUData:-/storage/dataset/VLM/LMUData}"
export HF_HOME="${HF_HOME:-/storage/dataset/VLM/huggingface}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-/storage/dataset/VLM/huggingface/hub}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

WORK_DIR="${WORK_DIR:-/storage/dataset/VLM/val_results}"
LOG_DIR="${LOG_DIR:-${WORK_DIR}/sparse_mvbench_realworldqa_logs}"
BASE_URL="${BASE_URL:-https://dashscope.aliyuncs.com/compatible-mode/v1}"

DATASETS_STR="${DATASETS:-MVBench_8frame RealWorldQA}"
LOCAL_MODELS_STR="${LOCAL_MODELS:-RynnBrain-2B RynnBrain-8B RoboBrain2-3B RoboBrain2-7B}"
API_MODELS_STR="${API_MODELS:-qwen3-vl-8b-thinking qwen3-vl-30b-a3b-thinking qwen3-vl-235b-a22b-instruct}"

RUN_LOCAL="${RUN_LOCAL:-1}"
RUN_API="${RUN_API:-1}"
API_NPROC="${API_NPROC:-1}"
JUDGE_API_NPROC="${JUDGE_API_NPROC:-1}"

IFS=' ' read -r -a DATASETS <<< "${DATASETS_STR}"
IFS=' ' read -r -a LOCAL_MODELS <<< "${LOCAL_MODELS_STR}"
IFS=' ' read -r -a API_MODELS <<< "${API_MODELS_STR}"

mkdir -p "${LOG_DIR}"

judge_args=()
if [[ -n "${DASHSCOPE_API_KEY:-}" ]]; then
  judge_args=(
    --judge qwen-plus
    --judge-key "${DASHSCOPE_API_KEY}"
    --judge-base-url "${BASE_URL}"
    --judge-api-nproc "${JUDGE_API_NPROC}"
  )
fi

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -r -a GPU_LIST <<< "${CUDA_VISIBLE_DEVICES}"
else
  mapfile -t GPU_LIST < <(nvidia-smi --query-gpu=index --format=csv,noheader)
fi

if [[ "${RUN_LOCAL}" == "1" && "${#GPU_LIST[@]}" -eq 0 ]]; then
  echo "ERROR: RUN_LOCAL=1 but no GPU is visible." >&2
  exit 1
fi

JOBS_PER_GPU="${JOBS_PER_GPU:-1}"
SLOT_GPUS=()
for gpu in "${GPU_LIST[@]}"; do
  for (( s = 0; s < JOBS_PER_GPU; s++ )); do
    SLOT_GPUS+=("${gpu}")
  done
done
MAX_PARALLEL="${MAX_PARALLEL:-${#SLOT_GPUS[@]}}"

run_local_one() {
  local gpu="$1"
  local model="$2"
  local dataset="$3"
  local slot="$4"
  local log_file="${LOG_DIR}/local_${model}_${dataset}_gpu${gpu}_s${slot}.log"

  echo "[$(date '+%F %T')] LOCAL START  gpu=${gpu} slot=${slot} model=${model} dataset=${dataset}"
  CUDA_VISIBLE_DEVICES="${gpu}" python run.py \
    --model "${model}" \
    --data "${dataset}" \
    --work-dir "${WORK_DIR}" \
    "${judge_args[@]}" \
    --reuse \
    --verbose \
    > "${log_file}" 2>&1
  echo "[$(date '+%F %T')] LOCAL DONE   gpu=${gpu} slot=${slot} model=${model} dataset=${dataset}"
}

run_local_jobs() {
  local -a jobs=()
  local model dataset
  for model in "${LOCAL_MODELS[@]}"; do
    for dataset in "${DATASETS[@]}"; do
      jobs+=("${model}|${dataset}")
    done
  done

  local total="${#jobs[@]}"
  local job_idx=0
  local active=0
  local failed=0
  local rc job model dataset gpu slot

  echo
  echo "============================================================"
  echo "Local sparse benchmarks"
  echo "Models: ${LOCAL_MODELS[*]}"
  echo "Datasets: ${DATASETS[*]}"
  echo "GPUs: ${GPU_LIST[*]}"
  echo "JOBS_PER_GPU=${JOBS_PER_GPU} MAX_PARALLEL=${MAX_PARALLEL}"
  echo "Logs: ${LOG_DIR}"
  echo "============================================================"

  for job in "${jobs[@]}"; do
    while (( active >= MAX_PARALLEL )); do
      set +e
      wait -n
      rc=$?
      set -e
      active=$((active - 1))
      if (( rc != 0 )); then
        failed=$((failed + 1))
      fi
    done

    IFS='|' read -r model dataset <<< "${job}"
    slot=$((job_idx % MAX_PARALLEL))
    gpu="${SLOT_GPUS[$slot]}"
    job_idx=$((job_idx + 1))
    run_local_one "${gpu}" "${model}" "${dataset}" "${slot}" &
    active=$((active + 1))
  done

  while (( active > 0 )); do
    set +e
    wait -n
    rc=$?
    set -e
    active=$((active - 1))
    if (( rc != 0 )); then
      failed=$((failed + 1))
    fi
  done

  if (( failed > 0 )); then
    return 1
  fi
}

run_api_model() {
  local model="$1"
  local max_tokens temperature log_file
  log_file="${LOG_DIR}/api_${model}.log"

  if [[ "${model}" == *thinking* ]]; then
    max_tokens="${MAX_TOKENS:-32768}"
    temperature="${TEMPERATURE:-1}"
  else
    max_tokens="${MAX_TOKENS:-16384}"
    temperature="${TEMPERATURE:-0.7}"
  fi

  echo
  echo "============================================================"
  echo "API sparse benchmarks: ${model}"
  echo "Datasets: ${DATASETS[*]}"
  echo "Log: ${log_file}"
  echo "============================================================"

  python run.py \
    --api-mode \
    --data "${DATASETS[@]}" \
    --model "${model}" \
    --base-url "${BASE_URL}" \
    --key "${DASHSCOPE_API_KEY}" \
    --custom-prompt qwen3 \
    --api-nproc "${API_NPROC}" \
    --max-tokens "${max_tokens}" \
    --temperature "${temperature}" \
    --work-dir "${WORK_DIR}" \
    "${judge_args[@]}" \
    --video-llm \
    --local-media \
    --reuse \
    --verbose \
    > "${log_file}" 2>&1
}

total_failed=0

if [[ "${RUN_LOCAL}" == "1" ]]; then
  set +e
  run_local_jobs
  rc=$?
  set -e
  if (( rc != 0 )); then
    total_failed=$((total_failed + 1))
  fi
fi

if [[ "${RUN_API}" == "1" ]]; then
  if [[ -z "${DASHSCOPE_API_KEY:-}" ]]; then
    echo "ERROR: RUN_API=1 requires DASHSCOPE_API_KEY." >&2
    exit 1
  fi
  for model in "${API_MODELS[@]}"; do
    set +e
    run_api_model "${model}"
    rc=$?
    set -e
    if (( rc != 0 )); then
      echo "FAILED: API model ${model}" >&2
      total_failed=$((total_failed + 1))
    fi
  done
fi

echo
echo "============================================================"
echo "Sparse benchmark run finished. total_failed=${total_failed}"
echo "Summarize results:"
echo "  python ${WORK_DIR}/summarize_results.py ${LOCAL_MODELS[*]} ${API_MODELS[*]}"
echo "============================================================"

if (( total_failed > 0 )); then
  exit 1
fi
