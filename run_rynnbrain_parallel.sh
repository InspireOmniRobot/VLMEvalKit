#!/usr/bin/env bash
# Parallel robot-VLM evaluation with multi-job-per-GPU scheduling.
#
# On 80GB GPUs, small models (2B/3B) can run several benchmarks on the same card;
# 7B/8B models typically use 1 job per GPU.
#
# Usage:
#   bash run_rynnbrain_parallel.sh RynnBrain-2B RoboBrain2-3B
#   JOBS_PER_GPU=3 bash run_rynnbrain_parallel.sh RynnBrain-2B
#   bash run_robot_vlm_parallel.sh

set -euo pipefail

cd "$(dirname "$0")"

if [[ -f ".venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source ".venv/bin/activate"
fi

export DASHSCOPE_API_KEY="${DASHSCOPE_API_KEY:-sk-cd7630e8582c4233801189b5941e1642}"
export LMUData="${LMUData:-/storage/dataset/VLM/LMUData}"
export HF_HOME="${HF_HOME:-/storage/dataset/VLM/huggingface}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-/storage/dataset/VLM/huggingface/hub}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

if [[ -z "${DASHSCOPE_API_KEY}" ]]; then
  echo "ERROR: please export DASHSCOPE_API_KEY for LLM judge on MCQ benchmarks." >&2
  exit 1
fi

WORK_DIR="${WORK_DIR:-/storage/dataset/VLM/val_results}"
LOG_DIR="${LOG_DIR:-${WORK_DIR}/parallel_logs}"
GPU_MEM_GB="${GPU_MEM_GB:-80}"
GPU_RESERVE_GB="${GPU_RESERVE_GB:-8}"

# Heavy datasets first.
DATASETS=(
  ShareRobot-Affordance
  EmbSpatialBench
  CV-Bench-2D
  CV-Bench-3D
  DA-2K
  RefSpatial-Expand-Bench
  ERQA
  RoboSpatialHome
  Where2Place
  RefSpatial
)

if [[ "$#" -gt 0 ]]; then
  MODELS=("$@")
else
  MODELS=(RynnBrain-2B RynnBrain-8B RoboBrain2-3B RoboBrain2-7B)
fi

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  IFS=',' read -r -a GPU_LIST <<< "${CUDA_VISIBLE_DEVICES}"
else
  mapfile -t GPU_LIST < <(nvidia-smi --query-gpu=index --format=csv,noheader)
fi

if [[ "${#GPU_LIST[@]}" -eq 0 ]]; then
  echo "ERROR: no GPU found." >&2
  exit 1
fi

mkdir -p "$LOG_DIR"

JUDGE_ARGS=(
  --judge qwen-plus
  --judge-key "$DASHSCOPE_API_KEY"
  --judge-base-url https://dashscope.aliyuncs.com/compatible-mode/v1
  --judge-api-nproc 1
)

estimate_vram_gb() {
  local model="$1"
  case "${model}" in
    *2B*) echo 18 ;;
    *3B*) echo 25 ;;
    *7B*|*8B*) echo 48 ;;
    *) echo 48 ;;
  esac
}

jobs_per_gpu_for_model() {
  local model="$1"
  local vram jobs
  vram="$(estimate_vram_gb "${model}")"
  jobs=$(( (GPU_MEM_GB - GPU_RESERVE_GB) / vram ))
  if (( jobs < 1 )); then
    jobs=1
  elif (( jobs > 4 )); then
    jobs=4
  fi
  echo "${jobs}"
}

auto_jobs_per_gpu() {
  local model jobs min_jobs=4
  for model in "${MODELS[@]}"; do
    jobs="$(jobs_per_gpu_for_model "${model}")"
    if (( jobs < min_jobs )); then
      min_jobs="${jobs}"
    fi
  done
  echo "${min_jobs}"
}

JOBS_PER_GPU="${JOBS_PER_GPU:-$(auto_jobs_per_gpu)}"

# Build slot list: each slot maps to one physical GPU; multiple slots may share a GPU.
SLOT_GPUS=()
for gpu in "${GPU_LIST[@]}"; do
  for (( s = 0; s < JOBS_PER_GPU; s++ )); do
    SLOT_GPUS+=("${gpu}")
  done
done
MAX_PARALLEL="${MAX_PARALLEL:-${#SLOT_GPUS[@]}}"

run_one_benchmark() {
  local gpu="$1"
  local model="$2"
  local dataset="$3"
  local slot="$4"
  local log_file="${LOG_DIR}/${model}_${dataset}_gpu${gpu}_s${slot}.log"
  local rc=0

  echo "[$(date '+%F %T')] START  gpu=${gpu} slot=${slot}  model=${model}  dataset=${dataset}"
  echo "  log: ${log_file}"

  set +e
  CUDA_VISIBLE_DEVICES="${gpu}" python run.py \
    --model "${model}" \
    --data "${dataset}" \
    --work-dir "${WORK_DIR}" \
    "${JUDGE_ARGS[@]}" \
    --reuse \
    --verbose \
    > "${log_file}" 2>&1
  rc=$?
  set -e

  if [[ "${rc}" -eq 0 ]]; then
    echo "[$(date '+%F %T')] DONE   gpu=${gpu} slot=${slot}  model=${model}  dataset=${dataset}"
  else
    echo "[$(date '+%F %T')] FAILED gpu=${gpu} slot=${slot}  model=${model}  dataset=${dataset}  rc=${rc}" >&2
    echo "  see log: ${log_file}" >&2
  fi
  return "${rc}"
}

run_all_jobs() {
  local -a jobs=()
  local model dataset
  for model in "${MODELS[@]}"; do
    for dataset in "${DATASETS[@]}"; do
      jobs+=("${model}|${dataset}")
    done
  done

  local failed=0
  local total="${#jobs[@]}"
  local next_idx=0
  local -a slot_pids=()
  local slot

  for (( slot = 0; slot < MAX_PARALLEL; slot++ )); do
    slot_pids+=("")
  done

  echo
  echo "============================================================"
  echo "Parallel evaluation"
  echo "Models (${#MODELS[@]}): ${MODELS[*]}"
  echo "Benchmarks (${#DATASETS[@]}): ${DATASETS[*]}"
  echo "Total jobs: ${total}"
  echo "GPUs: ${GPU_LIST[*]}"
  echo "JOBS_PER_GPU: ${JOBS_PER_GPU}  (auto from ~${GPU_MEM_GB}GB, override with env)"
  echo "MAX_PARALLEL: ${MAX_PARALLEL}"
  echo "Logs: ${LOG_DIR}"
  echo "============================================================"

  reap_finished() {
    local pid rc job_info job_model job_dataset gpu
    for slot in "${!slot_pids[@]}"; do
      pid="${slot_pids[$slot]}"
      [[ -z "${pid}" ]] && continue
      if ! kill -0 "${pid}" 2>/dev/null; then
        set +e
        wait "${pid}"
        rc=$?
        set -e
        if (( rc != 0 )); then
          job_info="${jobs[$((next_idx - 1))]:-unknown}"
          echo "FAILED slot=${slot} rc=${rc}" >&2
          failed=$((failed + 1))
        fi
        slot_pids[$slot]=""
      fi
    done
  }

  count_active() {
    local n=0 slot
    for slot in "${!slot_pids[@]}"; do
      [[ -n "${slot_pids[$slot]}" ]] && n=$((n + 1))
    done
    echo "${n}"
  }

  while (( next_idx < total )) || (( $(count_active) > 0 )); do
    reap_finished

    for slot in "${!slot_pids[@]}"; do
      [[ -n "${slot_pids[$slot]}" ]] && continue
      (( next_idx >= total )) && break

      IFS='|' read -r model dataset <<< "${jobs[$next_idx]}"
      next_idx=$((next_idx + 1))

      gpu="${SLOT_GPUS[$slot]}"
      run_one_benchmark "${gpu}" "${model}" "${dataset}" "${slot}" &
      slot_pids[$slot]=$!
    done

    if (( next_idx < total )) || (( $(count_active) > 0 )); then
      sleep 2
    fi
  done

  echo
  echo "Finished. failed=${failed}/${total}"
  return "${failed}"
}

echo "VRAM estimate per model:"
for model in "${MODELS[@]}"; do
  echo "  ${model}: ~$(estimate_vram_gb "${model}")GB -> up to $(jobs_per_gpu_for_model "${model}") jobs/GPU"
done

set +e
run_all_jobs
total_failed=$?
set -e

echo
echo "============================================================"
echo "All done. total_failed=${total_failed}"
echo "Summarize results:"
echo "  python ${WORK_DIR}/summarize_results.py ${MODELS[*]}"
echo "============================================================"

if (( total_failed > 0 )); then
  exit 1
fi
