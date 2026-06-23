#!/usr/bin/env bash
# Unified VLMEvalKit launcher for testing arbitrary model/benchmark combinations.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
cd "${REPO_ROOT}"

CORE_DATASETS=(
  CV-Bench-2D
  CV-Bench-3D
  DA-2K
  EmbSpatialBench
  ERQA
  RefSpatial
  RefSpatial-Expand-Bench
  RoboSpatialHome
  ShareRobot-Affordance
  Where2Place
)
SPARSE_DATASETS=(RealWorldQA MVBench_8frame)
NEW_ROBOTICS_DATASETS=(
  EgoPlan-Bench2
  RoboBench-MCQ
  ShareRobot-Trajectory
)
EMBODIED_MODELS=(HY-Embodied-0.5-X MiMo-Embodied-7B)
ROBOT_MODELS=(RynnBrain-2B RynnBrain-8B RoboBrain2-3B RoboBrain2-7B)
QWEN_API_MODELS=(qwen3-vl-8b-thinking qwen3-vl-30b-a3b-thinking qwen3-vl-235b-a22b-instruct)

usage() {
  cat <<'EOF'
Usage:
  bash run_val_bash/run_eval.sh --preset embodied-missing
  bash run_val_bash/run_eval.sh --models "HY-Embodied-0.5-X" --data "CV-Bench-2D RealWorldQA"
  bash run_val_bash/run_eval.sh --api-mode --models "qwen3-vl-8b-thinking" --preset sparse

Options:
  --preset NAME       Preset dataset/model set. See --list-presets.
  --models "A B"      Space-separated model names. Overrides preset models.
  --data "X Y"        Space-separated benchmark names. Overrides preset datasets.
  --api-mode          Use run.py --api-mode for OpenAI-compatible API models.
  --mode MODE         run.py mode: all, infer, or eval. Default: all.
  --work-dir PATH     Result directory. Default: /storage/dataset/VLM/val_results.
  --log-dir PATH      Log directory. Default is timestamped under work-dir.
  --judge NAME        Judge model. Default: qwen-plus. Use empty string to disable.
  --continue-on-fail  Continue remaining jobs if one job fails. Default.
  --stop-on-fail      Stop scheduling new jobs after first failure.
  --list-presets      Print available presets.
  -h, --help          Show this help.

Useful env overrides:
  CUDA_VISIBLE_DEVICES, JOBS_PER_GPU, MAX_PARALLEL, DASHSCOPE_API_KEY,
  API_NPROC, MAX_TOKENS, TEMPERATURE, BASE_URL, CUSTOM_PROMPT,
  VIDEO_LLM=1, LOCAL_MEDIA=1, REUSE=0, VERBOSE=0
EOF
}

list_presets() {
  cat <<'EOF'
Presets:
  embodied-missing  models: HY-Embodied-0.5-X MiMo-Embodied-7B
                    data: core + RealWorldQA + new robotics benchmarks
  embodied-core     models: HY-Embodied-0.5-X MiMo-Embodied-7B
                    data: core
  robot-core        models: RynnBrain/RoboBrain2 local models
                    data: core
  core              data: core only, models must be supplied with --models
  sparse            data: RealWorldQA MVBench_8frame, models must be supplied with --models
  new-robotics      data: EgoPlan-Bench2 RoboBench-MCQ ShareRobot-Trajectory,
                    models must be supplied with --models
  realworldqa       data: RealWorldQA, models must be supplied with --models
  mvbench           data: MVBench_8frame, models must be supplied with --models
  qwen-sparse       models: qwen3-vl API models
                    data: RealWorldQA MVBench_8frame
EOF
}

join_by_space() {
  printf "%s " "$@" | sed 's/[[:space:]]*$//'
}

PRESET=""
MODELS_STR="${MODELS:-}"
DATASETS_STR="${DATASETS:-}"
API_MODE=0
RUN_MODE="${RUN_MODE:-all}"
WORK_DIR="${WORK_DIR:-/storage/dataset/VLM/val_results}"
LOG_DIR="${LOG_DIR:-}"
JUDGE="${JUDGE:-qwen-plus}"
CONTINUE_ON_FAIL="${CONTINUE_ON_FAIL:-1}"

while [[ "$#" -gt 0 ]]; do
  case "$1" in
    --preset)
      PRESET="${2:?missing value for --preset}"
      shift 2
      ;;
    --models)
      MODELS_STR="${2:?missing value for --models}"
      shift 2
      ;;
    --data|--datasets)
      DATASETS_STR="${2:?missing value for --data}"
      shift 2
      ;;
    --api-mode)
      API_MODE=1
      shift
      ;;
    --mode)
      RUN_MODE="${2:?missing value for --mode}"
      shift 2
      ;;
    --work-dir)
      WORK_DIR="${2:?missing value for --work-dir}"
      shift 2
      ;;
    --log-dir)
      LOG_DIR="${2:?missing value for --log-dir}"
      shift 2
      ;;
    --judge)
      JUDGE="${2-}"
      shift 2
      ;;
    --continue-on-fail)
      CONTINUE_ON_FAIL=1
      shift
      ;;
    --stop-on-fail)
      CONTINUE_ON_FAIL=0
      shift
      ;;
    --list-presets)
      list_presets
      exit 0
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      echo "ERROR: unknown argument: $1" >&2
      usage >&2
      exit 1
      ;;
  esac
done

case "${PRESET}" in
  "")
    ;;
  embodied-missing)
    [[ -z "${MODELS_STR}" ]] && MODELS_STR="$(join_by_space "${EMBODIED_MODELS[@]}")"
    [[ -z "${DATASETS_STR}" ]] && DATASETS_STR="$(join_by_space "${CORE_DATASETS[@]}" RealWorldQA "${NEW_ROBOTICS_DATASETS[@]}")"
    ;;
  embodied-core)
    [[ -z "${MODELS_STR}" ]] && MODELS_STR="$(join_by_space "${EMBODIED_MODELS[@]}")"
    [[ -z "${DATASETS_STR}" ]] && DATASETS_STR="$(join_by_space "${CORE_DATASETS[@]}")"
    ;;
  robot-core)
    [[ -z "${MODELS_STR}" ]] && MODELS_STR="$(join_by_space "${ROBOT_MODELS[@]}")"
    [[ -z "${DATASETS_STR}" ]] && DATASETS_STR="$(join_by_space "${CORE_DATASETS[@]}")"
    ;;
  core)
    [[ -z "${DATASETS_STR}" ]] && DATASETS_STR="$(join_by_space "${CORE_DATASETS[@]}")"
    ;;
  sparse)
    [[ -z "${DATASETS_STR}" ]] && DATASETS_STR="$(join_by_space "${SPARSE_DATASETS[@]}")"
    ;;
  new-robotics)
    [[ -z "${DATASETS_STR}" ]] && DATASETS_STR="$(join_by_space "${NEW_ROBOTICS_DATASETS[@]}")"
    ;;
  realworldqa)
    [[ -z "${DATASETS_STR}" ]] && DATASETS_STR="RealWorldQA"
    ;;
  mvbench)
    [[ -z "${DATASETS_STR}" ]] && DATASETS_STR="MVBench_8frame"
    ;;
  qwen-sparse)
    [[ -z "${MODELS_STR}" ]] && MODELS_STR="$(join_by_space "${QWEN_API_MODELS[@]}")"
    [[ -z "${DATASETS_STR}" ]] && DATASETS_STR="$(join_by_space "${SPARSE_DATASETS[@]}")"
    API_MODE=1
    ;;
  *)
    echo "ERROR: unknown preset: ${PRESET}" >&2
    list_presets >&2
    exit 1
    ;;
esac

if [[ -z "${MODELS_STR}" || -z "${DATASETS_STR}" ]]; then
  echo "ERROR: please provide --models and --data, or use a preset that supplies both." >&2
  usage >&2
  exit 1
fi

# shellcheck disable=SC2206
MODELS=(${MODELS_STR})
# shellcheck disable=SC2206
DATASETS=(${DATASETS_STR})

if [[ -f ".venv/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source ".venv/bin/activate"
fi

export DASHSCOPE_API_KEY="${DASHSCOPE_API_KEY:-sk-cd7630e8582c4233801189b5941e1642}"
export LMUData="${LMUData:-/storage/dataset/VLM/LMUData}"
export HF_HOME="${HF_HOME:-/storage/dataset/VLM/huggingface}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-/storage/dataset/VLM/huggingface/hub}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"

if [[ -z "${LOG_DIR}" ]]; then
  LOG_DIR="${WORK_DIR}/run_eval_logs_$(date +%Y%m%d-%H%M%S)"
fi
mkdir -p "${LOG_DIR}"

if [[ -n "${JUDGE}" && -z "${DASHSCOPE_API_KEY}" ]]; then
  echo "ERROR: DASHSCOPE_API_KEY is required for judge=${JUDGE}." >&2
  exit 1
fi

model_path_for() {
  local model="$1"
  case "${model}" in
    HY-Embodied-0.5-X) echo "/storage/dataset/VLM/MODEL/HY-Embodied-0.5-X" ;;
    MiMo-Embodied-7B) echo "/storage/dataset/VLM/MODEL/MiMo-Embodied-7B" ;;
    RynnBrain-2B) echo "/storage/dataset/VLM/MODEL/RynnBrain-2B" ;;
    RynnBrain-8B) echo "/storage/dataset/VLM/MODEL/RynnBrain-8B" ;;
    RoboBrain2-3B) echo "/storage/dataset/VLM/MODEL/RoboBrain2-3B" ;;
    RoboBrain2-7B) echo "/storage/dataset/VLM/MODEL/RoboBrain2-7B" ;;
    *) echo "" ;;
  esac
}

estimate_vram_gb() {
  local model="$1"
  case "${model}" in
    HY-Embodied-0.5-X) echo 24 ;;
    *2B*) echo 18 ;;
    *3B*) echo 25 ;;
    *7B*|*8B*) echo 48 ;;
    *) echo 48 ;;
  esac
}

jobs_per_gpu_for_model() {
  local model="$1"
  local gpu_mem_gb="${GPU_MEM_GB:-80}"
  local reserve_gb="${GPU_RESERVE_GB:-8}"
  local vram jobs
  vram="$(estimate_vram_gb "${model}")"
  jobs=$(( (gpu_mem_gb - reserve_gb) / vram ))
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

JUDGE_ARGS=()
if [[ -n "${JUDGE}" ]]; then
  JUDGE_ARGS=(
    --judge "${JUDGE}"
    --judge-key "${DASHSCOPE_API_KEY}"
    --judge-base-url "${JUDGE_BASE_URL:-https://dashscope.aliyuncs.com/compatible-mode/v1}"
    --judge-api-nproc "${JUDGE_API_NPROC:-1}"
  )
fi

COMMON_ARGS=(--mode "${RUN_MODE}" --work-dir "${WORK_DIR}")
if [[ "${REUSE:-1}" == "1" ]]; then
  COMMON_ARGS+=(--reuse)
fi
if [[ "${VERBOSE:-1}" == "1" ]]; then
  COMMON_ARGS+=(--verbose)
fi

API_ARGS=()
if [[ "${API_MODE}" == "1" ]]; then
  API_ARGS=(
    --api-mode
    --base-url "${BASE_URL:-https://dashscope.aliyuncs.com/compatible-mode/v1}"
    --key "${DASHSCOPE_API_KEY}"
    --custom-prompt "${CUSTOM_PROMPT:-qwen3}"
    --api-nproc "${API_NPROC:-1}"
    --max-tokens "${MAX_TOKENS:-32768}"
  )
  if [[ -n "${TEMPERATURE:-}" ]]; then
    API_ARGS+=(--temperature "${TEMPERATURE}")
  fi
  if [[ "${VIDEO_LLM:-0}" == "1" ]]; then
    API_ARGS+=(--video-llm)
  fi
  if [[ "${LOCAL_MEDIA:-0}" == "1" ]]; then
    API_ARGS+=(--local-media)
  fi
fi

if [[ "${API_MODE}" != "1" ]]; then
  for model in "${MODELS[@]}"; do
    model_path="$(model_path_for "${model}")"
    if [[ -n "${model_path}" && ! -d "${model_path}" ]]; then
      echo "ERROR: model path does not exist for ${model}: ${model_path}" >&2
      exit 1
    fi
  done

  if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
    IFS=',' read -r -a GPU_LIST <<< "${CUDA_VISIBLE_DEVICES}"
  else
    mapfile -t GPU_LIST < <(nvidia-smi --query-gpu=index --format=csv,noheader)
  fi

  if [[ "${#GPU_LIST[@]}" -eq 0 ]]; then
    echo "ERROR: no GPU found." >&2
    exit 1
  fi

  JOBS_PER_GPU="${JOBS_PER_GPU:-$(auto_jobs_per_gpu)}"
  SLOT_GPUS=()
  for gpu in "${GPU_LIST[@]}"; do
    for (( s = 0; s < JOBS_PER_GPU; s++ )); do
      SLOT_GPUS+=("${gpu}")
    done
  done
  MAX_PARALLEL="${MAX_PARALLEL:-${#SLOT_GPUS[@]}}"
else
  GPU_LIST=()
  SLOT_GPUS=("api")
  JOBS_PER_GPU=0
  MAX_PARALLEL="${MAX_PARALLEL:-1}"
fi

run_one_job() {
  local slot="$1"
  local model="$2"
  local dataset="$3"
  local gpu="${SLOT_GPUS[$slot]}"
  local log_file="${LOG_DIR}/${model}_${dataset}_s${slot}.log"
  local rc=0

  echo "[$(date '+%F %T')] START slot=${slot} gpu=${gpu} model=${model} dataset=${dataset}"
  echo "  log: ${log_file}"

  set +e
  if [[ "${API_MODE}" == "1" ]]; then
    python run.py \
      "${API_ARGS[@]}" \
      --model "${model}" \
      --data "${dataset}" \
      "${COMMON_ARGS[@]}" \
      "${JUDGE_ARGS[@]}" \
      > "${log_file}" 2>&1
  else
    CUDA_VISIBLE_DEVICES="${gpu}" python run.py \
      --model "${model}" \
      --data "${dataset}" \
      "${COMMON_ARGS[@]}" \
      "${JUDGE_ARGS[@]}" \
      > "${log_file}" 2>&1
  fi
  rc=$?
  set -e

  if [[ "${rc}" -eq 0 ]]; then
    echo "[$(date '+%F %T')] DONE  slot=${slot} gpu=${gpu} model=${model} dataset=${dataset}"
  else
    echo "[$(date '+%F %T')] FAILED slot=${slot} gpu=${gpu} model=${model} dataset=${dataset} rc=${rc}" >&2
    echo "  see log: ${log_file}" >&2
  fi
  return "${rc}"
}

run_all_jobs() {
  local -a jobs=()
  local model dataset
  # Schedule by benchmark first so a slow dataset for one model does not
  # prevent the next model from starting.
  for dataset in "${DATASETS[@]}"; do
    for model in "${MODELS[@]}"; do
      jobs+=("${model}|${dataset}")
    done
  done

  local failed=0
  local total="${#jobs[@]}"
  local next_idx=0
  local -a slot_pids=()
  local -a slot_jobs=()
  local slot pid rc job_info

  for (( slot = 0; slot < MAX_PARALLEL; slot++ )); do
    slot_pids+=("")
    slot_jobs+=("")
  done

  echo
  echo "============================================================"
  echo "Unified VLMEvalKit run"
  echo "Preset: ${PRESET:-custom}"
  echo "API mode: ${API_MODE}"
  echo "Mode: ${RUN_MODE}"
  echo "Models (${#MODELS[@]}): ${MODELS[*]}"
  echo "Benchmarks (${#DATASETS[@]}): ${DATASETS[*]}"
  echo "Total jobs: ${total}"
  echo "GPUs: ${GPU_LIST[*]:-none}"
  echo "JOBS_PER_GPU: ${JOBS_PER_GPU}"
  echo "MAX_PARALLEL: ${MAX_PARALLEL}"
  echo "CONTINUE_ON_FAIL: ${CONTINUE_ON_FAIL}"
  echo "Logs: ${LOG_DIR}"
  echo "============================================================"

  reap_finished() {
    for slot in "${!slot_pids[@]}"; do
      pid="${slot_pids[$slot]}"
      [[ -z "${pid}" ]] && continue
      if ! kill -0 "${pid}" 2>/dev/null; then
        job_info="${slot_jobs[$slot]}"
        set +e
        wait "${pid}"
        rc=$?
        set -e
        if (( rc != 0 )); then
          echo "FAILED job=${job_info} slot=${slot} rc=${rc}" >&2
          failed=$((failed + 1))
          if [[ "${CONTINUE_ON_FAIL}" != "1" ]]; then
            return 1
          fi
        fi
        slot_pids[$slot]=""
        slot_jobs[$slot]=""
      fi
    done
  }

  count_active() {
    local n=0
    for slot in "${!slot_pids[@]}"; do
      [[ -n "${slot_pids[$slot]}" ]] && n=$((n + 1))
    done
    echo "${n}"
  }

  while (( next_idx < total )) || (( $(count_active) > 0 )); do
    reap_finished || break

    for slot in "${!slot_pids[@]}"; do
      [[ -n "${slot_pids[$slot]}" ]] && continue
      (( next_idx >= total )) && break

      IFS='|' read -r model dataset <<< "${jobs[$next_idx]}"
      next_idx=$((next_idx + 1))

      run_one_job "${slot}" "${model}" "${dataset}" &
      slot_pids[$slot]=$!
      slot_jobs[$slot]="${model}|${dataset}"
    done

    if (( next_idx < total )) || (( $(count_active) > 0 )); then
      sleep 2
    fi
  done

  echo
  echo "Finished. failed=${failed}/${total}"
  return "${failed}"
}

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
