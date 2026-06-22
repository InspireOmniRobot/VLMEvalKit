#!/usr/bin/env bash
set -euo pipefail

ROOT="${ROOT:-/storage/dataset/VLM}"
HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export HF_ENDPOINT
export HF_HOME="${HF_HOME:-$ROOT/huggingface}"
export HUGGINGFACE_HUB_CACHE="${HUGGINGFACE_HUB_CACHE:-$HF_HOME/hub}"
export LMUData="${LMUData:-$ROOT/LMUData}"

mkdir -p "$ROOT"/{datasets,huggingface/hub,LMUData,RoboBench,ShareRobot}

retry() {
  local attempts="${RETRY_ATTEMPTS:-20}"
  local sleep_seconds="${RETRY_SLEEP_SECONDS:-60}"
  local i
  for ((i = 1; i <= attempts; i++)); do
    echo "[try $i/$attempts] $*"
    if "$@"; then
      return 0
    fi
    echo "[warn] command failed; sleeping ${sleep_seconds}s before retry..." >&2
    sleep "$sleep_seconds"
  done
  echo "[error] failed after ${attempts} attempts: $*" >&2
  return 1
}

download_hf_dataset() {
  local repo="$1"
  local out="$2"
  shift 2
  retry huggingface-cli download "$repo" \
    --repo-type dataset \
    --local-dir "$out" \
    --local-dir-use-symlinks False \
    --max-workers "${HF_MAX_WORKERS:-1}" \
    "$@"
}

echo "ROOT=$ROOT"
echo "HF_ENDPOINT=$HF_ENDPOINT"

echo
echo "=== DA-2K ==="
mkdir -p "$ROOT/datasets/DA-2K"
download_hf_dataset depth-anything/DA-2K "$ROOT/datasets/DA-2K" --include "DA-2K.zip"
if [[ -f "$ROOT/datasets/DA-2K/DA-2K.zip" ]]; then
  python - <<'PY'
from pathlib import Path
import zipfile

root = Path("/storage/dataset/VLM/datasets/DA-2K")
zip_path = root / "DA-2K.zip"
if zip_path.exists() and not (root / "DA-2K").exists():
    print(f"Extracting {zip_path} -> {root}")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(root)
else:
    print("DA-2K zip already extracted or zip not found.")
PY
fi
ln -sfn "$ROOT/datasets/DA-2K" /root/.cache/huggingface/hub/DA-2K-extracted

echo
echo "=== RoboBench ==="
if [[ "${DOWNLOAD_ROBOBENCH:-0}" == "1" ]]; then
  # Use huggingface-cli here instead of hfd/aria2: RoboBench has filenames
  # containing "#", which aria2 can treat as a URL fragment and truncate.
  download_hf_dataset LeoFan01/RoboBench "$ROOT/RoboBench"
else
  echo "Skipping RoboBench. Set DOWNLOAD_ROBOBENCH=1 to try downloading it later."
fi

echo
echo "=== ShareRobot trajectory ==="
download_hf_dataset BAAI/ShareRobot "$ROOT/ShareRobot" \
  --include "trajectory/**" \
  --include "trajectory*"

echo "Done. Re-run this script if a network timeout happens; downloads are resumable."
