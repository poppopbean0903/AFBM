#!/usr/bin/env bash
# Prepare optional benchmark dependencies that are not bundled with lm-eval smoke runs.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
LOG_DIR="${LOG_DIR:-${PROJECT_DIR}/logs/eval_prepare_$(date +%Y%m%d_%H%M%S)}"
DATASETS="${DATASETS:-math500 gpqa live_code_bench}"
INSTALL_SWEBENCH="${INSTALL_SWEBENCH:-0}"
SWEBENCH_SPEC="${SWEBENCH_SPEC:-swebench}"

mkdir -p "$LOG_DIR"

dataset_local_cache() {
  local repo_id="$1"
  python3 - "$repo_id" <<'PY'
import sys
from pathlib import Path
repo_id = sys.argv[1]
owner, name = repo_id.split("/", 1)
for owner_key in (owner, owner.lower()):
    p = Path.home() / ".cache" / "modelscope" / "hub" / "datasets" / owner_key / name
    if p.is_dir():
        print(p)
        raise SystemExit(0)
raise SystemExit(1)
PY
}

download_dataset() {
  local name="$1"
  local repo_id="$2"
  local log_file="${LOG_DIR}/${name}.log"
  local local_path=""
  echo ">>> [eval_prepare_dependencies] dataset ${name}: ${repo_id}"
  if local_path="$(dataset_local_cache "$repo_id" 2>/dev/null)"; then
    echo ">>> [eval_prepare_dependencies] use local cache: ${local_path}" | tee "$log_file"
    return 0
  fi
  if [ -n "${MA_JOB_NAME:-}" ] || [ "${EVAL_OFFLINE:-}" = "1" ]; then
    echo "!!! [eval_prepare_dependencies] offline: missing ${repo_id}; run ma_fetch_eval_datasets.sh first" | tee "$log_file"
    return 1
  fi
  python3 - "$repo_id" >"$log_file" 2>&1 <<'PY'
import sys
from modelscope import snapshot_download

repo_id = sys.argv[1]
path = snapshot_download(repo_id, repo_type="dataset")
print(path)
PY
}

for dataset in $DATASETS; do
  case "$dataset" in
    math500|math_500|math-500)
      download_dataset "math500" "AI-ModelScope/MATH-500"
      ;;
    gpqa|gpqa_diamond)
      download_dataset "gpqa_diamond" "AI-ModelScope/gpqa_diamond"
      ;;
    live_code_bench|livecodebench|lcb)
      download_dataset "live_code_bench" "AI-ModelScope/code_generation_lite"
      ;;
    *)
      echo "!!! [eval_prepare_dependencies] unknown dataset: ${dataset}" | tee -a "${LOG_DIR}/unknown.log"
      ;;
  esac
done

if [ "$INSTALL_SWEBENCH" = "1" ]; then
  echo ">>> [eval_prepare_dependencies] installing ${SWEBENCH_SPEC}"
  python3 -m pip install "$SWEBENCH_SPEC" >"${LOG_DIR}/swebench_install.log" 2>&1
fi

python3 "${PROJECT_DIR}/Eval/check_eval_readiness.py" --out-dir "${LOG_DIR}/readiness_after_prepare"
echo ">>> [eval_prepare_dependencies] logs: ${LOG_DIR}"
