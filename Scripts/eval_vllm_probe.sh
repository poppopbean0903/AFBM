#!/usr/bin/env bash
# vLLM startup probe only (no benchmark). Writes RESULT_ROOT/vllm_probe_result.json
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
# shellcheck source=../submit_training/obs_paths.sh
source "${PROJECT_DIR}/submit_training/obs_paths.sh"

EVAL_MODEL="${EVAL_MODEL:?EVAL_MODEL required}"
MODEL_NAME="${MODEL_NAME:-$(basename "$EVAL_MODEL")}"
RUN_ROOT="${RUN_ROOT:-${PROJECT_DIR}/logs/eval_runs/vllm_probe_${RUN_ID:-$(date +%Y%m%d_%H%M%S)}}"
MODEL_DIR="${RUN_ROOT}/${MODEL_NAME}"
LOG_DIR="${MODEL_DIR}/_suite_logs"
mkdir -p "$LOG_DIR"

export PROJECT_DIR EVAL_MODEL RESULT_ROOT="$MODEL_DIR"
export BENCHES="${BENCHES:-gsm8k}"
export VLLM_PROBE_ONLY=1 VLLM_EVAL=1 EVAL_BASE_MODEL="${EVAL_BASE_MODEL:-1}"
export EVAL_NPUS="${EVAL_NPUS:-0,1}"
export EVALSCOPE_TP="${EVALSCOPE_TP:-2}"
export UPLOAD_TO_OBS="${UPLOAD_TO_OBS:-true}"
export UPLOAD_EACH_BENCH="${UPLOAD_EACH_BENCH:-true}"
# shellcheck source=../submit_training/naming.sh
source "${PROJECT_DIR}/submit_training/naming.sh"
if [ "${EVAL_BASE_MODEL:-1}" = "1" ]; then
  export RUN_TAG="${RUN_TAG:-$(build_pretrained_eval_root_name "$(short_model_tag "$MODEL_NAME")")}"
else
  export RUN_TAG="${RUN_TAG:-vllm_probe}"
fi
export OBS_EVAL_ID="${OBS_EVAL_ID:-$RUN_TAG}"
export MA_UPLOAD_SCRIPT="${MA_UPLOAD_SCRIPT:-${SCRIPT_DIR}/ma_upload_results.sh}"

echo ">>> [eval_vllm_probe] model=${MODEL_NAME} tp=${EVALSCOPE_TP} npus=${EVAL_NPUS} obs_eval_id=${OBS_EVAL_ID}"
set +e
bash "${PROJECT_DIR}/Eval/eval_parallel.sh" 2>&1 | tee "${LOG_DIR}/vllm_probe.log"
rc=${PIPESTATUS[0]}
set -e

if [ "$UPLOAD_TO_OBS" = "true" ] && [ -f "$MA_UPLOAD_SCRIPT" ]; then
  export RESULT_ROOT="$MODEL_DIR"
  UPLOAD_PHASE=eval RESULT_SUBDIR="" bash "$MA_UPLOAD_SCRIPT" \
    2>&1 | tee "${LOG_DIR}/upload_results.log" || true
fi

exit "$rc"
