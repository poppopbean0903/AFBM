#!/usr/bin/env bash
# Run a benchmark suite for one local checkpoint and aggregate normalized metrics.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
# shellcheck source=../submit_training/obs_paths.sh
source "${PROJECT_DIR}/submit_training/obs_paths.sh"

EVAL_MODEL="${EVAL_MODEL:?EVAL_MODEL required}"
MODEL_NAME="${MODEL_NAME:-$(basename "$EVAL_MODEL")}"
RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
RUN_ROOT="${RUN_ROOT:-${PROJECT_DIR}/logs/eval_runs/${RUN_ID}}"
BENCHES="${BENCHES:-gsm8k mmlu mmlu_pro bbh glue}"
EVAL_NPUS="${EVAL_NPUS:-0}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-1}"
EVAL_BASE_MODEL="${EVAL_BASE_MODEL:-1}"
VLLM_EVAL="${VLLM_EVAL:-0}"
EVAL_OFFLINE="${EVAL_OFFLINE:-1}"
UPLOAD_TO_OBS="${UPLOAD_TO_OBS:-false}"
# shellcheck source=../submit_training/naming.sh
source "${PROJECT_DIR}/submit_training/naming.sh"
if [ "${EVAL_BASE_MODEL}" = "1" ]; then
  RUN_TAG="${RUN_TAG:-$(build_pretrained_eval_root_name "$(short_model_tag "$MODEL_NAME")")}"
else
  RUN_TAG="${RUN_TAG:-${RUN_ID}}"
fi
OBS_EVAL_ID="${OBS_EVAL_ID:-$RUN_TAG}"

MODEL_DIR="${RUN_ROOT}/${MODEL_NAME}"
LOG_DIR="${MODEL_DIR}/_suite_logs"
mkdir -p "$LOG_DIR"

echo ">>> [eval_model_suite] model=${MODEL_NAME}"
echo ">>> [eval_model_suite] ckpt=${EVAL_MODEL}"
echo ">>> [eval_model_suite] benches=${BENCHES}"
echo ">>> [eval_model_suite] run_root=${RUN_ROOT}"
echo ">>> [eval_model_suite] obs_eval_id=${OBS_EVAL_ID}"
echo ">>> [eval_model_suite] npus=${EVAL_NPUS}"

for _req in "${PROJECT_DIR}/Eval/eval_parallel.sh" "${PROJECT_DIR}/Eval/aggregate_metrics.py"; do
  [ -f "$_req" ] || { echo "!!! [eval_model_suite] missing required file: ${_req}"; exit 127; }
done

export PROJECT_DIR EVAL_MODEL RESULT_ROOT="$MODEL_DIR" BENCHES EVAL_NPUS EVAL_BATCH_SIZE
export EVAL_BASE_MODEL VLLM_EVAL EVAL_OFFLINE UPLOAD_TO_OBS OBS_OUTPUT_BASE RUN_TAG OBS_EVAL_ID
export UPLOAD_EACH_BENCH="${UPLOAD_EACH_BENCH:-$([ "$UPLOAD_TO_OBS" = "true" ] && echo true || echo false)}"
export MA_UPLOAD_SCRIPT="${MA_UPLOAD_SCRIPT:-${SCRIPT_DIR}/ma_upload_results.sh}"

[ -n "${LM_EVAL_LIMIT:-}" ] && export LM_EVAL_LIMIT
[ -n "${EVALSCOPE_LIMIT:-}" ] && export EVALSCOPE_LIMIT
[ -n "${EVALSCOPE_TP:-}" ] && export EVALSCOPE_TP
[ -n "${EVALSCOPE_BATCH:-}" ] && export EVALSCOPE_BATCH
[ -n "${VLLM_PORT:-}" ] && export VLLM_PORT
[ -n "${VLLM_GPU_UTIL:-}" ] && export VLLM_GPU_UTIL
[ -n "${VLLM_MAX_MODEL_LEN:-}" ] && export VLLM_MAX_MODEL_LEN
[ -n "${VLLM_START_TIMEOUT:-}" ] && export VLLM_START_TIMEOUT
for _livebench_var in \
  LIVEBENCH_SHARDED_API LIVEBENCH_SERVER_TP LIVEBENCH_DATA_PARALLEL \
  LIVEBENCH_PARALLEL LIVEBENCH_PARALLEL_GRADING LIVEBENCH_QUESTION_SOURCE \
  LIVEBENCH_BENCH_NAME LIVEBENCH_RELEASE LIVEBENCH_MAX_TOKENS \
  LIVEBENCH_FORCE_TEMPERATURE LIVEBENCH_NUM_CHOICES LIVEBENCH_STREAM \
  LIVEBENCH_REMOVE_EXISTING_JUDGMENT_FILE LIVEBENCH_RESUME_GRADING; do
  [ -n "${!_livebench_var:-}" ] && export "$_livebench_var"
done

start_ts=$(date +%s)
set +e
bash "${PROJECT_DIR}/Eval/eval_parallel.sh" 2>&1 | tee "${LOG_DIR}/eval_parallel.log"
rc=${PIPESTATUS[0]}
set -e
elapsed=$(( $(date +%s) - start_ts ))
printf '{"elapsed_sec":%s,"rc":%s}\n' "$elapsed" "$rc" > "${MODEL_DIR}/suite_timing.json"

python3 "${PROJECT_DIR}/Eval/aggregate_metrics.py" --run-root "$RUN_ROOT" 2>&1 | tee "${LOG_DIR}/aggregate_metrics.log" || true

# Upsert unified leaderboard CSV (local + OBS).
_UPD_CSV="${PROJECT_DIR}/Process_Results/update_eval_results_csv.py"
if [ -f "$_UPD_CSV" ]; then
  echo ">>> [eval_model_suite] upsert eval_results.csv tag=${OBS_EVAL_ID} -> ${OBS_EVAL_RESULTS_CSV}"
  _upd_args=(--source-tag "$OBS_EVAL_ID" --result-root "$MODEL_DIR")
  [ "$UPLOAD_TO_OBS" != "true" ] && _upd_args+=(--seed-only)
  python3 "$_UPD_CSV" "${_upd_args[@]}" 2>&1 | tee "${LOG_DIR}/update_eval_results_csv.log" \
    || echo "[WARN] eval_results.csv upsert failed"
fi

if [ "$UPLOAD_TO_OBS" = "true" ]; then
  export RESULT_ROOT="$MODEL_DIR" EVAL_MODEL
  echo ">>> [eval_model_suite] upload eval results -> ${OBS_OUTPUT_BASE}/eval_results/${OBS_EVAL_ID}/"
  UPLOAD_PHASE=eval RESULT_SUBDIR="" bash "${SCRIPT_DIR}/ma_upload_results.sh" \
    2>&1 | tee "${LOG_DIR}/upload_results.log" || echo "[WARN] eval result upload failed"
fi

if [ "$rc" -ne 0 ]; then
  echo "!!! [eval_model_suite] evaluation failed rc=${rc}; aggregated partial results if any"
  exit "$rc"
fi

echo ">>> [eval_model_suite] done -> ${MODEL_DIR}"
