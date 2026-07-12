#!/usr/bin/env bash
# Resubmit the 4 failed jobs from logs:
#   f5bc0f0a ds16b gsm8k | 6e61be60 ds16b livebench
#   0fa5a9b3 moon vllm_probe | 9f96d1f0 moon numina
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
# shellcheck source=../submit_training/obs_paths.sh
source "${PROJECT_DIR}/submit_training/obs_paths.sh"
SUBMIT_DIR="${PROJECT_DIR}/submit_training"
SUBMIT_PY="${SUBMIT_DIR}/modelarts_assign_tasks.py"
CONFIG_FILE="${CONFIG_FILE:-${SUBMIT_DIR}/modelarts_config_train_dist.json}"
# shellcheck source=../submit_training/ma_job_tags.sh
source "${SUBMIT_DIR}/ma_job_tags.sh"

DRY_RUN="${DRY_RUN:-0}"
UPLOAD_CODE="${UPLOAD_CODE:-true}"
USER_IMAGE_URL="${USER_IMAGE_URL:-yw-2030lab-extern/cxw_rl:v6_vllm2}"
SUBMIT_DELAY="${SUBMIT_DELAY:-8}"
FETCH_MODEL_CKPT="${FETCH_MODEL_CKPT:-1}"
FETCH_EVAL_DATASETS="${FETCH_EVAL_DATASETS:-1}"
EVAL_NPUS_FULL="${EVAL_NPUS_FULL:-0,1,2,3,4,5,6,7}"
EVAL_NPUS_PROBE="${EVAL_NPUS_PROBE:-0,1}"
EVAL_NPUS_NUMINA="${EVAL_NPUS_NUMINA:-0}"
EVALSCOPE_TP="${EVALSCOPE_TP:-2}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-1}"
LOG_FILE="${LOG_FILE:-${PROJECT_DIR}/logs/eval_resubmit_four_failed_20260709.log}"

RUN_ID_GAPS="${RUN_ID_GAPS:-pretrained_gaps_20260709_fix}"
RUN_ID_PROBE="${RUN_ID_PROBE:-vllm_probe_20260709_fix}"
RUN_ID_NUMINA="${RUN_ID_NUMINA:-three_model_numina_20260709_fix}"

declare -A MODEL_PATH MODEL_ARCH
MODEL_PATH[DeepSeek-MoE-16B]="/home/ma-user/work/cxw/model_ckpt/DeepSeek-MoE-16B"
MODEL_PATH[Moonlight-16B-A3B]="/home/ma-user/work/cxw/model_ckpt/Moonlight-16B-A3B"
MODEL_ARCH[DeepSeek-MoE-16B]="ds"
MODEL_ARCH[Moonlight-16B-A3B]="kimi"

exec > >(tee -a "$LOG_FILE") 2>&1

if [ "$UPLOAD_CODE" = "true" ] && [ "$DRY_RUN" != "1" ]; then
  MOX_UPLOAD_PY="${MOX_UPLOAD_PY:-/home/ma-user/work/cxw/download_data/mox_upload.py}"
  echo ">>> upload Scripts+Eval (incremental force) -> ${OBS_DIR}"
  # 避免整仓 force 删 OBS; 只覆盖关键目录
  python3 "$MOX_UPLOAD_PY" --local_path "${PROJECT_DIR}/Scripts" --obs_path "${OBS_DIR}Scripts" --force \
    --exclude __pycache__ .cache kernel_meta
  python3 "$MOX_UPLOAD_PY" --local_path "${PROJECT_DIR}/Eval" --obs_path "${OBS_DIR}Eval" --force \
    --exclude __pycache__ .cache .pytest_cache LiveBench NUMINA aimo-progress-prize results
fi

submit_suite() {
  local model_name="$1" benches="$2" vllm_eval="$3" run_id="$4" eval_npus="$5"
  local model_path="${MODEL_PATH[$model_name]}" model_arch="${MODEL_ARCH[$model_name]}"
  local obs_eval_id
  obs_eval_id="$(build_pretrained_eval_root_name "$(short_model_tag "$model_name")")"
  local run_root="/home/ma-user/work/cxw/AFBM/logs/eval_runs/${run_id}"
  local job_name description user_command

  job_name="$(build_ma_base_eval_job_name "$run_id" "$model_name" "$benches")"
  description="$(build_ma_eval_description base "$run_id" "$model_name" "$benches")"

  user_command="cd \${MA_WORKING_DIR:-/home/ma-user/work/cxw/AFBM/Scripts}"
  if [ "$FETCH_MODEL_CKPT" = "1" ]; then
    user_command="${user_command} && OBS_MODEL_BASE=${OBS_MODEL_BASE} MODEL_CKPT_DIR=/home/ma-user/work/cxw/model_ckpt ARCH=${model_arch} bash ma_fetch_model_ckpt.sh"
  fi
  if [ "$FETCH_EVAL_DATASETS" = "1" ]; then
    user_command="${user_command} && OBS_EVAL_DATA_BASE=${OBS_EVAL_DATA_BASE} bash ma_fetch_eval_datasets.sh"
  fi
  user_command="${user_command} && PROJECT_DIR=/home/ma-user/work/cxw/AFBM RUN_ID=${run_id} RUN_ROOT=${run_root} MODEL_NAME=${model_name} EVAL_MODEL=${model_path} EVAL_ARCH=${model_arch} BENCHES='${benches}' EVAL_NPUS=${eval_npus} EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE} EVAL_BASE_MODEL=1 VLLM_EVAL=${vllm_eval} EVALSCOPE_TP=${EVALSCOPE_TP} UPLOAD_TO_OBS=true UPLOAD_EACH_BENCH=true OBS_OUTPUT_BASE=${OBS_OUTPUT_BASE} RUN_TAG=${obs_eval_id} OBS_EVAL_ID=${obs_eval_id} bash eval_model_suite.sh"

  echo ""
  echo "=== suite ${model_name} | ${benches} | VLLM=${vllm_eval} | ${run_id} ==="
  echo "job_name: ${job_name}"
  [ "$DRY_RUN" = "1" ] && return 0

  local submit_log submit_args=(
    --config "$CONFIG_FILE" --user_command "$user_command"
    --job_name "$job_name" --description "$description"
  )
  [ -n "$USER_IMAGE_URL" ] && submit_args+=(--user_image_url "$USER_IMAGE_URL")
  submit_log=$(mktemp /tmp/ma_submit_XXXXXX.log)
  if (cd "$SUBMIT_DIR" && python3 "$SUBMIT_PY" "${submit_args[@]}") 2>&1 | tee "$submit_log"; then
    python3 "${SUBMIT_DIR}/record_ma_job.py" --append --job-type eval --status submitted \
      --ma-job-name "$job_name" --run-id "$run_id" --arch "$model_arch" --algorithm base \
      --eval-benches "$benches" --submit-script "Scripts/eval_resubmit_four_failed_20260709.sh" \
      --parse-submit-output "$submit_log" --notes "fix resubmit ${model_name} ${benches}" || true
  fi
  rm -f "$submit_log"
}

submit_probe() {
  local model_name="$1"
  local model_path="${MODEL_PATH[$model_name]}" model_arch="${MODEL_ARCH[$model_name]}"
  local obs_eval_id
  obs_eval_id="$(build_pretrained_eval_root_name "$(short_model_tag "$model_name")")"
  local run_id="$RUN_ID_PROBE"
  local run_root="/home/ma-user/work/cxw/AFBM/logs/eval_runs/${run_id}"
  local job_name description user_command

  job_name="$(build_ma_base_eval_job_name "$run_id" "$model_name" "vllm_probe")"
  description="$(build_ma_eval_description base "$run_id" "$model_name" "vllm_probe")"

  user_command="cd \${MA_WORKING_DIR:-/home/ma-user/work/cxw/AFBM/Scripts}"
  if [ "$FETCH_MODEL_CKPT" = "1" ]; then
    user_command="${user_command} && OBS_MODEL_BASE=${OBS_MODEL_BASE} MODEL_CKPT_DIR=/home/ma-user/work/cxw/model_ckpt ARCH=${model_arch} bash ma_fetch_model_ckpt.sh"
  fi
  user_command="${user_command} && PROJECT_DIR=/home/ma-user/work/cxw/AFBM RUN_ID=${run_id} RUN_ROOT=${run_root} MODEL_NAME=${model_name} EVAL_MODEL=${model_path} EVAL_ARCH=${model_arch} EVAL_NPUS=${EVAL_NPUS_PROBE} EVALSCOPE_TP=${EVALSCOPE_TP} EVAL_BASE_MODEL=1 UPLOAD_TO_OBS=true UPLOAD_EACH_BENCH=true OBS_OUTPUT_BASE=${OBS_OUTPUT_BASE} RUN_TAG=${obs_eval_id} OBS_EVAL_ID=${obs_eval_id} bash eval_vllm_probe.sh"

  echo ""
  echo "=== probe ${model_name} | ${run_id} ==="
  echo "job_name: ${job_name}"
  [ "$DRY_RUN" = "1" ] && return 0

  local submit_log submit_args=(
    --config "$CONFIG_FILE" --user_command "$user_command"
    --job_name "$job_name" --description "$description"
  )
  [ -n "$USER_IMAGE_URL" ] && submit_args+=(--user_image_url "$USER_IMAGE_URL")
  submit_log=$(mktemp /tmp/ma_submit_XXXXXX.log)
  if (cd "$SUBMIT_DIR" && python3 "$SUBMIT_PY" "${submit_args[@]}") 2>&1 | tee "$submit_log"; then
    python3 "${SUBMIT_DIR}/record_ma_job.py" --append --job-type eval --status submitted \
      --ma-job-name "$job_name" --run-id "$run_id" --arch "$model_arch" --algorithm base \
      --eval-benches "vllm_probe" --submit-script "Scripts/eval_resubmit_four_failed_20260709.sh" \
      --parse-submit-output "$submit_log" --notes "fix resubmit vllm_probe ${model_name}" || true
  fi
  rm -f "$submit_log"
}

echo ">>> [eval_resubmit_four_failed_20260709] dry_run=${DRY_RUN}"

# 1) f5bc0f0a: ds16b gsm8k
submit_suite "DeepSeek-MoE-16B" "gsm8k" "0" "$RUN_ID_GAPS" "$EVAL_NPUS_FULL"
[ "$DRY_RUN" = "1" ] || sleep "$SUBMIT_DELAY"

# 2) 6e61be60: ds16b livebench (needs vLLM)
submit_suite "DeepSeek-MoE-16B" "livebench" "1" "$RUN_ID_GAPS" "$EVAL_NPUS_FULL"
[ "$DRY_RUN" = "1" ] || sleep "$SUBMIT_DELAY"

# 3) 0fa5a9b3: moon vllm_probe
submit_probe "Moonlight-16B-A3B"
[ "$DRY_RUN" = "1" ] || sleep "$SUBMIT_DELAY"

# 4) 9f96d1f0: moon numina
submit_suite "Moonlight-16B-A3B" "numina" "0" "$RUN_ID_NUMINA" "$EVAL_NPUS_NUMINA"

echo ">>> [eval_resubmit_four_failed_20260709] done"
