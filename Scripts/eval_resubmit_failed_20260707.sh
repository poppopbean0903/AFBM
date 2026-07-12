#!/usr/bin/env bash
# Resubmit failed eval jobs from 20260707 (logs + screenshot homologous jobs).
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

RUN_ID_GAPS="${RUN_ID_GAPS:-pretrained_gaps_20260707_resubmit}"
RUN_ID_MPRO="${RUN_ID_MPRO:-mmlu_pro_only_20260707_v3_resubmit}"
RUN_ROOT_GAPS="${RUN_ROOT_GAPS:-/home/ma-user/work/cxw/AFBM/logs/eval_runs/${RUN_ID_GAPS}}"
RUN_ROOT_MPRO="${RUN_ROOT_MPRO:-/home/ma-user/work/cxw/AFBM/logs/eval_runs/${RUN_ID_MPRO}}"
EVAL_NPUS="${EVAL_NPUS:-0,1,2,3,4,5,6,7}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-1}"
EVALSCOPE_TP="${EVALSCOPE_TP:-2}"
DRY_RUN="${DRY_RUN:-1}"
USER_IMAGE_URL="${USER_IMAGE_URL:-yw-2030lab-extern/cxw_rl:v6_vllm2}"
SUBMIT_DELAY="${SUBMIT_DELAY:-8}"
UPLOAD_CODE="${UPLOAD_CODE:-true}"
FETCH_MODEL_CKPT="${FETCH_MODEL_CKPT:-1}"
FETCH_EVAL_DATASETS="${FETCH_EVAL_DATASETS:-1}"
LOG_FILE="${LOG_FILE:-${PROJECT_DIR}/logs/eval_resubmit_failed_20260707.log}"

declare -A MODEL_PATH MODEL_ARCH
MODEL_PATH[DeepSeek-MoE-16B]="/home/ma-user/work/cxw/model_ckpt/DeepSeek-MoE-16B"
MODEL_PATH[DeepSeek-V2-Lite]="/home/ma-user/work/cxw/model_ckpt/DeepSeek-V2-Lite"
MODEL_PATH[Moonlight-16B-A3B]="/home/ma-user/work/cxw/model_ckpt/Moonlight-16B-A3B"
MODEL_ARCH[DeepSeek-MoE-16B]="ds"
MODEL_ARCH[DeepSeek-V2-Lite]="ds_v2_lite"
MODEL_ARCH[Moonlight-16B-A3B]="kimi"

exec > >(tee -a "$LOG_FILE") 2>&1

if [ "$UPLOAD_CODE" = "true" ] && [ "$DRY_RUN" != "1" ]; then
  MOX_UPLOAD_PY="${MOX_UPLOAD_PY:-/home/ma-user/work/cxw/download_data/mox_upload.py}"
  echo ">>> upload code -> ${OBS_DIR}"
  python3 "$MOX_UPLOAD_PY" --local_path "$PROJECT_DIR" --obs_path "$OBS_DIR" --force
fi

submit_gap() {
  local model_name="$1" benches="$2" vllm_eval="$3"
  local run_id="$4" run_root="$5"
  local model_path="${MODEL_PATH[$model_name]}" model_arch="${MODEL_ARCH[$model_name]}"
  local obs_eval_id
  obs_eval_id="$(build_pretrained_eval_root_name "$(short_model_tag "$model_name")")"
  local job_name description user_command bench_tag

  job_name="$(build_ma_base_eval_job_name "$run_id" "$model_name" "$benches")"
  description="$(build_ma_eval_description base "$run_id" "$model_name" "$benches")"
  bench_tag="$(build_bench_tag "$benches")"

  user_command="cd \${MA_WORKING_DIR:-/home/ma-user/work/cxw/AFBM/Scripts}"
  if [ "$FETCH_MODEL_CKPT" = "1" ]; then
    user_command="${user_command} && OBS_MODEL_BASE=${OBS_MODEL_BASE} MODEL_CKPT_DIR=/home/ma-user/work/cxw/model_ckpt ARCH=${model_arch} bash ma_fetch_model_ckpt.sh"
  fi
  if [ "$FETCH_EVAL_DATASETS" = "1" ]; then
    user_command="${user_command} && OBS_EVAL_DATA_BASE=${OBS_EVAL_DATA_BASE} bash ma_fetch_eval_datasets.sh"
  fi
  user_command="${user_command} && PROJECT_DIR=/home/ma-user/work/cxw/AFBM RUN_ID=${run_id} RUN_ROOT=${run_root} MODEL_NAME=${model_name} EVAL_MODEL=${model_path} EVAL_ARCH=${model_arch} BENCHES='${benches}' EVAL_NPUS=${EVAL_NPUS} EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE} EVAL_BASE_MODEL=1 VLLM_EVAL=${vllm_eval} EVALSCOPE_TP=${EVALSCOPE_TP} UPLOAD_TO_OBS=true UPLOAD_EACH_BENCH=true OBS_OUTPUT_BASE=${OBS_OUTPUT_BASE} RUN_TAG=${obs_eval_id} OBS_EVAL_ID=${obs_eval_id} bash eval_model_suite.sh"

  echo ""
  echo "=== ${model_name} | ${benches} | VLLM=${vllm_eval} | run=${run_id} ==="
  echo "job_name : ${job_name}"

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
      --eval-benches "$benches" --submit-script "Scripts/eval_resubmit_failed_20260707.sh" \
      --parse-submit-output "$submit_log" --notes "resubmit ${model_name} ${benches}" || true
  fi
  rm -f "$submit_log"
}

submit_mpro() {
  local model_name="$1"
  submit_gap "$model_name" "mmlu_pro" "0" "$RUN_ID_MPRO" "$RUN_ROOT_MPRO"
}

echo ">>> [eval_resubmit_failed_20260707] dry_run=${DRY_RUN} gaps=${RUN_ID_GAPS} mpro=${RUN_ID_MPRO}"

# mmlu_pro (66c5b25c v2lite, 50b0af20 ds16b)
submit_mpro "DeepSeek-V2-Lite"
[ "$DRY_RUN" = "1" ] || sleep "$SUBMIT_DELAY"
submit_mpro "DeepSeek-MoE-16B"
[ "$DRY_RUN" = "1" ] || sleep "$SUBMIT_DELAY"

# pretrained_gaps: livebench (637d330f v2lite, be2f2fb1 moon)
submit_gap "DeepSeek-V2-Lite" "livebench" "1" "$RUN_ID_GAPS" "$RUN_ROOT_GAPS"
[ "$DRY_RUN" = "1" ] || sleep "$SUBMIT_DELAY"
submit_gap "Moonlight-16B-A3B" "livebench" "1" "$RUN_ID_GAPS" "$RUN_ROOT_GAPS"
[ "$DRY_RUN" = "1" ] || sleep "$SUBMIT_DELAY"

# pretrained_gaps: humaneval mbpp (7003f50a moon)
submit_gap "Moonlight-16B-A3B" "humaneval mbpp" "0" "$RUN_ID_GAPS" "$RUN_ROOT_GAPS"

echo ">>> [eval_resubmit_failed_20260707] done"
