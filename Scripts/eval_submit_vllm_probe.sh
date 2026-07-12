#!/usr/bin/env bash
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

RUN_ID="${RUN_ID:-vllm_probe_$(date +%Y%m%d_%H%M%S)}"
RUN_ROOT="${RUN_ROOT:-/home/ma-user/work/cxw/AFBM/logs/eval_runs/${RUN_ID}}"
BENCHES="vllm_probe"
EVAL_NPUS="${EVAL_NPUS:-0,1}"
EVALSCOPE_TP="${EVALSCOPE_TP:-2}"
DRY_RUN="${DRY_RUN:-1}"
USER_IMAGE_URL="${USER_IMAGE_URL:-yw-2030lab-extern/cxw_rl:v6_vllm2}"
SUBMIT_DELAY="${SUBMIT_DELAY:-5}"
UPLOAD_CODE="${UPLOAD_CODE:-true}"
FETCH_MODEL_CKPT="${FETCH_MODEL_CKPT:-1}"

MODEL_NAMES=("DeepSeek-MoE-16B" "DeepSeek-V2-Lite" "Moonlight-16B-A3B")
MODEL_PATHS=(
  "/home/ma-user/work/cxw/model_ckpt/DeepSeek-MoE-16B"
  "/home/ma-user/work/cxw/model_ckpt/DeepSeek-V2-Lite"
  "/home/ma-user/work/cxw/model_ckpt/Moonlight-16B-A3B"
)
MODEL_ARCHS=("ds" "ds_v2_lite" "kimi")

if [ "$UPLOAD_CODE" = "true" ] && [ "$DRY_RUN" != "1" ]; then
  MOX_UPLOAD_PY="${MOX_UPLOAD_PY:-/home/ma-user/work/cxw/download_data/mox_upload.py}"
  python3 "$MOX_UPLOAD_PY" --local_path "$PROJECT_DIR" --obs_path "$OBS_DIR" --force
fi

submit_one() {
  local model_name="$1" model_path="$2" model_arch="$3"
  local job_name description user_command obs_eval_id

  obs_eval_id="$(build_pretrained_eval_root_name "$(short_model_tag "$model_name")")"
  job_name="$(build_ma_base_eval_job_name "$RUN_ID" "$model_name" "$BENCHES")"
  description="$(build_ma_eval_description base "$obs_eval_id" "$model_name" "$BENCHES")"

  user_command="cd \${MA_WORKING_DIR:-/home/ma-user/work/cxw/AFBM/Scripts}"
  if [ "$FETCH_MODEL_CKPT" = "1" ]; then
    user_command="${user_command} && OBS_MODEL_BASE=${OBS_MODEL_BASE} MODEL_CKPT_DIR=/home/ma-user/work/cxw/model_ckpt ARCH=${model_arch} bash ma_fetch_model_ckpt.sh"
  fi
  user_command="${user_command} && PROJECT_DIR=/home/ma-user/work/cxw/AFBM RUN_ID=${RUN_ID} RUN_ROOT=${RUN_ROOT} MODEL_NAME=${model_name} EVAL_MODEL=${model_path} EVAL_ARCH=${model_arch} EVAL_NPUS=${EVAL_NPUS} EVALSCOPE_TP=${EVALSCOPE_TP} EVAL_BASE_MODEL=1 UPLOAD_TO_OBS=true UPLOAD_EACH_BENCH=true OBS_OUTPUT_BASE=${OBS_OUTPUT_BASE} RUN_TAG=${obs_eval_id} OBS_EVAL_ID=${obs_eval_id} bash eval_vllm_probe.sh"

  echo "=== ${model_name} ==="
  echo "job_name: ${job_name}"
  echo "obs_out : ${OBS_OUTPUT_BASE}/eval_results/${obs_eval_id}/"
  echo "command : ${user_command}"
  [ "$DRY_RUN" = "1" ] && return 0

  local submit_log submit_args=(
    --config "$CONFIG_FILE" --user_command "$user_command"
    --job_name "$job_name" --description "$description"
  )
  [ -n "$USER_IMAGE_URL" ] && submit_args+=(--user_image_url "$USER_IMAGE_URL")
  submit_log=$(mktemp /tmp/ma_submit_XXXXXX.log)
  (cd "$SUBMIT_DIR" && python3 "$SUBMIT_PY" "${submit_args[@]}") 2>&1 | tee "$submit_log"
  python3 "${SUBMIT_DIR}/record_ma_job.py" --append --job-type eval --status submitted \
    --ma-job-name "$job_name" --run-id "$RUN_ID" --arch "$model_arch" --algorithm base \
    --eval-benches "$BENCHES" --submit-script "Scripts/eval_submit_vllm_probe.sh" \
    --obs-output-path "${OBS_OUTPUT_BASE}/eval_results/${obs_eval_id}/" \
    --parse-submit-output "$submit_log" --notes "vLLM probe ${model_name}" || true
  rm -f "$submit_log"
}

echo ">>> [eval_submit_vllm_probe] run_id=${RUN_ID} dry_run=${DRY_RUN}"
for i in "${!MODEL_NAMES[@]}"; do
  submit_one "${MODEL_NAMES[$i]}" "${MODEL_PATHS[$i]}" "${MODEL_ARCHS[$i]}"
  [ "$DRY_RUN" = "1" ] || sleep "$SUBMIT_DELAY"
done
