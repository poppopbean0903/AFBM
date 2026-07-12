#!/usr/bin/env bash
# 2026-07-10: after log review
#   - livebench/vllm: same start_vllm_server as probe; dump server log on fail; probe NPUs=0,1
#   - gsm8k: 8-shot (paper EM); resubmit MoE
#   - gpqa: switch to lm-eval gpqa_diamond_zeroshot (loglikelihood) for base
# Jobs:
#   1) DeepSeek-MoE-16B vllm_probe
#   2) DeepSeek-MoE-16B livebench (NPUs=0,1 like probe)
#   3) Moonlight-16B-A3B livebench (known-good vLLM path)
#   4) DeepSeek-MoE-16B gsm8k (8-shot)
#   5) three-model gpqa (ll zeroshot)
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
EVALSCOPE_TP="${EVALSCOPE_TP:-2}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-1}"
LOG_FILE="${LOG_FILE:-${PROJECT_DIR}/logs/eval_resubmit_vllm_gsm8k_gpqa_20260710.log}"

RUN_ID_PROBE="${RUN_ID_PROBE:-vllm_probe_20260710}"
RUN_ID_LB="${RUN_ID_LB:-pretrained_livebench_20260710}"
RUN_ID_GSM="${RUN_ID_GSM:-pretrained_gsm8k_8shot_20260710}"
RUN_ID_GPQA="${RUN_ID_GPQA:-three_model_gpqa_ll_20260710}"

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
  echo ">>> upload Scripts+Eval+submit_training/obs_paths (incremental force) -> ${OBS_DIR}"
  python3 "$MOX_UPLOAD_PY" --local_path "${PROJECT_DIR}/Scripts" --obs_path "${OBS_DIR}Scripts" --force \
    --exclude __pycache__ .cache kernel_meta
  python3 "$MOX_UPLOAD_PY" --local_path "${PROJECT_DIR}/Eval" --obs_path "${OBS_DIR}Eval" --force \
    --exclude __pycache__ .cache .pytest_cache LiveBench NUMINA aimo-progress-prize results
  # runtime Scripts source submit_training/obs_paths.sh; partial upload must include it
  python3 "$MOX_UPLOAD_PY" --local_path "${PROJECT_DIR}/submit_training/obs_paths.sh" \
    --obs_path "${OBS_DIR}submit_training/obs_paths.sh" --force
  python3 "$MOX_UPLOAD_PY" --local_path "${PROJECT_DIR}/submit_training/obs_paths.py" \
    --obs_path "${OBS_DIR}submit_training/obs_paths.py" --force
fi

_submit() {
  local model_name="$1" benches="$2" vllm_eval="$3" run_id="$4" eval_npus="$5"
  local extra_env="${6:-}"
  local model_path="${MODEL_PATH[$model_name]}" model_arch="${MODEL_ARCH[$model_name]}"
  local obs_eval_id run_root job_name description user_command
  obs_eval_id="$(build_pretrained_eval_root_name "$(short_model_tag "$model_name")")"
  run_root="/home/ma-user/work/cxw/AFBM/logs/eval_runs/${run_id}"
  job_name="$(build_ma_base_eval_job_name "$run_id" "$model_name" "$benches")"
  description="$(build_ma_eval_description base "$run_id" "$model_name" "$benches")"

  user_command="cd \${MA_WORKING_DIR:-/home/ma-user/work/cxw/AFBM/Scripts}"
  if [ "$FETCH_MODEL_CKPT" = "1" ]; then
    user_command="${user_command} && OBS_MODEL_BASE=${OBS_MODEL_BASE} MODEL_CKPT_DIR=/home/ma-user/work/cxw/model_ckpt ARCH=${model_arch} bash ma_fetch_model_ckpt.sh"
  fi
  if [ "$FETCH_EVAL_DATASETS" = "1" ] && [ "$benches" != "vllm_probe" ]; then
    user_command="${user_command} && OBS_EVAL_DATA_BASE=${OBS_EVAL_DATA_BASE} bash ma_fetch_eval_datasets.sh"
  fi

  if [ "$benches" = "vllm_probe" ]; then
    user_command="${user_command} && PROJECT_DIR=/home/ma-user/work/cxw/AFBM RUN_ID=${run_id} RUN_ROOT=${run_root} MODEL_NAME=${model_name} EVAL_MODEL=${model_path} EVAL_ARCH=${model_arch} EVAL_NPUS=${eval_npus} EVALSCOPE_TP=${EVALSCOPE_TP} EVAL_BASE_MODEL=1 UPLOAD_TO_OBS=true UPLOAD_EACH_BENCH=true OBS_OUTPUT_BASE=${OBS_OUTPUT_BASE} RUN_TAG=${obs_eval_id} OBS_EVAL_ID=${obs_eval_id} bash eval_vllm_probe.sh"
  else
    user_command="${user_command} && PROJECT_DIR=/home/ma-user/work/cxw/AFBM RUN_ID=${run_id} RUN_ROOT=${run_root} MODEL_NAME=${model_name} EVAL_MODEL=${model_path} EVAL_ARCH=${model_arch} BENCHES='${benches}' EVAL_NPUS=${eval_npus} EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE} EVAL_BASE_MODEL=1 VLLM_EVAL=${vllm_eval} EVALSCOPE_TP=${EVALSCOPE_TP} EVAL_RESUME=0 UPLOAD_TO_OBS=true UPLOAD_EACH_BENCH=true OBS_OUTPUT_BASE=${OBS_OUTPUT_BASE} RUN_TAG=${obs_eval_id} OBS_EVAL_ID=${obs_eval_id} ${extra_env} bash eval_model_suite.sh"
  fi

  echo ""
  echo "=== ${model_name} | ${benches} | VLLM=${vllm_eval} | ${run_id} | npus=${eval_npus} ==="
  echo "job_name: ${job_name}"
  [ "$DRY_RUN" = "1" ] && return 0

  local submit_log submit_args=(
    --config "$CONFIG_FILE" --user_command "$user_command"
    --job_name "$job_name" --description "$description"
  )
  [ -n "$USER_IMAGE_URL" ] && submit_args+=(--user_image_url "$USER_IMAGE_URL")
  submit_log=$(mktemp /tmp/ma_submit_XXXXXX.log)
  (cd "$SUBMIT_DIR" && python3 "$SUBMIT_PY" "${submit_args[@]}") 2>&1 | tee "$submit_log"
  python3 "${SUBMIT_DIR}/record_ma_job.py" --append --job-type eval --status submitted \
    --ma-job-name "$job_name" --run-id "$run_id" --arch "$model_arch" --algorithm base \
    --eval-benches "$benches" --submit-script "Scripts/eval_resubmit_vllm_gsm8k_gpqa_20260710.sh" \
    --obs-output-path "${OBS_OUTPUT_BASE}/eval_results/${obs_eval_id}/" \
    --parse-submit-output "$submit_log" --notes "20260710 fix ${benches} ${model_name}" || true
  rm -f "$submit_log"
  sleep "$SUBMIT_DELAY"
}

echo ">>> [eval_resubmit_vllm_gsm8k_gpqa_20260710] dry_run=${DRY_RUN}"

# 1) MoE vLLM probe (diagnose DeepseekForCausalLM on Ascend)
_submit "DeepSeek-MoE-16B" "vllm_probe" 1 "$RUN_ID_PROBE" "$EVAL_NPUS_PROBE"

# 2) LiveBench with probe-aligned NPUs
_submit "DeepSeek-MoE-16B" "livebench" 1 "$RUN_ID_LB" "$EVAL_NPUS_PROBE"
_submit "Moonlight-16B-A3B" "livebench" 1 "$RUN_ID_LB" "$EVAL_NPUS_PROBE"

# 3) MoE GSM8K 8-shot (paper protocol)
_submit "DeepSeek-MoE-16B" "gsm8k" 0 "$RUN_ID_GSM" "$EVAL_NPUS_FULL" "GSM8K_NUM_FEWSHOT=8"

# 4) GPQA loglikelihood zeroshot — three models
_submit "DeepSeek-MoE-16B" "gpqa" 0 "$RUN_ID_GPQA" "$EVAL_NPUS_FULL"
_submit "DeepSeek-V2-Lite" "gpqa" 0 "$RUN_ID_GPQA" "$EVAL_NPUS_FULL"
_submit "Moonlight-16B-A3B" "gpqa" 0 "$RUN_ID_GPQA" "$EVAL_NPUS_FULL"

echo ">>> done. log=${LOG_FILE}"
