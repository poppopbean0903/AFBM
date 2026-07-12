#!/bin/bash
# AFBM train_dist.sh ModelArts 提交: 只训练+上传 SavedModels (默认 INLINE_EVAL=0)
#
# Usage:
#   bash run_training_train_dist.sh --datasets balanced_20k
#   bash run_training_train_dist.sh --datasets numina --algo DeepSeekV2_ASAMWR
#   DATASETS=balanced_20k ARCH=ds_v2_lite bash run_training_train_dist.sh
set -e

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_DIR="$PWD"
# shellcheck source=ma_job_tags.sh
source "${SCRIPT_DIR}/ma_job_tags.sh"

DATASETS="${DATASETS:-numina}"
ALGO="${ALGO:-}"
TRAIN_NPUS="${TRAIN_NPUS:-0,1,2,3,4,5,6,7}"
ARCH="${ARCH:-ds_v2_lite}"
MAX_LEN="${MAX_LEN:-512}"
EPOCHS="${EPOCHS:-3}"
MAX_STEPS="${MAX_STEPS:--1}"
LR="${LR:-1e-4}"
GLOBAL_BATCH="${GLOBAL_BATCH:-32}"
GRAD_ACC="${GRAD_ACC:-1}"
LORA_R="${LORA_R:-32}"
LORA_ALPHA="${LORA_ALPHA:-128}"
LORA_DROPOUT="${LORA_DROPOUT:-0.1}"
INLINE_EVAL="${INLINE_EVAL:-0}"
TRAIN_ROUTER_LORA="${TRAIN_ROUTER_LORA:-1}"
MODEL_CKPT_DIR="${MODEL_CKPT_DIR:-/home/ma-user/work/cxw/model_ckpt}"
DEBUG_MODE="${DEBUG_MODE:-false}"
UPLOAD_CODE="${UPLOAD_CODE:-true}"
UPLOAD_MODEL="${UPLOAD_MODEL:-true}"
UPLOAD_RESULTS="${UPLOAD_RESULTS:-true}"
DESCRIPTION="${DESCRIPTION:-}"
JOB_NAME="${JOB_NAME:-}"
AUTO_SUBMIT_EVAL="${AUTO_SUBMIT_EVAL:-0}"

ckpt_name_for_arch() {
  case "$1" in
    ds_v2_lite) echo "DeepSeek-V2-Lite" ;;
    ds)         echo "DeepSeek-MoE-16B" ;;
    kimi)       echo "Moonlight-16B-A3B" ;;
    *) echo "unknown"; return 1 ;;
  esac
}

while [ $# -gt 0 ]; do
  case "$1" in
    --datasets) DATASETS="$2"; shift 2 ;;
    --algo)     ALGO="$2";     shift 2 ;;
    --debug)    DEBUG_MODE="true"; shift ;;
    --no-upload) UPLOAD_CODE="false"; shift ;;
    --no-upload-model) UPLOAD_MODEL="false"; shift ;;
    --no-upload-results) UPLOAD_RESULTS="false"; shift ;;
    -h|--help)
      sed -n '2,10p' "$0"
      exit 0 ;;
    *) echo "unknown arg: $1"; exit 1 ;;
  esac
done

NPROC=$(echo "$TRAIN_NPUS" | awk -F, '{print NF}')
PER_DEVICE_BATCH=${PER_DEVICE_BATCH:-$(( GLOBAL_BATCH / (NPROC * GRAD_ACC) ))}
[ "$PER_DEVICE_BATCH" -lt 1 ] && PER_DEVICE_BATCH=1

BASE_CONFIG_FILE="modelarts_config_train_dist.json"
SHELL_SCRIPT="train_dist.sh"
MA_WORKING_DIR="/home/ma-user/work/cxw/AFBM/Scripts"
LOCAL_DIR="/home/ma-user/work/cxw/AFBM"
# shellcheck source=obs_paths.sh
source "${SCRIPT_DIR}/obs_paths.sh"
CKPT_NAME="$(ckpt_name_for_arch "$ARCH")"
LOCAL_MODEL="${MODEL_CKPT_DIR}/${CKPT_NAME}"
OBS_MODEL="${OBS_MODEL_BASE}/${CKPT_NAME}/"

MODEL_TAG=$(short_arch_tag "$ARCH")
ALGO_TAG=$(short_algo_tag "$ALGO")
DATA_TAG=$(sanitize_tag "${DATASETS//,/_}")
HPARAMS=$(build_hparams_tag "$LR" "$GLOBAL_BATCH" "$GRAD_ACC" "$EPOCHS" "$MAX_STEPS" "$MAX_LEN" "$LORA_R" "$LORA_ALPHA")
# Distinguish router-LoRA runs in TRAIN_TAG / OBS paths
case "${TRAIN_ROUTER_LORA}" in
  1|true|TRUE|yes|YES) HPARAMS="${HPARAMS}_rt1" ;;
esac
TRAIN_TAG=$(build_train_tag "$MODEL_TAG" "$ALGO_TAG" "$DATA_TAG" "$HPARAMS")
OBS_MODEL_REL=$(obs_saved_models_relpath "$MODEL_TAG" "$ALGO_TAG" "$DATA_TAG" "$HPARAMS")
# Short MA name so lr+gbs survive 64-char limit (+ timestamp); TRAIN_TAG stays full for OBS.
JOB_NAME="${JOB_NAME:-$(build_ma_short_train_job_name "$MODEL_TAG" "$ALGO_TAG" "$DATA_TAG" "$LR" "$GLOBAL_BATCH" "$EPOCHS")}"
case "${TRAIN_ROUTER_LORA}" in
  1|true|TRUE|yes|YES) JOB_NAME="${JOB_NAME}_rt1" ;;
esac
DESCRIPTION="${DESCRIPTION:-AFBM train data=${DATA_TAG} algo=${ALGO_TAG} ${HPARAMS} ${NPROC}NPU}"

upload_code_to_obs() {
  # Avoid full-tree force delete/list of 10G+ Dataset/Investigation on OBS.
  echo "Upload code (incremental, excludes): $LOCAL_DIR -> $OBS_DIR"
  python3 "$MOX_UPLOAD_PY" --local_path "$LOCAL_DIR" --obs_path "$OBS_DIR" --force \
    --exclude Investigation Output logs ascend_training_work_logs kernel_meta \
    hf_dataset canonical raw mixtures json_dataset Process_Results STAR Eval \
    .cache __pycache__ .git
  # Upload only the requested mixture (DATASETS may be a mixture name).
  MIX_LOCAL="${LOCAL_DIR}/Dataset/mixed_dataset/data/mixtures/${DATASETS}"
  if [ -d "$MIX_LOCAL" ]; then
    MIX_OBS="${OBS_DIR}Dataset/mixed_dataset/data/mixtures/${DATASETS}/"
    echo "Upload mixture: $MIX_LOCAL -> $MIX_OBS"
    python3 "$MOX_UPLOAD_PY" --local_path "${MIX_LOCAL%/}/" --obs_path "${MIX_OBS}" --force
  fi
}

upload_model_to_obs() {
  [ -d "$LOCAL_MODEL" ] || { echo "!!! local model not found: $LOCAL_MODEL"; exit 1; }
  [ -f "$LOCAL_MODEL/config.json" ] || { echo "!!! invalid model dir (no config.json): $LOCAL_MODEL"; exit 1; }
  echo "Upload model (force overwrite): $LOCAL_MODEL -> $OBS_MODEL"
  python3 "$MOX_UPLOAD_PY" \
    --local_path "${LOCAL_MODEL%/}/" \
    --obs_path "${OBS_MODEL%/}/" \
    --force
}

[ "$UPLOAD_CODE" = "true" ] && upload_code_to_obs
[ "$UPLOAD_MODEL" = "true" ] && upload_model_to_obs

USER_COMMAND="cd \${MA_WORKING_DIR:-${MA_WORKING_DIR}} && OBS_MODEL_BASE=${OBS_MODEL_BASE} ARCH=${ARCH} MODEL_CKPT_DIR=${MODEL_CKPT_DIR} bash ma_fetch_model_ckpt.sh && TRAIN_NPUS=${TRAIN_NPUS} ARCH=${ARCH} MODEL_CKPT_DIR=${MODEL_CKPT_DIR} DATASETS=${DATASETS} SAVED_MODELS_ROOT=/cache/SavedModels OBS_OUTPUT_BASE=${OBS_OUTPUT_BASE} RUN_TAG=${TRAIN_TAG} TRAIN_TAG=${TRAIN_TAG} OBS_MODEL_REL=${OBS_MODEL_REL} OBS_EVAL_ID=${TRAIN_TAG} UPLOAD_TO_OBS=${UPLOAD_RESULTS} INLINE_EVAL=${INLINE_EVAL}"
[ -n "$ALGO" ] && USER_COMMAND="${USER_COMMAND} ALGO=${ALGO}"
USER_COMMAND="${USER_COMMAND} MAX_LEN=${MAX_LEN} LR=${LR} EPOCHS=${EPOCHS} MAX_STEPS=${MAX_STEPS} GRAD_ACC=${GRAD_ACC} GLOBAL_BATCH=${GLOBAL_BATCH} PER_DEVICE_BATCH=${PER_DEVICE_BATCH} LORA_R=${LORA_R} LORA_ALPHA=${LORA_ALPHA} LORA_DROPOUT=${LORA_DROPOUT} TRAIN_ROUTER_LORA=${TRAIN_ROUTER_LORA}"
for _v in GROUP_BY_LENGTH GRAD_CKPT REF ASAMR_MODE ASAMR_RHO ASAMR_TAU DATA_SOURCE MOE_METRICS_STEPS MOE_EVAL_MAX_SAMPLES LOGGING_STEPS; do
  if [ -n "${!_v:-}" ]; then
    USER_COMMAND="${USER_COMMAND} ${_v}=${!_v}"
  fi
done
USER_COMMAND="${USER_COMMAND} bash ${SHELL_SCRIPT}"

echo "Model    : $LOCAL_MODEL"
echo "OBS model: $OBS_MODEL"
echo "TRAIN_TAG: $TRAIN_TAG"
echo "OBS SavedModels : ${OBS_OUTPUT_BASE}/${OBS_MODEL_REL}/model/"
echo "OBS eval_results: ${OBS_OUTPUT_BASE}/eval_results/${TRAIN_TAG}/"
echo "Datasets : $DATASETS"
echo "Algo     : ${ALGO:-<SFT>}"
echo "Hparams  : $HPARAMS (gbs=${GLOBAL_BATCH} pdb=${PER_DEVICE_BATCH} ga=${GRAD_ACC})"
echo "NPUs     : train=$TRAIN_NPUS ($NPROC cards)"
echo "Job      : $JOB_NAME"
echo "Command  : $USER_COMMAND"
echo "After train, submit eval with:"
echo "  bash ${SCRIPT_DIR}/submit_eval_groups.sh --train-tag ${TRAIN_TAG}"

PYTHON_ARGS=(python3 modelarts_assign_tasks.py --config "$BASE_CONFIG_FILE" --user_command "$USER_COMMAND")
PYTHON_ARGS+=(--job_name "$JOB_NAME" --description "$DESCRIPTION")
[ "$DEBUG_MODE" = "true" ] && PYTHON_ARGS+=(--debug)

RECORD_PY="${SCRIPT_DIR}/record_ma_job.py"
SUBMIT_LOG=$(mktemp /tmp/ma_submit_XXXXXX.log)
echo "Submit: ${PYTHON_ARGS[*]}"
if "${PYTHON_ARGS[@]}" 2>&1 | tee "$SUBMIT_LOG"; then
  SUBMIT_RC=0
else
  SUBMIT_RC=$?
fi

if [ "$SUBMIT_RC" -eq 0 ]; then
  python3 "$RECORD_PY" --append \
    --job-type train --status submitted \
    --ma-job-name "$JOB_NAME" --run-tag "$TRAIN_TAG" \
    --arch "$ARCH" --algorithm "${ALGO:-SFT}" \
    --train-datasets "$DATASETS" --eval-benches "" \
    --aspect "" \
    --obs-model-path "${OBS_OUTPUT_BASE}/${OBS_MODEL_REL}/model/" \
    --obs-output-path "${OBS_OUTPUT_BASE}/eval_results/${TRAIN_TAG}/" \
    --submit-script "submit_training/run_training_train_dist.sh" \
    --parse-submit-output "$SUBMIT_LOG" \
    --notes "${DESCRIPTION}" \
    || echo "[warn] record_ma_job failed"
fi
rm -f "$SUBMIT_LOG"
[ "$SUBMIT_RC" -ne 0 ] && exit "$SUBMIT_RC"

if [ "$AUTO_SUBMIT_EVAL" = "1" ]; then
  echo "[info] AUTO_SUBMIT_EVAL=1: eval submit after train completes must be run manually once model is on OBS:"
  echo "  bash ${SCRIPT_DIR}/submit_eval_groups.sh --train-tag ${TRAIN_TAG}"
fi
