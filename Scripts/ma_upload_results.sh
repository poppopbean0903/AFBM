#!/bin/bash
# ModelArts 作业: 上传微调模型与/或评测结果到 OBS
# UPLOAD_PHASE=model|eval|all  (默认 all)
set -e

UPLOAD_TO_OBS=${UPLOAD_TO_OBS:-true}
UPLOAD_PHASE=${UPLOAD_PHASE:-all}
OBS_OUTPUT_BASE=${OBS_OUTPUT_BASE:-obs://yw-2030-extern/Partner_Huang/CXW_WORK/AFBM/outputs}
RUN_TAG=${RUN_TAG:-${MA_VJ_NAME:-$(date +%Y%m%d_%H%M%S)}}

[ "$UPLOAD_TO_OBS" = "true" ] || { echo ">>> [ma_upload] skip (UPLOAD_TO_OBS=$UPLOAD_TO_OBS)"; exit 0; }

case "$UPLOAD_PHASE" in
  model|eval|all) ;;
  *) echo "!!! [ma_upload] unknown UPLOAD_PHASE=$UPLOAD_PHASE (model|eval|all)"; exit 1 ;;
esac

SAVED_MODELS_ROOT=${SAVED_MODELS_ROOT:-/cache/SavedModels}
EVAL_MODEL=${EVAL_MODEL:-}
RESULT_ROOT=${RESULT_ROOT:-}
LORA_CKPT_DIR=${LORA_CKPT_DIR:-}

_has_saved_models() {
  [ -d "$SAVED_MODELS_ROOT" ] && [ -n "$(ls -A "$SAVED_MODELS_ROOT" 2>/dev/null)" ]
}

_want_model=0; _want_eval=0
case "$UPLOAD_PHASE" in
  model) _want_model=1 ;;
  eval)  _want_eval=1 ;;
  all)   _want_model=1; _want_eval=1 ;;
esac

if [ "$_want_model" = 0 ] && [ "$_want_eval" = 0 ]; then
  echo ">>> [ma_upload] nothing to upload (phase=$UPLOAD_PHASE)"
  exit 0
fi
if [ "$_want_model" = 1 ] && [ -z "$EVAL_MODEL" ] && [ -z "$LORA_CKPT_DIR" ] && ! _has_saved_models; then
  echo ">>> [ma_upload] skip model phase: nothing to upload"
  [ "$_want_eval" = 0 ] && exit 0
fi
if [ "$_want_eval" = 1 ] && [ -z "$RESULT_ROOT" ]; then
  echo ">>> [ma_upload] skip eval phase: RESULT_ROOT empty"
  [ "$_want_model" = 0 ] && exit 0
fi

OBS_RUN="${OBS_OUTPUT_BASE%/}/${RUN_TAG}/"
echo ">>> [ma_upload] phase=$UPLOAD_PHASE RUN_TAG=$RUN_TAG -> $OBS_RUN"

python3 << EOF
import os, sys

try:
    import moxing as mox
except ImportError:
    print(">>> [ma_upload] moxing not available, skip")
    sys.exit(0)

phase = "${UPLOAD_PHASE}"
obs_run = "${OBS_RUN}".rstrip("/") + "/"


def upload_dir(local_path, obs_path, label):
    local_path = local_path.rstrip("/")
    obs_path = obs_path.rstrip("/") + "/"
    if not local_path or not os.path.isdir(local_path):
        print(f">>> [ma_upload] skip {label}: missing {local_path}")
        return
    print(f">>> [ma_upload] {label}: {local_path} -> {obs_path}")
    try:
        mox.file.copy_parallel(local_path + "/", obs_path, threads=16)
    except Exception as e:
        print(f">>> [ma_upload] copy_parallel failed ({e}), fallback to copy")
        mox.file.copy(local_path + "/", obs_path)
    print(f">>> [ma_upload] {label} done")


if phase in ("model", "all"):
    upload_dir("${EVAL_MODEL}", obs_run + "model", "eval_model")
    upload_dir("${LORA_CKPT_DIR}", obs_run + "lora_ckpt", "lora_ckpt")
    upload_dir("${SAVED_MODELS_ROOT}", obs_run + "SavedModels", "saved_models")

if phase in ("eval", "all"):
    upload_dir("${RESULT_ROOT}", obs_run + "eval_results", "eval_results")

print(f">>> [ma_upload] phase {phase} done: {obs_run}")
EOF
