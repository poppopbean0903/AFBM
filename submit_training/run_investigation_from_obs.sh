#!/bin/bash
# 提交 Investigation routing sweep 到 ModelArts (8×NPU)，并可选上传本地进度到 OBS 以便 resume
#
# 用法:
#   bash run_investigation_from_obs.sh --upload-only          # 仅上传本地 sweep 到 OBS
#   bash run_investigation_from_obs.sh                        # 上传代码+进度后提交作业
#   RUN_TAG=inv-sweep-v2l SWEEP_LAYERS=8 bash run_investigation_from_obs.sh
#   DRY_RUN=1 bash run_investigation_from_obs.sh
#
set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

SCRIPT_DIR="$PWD"
LOCAL_DIR="/home/ma-user/work/cxw/AFBM"
# shellcheck source=obs_paths.sh
source "${SCRIPT_DIR}/obs_paths.sh"
BASE_CONFIG_FILE="modelarts_config_train_dist.json"

# ============ 默认参数 ============
RUN_TAG="${RUN_TAG:-inv-sweep-v2l}"

ARCH="${ARCH:-ds_v2_lite}"
MODEL_CKPT_DIR="${MODEL_CKPT_DIR:-/home/ma-user/work/cxw/model_ckpt}"
EVAL_NPUS="${EVAL_NPUS:-0,1,2,3,4,5,6,7}"
SWEEP_LAYERS="${SWEEP_LAYERS:-8}"
SWEEP_ALPHAS="${SWEEP_ALPHAS:-0.3}"
EVAL_TASKS="${EVAL_TASKS:-mmlu,gsm8k}"
LIMIT="${LIMIT:-500}"
UPLOAD_CODE="${UPLOAD_CODE:-true}"
UPLOAD_STATE="${UPLOAD_STATE:-true}"
UPLOAD_TO_OBS="${UPLOAD_TO_OBS:-true}"
DEBUG_MODE="${DEBUG_MODE:-false}"
DRY_RUN="${DRY_RUN:-false}"
UPLOAD_ONLY="${UPLOAD_ONLY:-false}"
DESCRIPTION="${DESCRIPTION:-Investigation routing sweep ${RUN_TAG}}"

MA_WORKING_DIR="/home/ma-user/work/cxw/AFBM/Scripts"
MA_PROJECT_DIR="/home/ma-user/work/cxw/AFBM"
LOCAL_SWEEP_DIR="${LOCAL_DIR}/Investigation/results/sweep"
MA_JOB_NAME="inv-${RUN_TAG}"
[ "${#MA_JOB_NAME}" -gt 53 ] && MA_JOB_NAME="${MA_JOB_NAME:0:53}"

while [ $# -gt 0 ]; do
  case "$1" in
    --upload-only) UPLOAD_ONLY="true"; shift ;;
    --no-upload-code) UPLOAD_CODE="false"; shift ;;
    --no-upload-state) UPLOAD_STATE="false"; shift ;;
    --run-tag) RUN_TAG="$2"; shift 2 ;;
    --sweep-layers) SWEEP_LAYERS="$2"; shift 2 ;;
    --sweep-alphas) SWEEP_ALPHAS="$2"; shift 2 ;;
    --limit) LIMIT="$2"; shift 2 ;;
    --debug) DEBUG_MODE="true"; shift ;;
    -h|--help)
      sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1"; exit 1 ;;
  esac
done

MA_RUN_SCRIPT="${MA_PROJECT_DIR}/Scripts/ma_investigation_run.sh"

upload_code_to_obs() {
  echo "Upload code: ${LOCAL_DIR} -> ${OBS_DIR}"
  python3 "${MOX_UPLOAD_PY}" --local_path "${LOCAL_DIR}" --obs_path "${OBS_DIR}" --force
  python3 - <<PY
import moxing as mox
mox.file.set_auth(ak='HPUAEX8MXPRBJAVSAVSP', sk='p7Sz1Ua2tTx8GVao8ZLNPawXIAEW2IKOrk2nvU9u')
obs = "${OBS_DIR}Scripts/ma_investigation_run.sh"
assert mox.file.exists(obs), f"missing on OBS: {obs}"
print("verified:", obs)
PY
}

upload_state_to_obs() {
  echo "Upload local sweep state -> OBS (RUN_TAG=${RUN_TAG})"
  RUN_TAG="${RUN_TAG}" OBS_OUTPUT_BASE="${OBS_OUTPUT_BASE}" LOCAL_SWEEP_DIR="${LOCAL_SWEEP_DIR}" \
    bash "${LOCAL_DIR}/Scripts/ma_investigation_sync.sh" upload
}

if [ "${UPLOAD_CODE}" = "true" ]; then
  upload_code_to_obs
fi

if [ "${UPLOAD_STATE}" = "true" ]; then
  upload_state_to_obs
fi

if [ "${UPLOAD_ONLY}" = "true" ]; then
  echo "=== upload-only done (RUN_TAG=${RUN_TAG}) ==="
  RUN_TAG="${RUN_TAG}" OBS_OUTPUT_BASE="${OBS_OUTPUT_BASE}" LOCAL_SWEEP_DIR="${LOCAL_SWEEP_DIR}" \
    bash "${LOCAL_DIR}/Scripts/ma_investigation_sync.sh" status
  exit 0
fi

USER_COMMAND="ARCH=${ARCH} MODEL_CKPT_DIR=${MODEL_CKPT_DIR} OBS_MODEL_BASE=${OBS_MODEL_BASE} OBS_OUTPUT_BASE=${OBS_OUTPUT_BASE} RUN_TAG=${RUN_TAG} EVAL_NPUS=${EVAL_NPUS} SWEEP_LAYERS=${SWEEP_LAYERS} SWEEP_ALPHAS=${SWEEP_ALPHAS} EVAL_TASKS=${EVAL_TASKS} LIMIT=${LIMIT} UPLOAD_TO_OBS=${UPLOAD_TO_OBS} INVESTIGATION_WORKER_STAGGER_SEC=${INVESTIGATION_WORKER_STAGGER_SEC:-20} DATASETS=investigation bash ${MA_RUN_SCRIPT} # --stage investigation"

echo "RUN_TAG        : ${RUN_TAG}"
echo "OBS_MODEL_BASE : ${OBS_MODEL_BASE}"
echo "OBS sweep root : ${OBS_OUTPUT_BASE}/investigation/${RUN_TAG}/sweep/"
echo "Local sweep    : ${LOCAL_SWEEP_DIR}"
echo "MA job         : ${MA_JOB_NAME}"
echo "SWEEP_LAYERS   : ${SWEEP_LAYERS}  SWEEP_ALPHAS: ${SWEEP_ALPHAS}  LIMIT: ${LIMIT}"
echo "EVAL_NPUS      : ${EVAL_NPUS}"
echo "Command        : ${USER_COMMAND}"

if [ "${DRY_RUN}" = "true" ] || [ "${DRY_RUN}" = "1" ]; then
  echo "=== DRY_RUN: skip ModelArts submit ==="
  exit 0
fi

PYTHON_ARGS=(python3 modelarts_assign_tasks.py --config "${BASE_CONFIG_FILE}" --user_command "${USER_COMMAND}")
PYTHON_ARGS+=(--job_name "${MA_JOB_NAME}" --description "${DESCRIPTION}")
[ "${DEBUG_MODE}" = "true" ] && PYTHON_ARGS+=(--debug)

echo "Submit: ${PYTHON_ARGS[*]}"
"${PYTHON_ARGS[@]}"

echo "=== submitted. After job finishes, download resume state:"
echo "  RUN_TAG=${RUN_TAG} bash ${LOCAL_DIR}/Scripts/ma_investigation_sync.sh download"
