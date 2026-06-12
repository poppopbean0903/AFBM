#!/bin/bash
# AFBM train_dist.sh ModelArts 提交: SFT(8卡) -> LoRA merge -> benchmark 评测
#
# Usage:
#   bash run_training_train_dist.sh
#   bash run_training_train_dist.sh --datasets numina --algo DeepSeekV2_ASAMWR --aspect math
#   DATASETS=flan,numina,glue ALGO= ASPECT=multi-domain bash run_training_train_dist.sh
#
# 实验参数 (命令行 / 环境变量):
#   --datasets / DATASETS   训练数据, 逗号分隔 (flan,numina,glue)
#   --algo     / ALGO        路由算法; 空=纯 SFT
#   --aspect   / ASPECT      评测大类: multi-domain | code | math | all; 默认 math
#   --benches  / BENCHES     自定义 benchmark 列表 (空格分隔, 优先于 ASPECT)
set -e

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

sanitize_tag() {
  echo "$1" | tr ' ,' '_+' | tr '[:upper:]' '[:lower:]' | sed -E 's/_+/_/g; s/^_//; s/_$//'
}

short_algo_tag() {
  local a
  a=$(sanitize_tag "${1:-sft}")
  case "$a" in
    deepseekv2_asamwr) echo "asamwr" ;;
    *) echo "$a" ;;
  esac
}

aspect_eval_tag() {
  case "$1" in
    multi-domain|multidomain|multi_domain|general) echo "md" ;;
    math)  echo "math" ;;
    code)  echo "code" ;;
    all)   echo "all11" ;;
    *)     echo "$(sanitize_tag "$1" | cut -c1-8)" ;;
  esac
}

short_arch_tag() {
  case "$1" in
    ds_v2_lite) echo "v2l" ;;
    ds)         echo "ds16b" ;;
    kimi)       echo "kimi" ;;
    *)          echo "$(sanitize_tag "$1" | cut -c1-6)" ;;
  esac
}

# ModelArts job name <=64 chars; assign script appends _MMDDHHMMSS (11 chars)
MAX_JOB_BASE_LEN=53

build_job_name() {
  local arch_tag data_tag algo_tag eval_tag name
  arch_tag=$(short_arch_tag "$ARCH")
  data_tag=$(sanitize_tag "${DATASETS//,/_}")
  algo_tag=$(short_algo_tag "$ALGO")
  if [ -n "${BENCHES:-}" ]; then
    eval_tag="b-$(sanitize_tag "${BENCHES// /_}")"
  else
    eval_tag="e-$(aspect_eval_tag "$ASPECT")"
  fi
  name="AFBM-${arch_tag}-d-${data_tag}-a-${algo_tag}-${eval_tag}-cxw"
  if [ "${#name}" -gt "$MAX_JOB_BASE_LEN" ]; then
    name="${name:0:MAX_JOB_BASE_LEN}"
    name="${name%-}"; name="${name%_}"
  fi
  echo "$name"
}

# ============ 实验参数 (提交命令行可指定) ============
DATASETS="${DATASETS:-numina}"
ALGO="${ALGO:-}"
ASPECT="${ASPECT:-math}"
BENCHES="${BENCHES:-}"
TRAIN_NPUS="${TRAIN_NPUS:-0,1,2,3,4,5,6,7}"
ARCH="${ARCH:-ds_v2_lite}"
MODEL_CKPT_DIR="${MODEL_CKPT_DIR:-/home/ma-user/work/cxw/model_ckpt}"
DEBUG_MODE="${DEBUG_MODE:-false}"
# 提交作业前（本机）
UPLOAD_CODE="${UPLOAD_CODE:-true}"
# 提交作业前（本机）
UPLOAD_MODEL="${UPLOAD_MODEL:-true}"
# 训练产出: ModelArts 节点评测前上传; 评测结果: 评测结束后上传
UPLOAD_RESULTS="${UPLOAD_RESULTS:-true}"
DESCRIPTION="${DESCRIPTION:-}"
JOB_NAME="${JOB_NAME:-}"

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
    --aspect)   ASPECT="$2";   shift 2 ;;
    --benches)  BENCHES="$2";  shift 2 ;;
    --debug)    DEBUG_MODE="true"; shift ;;
    --no-upload) UPLOAD_CODE="false"; shift ;;
    --no-upload-model) UPLOAD_MODEL="false"; shift ;;
    --no-upload-results) UPLOAD_RESULTS="false"; shift ;;
    -h|--help)
      sed -n '2,13p' "$0"
      exit 0 ;;
    *) echo "unknown arg: $1"; exit 1 ;;
  esac
done

# ============ ModelArts 作业配置 (请确认后修改) ============
# 代码: LOCAL_DIR -> OBS_DIR; ModelArts 同步 code_dir -> local_code_dir
# 训练/评测产出 (SavedModels、eval_results 等): OBS_OUTPUT_BASE (与代码目录分离)
BASE_CONFIG_FILE="modelarts_config_train_dist.json"
SHELL_SCRIPT="train_dist.sh"
MA_WORKING_DIR="/home/ma-user/work/cxw/AFBM/Scripts"
LOCAL_DIR="/home/ma-user/work/cxw/AFBM"
OBS_DIR="obs://yw-2030-extern/Partner_Huang/CXW_WORK/AFBM/"
OBS_MODEL_BASE="obs://yw-2030-extern/Partner_Huang/CXW_WORK/AFBM/model_ckpt"
OBS_OUTPUT_BASE="obs://yw-2030-extern/Partner_Huang/outputs/cxw/AFBM"
CKPT_NAME="$(ckpt_name_for_arch "$ARCH")"
LOCAL_MODEL="${MODEL_CKPT_DIR}/${CKPT_NAME}"
OBS_MODEL="${OBS_MODEL_BASE}/${CKPT_NAME}/"
MOXING_UTILS="/home/ma-user/work/cxw/cxw_based_lyh_moe/internvl_chat_gpt_oss/internvl/train"

ALGO_TAG=$(short_algo_tag "$ALGO")
if [ -n "$BENCHES" ]; then
  EVAL_TAG="b-$(sanitize_tag "${BENCHES// /_}")"
else
  EVAL_TAG="e-$(aspect_eval_tag "$ASPECT")"
fi
DATA_TAG=$(sanitize_tag "${DATASETS//,/_}")
JOB_NAME="${JOB_NAME:-$(build_job_name)}"
DESCRIPTION="${DESCRIPTION:-AFBM train_dist data=${DATA_TAG} algo=${ALGO_TAG} ${EVAL_TAG} 8NPU}"

upload_code_to_obs() {
  echo "Upload code: $LOCAL_DIR -> $OBS_DIR"
  python3 << EOF
import sys
sys.path.append("${MOXING_UTILS}")
from utils import MoxingIntegration
MoxingIntegration().upload_directory("${LOCAL_DIR}", "${OBS_DIR}")
print("Code upload done.")
EOF
}

upload_model_to_obs() {
  [ -d "$LOCAL_MODEL" ] || { echo "!!! local model not found: $LOCAL_MODEL"; exit 1; }
  [ -f "$LOCAL_MODEL/config.json" ] || { echo "!!! invalid model dir (no config.json): $LOCAL_MODEL"; exit 1; }
  echo "Upload model: $LOCAL_MODEL -> $OBS_MODEL"
  python3 << EOF
import sys
sys.path.append("${MOXING_UTILS}")
from utils import MoxingIntegration
# 末尾 / 保证上传目录内容而非再套一层 CKPT 目录名
local_src = "${LOCAL_MODEL%/}/"
obs_dst = "${OBS_MODEL%/}/"
MoxingIntegration().upload_directory(local_src, obs_dst)
print("Model upload done.")
EOF
}

[ "$UPLOAD_CODE" = "true" ] && upload_code_to_obs
[ "$UPLOAD_MODEL" = "true" ] && upload_model_to_obs

USER_COMMAND="cd \${MA_WORKING_DIR:-${MA_WORKING_DIR}} && OBS_MODEL_BASE=${OBS_MODEL_BASE} ARCH=${ARCH} MODEL_CKPT_DIR=${MODEL_CKPT_DIR} bash ma_fetch_model_ckpt.sh && TRAIN_NPUS=${TRAIN_NPUS} ARCH=${ARCH} MODEL_CKPT_DIR=${MODEL_CKPT_DIR} DATASETS=${DATASETS} SAVED_MODELS_ROOT=/cache/SavedModels OBS_OUTPUT_BASE=${OBS_OUTPUT_BASE} RUN_TAG=${JOB_NAME} UPLOAD_TO_OBS=${UPLOAD_RESULTS}"
[ -n "$ALGO" ]   && USER_COMMAND="${USER_COMMAND} ALGO=${ALGO}"
[ -n "$ASPECT" ]  && USER_COMMAND="${USER_COMMAND} ASPECT=${ASPECT}"
[ -n "$BENCHES" ] && USER_COMMAND="${USER_COMMAND} BENCHES=\"${BENCHES}\""
USER_COMMAND="${USER_COMMAND} bash ${SHELL_SCRIPT}"

echo "Model    : $LOCAL_MODEL"
echo "OBS model: $OBS_MODEL"
echo "OBS output: ${OBS_OUTPUT_BASE}/${JOB_NAME}/"
echo "Datasets : $DATASETS"
echo "Algo     : ${ALGO:-<SFT>}"
echo "Aspect   : $ASPECT"
[ -n "$BENCHES" ] && echo "Benches  : $BENCHES"
echo "NPUs     : $TRAIN_NPUS ($(echo "$TRAIN_NPUS" | awk -F, '{print NF}') cards)"
echo "Job      : $JOB_NAME"
echo "Command  : $USER_COMMAND"

PYTHON_ARGS=(python3 modelarts_assign_tasks.py --config "$BASE_CONFIG_FILE" --user_command "$USER_COMMAND")
PYTHON_ARGS+=(--job_name "$JOB_NAME" --description "$DESCRIPTION")
[ "$DEBUG_MODE" = "true" ] && PYTHON_ARGS+=(--debug)

echo "Submit: ${PYTHON_ARGS[*]}"
"${PYTHON_ARGS[@]}"
