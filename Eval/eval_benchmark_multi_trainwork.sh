#!/usr/bin/env bash
set -euo pipefail
cd /home/ma-user/work/cxw/download_data
python mox_upload.py --local_path /home/ma-user/work/cxw/Auxloss-For-Advancing-Expert-Specialization --obs_path obs://yw-2030-extern/Partner_Huang/CXW_WORK/Auxloss-For-Advancing-Expert-Specialization \
--exclude Scipts/kernel_meta, Scipts/Output --force
# 通过 ModelArts 提交 eval_benchmark_multi.sh 为单机8卡评测作业
#
# 模型来源: 项目内 Models/ 目录（随 code_dir 同步到容器，无需额外下载）
#   Models/DeepSeek-V2-Lite
#   Models/DeepSeek-MoE-16B
#
# 用法:
#   ./eval_benchmark_multi_trainwork.sh <MODEL_NAME> [OPTIONS]
#
# 参数:
#   MODEL_NAME  Models/ 下的模型目录名，如 DeepSeek-V2-Lite、DeepSeek-MoE-16B
#
# 可选项:
#   --config FILE     ModelArts配置文件 (默认: 同目录 modelarts_config_auxloss_eval.json)
#   --image URL       自定义镜像地址 (覆盖配置文件)
#   --job_name NAME   作业名称 (默认: eval-<model_name>)
#   --debug           Debug模式
#
# 示例:
#   ./eval_benchmark_multi_trainwork.sh DeepSeek-V2-Lite
#   ./eval_benchmark_multi_trainwork.sh DeepSeek-MoE-16B
#   ./eval_benchmark_multi_trainwork.sh DeepSeek-V2-Lite --job_name "my-eval" --debug
cd /home/ma-user/work/cxw/Auxloss-For-Advancing-Expert-Specialization/Eval
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
TRAINWORK_DIR="/home/ma-user/work/cxw/modelarts_trainwork"

# ============== 可配置项 ==============
DEFAULT_CONFIG="${SCRIPT_DIR}/modelarts_config_auxloss_eval.json"
# ======================================

MODEL_NAME="${1:?用法: $0 <MODEL_NAME> [--config FILE] [--job_name NAME] [--image URL] [--debug]}"
shift

MODELARTS_CONFIG="${DEFAULT_CONFIG}"
IMAGE_URL=""
JOB_NAME=""
DEBUG_FLAG=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --config)    MODELARTS_CONFIG="$2"; shift 2 ;;
    --image)     IMAGE_URL="$2"; shift 2 ;;
    --job_name)  JOB_NAME="$2"; shift 2 ;;
    --debug)     DEBUG_FLAG="--debug"; shift ;;
    *)           echo "未知参数: $1" >&2; exit 1 ;;
  esac
done

JOB_NAME="${JOB_NAME:-eval-${MODEL_NAME}}"

# 模型路径: Models/{MODEL_NAME} 已随 code_dir 同步到容器 working_dir 下
# eval_benchmark_multi.sh 的第2个参数是模型路径（相对于 working_dir）
USER_COMMAND="bash eval_benchmark_multi.sh 0 Models/${MODEL_NAME}"

echo "=== ModelArts 评测作业提交 ==="
echo "模型名称:     ${MODEL_NAME}"
echo "模型路径:     Models/${MODEL_NAME} (随 code_dir 同步，无需额外下载)"
echo "作业名称:     ${JOB_NAME}"
echo "配置文件:     ${MODELARTS_CONFIG}"
echo "user_command: ${USER_COMMAND}"
echo "=============================="

SUBMIT_ARGS=(
  --config "${MODELARTS_CONFIG}"
  --job_name "${JOB_NAME}"
  --user_command "${USER_COMMAND}"
  --description "eval ${MODEL_NAME}"
)
[[ -n "${IMAGE_URL}" ]]  && SUBMIT_ARGS+=(--user_image_url "${IMAGE_URL}")
[[ -n "${DEBUG_FLAG}" ]]  && SUBMIT_ARGS+=("${DEBUG_FLAG}")

python "${TRAINWORK_DIR}/modelarts_assign_tasks.py" "${SUBMIT_ARGS[@]}"
