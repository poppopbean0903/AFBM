#!/bin/bash
# AFBM 重新评测: 从 OBS SavedModels/{RUN_TAG}/model/ 拉模型 -> 评测 -> 回传 eval_results/{RUN_TAG}/
#
# 用法:
#   bash run_eval_from_obs.sh --list
#   bash run_eval_from_obs.sh --run-tag AFBM-v2l-d-numina-a-sft-e-math-cxw
#   bash run_eval_from_obs.sh --run-tag AFBM-v2l-d-numina-a-deepseekv2_afbm-e-math-cxw --aspect math
#   bash run_eval_from_obs.sh --base-model --aspect math
#   bash run_eval_from_obs.sh --run-tag AFBM-v2l-d-glue-a-sft-e-md-cxw --aspect multi-domain
#
set -e

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=ma_job_tags.sh
source "${PWD}/ma_job_tags.sh"

SCRIPT_DIR="$PWD"
OBS_LIST_PY="${SCRIPT_DIR}/obs_saved_models.py"
# shellcheck source=obs_paths.sh
source "${SCRIPT_DIR}/obs_paths.sh"

# 避免 shell 残留 ALGO 污染 RUN_TAG 推断
unset ALGO

sanitize_tag() {
  echo "$1" | tr ' ,' '_+' | tr '[:upper:]' '[:lower:]' | sed -E 's/_+/_/g; s/^_//; s/_$//'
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

infer_aspect_from_run_tag() {
  case "$1" in
    *-e-math-*|*-b-g8k*) echo "math" ;;
    *-e-md-*|*-b-md4-*|*-b-mmlu*) echo "multi-domain" ;;
    *-e-code-*|*-b-c2-*|*-b-he*) echo "code" ;;
    *-e-all11-*|*-e-all8-*|*-b-all8*) echo "all" ;;
    *)          echo "math" ;;
  esac
}

infer_datasets_from_run_tag() {
  local tag="$1" ds
  ds=$(echo "$tag" | sed -n 's/.*-d-\([^-]*\)-a-.*/\1/p')
  echo "${ds//_/,}"
}

MAX_JOB_BASE_LEN=53

build_base_run_tag() {
  local arch_tag eval_tag
  arch_tag=$(short_arch_tag "$ARCH")
  eval_tag=$(aspect_eval_tag "${ASPECT:-math}")
  echo "AFBM-${arch_tag}-d-base-a-sft-e-${eval_tag}-cxw"
}

# ============ 参数 ============
RUN_TAG="${RUN_TAG:-}"
BASE_MODEL="${BASE_MODEL:-false}"
LIST_ONLY="${LIST_ONLY:-false}"
DATASETS="${DATASETS:-}"
ASPECT="${ASPECT:-}"
BENCHES="${BENCHES:-}"
EVAL_NPUS="${EVAL_NPUS:-0,1,2,3,4,5,6,7}"
ARCH="${ARCH:-ds_v2_lite}"
MAX_LEN="${MAX_LEN:-512}"   # 训练上下文长度; 与评测生成长度无关
# 评测生成长度/few-shot: 不再全局写死, 由 Eval/eval_policy.py 按 benchmark+模型类型决定
# (GSM8K base=5-shot/512, GSM8K sft=0-shot/512, MATH-500=0-shot CoT/2048)。
# 仅当需要覆盖时设置以下 per-bench 变量 (留空=用策略默认):
GSM8K_NUM_FEWSHOT="${GSM8K_NUM_FEWSHOT:-}"
MATH500_NUM_FEWSHOT="${MATH500_NUM_FEWSHOT:-}"
GSM8K_MAX_GEN_TOKS="${GSM8K_MAX_GEN_TOKS:-}"
MATH500_MAX_GEN_TOKS="${MATH500_MAX_GEN_TOKS:-}"
EVAL_PROMPT_PREVIEW="${EVAL_PROMPT_PREVIEW:-1}"
BASE_CHAT_TEMPLATE="${BASE_CHAT_TEMPLATE:-native}"  # base 模型评测模板: native(自带)|sft(Llama-3)
MODEL_CKPT_DIR="${MODEL_CKPT_DIR:-/home/ma-user/work/cxw/model_ckpt}"
DEBUG_MODE="${DEBUG_MODE:-false}"
UPLOAD_CODE="${UPLOAD_CODE:-true}"
UPLOAD_RESULTS="${UPLOAD_RESULTS:-true}"
FULL_EVAL="${FULL_EVAL:-1}"
LM_EVAL_LIMIT="${LM_EVAL_LIMIT:-}"
EVALSCOPE_LIMIT="${EVALSCOPE_LIMIT:-}"
# evalscope vLLM 加速 / 并行参数 (空=用 eval_parallel.sh 默认)
VLLM_EVAL="${VLLM_EVAL:-}"
EVALSCOPE_TP="${EVALSCOPE_TP:-}"
EVALSCOPE_BATCH="${EVALSCOPE_BATCH:-}"
VLLM_PORT="${VLLM_PORT:-}"
VLLM_GPU_UTIL="${VLLM_GPU_UTIL:-}"
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-}"
DESCRIPTION="${DESCRIPTION:-}"

while [ $# -gt 0 ]; do
  case "$1" in
    --run-tag)  RUN_TAG="$2"; shift 2 ;;
    --base-model) BASE_MODEL="true"; shift ;;
    --list)     LIST_ONLY="true"; shift ;;
    --datasets) DATASETS="$2"; shift 2 ;;
    --aspect)   ASPECT="$2";   shift 2 ;;
    --benches)  BENCHES="$2";  shift 2 ;;
    --lm-eval-limit)   LM_EVAL_LIMIT="$2"; FULL_EVAL=0; shift 2 ;;
    --evalscope-limit) EVALSCOPE_LIMIT="$2"; FULL_EVAL=0; shift 2 ;;
    --debug)    DEBUG_MODE="true"; shift ;;
    --no-upload) UPLOAD_CODE="false"; shift ;;
    --no-upload-results) UPLOAD_RESULTS="false"; shift ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1"; exit 1 ;;
  esac
done

# 正式重评默认全量; 避免 shell 残留 LM_EVAL_LIMIT/EVALSCOPE_LIMIT 截样
if [ "$FULL_EVAL" = "1" ]; then
  LM_EVAL_LIMIT=""
  EVALSCOPE_LIMIT=""
fi

BASE_CONFIG_FILE="modelarts_config_train_dist.json"
MA_WORKING_DIR="/home/ma-user/work/cxw/AFBM/Scripts"
MA_PROJECT_DIR="/home/ma-user/work/cxw/AFBM"
LOCAL_DIR="/home/ma-user/work/cxw/AFBM"
# OBS_* from obs_paths.sh (sourced above)

if [ "$LIST_ONLY" = "true" ]; then
  echo "=== OBS SavedModels (with model/) ==="
  OBS_OUTPUT_BASE="$OBS_OUTPUT_BASE" python3 "$OBS_LIST_PY"
  echo ""
  echo "=== suggested base model RUN_TAG ==="
  ASPECT="${ASPECT:-math}"
  echo "$(build_base_run_tag)"
  exit 0
fi

if [ "$BASE_MODEL" = "true" ]; then
  ASPECT="${ASPECT:-math}"
  RUN_TAG="$(build_base_run_tag)"
  EVAL_BASE_MODEL=1
else
  EVAL_BASE_MODEL=0
  [ -n "$RUN_TAG" ] || { echo "!!! --run-tag required (or --list / --base-model)"; exit 1; }
fi

[ -z "$ASPECT" ] && ASPECT="$(infer_aspect_from_run_tag "$RUN_TAG")"
[ -z "$DATASETS" ] && DATASETS="$(infer_datasets_from_run_tag "$RUN_TAG")"
[ "$DATASETS" = "base" ] && DATASETS="numina"

LOCAL_EVAL_MODEL="/cache/eval_models/${RUN_TAG}_merged"
MA_JOB_NAME=$(build_ma_eval_job_name "$RUN_TAG" "${BENCHES:-}" "$ASPECT")
DESCRIPTION="${DESCRIPTION:-$(build_ma_eval_description re-eval "$RUN_TAG" "" "${BENCHES:-}" "$ASPECT")}"

upload_code_to_obs() {
  echo "Upload code (force overwrite): $LOCAL_DIR -> $OBS_DIR"
  python3 "$MOX_UPLOAD_PY" --local_path "$LOCAL_DIR" --obs_path "$OBS_DIR" --force
}

[ "$UPLOAD_CODE" = "true" ] && upload_code_to_obs

USER_COMMAND="cd \${MA_WORKING_DIR:-${MA_WORKING_DIR}}"

if [ "$EVAL_BASE_MODEL" = "1" ]; then
  USER_COMMAND="${USER_COMMAND} && ARCH=${ARCH} MODEL_CKPT_DIR=${MODEL_CKPT_DIR} EVAL_MODEL_DIR=${LOCAL_EVAL_MODEL} PROJECT_DIR=${MA_PROJECT_DIR} BASE_CHAT_TEMPLATE=${BASE_CHAT_TEMPLATE} bash ma_prepare_base_eval_model.sh"
else
  USER_COMMAND="${USER_COMMAND} && ARCH=${ARCH} RUN_TAG=${RUN_TAG} OBS_OUTPUT_BASE=${OBS_OUTPUT_BASE} EVAL_MODEL_DIR=${LOCAL_EVAL_MODEL} PROJECT_DIR=${MA_PROJECT_DIR} bash ma_fetch_saved_model.sh"
fi

USER_COMMAND="${USER_COMMAND} && OBS_EVAL_DATA_BASE=${OBS_EVAL_DATA_BASE} bash ma_fetch_eval_datasets.sh"
USER_COMMAND="${USER_COMMAND} && EVAL_ONLY=1 EVAL_MODEL_DIR=${LOCAL_EVAL_MODEL} MODEL_PATH=${LOCAL_EVAL_MODEL} ARCH=${ARCH} MODEL_CKPT_DIR=${MODEL_CKPT_DIR} EVAL_NPUS=${EVAL_NPUS} DATASETS=${DATASETS} SAVED_MODELS_ROOT=/cache/SavedModels OBS_OUTPUT_BASE=${OBS_OUTPUT_BASE} RUN_TAG=${RUN_TAG} UPLOAD_TO_OBS=${UPLOAD_RESULTS} UPLOAD_EACH_BENCH=${UPLOAD_RESULTS} EVAL_BASE_MODEL=${EVAL_BASE_MODEL} MAX_LEN=${MAX_LEN} EVAL_PROMPT_PREVIEW=${EVAL_PROMPT_PREVIEW}"
[ -n "$ASPECT" ]  && USER_COMMAND="${USER_COMMAND} ASPECT=${ASPECT}"
# per-bench few-shot / 生成长度覆盖 (空则不传, 用 eval_policy 默认)
[ -n "$GSM8K_NUM_FEWSHOT" ]   && USER_COMMAND="${USER_COMMAND} GSM8K_NUM_FEWSHOT=${GSM8K_NUM_FEWSHOT}"
[ -n "$MATH500_NUM_FEWSHOT" ] && USER_COMMAND="${USER_COMMAND} MATH500_NUM_FEWSHOT=${MATH500_NUM_FEWSHOT}"
[ -n "$GSM8K_MAX_GEN_TOKS" ]   && USER_COMMAND="${USER_COMMAND} GSM8K_MAX_GEN_TOKS=${GSM8K_MAX_GEN_TOKS}"
[ -n "$MATH500_MAX_GEN_TOKS" ] && USER_COMMAND="${USER_COMMAND} MATH500_MAX_GEN_TOKS=${MATH500_MAX_GEN_TOKS}"
[ -n "$BENCHES" ] && USER_COMMAND="${USER_COMMAND} BENCHES=\"${BENCHES}\""
[ -n "$LM_EVAL_LIMIT" ]   && USER_COMMAND="${USER_COMMAND} LM_EVAL_LIMIT=${LM_EVAL_LIMIT}"
[ -n "$EVALSCOPE_LIMIT" ] && USER_COMMAND="${USER_COMMAND} EVALSCOPE_LIMIT=${EVALSCOPE_LIMIT}"
# evalscope vLLM 加速 / 并行参数 (空则用 eval_parallel.sh 默认)
[ -n "$VLLM_EVAL" ]          && USER_COMMAND="${USER_COMMAND} VLLM_EVAL=${VLLM_EVAL}"
[ -n "$EVALSCOPE_TP" ]       && USER_COMMAND="${USER_COMMAND} EVALSCOPE_TP=${EVALSCOPE_TP}"
[ -n "$EVALSCOPE_BATCH" ]    && USER_COMMAND="${USER_COMMAND} EVALSCOPE_BATCH=${EVALSCOPE_BATCH}"
[ -n "$VLLM_PORT" ]          && USER_COMMAND="${USER_COMMAND} VLLM_PORT=${VLLM_PORT}"
[ -n "$VLLM_GPU_UTIL" ]      && USER_COMMAND="${USER_COMMAND} VLLM_GPU_UTIL=${VLLM_GPU_UTIL}"
[ -n "$VLLM_MAX_MODEL_LEN" ] && USER_COMMAND="${USER_COMMAND} VLLM_MAX_MODEL_LEN=${VLLM_MAX_MODEL_LEN}"
[ -n "$EVAL_BATCH_SIZE" ]    && USER_COMMAND="${USER_COMMAND} EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE}"
USER_COMMAND="${USER_COMMAND} bash train_dist.sh"

echo "RUN_TAG (OBS key): $RUN_TAG"
if [ "$EVAL_BASE_MODEL" = "1" ]; then
  echo "Model source     : base ckpt (${MODEL_CKPT_DIR}) -> ${LOCAL_EVAL_MODEL}"
else
  echo "OBS model in     : ${OBS_OUTPUT_BASE}/SavedModels/${RUN_TAG}/model/"
fi
echo "OBS eval out     : ${OBS_OUTPUT_BASE}/eval_results/${RUN_TAG}/"
echo "Datasets : $DATASETS  Aspect: $ASPECT"
[ -n "$BENCHES" ] && echo "Benches  : $BENCHES"
echo "MA job   : $MA_JOB_NAME"
echo "Command  : $USER_COMMAND"

PYTHON_ARGS=(python3 modelarts_assign_tasks.py --config "$BASE_CONFIG_FILE" --user_command "$USER_COMMAND")
PYTHON_ARGS+=(--job_name "$MA_JOB_NAME" --description "$DESCRIPTION")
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
  OBS_MODEL_IN="${OBS_OUTPUT_BASE}/SavedModels/${RUN_TAG}/model/"
  [ "$EVAL_BASE_MODEL" = "1" ] && OBS_MODEL_IN="${MODEL_CKPT_DIR}/${CKPT_NAME:-DeepSeek-V2-Lite}"
  python3 "$RECORD_PY" --append \
    --job-type eval --status submitted \
    --ma-job-name "$MA_JOB_NAME" --run-tag "$RUN_TAG" \
    --arch "$ARCH" --algorithm "${ALGO:-}" \
    --train-datasets "$DATASETS" --eval-benches "${BENCHES:-$ASPECT}" \
    --aspect "$ASPECT" \
    --obs-model-path "$OBS_MODEL_IN" \
    --obs-output-path "${OBS_OUTPUT_BASE}/eval_results/${RUN_TAG}/" \
    --submit-script "submit_training/run_eval_from_obs.sh" \
    --parse-submit-output "$SUBMIT_LOG" \
    --notes "${DESCRIPTION}" \
    || echo "[warn] record_ma_job failed"
fi
rm -f "$SUBMIT_LOG"
[ "$SUBMIT_RC" -ne 0 ] && exit "$SUBMIT_RC"

# 提交成功后写入评估记录文件 (OBS SavedModels/eval_status.json)
if [ "${MARK_EVAL_STATUS:-true}" = "true" ]; then
  OBS_OUTPUT_BASE="$OBS_OUTPUT_BASE" python3 "$OBS_LIST_PY" \
    --obs-base "$OBS_OUTPUT_BASE" --mark "$RUN_TAG" --status submitted --job-name "$MA_JOB_NAME" \
    || echo "[warn] mark eval_status failed for $RUN_TAG"
fi
