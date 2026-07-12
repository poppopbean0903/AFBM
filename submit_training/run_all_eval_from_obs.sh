#!/bin/bash
# 批量重新评测: 先列出 OBS SavedModels, 再对每个 RUN_TAG 提交 EVAL_ONLY 作业 (+ 可选 base model)
#
# RUN_TAG 命名: AFBM-{arch}-d-{datasets}-a-{algo}-e-{aspect}-cxw
#   例: AFBM-v2l-d-numina-a-sft-e-math-cxw  (numina 上训练, math aspect 评测)
#
# 两个概念 (勿混淆):
#   DATASETS  训练数据 tag (RUN_TAG 里 -d-numina- 段); 本脚本里仅用于筛选要提交的模型
#   ASPECT    评测 benchmark 集合 (math / multi-domain / code / all); 由 RUN_TAG 里 -e-math- 等推断
# 训练数据 -> 评测 aspect (提交训练时的默认映射, 见 run_all_training_train_dist.sh):
#   numina -> math (gsm8k, math500, numina)
#   glue, flan -> multi-domain (mmlu, mmlu_pro, bbh, glue, gpqa, livebench)
#   flan,numina,glue -> all
#
# 用法:
#   bash run_all_eval_from_obs.sh --list          # 列出 OBS 模型 + eval_status.json
#   bash run_all_eval_from_obs.sh                 # 默认只评未记录 (eval_status.json) 的模型
#   bash run_all_eval_from_obs.sh --force-reeval  # 忽略已评估记录, 全部重评 (同 EVAL_ALL=1)
#   bash run_all_eval_from_obs.sh --help
#
#   JOBS="AFBM-v2l-d-numina-a-sft-e-math-cxw ..." bash run_all_eval_from_obs.sh  # 精确指定 RUN_TAG
#   DATASETS=numina bash run_all_eval_from_obs.sh   # 只选 -d-numina- 训练的 SavedModels (不覆盖评测 aspect)
#   ALGOS=sft bash run_all_eval_from_obs.sh         # 只选 sft 算法
#   BASE_ASPECT=math INCLUDE_BASE=1 bash run_all_eval_from_obs.sh  # base 模型用 math aspect 评测
#   DRY_RUN=1 bash run_all_eval_from_obs.sh         # 只打印将提交的作业, 不实际上传/提交
#
# 按 aspect 筛选模型: 本脚本无 ASPECT 过滤; 各模型评测 aspect 从 RUN_TAG 自动推断。
#   只评 math:  JOBS=... 或  bash run_all_eval_from_obs.sh --list | grep '\-e-math\-'
#   强制所有选中模型用同一 aspect 评测: 当前不支持, 需改 submit_one 传 ASPECT/--aspect
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
SUBMIT_SCRIPT="${SCRIPT_DIR}/run_eval_from_obs.sh"
OBS_LIST_PY="${SCRIPT_DIR}/obs_saved_models.py"

ARCH=${ARCH:-ds_v2_lite}
OBS_OUTPUT_BASE=${OBS_OUTPUT_BASE:-}  # filled by obs_paths if unset
# shellcheck source=obs_paths.sh
source "${SCRIPT_DIR}/obs_paths.sh"
DATASETS=${DATASETS:-}
ALGOS=${ALGOS:-}
JOBS=${JOBS:-}
INCLUDE_BASE=${INCLUDE_BASE:-1}
BASE_ASPECT=${BASE_ASPECT:-math}
DRY_RUN=${DRY_RUN:-0}
EVAL_ALL=${EVAL_ALL:-0}            # 1 = 忽略记录文件, 重新评估全部 (默认只评未记录的)
UPLOAD_ONCE=${UPLOAD_ONCE:-true}
SUBMIT_DELAY=${SUBMIT_DELAY:-5}
MAX_LEN=${MAX_LEN:-512}
# few-shot / 生成长度不再全局写死, 由 eval_policy.py 按 benchmark 决定; 仅覆盖时设 per-bench 变量
GSM8K_NUM_FEWSHOT=${GSM8K_NUM_FEWSHOT:-}
MATH500_NUM_FEWSHOT=${MATH500_NUM_FEWSHOT:-}
GSM8K_MAX_GEN_TOKS=${GSM8K_MAX_GEN_TOKS:-}
MATH500_MAX_GEN_TOKS=${MATH500_MAX_GEN_TOKS:-}
BASE_CHAT_TEMPLATE=${BASE_CHAT_TEMPLATE:-native}
FULL_EVAL=${FULL_EVAL:-1}              # 1=全量评测; 0=允许 LM_EVAL_LIMIT/EVALSCOPE_LIMIT
BENCHES=${BENCHES:-}

while [ $# -gt 0 ]; do
  case "$1" in
    --list)
      bash "$SUBMIT_SCRIPT" --list
      echo ""
      echo "=== eval_status.json (已评估记录) ==="
      python3 "$OBS_LIST_PY" --obs-base "$OBS_OUTPUT_BASE" --show-status
      exit 0
      ;;
    --force-reeval|--all)
      EVAL_ALL=1
      shift
      ;;
    --benches)
      BENCHES="$2"
      shift 2
      ;;
    -h|--help)
      sed -n '2,/^set -e/p' "$0" | sed -e '/^set -e/d' -e 's/^# \?//'
      exit 0
      ;;
    *)
      echo "Unknown option: $1 (try --help)" >&2
      exit 1
      ;;
  esac
done

unset ALGO

# 默认只列出"未评估"(记录文件中不存在或非 submitted/done); 记录文件不存在 -> 全部
mapfile -t RUN_TAGS < <(
  if [ -n "$JOBS" ]; then
    for j in $JOBS; do echo "$j"; done
  else
    ARGS=(python3 "$OBS_LIST_PY" --obs-base "$OBS_OUTPUT_BASE")
    [ "$EVAL_ALL" = "1" ] && ARGS+=(--all)
    [ -n "$DATASETS" ] && ARGS+=(--datasets $DATASETS)
    [ -n "$ALGOS" ] && ARGS+=(--algos $ALGOS)
    "${ARGS[@]}"
  fi
)

if [ "${#RUN_TAGS[@]}" -eq 0 ]; then
  echo "!!! No OBS models matched. Run: bash run_all_eval_from_obs.sh --list"
  exit 1
fi

echo "=== OBS models to re-eval (${#RUN_TAGS[@]}) ==="
printf '  %s\n' "${RUN_TAGS[@]}"

if [ "$INCLUDE_BASE" = "1" ]; then
  BASE_TAG=$(ARCH="$ARCH" BASE_ASPECT="$BASE_ASPECT" python3 "$OBS_LIST_PY" --include-base-tag --arch "$ARCH" --base-aspect "$BASE_ASPECT" | tail -n 1)
  echo "=== + base model: ${BASE_TAG} ==="
fi

if [ "$DRY_RUN" = "1" ]; then
  i=0
  for tag in "${RUN_TAGS[@]}"; do
    echo "  [$i] --run-tag $tag"
    i=$((i + 1))
  done
  [ "$INCLUDE_BASE" = "1" ] && echo "  [base] --base-model --aspect ${BASE_ASPECT}"
  exit 0
fi

[ -x "$SUBMIT_SCRIPT" ] || chmod +x "$SUBMIT_SCRIPT"

submit_one() {
  local extra=("$@")
  ARCH="$ARCH" MAX_LEN="$MAX_LEN" \
    GSM8K_NUM_FEWSHOT="$GSM8K_NUM_FEWSHOT" MATH500_NUM_FEWSHOT="$MATH500_NUM_FEWSHOT" \
    GSM8K_MAX_GEN_TOKS="$GSM8K_MAX_GEN_TOKS" MATH500_MAX_GEN_TOKS="$MATH500_MAX_GEN_TOKS" \
    BASE_CHAT_TEMPLATE="$BASE_CHAT_TEMPLATE" \
    FULL_EVAL="$FULL_EVAL" \
    bash "$SUBMIT_SCRIPT" "${extra[@]}"
}

i=0
first_job=1
for tag in "${RUN_TAGS[@]}"; do
  echo ">>> [$i/${#RUN_TAGS[@]}] RUN_TAG=${tag}"
  cmd=(--run-tag "$tag")
  [ -n "$BENCHES" ] && cmd+=(--benches "$BENCHES")
  if [ "$UPLOAD_ONCE" = "true" ] && [ "$first_job" -eq 0 ]; then
    cmd+=(--no-upload)
  fi
  submit_one "${cmd[@]}"
  first_job=0
  i=$((i + 1))
  sleep "$SUBMIT_DELAY"
done

if [ "$INCLUDE_BASE" = "1" ]; then
  echo ">>> [base] aspect=${BASE_ASPECT} RUN_TAG=${BASE_TAG}"
  cmd=(--base-model --aspect "$BASE_ASPECT")
  [ "$UPLOAD_ONCE" = "true" ] && [ "$first_job" -eq 0 ] && cmd+=(--no-upload)
  submit_one "${cmd[@]}"
fi

echo "=== ALL RE-EVAL SUBMITTED (${#RUN_TAGS[@]} models + base=${INCLUDE_BASE}) ==="
