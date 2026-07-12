#!/bin/bash
# ModelArts 批量提交 train_dist 实验:
#   矩阵 = 训练数据(DATASETS) x 算法(ALGOS), 评测 ASPECT 由训练数据自动固定
#
# 数据 -> 评测映射 (对齐 train_dist.sh / 论文 Table 1 domain):
#   numina -> math        (gsm8k math500 numina)
#   glue   -> multi-domain (mmlu mmlu_pro bbh glue gpqa livebench)
#   flan   -> multi-domain
#
# 用法:
#   DATASETS="numina" bash run_all_training_train_dist.sh
#   DRY_RUN=1 bash run_all_training_train_dist.sh
#   DATASETS="numina glue" ALGOS="DeepSeekV2_AFBM DeepSeekV2_ASAMWR" bash run_all_training_train_dist.sh
#   INCLUDE_COMBINED=1 bash run_all_training_train_dist.sh   # 额外提交 flan,numina,glue -> all
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
SUBMIT_SCRIPT="${SCRIPT_DIR}/run_training_train_dist.sh"

# -------- 实验矩阵 (可覆盖) --------
ARCH=${ARCH:-ds_v2_lite}
# 空格分隔; 用 _SFT_ 表示纯 SFT (空 ALGO)
ALGOS=${ALGOS:-"_SFT_ DeepSeekV2_AuxLoss DeepSeekV2_GShard DeepSeekV2_STMoE DeepSeekV2_LossFree DeepSeekV2_AFBM DeepSeekV2_AWR DeepSeekV2_ASAMR DeepSeekV2_ASAMWR"}
# 单数据集; 可选加组合集 flan,numina,glue (INCLUDE_COMBINED=1)
DATASETS=${DATASETS:-"numina glue flan"}
INCLUDE_COMBINED=${INCLUDE_COMBINED:-0}

DRY_RUN=${DRY_RUN:-0}
UPLOAD_ONCE=${UPLOAD_ONCE:-true}
SUBMIT_DELAY=${SUBMIT_DELAY:-5}
MAX_LEN=${MAX_LEN:-512}

aspect_for_dataset() {
  case "$1" in
    numina)              echo "math" ;;
    glue)                echo "multi-domain" ;;
    flan)                echo "multi-domain" ;;
    flan,numina,glue)    echo "all" ;;
    *) echo "!!! unknown DATASET=$1 (numina|glue|flan|flan,numina,glue)"; return 1 ;;
  esac
}

normalize_algo() {
  if [ "$1" = "_SFT_" ]; then
    echo ""
  else
    echo "$1"
  fi
}

# -------- 生成任务列表 --------
JOBS=()
for ds in $DATASETS; do
  aspect=$(aspect_for_dataset "$ds") || exit 1
  for algo in $ALGOS; do
    JOBS+=("${ds}|$(normalize_algo "$algo")|${aspect}")
  done
done
if [ "$INCLUDE_COMBINED" = "1" ]; then
  ds="flan,numina,glue"
  aspect=$(aspect_for_dataset "$ds")
  for algo in $ALGOS; do
    JOBS+=("${ds}|$(normalize_algo "$algo")|${aspect}")
  done
fi

echo "=== ${#JOBS[@]} ModelArts jobs | ARCH=${ARCH} | UPLOAD_ONCE=${UPLOAD_ONCE} ==="

if [ "$DRY_RUN" = "1" ]; then
  i=0
  for job in "${JOBS[@]}"; do
    IFS='|' read -r ds algo aspect <<< "$job"
    algo_disp=${algo:-SFT}
    echo "  [$i] datasets=${ds} algo=${algo_disp} aspect=${aspect}"
    i=$((i + 1))
  done
  exit 0
fi

[ -x "$SUBMIT_SCRIPT" ] || chmod +x "$SUBMIT_SCRIPT"

i=0
first_job=1
for job in "${JOBS[@]}"; do
  IFS='|' read -r ds algo aspect <<< "$job"
  algo_disp=${algo:-SFT}
  echo ">>> [$i/${#JOBS[@]}] datasets=${ds} algo=${algo_disp} aspect=${aspect}"

  cmd=(bash "$SUBMIT_SCRIPT" --datasets "$ds" --aspect "$aspect")
  [ -n "$algo" ] && cmd+=(--algo "$algo")
  if [ "$UPLOAD_ONCE" = "true" ] && [ "$first_job" -eq 0 ]; then
    cmd+=(--no-upload --no-upload-model)
  fi
  ARCH="$ARCH" MAX_LEN="$MAX_LEN" "${cmd[@]}"

  first_job=0
  i=$((i + 1))
  [ "$i" -lt "${#JOBS[@]}" ] && sleep "$SUBMIT_DELAY"
done

echo "=== ALL SUBMITTED (${#JOBS[@]} jobs) ==="
