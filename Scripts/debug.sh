#!/bin/bash
# 最小正式 pipeline (单卡): SFT 微调 -> 合并 LoRA -> 论文 11 benchmark 评测。
# 训练只跑 1 step (验证全链路), 但 训练数据 / LoRA 超参 / 评测 benchmark 集合
# 均与 "Advancing Expert Specialization for Better MoE" 对齐。
#
# 用法:
#   bash Scripts/debug.sh                       # SFT, 1 step, 全 11 benchmark
#   ARCH=ds_v2_lite TRAIN_NPU=0 EVAL_NPU=0 bash Scripts/debug.sh
#   BENCHES="gsm8k mmlu" bash Scripts/debug.sh  # 只评测部分 benchmark
#   EVAL_ONLY=1 EVAL_MODEL_DIR=<merged_dir> bash Scripts/debug.sh
set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJECT_DIR=$(cd "$SCRIPT_DIR/.." && pwd)
MODEL_CKPT_DIR=${MODEL_CKPT_DIR:-/home/ma-user/work/cxw/model_ckpt}
# shellcheck source=train_common.sh
source "${SCRIPT_DIR}/train_common.sh"

# -------- 训练配置 (1 step, 其余对齐论文 Appendix H.2) --------
ARCH=${ARCH:-ds_v2_lite}
ALGO=${ALGO:-}                       # 以 SFT 为例: 默认空 = 纯 SFT
CONFIG=${CONFIG:-$(resolve_train_config "$ARCH" "$ALGO")}
DATASETS=${DATASETS:-numina}   # 论文训练数据
MAX_STEPS=${MAX_STEPS:-1}            # 最小 pipeline: 只跑 1 step
EPOCHS=${EPOCHS:-3}
LR=${LR:-1e-4}
PER_DEVICE_BATCH=${PER_DEVICE_BATCH:-1}   # 单卡 16B MoE 显存吃紧, debug 用 1
GRAD_ACC=${GRAD_ACC:-16}            # 有效 batch = 16
MAX_LEN=${MAX_LEN:-512}
LORA_R=${LORA_R:-32}
LORA_ALPHA=${LORA_ALPHA:-128}
LORA_DROPOUT=${LORA_DROPOUT:-0.1}
REF=${REF:-min_sft}

# -------- 评测配置 (benchmark 集合对齐论文 11 项) --------
BENCHES=${BENCHES:-"gsm8k math500 numina mmlu mmlu_pro bbh glue gpqa livebench humaneval mbpp"}
LM_EVAL_LIMIT=${LM_EVAL_LIMIT:-}    # lm_eval 样本上限; 空=全量(论文); 调试可设小值
EVALSCOPE_LIMIT=${EVALSCOPE_LIMIT:-100}   # 与 eval_benchmark.sh 一致

# -------- 设备 / 开关 --------
TRAIN_NPUS=${TRAIN_NPUS:-0}              # 训练用 NPU 列表 (单卡; 稀疏 MoE+LoRA 多卡会因专家未激活导致 ZeRO 梯度 allreduce 死锁)
NPROC=$(echo "$TRAIN_NPUS" | awk -F, '{print NF}')
DS_CONFIG=${DS_CONFIG:-Train/zero_stage2_config.json}   # NPROC>1 时启用 ZeRO-3 分片
EVAL_NPU=${EVAL_NPU:-0}
DO_MERGE=${DO_MERGE:-1}
EVAL_ONLY=${EVAL_ONLY:-0}
EVAL_MODEL_DIR=${EVAL_MODEL_DIR:-}

case "$ARCH" in
  ds_v2_lite) CKPT_NAME=DeepSeek-V2-Lite ;;
  ds)         CKPT_NAME=DeepSeek-MoE-16B ;;
  kimi)       CKPT_NAME=Moonlight-16B-A3B ;;
  *) echo "!!! unknown ARCH=$ARCH"; exit 1 ;;
esac
MODEL_PATH=${MODEL_PATH:-${MODEL_CKPT_DIR}/${CKPT_NAME}}

# -------- HF 缓存 (复用 prepare_data.sh 落位的 repo 缓存) --------
HF_CACHE_ROOT="${PROJECT_DIR}/Dataset/hf_dataset"
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_HOME="${HF_CACHE_ROOT}"
export HF_HUB_CACHE="${HF_CACHE_ROOT}/hub"
export HF_DATASETS_CACHE="${HF_CACHE_ROOT}/datasets"
export TRANSFORMERS_CACHE="${HF_CACHE_ROOT}/transformers"
export HF_ALLOW_CODE_EVAL=1
export FLASH_ATTENTION_FORCE_DISABLE=1 DISABLE_FLASH_ATTN=1
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"

# -------- 分布式 --------
export HCCL_CONNECT_TIMEOUT=1800
export HCCL_EXEC_TIMEOUT=1800
export ASCEND_LAUNCH_BLOCKING=${ASCEND_LAUNCH_BLOCKING:-0}
export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
export MASTER_PORT=${MASTER_PORT:-29555}
export MODEL_CKPT_DIR
cd "$SCRIPT_DIR"
export PYTHONPATH="${PYTHONPATH}:$(pwd):${PROJECT_DIR}"

ensure_custom_code() {
  local dst="$1" src="${PROJECT_DIR}/Model/${ARCH}"
  if [ "${EVAL_BASE_MODEL:-0}" = "1" ]; then
    bash "${PROJECT_DIR}/Scripts/restore_official_model_code.sh" "$dst" "$ARCH"
    return
  fi
  for f in modeling_deepseek.py configuration_deepseek.py; do
    [ -f "$src/$f" ] && cp -f "$src/$f" "$dst/$f"
  done
}

# ================= 训练 + 合并 =================
if [ "$EVAL_ONLY" = "1" ]; then
  [ -z "$EVAL_MODEL_DIR" ] && { echo "!!! EVAL_ONLY=1 需指定 EVAL_MODEL_DIR"; exit 1; }
  EVAL_MODEL=$(cd "$EVAL_MODEL_DIR" && pwd)
else
  RUN_NAME=${RUN_NAME:-$(build_run_name "$DATASETS" "$LR" "$PER_DEVICE_BATCH" "$GRAD_ACC" "$EPOCHS" "$MAX_STEPS" "$MAX_LEN" "$LORA_R" "$LORA_ALPHA")}
  echo ">>> [min] TRAIN | arch=$ARCH algo=${ALGO:-sft} config=$CONFIG ref=$REF run=$RUN_NAME"
  SETS=( "--set" "ref=${REF}" \
         "--set" "run_name=${RUN_NAME}" \
         "--set" "architecture=${ARCH}" \
         "--set" "model_path=${MODEL_PATH}" \
         "--set" "training_config.epochs=${EPOCHS}" \
         "--set" "training_config.max_steps=${MAX_STEPS}" \
         "--set" "training_config.lr=${LR}" \
         "--set" "training_config.batch_size=${PER_DEVICE_BATCH}" \
         "--set" "training_config.gradient_accumulate_steps=${GRAD_ACC}" \
         "--set" "training_config.max_length=${MAX_LEN}" \
         "--set" "lora_config.r=${LORA_R}" \
         "--set" "lora_config.lora_alpha=${LORA_ALPHA}" \
         "--set" "lora_config.lora_dropout=${LORA_DROPOUT}" \
         "--set" "data_config.data_source=json" \
         "--set" "data_config.datasets=${DATASETS}" )
  if [ -n "$ALGO" ]; then
    SETS+=( "--set" "model_type=${ALGO}" "--set" "use_custom_model=true" )
  else
    SETS+=( "--set" "model_type=null" "--set" "use_custom_model=false" )
  fi

  [ "$NPROC" -gt 1 ] && SETS+=( "--deepspeed" "${DS_CONFIG}" )

  echo ">>> [min] distributed: NPUs=${TRAIN_NPUS} nproc=${NPROC} deepspeed=$([ "$NPROC" -gt 1 ] && echo "${DS_CONFIG}" || echo none)"
  ASCEND_RT_VISIBLE_DEVICES=${TRAIN_NPUS} torchrun \
    --nnodes=1 --nproc-per-node=${NPROC} \
    --master-addr=$MASTER_ADDR --master-port=$MASTER_PORT \
    Train/batch_train.py \
      --config "${PROJECT_DIR}/${CONFIG}" \
      "${SETS[@]}"

  SAVED=$(latest_saved_under_ref "$ARCH" "$ALGO" "$REF")
  [ -z "$SAVED" ] && { echo "!!! no saved model"; exit 1; }
  SAVED_ABS=$(cd "$SAVED" && pwd)
  echo ">>> [min] saved: $SAVED_ABS"

  EVAL_MODEL="$SAVED_ABS"
  if [ "$DO_MERGE" = "1" ] && [ -f "$SAVED_ABS/adapter_config.json" ]; then
    MERGED="${SAVED_ABS}_merged"
    echo ">>> [min] merge LoRA -> $MERGED"
    BASE_MODEL_DIR="$MODEL_PATH" LORA_MODEL_DIR="$SAVED_ABS" MERGED_MODEL_DIR="$MERGED" \
      python "${PROJECT_DIR}/Scripts/Inference/lora_merge.py"
    EVAL_MODEL="$MERGED"
  fi
fi
ensure_custom_code "$EVAL_MODEL"

# ================= 评测 (论文 11 benchmark) =================
# benchmark -> 评测后端 + 任务 id
backend_of() { case "$1" in
  gsm8k|mmlu|mmlu_pro|bbh|glue) echo lm_eval ;;
  humaneval|mbpp)              echo evalplus ;;
  math500|numina|gpqa|livebench) echo evalscope ;;
  *) echo unknown ;; esac; }
task_of() { case "$1" in
  math500) echo math_500 ;; numina) echo numina_math ;; *) echo "$1" ;; esac; }

RESULT_ROOT="${PROJECT_DIR}/Eval/results/min_${ARCH}_${ALGO:-sft}"
mkdir -p "$RESULT_ROOT"
export ASCEND_RT_VISIBLE_DEVICES=${EVAL_NPU}

for bench in $BENCHES; do
  kind=$(backend_of "$bench"); task=$(task_of "$bench")
  out="${RESULT_ROOT}/${bench}"; mkdir -p "$out"
  echo ">>> [min] EVAL ${bench} (${kind}) | model=$EVAL_MODEL"
  case "$kind" in
    lm_eval)
      LIM=(); [ -n "$LM_EVAL_LIMIT" ] && LIM=(--limit "$LM_EVAL_LIMIT")
      lm_eval --model hf \
        --model_args "pretrained=${EVAL_MODEL},trust_remote_code=True,dtype=bfloat16,attn_implementation=eager" \
        --confirm_run_unsafe_code \
        --tasks "$task" --batch_size 1 --device npu:0 \
        "${LIM[@]}" --output_path "$out" || echo "[FAIL] $bench" ;;
    evalplus)
      evalplus.codegen --model "${EVAL_MODEL}" --backend hf --dataset "$task" --greedy --root "$out" || echo "[FAIL] $bench"
      S="$(ls -1 "${out}/${task}/"*.jsonl 2>/dev/null | head -n 1)"
      [ -n "$S" ] && evalplus.evaluate --dataset "$task" --samples "$S" --parallel "$(nproc)" || true ;;
    evalscope)
      evalscope eval --model "${EVAL_MODEL}" --datasets "$task" \
        --limit "$EVALSCOPE_LIMIT" --work_dir "$out" || echo "[FAIL] $bench" ;;
    *) echo "[SKIP] unknown benchmark: $bench" ;;
  esac
done

echo ">>> [min] done. results -> $RESULT_ROOT"
