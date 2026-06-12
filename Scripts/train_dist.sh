#!/bin/bash
# 分布式正式 pipeline (单机多卡): SFT 微调 -> NPU 合并 LoRA -> 论文 11 benchmark 评测。
# 训练用 DeepSpeed ZeRO-3 + MoE leaf-module 分片到多卡, 规避稀疏 MoE 的集合通信死锁与单卡 OOM。
#
# 用法:
#   bash Scripts/train_dist.sh                          # numina 训练 + math 评测 (gsm8k math500 numina)
#   TRAIN_NPUS=0,1 bash Scripts/train_dist.sh           # 指定 2 卡
#   MAX_STEPS=2 bash Scripts/train_dist.sh              # 小步数验证全链路
#   ALGO=DeepSeekV2_ASAMWR bash Scripts/train_dist.sh   # 自定义路由算法
#   ASPECT=math bash Scripts/train_dist.sh              # 按大类评测 (multi-domain|code|math)
#   BENCHES="gsm8k mmlu" bash Scripts/train_dist.sh     # 自定义 benchmark 列表 (优先于 ASPECT)
#   EVAL_ONLY=1 EVAL_MODEL_DIR=<merged_dir> bash Scripts/train_dist.sh
set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJECT_DIR=$(cd "$SCRIPT_DIR/.." && pwd)
MODEL_CKPT_DIR=${MODEL_CKPT_DIR:-/home/ma-user/work/cxw/model_ckpt}
# shellcheck source=train_common.sh
source "${SCRIPT_DIR}/train_common.sh"

# -------- 训练配置 (对齐论文 Appendix H.2) --------
# 22–37 行里，除了 CONFIG（选文件）和 ARCH/ALGO（兼选文件+覆盖），
# 其余训练超参在真实运行时都会用 shell 默认值覆盖 YAML；
# 想改它们必须设环境变量（如 LR=5e-5 bash train_dist.sh），只改 yaml 无效。
ARCH=${ARCH:-ds_v2_lite}
ALGO=${ALGO:-}                       # 默认空 = 纯 SFT
CONFIG=${CONFIG:-$(resolve_train_config "$ARCH" "$ALGO")}
DATASETS=${DATASETS:-numina}   # 论文训练数据
MAX_STEPS=${MAX_STEPS:--1}           # -1 = 按 epoch 全量训练
EPOCHS=${EPOCHS:-3}
LR=${LR:-1e-4}
PER_DEVICE_BATCH=${PER_DEVICE_BATCH:-32}   # 开重计算后单卡峰值~低位, 可逐步上调; 看 npu-smi 余量(单进程上限约 30GB)
GRAD_ACC=${GRAD_ACC:-1}              # 有效 batch = PER_DEVICE_BATCH * GRAD_ACC * NPROC
MAX_LEN=${MAX_LEN:-1024}            # 覆盖 99% 样本(仅截断 0.9%, 保留 numina 长 CoT)
GROUP_BY_LENGTH=${GROUP_BY_LENGTH:-true}   # 按长度分桶, 减少 padding 浪费
GRAD_CKPT=${GRAD_CKPT:-true}
LORA_R=${LORA_R:-32}
LORA_ALPHA=${LORA_ALPHA:-128}
LORA_DROPOUT=${LORA_DROPOUT:-0.1}
REF=${REF:-dist_sft}

# -------- 评测配置 (对齐论文 Table 1 三大类) --------
# multi-domain: MMLU, MMLU-pro, BBH, GLUE, Livebench, GPQA
BENCH_MULTIDOMAIN="mmlu mmlu_pro bbh glue gpqa livebench"
# code: HumanEval, MBPP
BENCH_CODE="humaneval mbpp"
# math: GSM8K, MATH500, NuminaTest
BENCH_MATH="gsm8k math500 numina"
BENCH_ALL="${BENCH_MULTIDOMAIN} ${BENCH_CODE} ${BENCH_MATH}"

ASPECT=${ASPECT:-math}   # multi-domain | code | math
if [ -z "${BENCHES+x}" ]; then
  case "$ASPECT" in
    multi-domain|multidomain|multi_domain|general) BENCHES="$BENCH_MULTIDOMAIN" ;;
    code)  BENCHES="$BENCH_CODE" ;;
    math)  BENCHES="$BENCH_MATH" ;;
    all|"") BENCHES="$BENCH_ALL" ;;
    *) echo "!!! unknown ASPECT=$ASPECT (multi-domain|code|math|all)"; exit 1 ;;
  esac
fi
LM_EVAL_LIMIT=${LM_EVAL_LIMIT:-}    # lm_eval 样本上限; 空=全量(论文); 调试可设小值
EVALSCOPE_LIMIT=${EVALSCOPE_LIMIT:-100}

# -------- 设备 / 开关 --------
TRAIN_NPUS=${TRAIN_NPUS:-0,1,2,3}        # 训练用 NPU 列表 (单机多卡)
NPROC=$(echo "$TRAIN_NPUS" | awk -F, '{print NF}')
DS_CONFIG=${DS_CONFIG:-Train/zero_stage3_config.json}   # ZeRO-3 无 offload: 参数分片到多卡(单卡仅 ~8GB), HCCL 按需 gather; 比 CPU offload 快得多, 又留足激活余量
EVAL_NPU=${EVAL_NPU:-0}
DO_MERGE=${DO_MERGE:-1}
MERGE_DEVICE=${MERGE_DEVICE:-npu}        # LoRA 合并设备: npu 加速 / cpu
EVAL_ONLY=${EVAL_ONLY:-0}
EVAL_MODEL_DIR=${EVAL_MODEL_DIR:-}

case "$ARCH" in
  ds_v2_lite) CKPT_NAME=DeepSeek-V2-Lite ;;
  ds)         CKPT_NAME=DeepSeek-MoE-16B ;;
  kimi)       CKPT_NAME=Moonlight-16B-A3B ;;
  *) echo "!!! unknown ARCH=$ARCH"; exit 1 ;;
esac
MODEL_PATH=${MODEL_PATH:-${MODEL_CKPT_DIR}/${CKPT_NAME}}
[ -f "$MODEL_PATH/config.json" ] || { echo "!!! model not found: $MODEL_PATH (check ma_fetch_model_ckpt.sh / OBS upload)"; exit 1; }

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
export HCCL_CONNECT_TIMEOUT=${HCCL_CONNECT_TIMEOUT:-7200}
export HCCL_EXEC_TIMEOUT=${HCCL_EXEC_TIMEOUT:-7200}
export ASCEND_LAUNCH_BLOCKING=${ASCEND_LAUNCH_BLOCKING:-0}
export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
export MASTER_PORT=${MASTER_PORT:-29555}
export MODEL_CKPT_DIR
cd "$SCRIPT_DIR"
export PYTHONPATH="${PYTHONPATH}:$(pwd):${PROJECT_DIR}"

ensure_custom_code() {
  local dst="$1" src="${PROJECT_DIR}/Model/${ARCH}"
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
  echo ">>> [dist] TRAIN | arch=$ARCH algo=${ALGO:-sft} config=$CONFIG ref=$REF run=$RUN_NAME"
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
         "--set" "training_config.group_by_length=${GROUP_BY_LENGTH}" \
         "--set" "training_config.gradient_checkpointing=${GRAD_CKPT}" \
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

  echo ">>> [dist] NPUs=${TRAIN_NPUS} nproc=${NPROC} deepspeed=$([ "$NPROC" -gt 1 ] && echo "${DS_CONFIG}" || echo none)"
  ASCEND_RT_VISIBLE_DEVICES=${TRAIN_NPUS} torchrun \
    --nnodes=1 --nproc-per-node=${NPROC} \
    --master-addr=$MASTER_ADDR --master-port=$MASTER_PORT \
    Train/batch_train.py \
      --config "${PROJECT_DIR}/${CONFIG}" \
      "${SETS[@]}"

  SAVED=$(latest_saved_under_ref "$ARCH" "$ALGO" "$REF")
  [ -z "$SAVED" ] && { echo "!!! no saved model"; exit 1; }
  SAVED_ABS=$(cd "$SAVED" && pwd)
  echo ">>> [dist] saved: $SAVED_ABS"

  EVAL_MODEL="$SAVED_ABS"
  if [ "$DO_MERGE" = "1" ] && [ -f "$SAVED_ABS/adapter_config.json" ]; then
    MERGED="${SAVED_ABS}_merged"
    echo ">>> [dist] merge LoRA on ${MERGE_DEVICE} -> $MERGED"
    ASCEND_RT_VISIBLE_DEVICES=${EVAL_NPU} \
      BASE_MODEL_DIR="$MODEL_PATH" LORA_MODEL_DIR="$SAVED_ABS" MERGED_MODEL_DIR="$MERGED" \
      MERGE_DEVICE="$MERGE_DEVICE" \
      python "${PROJECT_DIR}/Scripts/Inference/lora_merge.py"
    EVAL_MODEL="$MERGED"
  fi
fi
ensure_custom_code "$EVAL_MODEL"

# ================= 评测 (论文 11 benchmark, 三大类) =================
[ -n "$ASPECT" ] && echo ">>> [dist] ASPECT=$ASPECT | benches=$BENCHES"
# benchmark -> 评测后端 + 任务 id
backend_of() { case "$1" in
  gsm8k|mmlu|mmlu_pro|bbh|glue) echo lm_eval ;;
  humaneval|mbpp)              echo evalplus ;;
  math500|numina|gpqa|livebench) echo evalscope ;;
  *) echo unknown ;; esac; }
task_of() { case "$1" in
  math500) echo math_500 ;; numina) echo numina_math ;; *) echo "$1" ;; esac; }

if [ -n "${RUN_NAME:-}" ]; then
  RESULT_ROOT=$(build_result_root "$PROJECT_DIR" "$ARCH" "$ALGO" "$REF" "$RUN_NAME")
else
  RESULT_ROOT=$(result_root_from_model_dir "$PROJECT_DIR" "$EVAL_MODEL")
fi
mkdir -p "$RESULT_ROOT"
echo ">>> [dist] RESULT_ROOT=$RESULT_ROOT"

if [ "$EVAL_ONLY" != "1" ]; then
  export EVAL_MODEL SAVED_MODELS_ROOT
  [ -n "${SAVED_ABS:-}" ] && export LORA_CKPT_DIR="$SAVED_ABS"
  echo ">>> [dist] upload trained model (before eval)"
  UPLOAD_PHASE=model bash "${SCRIPT_DIR}/ma_upload_results.sh"
fi

export ASCEND_RT_VISIBLE_DEVICES=${EVAL_NPU}

for bench in $BENCHES; do
  kind=$(backend_of "$bench"); task=$(task_of "$bench")
  out="${RESULT_ROOT}/${bench}"; mkdir -p "$out"
  echo ">>> [dist] EVAL ${bench} (${kind}) | model=$EVAL_MODEL"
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

echo ">>> [dist] done. results -> $RESULT_ROOT"

export EVAL_MODEL RESULT_ROOT SAVED_MODELS_ROOT
[ -n "${SAVED_ABS:-}" ] && export LORA_CKPT_DIR="$SAVED_ABS"
echo ">>> [dist] upload eval results"
UPLOAD_PHASE=eval bash "${SCRIPT_DIR}/ma_upload_results.sh"
