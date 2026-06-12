#!/bin/bash
# 单个实验 (复现 "Advancing Expert Specialization for Better MoE" 设定):
#   单卡 LoRA 微调 -> 合并 LoRA -> 在该 benchmark 上评测。
# 训练/推理同卡, 算法与 benchmark 全部由 命令行/环境变量 配置。
#
# 论文设定 (Appendix H.2): LoRA r=32 alpha=128 lr=1e-4 dropout=0.1 bs=32,
#   每个 benchmark 单独用 6000 样本微调 3 epoch (~550 step), aux_loss alpha=0.001,
#   AFBM 的 ortho/variance 权重 beta=gamma=alpha; 推理先 merge LoRA 再生成。
#
# ===== 各算法训练参数 (公共: r=32 alpha=128 dropout=0.1 lr=1e-4 有效bs=32 3ep/~550step bf16) =====
#  ALGO(model_type)        | 算法专属参数 (model_config)                         | 来源
#  ------------------------|----------------------------------------------------|------
#  "" (空, 纯SFT)          | 无 (用预训练 gate, 不加负载均衡)                    | 基线
#  DeepSeekV2_AuxLoss      | aux_loss_alpha=0.001, seq_aux=true                 | baseline (With Aux Loss)
#  DeepSeekV2_GShard       | aux_loss_alpha=0.001, capacity_factor=1.25,        | baseline
#                          |   second_expert_policy=sampling, drop_tokens=true  |
#  DeepSeekV2_STMoE        | aux_loss_alpha=0.001, router_z_loss_coef=1e-3,     | baseline (ST-MoE)
#                          |   router_dropout=0.0                               |
#  DeepSeekV2_LossFree     | aux_loss_alpha=0.0, lfb_update_rate=1e-3,          | baseline (Loss-Free)
#                          |   lfb_update_rule=sign                             |
#  DeepSeekV2_AFBM         | variance_loss_weight=0.001, ortho_loss_weight=     | 本文方法 (Ours)
#                          |   0.001 (= beta/gamma)                             |
#  DeepSeekV2_AWR          | 权重派生路由, router_temperature=1.0               | repo 扩展
#  DeepSeekV2_ASAMR        | asamr_rho=0.01, asamr_tau=1e-6,                    | repo 扩展
#                          |   weak_center_mode=tokenwise_top2k (token 级)      |
#  DeepSeekV2_ASAMWR       | AWR 路由 + 扰动; asamr_rho=0.01, asamr_tau=1e-6,   | repo 扩展
#                          |   weak_center_mode=activation_count_topk_2k        |
#                          |   (batch-wise 激活计数选弱专家)                    |
# 覆盖示例: ASAMR_RHO / ASAMR_TAU / ASAMR_MODE / AUX_ALPHA
#
# 用法:
#   ALGO=DeepSeekV2_AuxLoss BENCH=gsm8k NPU=0 bash Scripts/run_experiment.sh
#   ALGO=DeepSeekV2_AFBM ARCH=ds_v2_lite BENCH=mmlu NPU=1 bash Scripts/run_experiment.sh
#   ALGO= BENCH=humaneval NPU=2 bash Scripts/run_experiment.sh      # ALGO 空 = 纯 SFT
set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)        # .../AFBM/Scripts
PROJECT_DIR=$(cd "$SCRIPT_DIR/.." && pwd)         # .../AFBM
MODEL_CKPT_DIR=${MODEL_CKPT_DIR:-/home/ma-user/work/cxw/model_ckpt}

# -------- 算法 / 架构 / benchmark --------
ARCH=${ARCH:-ds_v2_lite}                 # ds_v2_lite | ds | kimi (算法适配器目前仅 ds_v2_lite 完整)
ALGO=${ALGO:-DeepSeekV2_AFBM}            # 见 MODEL_REGISTRY; 空字符串 = 纯 SFT 基线
BENCH=${BENCH:-gsm8k}                    # gsm8k|math500|numina|mmlu|mmlu_pro|bbh|glue|gpqa|livebench|humaneval|mbpp
REF=${REF:-${ALGO:-sft}_${BENCH}}

# -------- 论文超参 (可覆盖) --------
EPOCHS=${EPOCHS:-3}
MAX_STEPS=${MAX_STEPS:-550}              # ~550 step (6000 样本 *3 / bs32); -1=按 epochs 全量
LR=${LR:-1e-4}
PER_DEVICE_BATCH=${PER_DEVICE_BATCH:-2}
GRAD_ACC=${GRAD_ACC:-16}                 # 有效 batch = PER_DEVICE_BATCH*GRAD_ACC = 32
MAX_LEN=${MAX_LEN:-512}
LORA_R=${LORA_R:-32}
LORA_ALPHA=${LORA_ALPHA:-128}
LORA_DROPOUT=${LORA_DROPOUT:-0.1}
AUX_ALPHA=${AUX_ALPHA:-0.001}           # L_aux 权重 (也用作 AFBM 的 beta/gamma)
EVAL_LIMIT=${EVAL_LIMIT:-100}           # 评测样本上限 (evalscope/-1=lm_eval 全量)

# -------- 设备 --------
NPU=${NPU:-0}
TRAIN_NPU=${TRAIN_NPU:-$NPU}
EVAL_NPU=${EVAL_NPU:-$NPU}
DO_TRAIN=${DO_TRAIN:-1}
DO_EVAL=${DO_EVAL:-1}

# -------- benchmark -> (训练数据, 评测后端, 评测任务) --------
# 训练/评测按 domain 对齐 (论文 Table 1)。训练数据可用 TRAIN_DATA 覆盖。
case "$BENCH" in
  gsm8k)     def_data=numina; EVAL_KIND=lm_eval;   EVAL_TASK=gsm8k ;;
  math500)   def_data=numina; EVAL_KIND=evalscope; EVAL_TASK=math_500 ;;
  numina)    def_data=numina; EVAL_KIND=evalscope; EVAL_TASK=numina_math ;;
  mmlu)      def_data=flan;   EVAL_KIND=lm_eval;   EVAL_TASK=mmlu ;;
  mmlu_pro)  def_data=flan;   EVAL_KIND=lm_eval;   EVAL_TASK=mmlu_pro ;;
  bbh)       def_data=flan;   EVAL_KIND=lm_eval;   EVAL_TASK=bbh ;;
  glue)      def_data=glue;   EVAL_KIND=lm_eval;   EVAL_TASK=glue ;;
  gpqa)      def_data=flan;   EVAL_KIND=evalscope; EVAL_TASK=gpqa ;;
  livebench) def_data=flan;   EVAL_KIND=evalscope; EVAL_TASK=livebench ;;
  humaneval) def_data=flan;   EVAL_KIND=evalplus;  EVAL_TASK=humaneval ;;
  mbpp)      def_data=flan;   EVAL_KIND=evalplus;  EVAL_TASK=mbpp ;;
  *) echo "!!! unknown BENCH=$BENCH"; exit 1 ;;
esac
TRAIN_DATA=${TRAIN_DATA:-$def_data}

# -------- 架构 -> 预训练权重 --------
case "$ARCH" in
  ds_v2_lite) CKPT_NAME=DeepSeek-V2-Lite ;;
  ds)         CKPT_NAME=DeepSeek-MoE-16B ;;
  kimi)       CKPT_NAME=Moonlight-16B-A3B ;;
  *) echo "!!! unknown ARCH=$ARCH"; exit 1 ;;
esac
MODEL_PATH=${MODEL_PATH:-${MODEL_CKPT_DIR}/${CKPT_NAME}}

# -------- 算法专属 model_config --set --------
algo_sets() {
  case "$ALGO" in
    DeepSeekV2_AFBM)
      echo "--set model_config.variance_loss_weight=${AUX_ALPHA} --set model_config.ortho_loss_weight=${AUX_ALPHA}" ;;
    DeepSeekV2_AuxLoss|DeepSeekV2_STMoE)
      echo "--set model_config.aux_loss_alpha=${AUX_ALPHA}" ;;
    DeepSeekV2_GShard)
      echo "--set model_config.aux_loss_alpha=${AUX_ALPHA}" ;;
    DeepSeekV2_LossFree)
      echo "--set model_config.aux_loss_alpha=0.0" ;;
    DeepSeekV2_AWR)
      echo "" ;;
    DeepSeekV2_ASAMR)
      echo "--set model_config.asamr_rho=${ASAMR_RHO:-0.01} --set model_config.asamr_tau=${ASAMR_TAU:-1e-6} --set model_config.asamr_weak_center_mode=${ASAMR_MODE:-tokenwise_top2k}" ;;
    DeepSeekV2_ASAMWR)
      # batch-wise 激活专家选择: 用整个 batch 的 selected_experts 激活计数挑弱专家
      echo "--set model_config.asamr_rho=${ASAMR_RHO:-0.01} --set model_config.asamr_tau=${ASAMR_TAU:-1e-6} --set model_config.asamr_weak_center_mode=${ASAMR_MODE:-activation_count_topk_2k}" ;;
    *) echo "" ;;
  esac
}

# -------- 分布式 (单卡) --------
export HCCL_CONNECT_TIMEOUT=1800
export ASCEND_LAUNCH_BLOCKING=${ASCEND_LAUNCH_BLOCKING:-0}
export MASTER_ADDR=${MASTER_ADDR:-127.0.0.1}
export MASTER_PORT=${MASTER_PORT:-$((29500 + NPU))}     # 不同卡用不同端口, 便于并行
export RANK=0 WORLD_SIZE=1
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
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
EVAL_MODEL=${EVAL_MODEL_DIR:-}
if [ "$DO_TRAIN" = "1" ]; then
  echo ">>> [exp] TRAIN | arch=$ARCH algo=${ALGO:-sft} bench=$BENCH data=$TRAIN_DATA npu=$TRAIN_NPU"
  SETS=( "--set" "ref=${REF}" \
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
         "--set" "data_config.datasets=${TRAIN_DATA}" )
  if [ -n "$ALGO" ]; then
    SETS+=( "--set" "model_type=${ALGO}" "--set" "use_custom_model=true" )
  else
    SETS+=( "--set" "model_type=null" "--set" "use_custom_model=false" )
  fi
  read -r -a ALGO_SETS <<< "$(algo_sets)"

  ASCEND_RT_VISIBLE_DEVICES=${TRAIN_NPU} torchrun \
    --nnodes=1 --nproc-per-node=1 \
    --master-addr=$MASTER_ADDR --master-port=$MASTER_PORT \
    Train/batch_train.py \
      --config "${PROJECT_DIR}/config/DeepSeekV2Lite_ASAMWR.yaml" \
      "${SETS[@]}" "${ALGO_SETS[@]}"

  SAVED=$(ls -td SavedModels/*/${REF}/saved_model_* 2>/dev/null | grep -v _merged | head -n 1)
  [ -z "$SAVED" ] && { echo "!!! [exp] no saved model"; exit 1; }
  SAVED_ABS=$(cd "$SAVED" && pwd)
  echo ">>> [exp] saved: $SAVED_ABS"

  # 合并 LoRA (论文: 推理前先 merge)
  if [ -f "$SAVED_ABS/adapter_config.json" ]; then
    MERGED="${SAVED_ABS}_merged"
    BASE_MODEL_DIR="$MODEL_PATH" LORA_MODEL_DIR="$SAVED_ABS" MERGED_MODEL_DIR="$MERGED" \
      python "${PROJECT_DIR}/Scripts/Inference/lora_merge.py"
    EVAL_MODEL="$MERGED"
  else
    EVAL_MODEL="$SAVED_ABS"
  fi
fi

[ "$DO_EVAL" = "1" ] || { echo ">>> [exp] train-only done."; exit 0; }
[ -z "$EVAL_MODEL" ] && { echo "!!! [exp] no model to eval (set EVAL_MODEL_DIR)"; exit 1; }
ensure_custom_code "$EVAL_MODEL"

# ================= 评测 =================
RESULT_DIR="${PROJECT_DIR}/Eval/results/${ARCH}_${ALGO:-sft}_${BENCH}"
mkdir -p "$RESULT_DIR"
export HF_ALLOW_CODE_EVAL=1
export FLASH_ATTENTION_FORCE_DISABLE=1 DISABLE_FLASH_ATTN=1
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
export ASCEND_RT_VISIBLE_DEVICES=${EVAL_NPU}

echo ">>> [exp] EVAL | kind=$EVAL_KIND task=$EVAL_TASK npu=$EVAL_NPU model=$EVAL_MODEL"
case "$EVAL_KIND" in
  lm_eval)
    LIM_ARG=(); [ "$EVAL_LIMIT" -gt 0 ] 2>/dev/null && LIM_ARG=(--limit "$EVAL_LIMIT")
    lm_eval --model hf \
      --model_args "pretrained=${EVAL_MODEL},trust_remote_code=True,dtype=bfloat16,attn_implementation=eager" \
      --confirm_run_unsafe_code \
      --tasks "$EVAL_TASK" --batch_size 1 --device npu:0 \
      "${LIM_ARG[@]}" --output_path "$RESULT_DIR" ;;
  evalplus)
    evalplus.codegen --model "${EVAL_MODEL}" --backend hf --dataset "$EVAL_TASK" --greedy --root "$RESULT_DIR"
    SAMPLES="$(ls -1 "${RESULT_DIR}/${EVAL_TASK}/"*.jsonl 2>/dev/null | head -n 1)"
    [ -n "$SAMPLES" ] && evalplus.evaluate --dataset "$EVAL_TASK" --samples "$SAMPLES" --parallel "$(nproc)" ;;
  evalscope)
    evalscope eval --model "${EVAL_MODEL}" --datasets "$EVAL_TASK" \
      --limit "$EVAL_LIMIT" --work_dir "$RESULT_DIR" ;;
esac
echo ">>> [exp] done. results -> $RESULT_DIR"
