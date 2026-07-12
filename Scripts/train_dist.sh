#!/bin/bash
# 分布式正式 pipeline (单机多卡): SFT 微调 -> NPU 合并 LoRA -> 论文 11 benchmark 评测。
# 训练用 DeepSpeed ZeRO-3 + MoE leaf-module 分片到多卡, 规避稀疏 MoE 的集合通信死锁与单卡 OOM。
#
# 用法:
#   bash Scripts/train_dist.sh                          # numina 训练 + math 评测 (gsm8k math500 numina)
#   TRAIN_NPUS=0,1 bash Scripts/train_dist.sh           # 指定训练卡数
#   EVAL_NPUS=0,1,2,3 bash Scripts/train_dist.sh        # 评测用卡 (默认=TRAIN_NPUS, 多卡数据并行)
#   MAX_STEPS=2 bash Scripts/train_dist.sh              # 小步数验证全链路
#   ALGO=DeepSeekV2_ASAMWR bash Scripts/train_dist.sh   # 自定义路由算法
#   DATASETS=balanced_20k bash Scripts/train_dist.sh    # mixed_dataset mixture
#   INLINE_EVAL=1 BENCHES="gsm8k" bash Scripts/train_dist.sh  # 同机评测(默认关)
#   EVAL_ONLY=1 EVAL_MODEL_DIR=<merged_dir> bash Scripts/train_dist.sh
set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJECT_DIR=$(cd "$SCRIPT_DIR/.." && pwd)
# shellcheck source=../submit_training/obs_paths.sh
source "${PROJECT_DIR}/submit_training/obs_paths.sh"
MODEL_CKPT_DIR=${MODEL_CKPT_DIR:-/home/ma-user/work/cxw/model_ckpt}
# shellcheck source=train_common.sh
source "${SCRIPT_DIR}/train_common.sh"

# -------- 训练配置 (对齐论文 Appendix H.2) --------
ARCH=${ARCH:-ds_v2_lite}
ALGO=${ALGO:-}                       # 默认空 = 纯 SFT
CONFIG=${CONFIG:-$(resolve_train_config "$ARCH" "$ALGO")}
DATASETS=${DATASETS:-numina}
DATA_SOURCE=${DATA_SOURCE:-$(infer_data_source "$DATASETS")}
MAX_STEPS=${MAX_STEPS:--1}           # -1 = 按 epoch 全量训练
EPOCHS=${EPOCHS:-3}
LR=${LR:-1e-4}
GLOBAL_BATCH=${GLOBAL_BATCH:-32}     # 论文有效 batch=32 (固定); per-device 由卡数派生
PER_DEVICE_BATCH=${PER_DEVICE_BATCH:-}     # 留空 = GLOBAL_BATCH/(NPROC*GRAD_ACC); 显式设置则覆盖
GRAD_ACC=${GRAD_ACC:-1}              # 有效 batch = PER_DEVICE_BATCH * GRAD_ACC * NPROC
MAX_LEN=${MAX_LEN:-512}
GROUP_BY_LENGTH=${GROUP_BY_LENGTH:-true}
GRAD_CKPT=${GRAD_CKPT:-true}
LORA_R=${LORA_R:-32}
LORA_ALPHA=${LORA_ALPHA:-128}
LORA_DROPOUT=${LORA_DROPOUT:-0.1}
REF=${REF:-dist_sft}
ASAMR_MODE=${ASAMR_MODE:-batch_accum_top2k}
INLINE_EVAL=${INLINE_EVAL:-0}        # 0=只训+上传; 1=同机评测(旧行为)

# -------- 评测配置 (仅 INLINE_EVAL=1 时使用) --------
BENCH_LOCAL_ONLY="numina gpqa livebench"
BENCH_MULTIDOMAIN="mmlu mmlu_pro bbh glue"
BENCH_CODE="humaneval mbpp"
BENCH_MATH="gsm8k math500"
BENCH_MA_ALL="${BENCH_MULTIDOMAIN} ${BENCH_CODE} ${BENCH_MATH}"
BENCH_ALL="${BENCH_MA_ALL} ${BENCH_LOCAL_ONLY}"

ASPECT=${ASPECT:-}
if [ -z "${BENCHES+x}" ]; then
  BENCHES=""
  if [ -n "$ASPECT" ]; then
    case "$ASPECT" in
      multi-domain|multidomain|multi_domain|general) BENCHES="$BENCH_MULTIDOMAIN" ;;
      code)  BENCHES="$BENCH_CODE" ;;
      math)  BENCHES="$BENCH_MATH" ;;
      all)   BENCHES="$BENCH_ALL" ;;
      *) echo "!!! unknown ASPECT=$ASPECT"; exit 1 ;;
    esac
  fi
fi
if [ "$INLINE_EVAL" = "1" ] && [ "${RUN_LOCAL_EVAL:-}" != "1" ] && [ -n "$BENCHES" ]; then
  # shellcheck source=eval_offline_env.sh
  source "${SCRIPT_DIR}/eval_offline_env.sh"
  _filtered=$(filter_out_local_only_benches "$BENCHES")
  if [ "$_filtered" != "$BENCHES" ]; then
    echo ">>> [dist] skip local-only benches on MA: ${BENCH_LOCAL_ONLY}"
    BENCHES="$_filtered"
  fi
  [ -n "${MA_JOB_NAME:-}" ] && EVAL_OFFLINE=1
fi
LM_EVAL_LIMIT=${LM_EVAL_LIMIT:-}
EVALSCOPE_LIMIT=${EVALSCOPE_LIMIT:-}

# -------- 设备 / 开关 --------
TRAIN_NPUS=${TRAIN_NPUS:-0,1,2,3}
NPROC=$(echo "$TRAIN_NPUS" | awk -F, '{print NF}')
if [ -z "$PER_DEVICE_BATCH" ]; then
  PER_DEVICE_BATCH=$(( GLOBAL_BATCH / (NPROC * GRAD_ACC) ))
  [ "$PER_DEVICE_BATCH" -lt 1 ] && PER_DEVICE_BATCH=1
fi
DS_CONFIG=${DS_CONFIG:-Train/zero_stage3_config.json}
EVAL_NPUS=${EVAL_NPUS:-${TRAIN_NPUS}}
DO_MERGE=${DO_MERGE:-1}
MERGE_DEVICE=${MERGE_DEVICE:-npu}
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

# -------- HF 缓存 + 离线模式 --------
# shellcheck source=eval_offline_env.sh
source "${SCRIPT_DIR}/eval_offline_env.sh"
setup_eval_env "$PROJECT_DIR"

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
  MODEL_TAG=$(short_arch_tag "$ARCH")
  ALGO_TAG=$(short_algo_tag "$ALGO")
  DATA_TAG=$(sanitize_tag "${DATASETS//,/_}")
  HPARAMS=$(build_hparams_tag "$LR" "$GLOBAL_BATCH" "$GRAD_ACC" "$EPOCHS" "$MAX_STEPS" "$MAX_LEN" "$LORA_R" "$LORA_ALPHA")
  case "${TRAIN_ROUTER_LORA:-1}" in
    1|true|TRUE|yes|YES) HPARAMS="${HPARAMS}_rt1" ;;
  esac
  TRAIN_TAG=${TRAIN_TAG:-$(build_train_tag "$MODEL_TAG" "$ALGO_TAG" "$DATA_TAG" "$HPARAMS")}
  RUN_TAG=${RUN_TAG:-$TRAIN_TAG}
  OBS_MODEL_REL=${OBS_MODEL_REL:-$(obs_saved_models_relpath "$MODEL_TAG" "$ALGO_TAG" "$DATA_TAG" "$HPARAMS")}
  OBS_EVAL_ID=${OBS_EVAL_ID:-$TRAIN_TAG}
  RUN_NAME=${RUN_NAME:-$(build_run_name "$DATASETS" "$LR" "$GLOBAL_BATCH" "$GRAD_ACC" "$EPOCHS" "$MAX_STEPS" "$MAX_LEN" "$LORA_R" "$LORA_ALPHA")}
  case "${TRAIN_ROUTER_LORA:-1}" in
    1|true|TRUE|yes|YES) RUN_NAME="${RUN_NAME}_rt1" ;;
  esac
  RESULT_ROOT=$(build_result_root "$PROJECT_DIR" "$ARCH" "$ALGO" "$REF" "$RUN_NAME")
  mkdir -p "$RESULT_ROOT"
  TRAIN_LOG="${RESULT_ROOT}/train.log"
  echo ">>> [dist] TRAIN | arch=$ARCH algo=${ALGO:-sft} data=$DATASETS source=$DATA_SOURCE"
  echo ">>> [dist] TRAIN_TAG=$TRAIN_TAG"
  echo ">>> [dist] OBS_MODEL_REL=$OBS_MODEL_REL"
  echo ">>> [dist] RESULT_ROOT=$RESULT_ROOT TRAIN_LOG=$TRAIN_LOG"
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
         "--set" "training_config.logging_steps=${LOGGING_STEPS:-1}" \
         "--set" "training_config.moe_metrics_steps=${MOE_METRICS_STEPS:-50}" \
         "--set" "training_config.moe_eval_max_samples=${MOE_EVAL_MAX_SAMPLES:-1024}" \
         "--set" "lora_config.r=${LORA_R}" \
         "--set" "lora_config.lora_alpha=${LORA_ALPHA}" \
         "--set" "lora_config.lora_dropout=${LORA_DROPOUT}" \
         "--set" "lora_config.train_router=${TRAIN_ROUTER_LORA:-1}" \
         "--set" "data_config.data_source=${DATA_SOURCE}" )
  export TRAIN_TAG HPARAMS MODEL_TAG ALGO_TAG DATA_TAG GLOBAL_BATCH
  export TB_LOGGING_DIR="${PROJECT_DIR}/Output/Tensorboard/${MODEL_TAG}/${DATA_TAG}/${ALGO_TAG}/${HPARAMS}"
  mkdir -p "$TB_LOGGING_DIR"

  if [ "$DATA_SOURCE" = "mixed" ]; then
    SETS+=( "--set" "data_config.mixture=${DATASETS}" "--set" "data_config.datasets=${DATASETS}" )
  else
    SETS+=( "--set" "data_config.datasets=${DATASETS}" )
  fi
  if [ -n "$ALGO" ]; then
    SETS+=( "--set" "model_type=${ALGO}" "--set" "use_custom_model=true" )
  else
    SETS+=( "--set" "model_type=null" "--set" "use_custom_model=false" )
  fi
  case "$ALGO" in
    DeepSeekV2_AFBM)
      SETS+=( "--set" "model_config.variance_loss_weight=${AFBM_VARIANCE_WEIGHT:-0.001}" \
              "--set" "model_config.ortho_loss_weight=${AFBM_ORTHO_WEIGHT:-0.001}" )
      ;;
    DeepSeekV2_ASAMR|DeepSeekV2_ASAMWR)
      SETS+=( "--set" "model_config.asamr_rho=${ASAMR_RHO:-0.01}" \
              "--set" "model_config.asamr_tau=${ASAMR_TAU:-1e-6}" \
              "--set" "model_config.asamr_weak_center_mode=${ASAMR_MODE}" )
      ;;
  esac

  [ "$NPROC" -gt 1 ] && SETS+=( "--deepspeed" "${DS_CONFIG}" )

  echo ">>> [dist] NPUs=${TRAIN_NPUS} nproc=${NPROC} deepspeed=$([ "$NPROC" -gt 1 ] && echo "${DS_CONFIG}" || echo none)"
  # TRAIN_NPUS = Ascend logical ids (0..N-1), not npu-smi board ids.
  set +e
  ASCEND_RT_VISIBLE_DEVICES=${TRAIN_NPUS} torchrun \
    --nnodes=1 --nproc-per-node=${NPROC} \
    --master-addr=$MASTER_ADDR --master-port=$MASTER_PORT \
    Train/batch_train.py \
      --config "${PROJECT_DIR}/${CONFIG}" \
      "${SETS[@]}" 2>&1 | tee "$TRAIN_LOG"
  TRAIN_RC=${PIPESTATUS[0]}
  set -e
  [ "$TRAIN_RC" -ne 0 ] && { echo "!!! training failed (rc=$TRAIN_RC)"; exit "$TRAIN_RC"; }

  SAVED=$(latest_saved_under_ref "$ARCH" "$ALGO" "$REF")
  [ -z "$SAVED" ] && { echo "!!! no saved model"; exit 1; }
  SAVED_ABS=$(cd "$SAVED" && pwd)
  echo ">>> [dist] saved: $SAVED_ABS"

  EVAL_MODEL="$SAVED_ABS"
  if [ "$DO_MERGE" = "1" ] && [ -f "$SAVED_ABS/adapter_config.json" ]; then
    MERGED="${SAVED_ABS}_merged"
    echo ">>> [dist] merge LoRA on ${MERGE_DEVICE} -> $MERGED" | tee -a "$TRAIN_LOG"
    MERGE_NPU="${EVAL_NPUS%%,*}"
    set +e
    ASCEND_RT_VISIBLE_DEVICES=${MERGE_NPU} \
      BASE_MODEL_DIR="$MODEL_PATH" LORA_MODEL_DIR="$SAVED_ABS" MERGED_MODEL_DIR="$MERGED" \
      MERGE_DEVICE="$MERGE_DEVICE" \
      python "${PROJECT_DIR}/Scripts/Inference/lora_merge.py" 2>&1 | tee -a "$TRAIN_LOG"
    MERGE_RC=${PIPESTATUS[0]}
    set -e
    [ "$MERGE_RC" -ne 0 ] && { echo "!!! merge failed (rc=$MERGE_RC)"; exit "$MERGE_RC"; }
    EVAL_MODEL="$MERGED"
  fi

  if [ -f "$EVAL_MODEL/adapter_config.json" ] || [ -f "$EVAL_MODEL/config.json" ]; then
    echo ">>> [dist] patch train chat template -> $EVAL_MODEL" | tee -a "$TRAIN_LOG"
    python3 "${PROJECT_DIR}/Scripts/Inference/chat_template.py" "$EVAL_MODEL" 2>&1 | tee -a "$TRAIN_LOG"
  fi

  export TRAIN_LOG RESULT_ROOT EVAL_MODEL SAVED_MODELS_ROOT
  export RUN_TAG OBS_OUTPUT_BASE OBS_MODEL_REL OBS_EVAL_ID
  export JOB_TYPE=train LOG_TAG="$TRAIN_TAG" JOB_STATUS=success
  export TRAIN_TAG HPARAMS
  # TB path mirrors batch_train layout
  export TB_LOGGING_DIR="${TB_LOGGING_DIR:-${PROJECT_DIR}/Output/Tensorboard/${MODEL_TAG}/${DATA_TAG}/${ALGO_TAG}/${HPARAMS}}"
  export OBS_TB_REL="tensorboard/${MODEL_TAG}/${DATA_TAG}/${ALGO_TAG}/${HPARAMS}"
  if [ -f "${TB_LOGGING_DIR}/moe_metrics_final.json" ]; then
    export MOE_METRICS_JSON="${TB_LOGGING_DIR}/moe_metrics_final.json"
  elif [ -f "${SAVED_ABS}/moe_metrics_final.json" ]; then
    export MOE_METRICS_JSON="${SAVED_ABS}/moe_metrics_final.json"
  fi
  [ -n "${SAVED_ABS:-}" ] && export LORA_CKPT_DIR="$SAVED_ABS"
  echo ">>> [dist] upload train.log + model -> ${OBS_OUTPUT_BASE%/}/${OBS_MODEL_REL}/"
  echo ">>> [dist] TB_LOGGING_DIR=$TB_LOGGING_DIR"
  UPLOAD_PHASE=train bash "${SCRIPT_DIR}/ma_upload_results.sh" || true
  UPLOAD_PHASE=model bash "${SCRIPT_DIR}/ma_upload_results.sh" || true
  UPLOAD_PHASE=tensorboard bash "${SCRIPT_DIR}/ma_upload_results.sh" || true
  UPLOAD_PHASE=moe_metrics bash "${SCRIPT_DIR}/ma_upload_results.sh" || true
  UPLOAD_PHASE=job_logs bash "${SCRIPT_DIR}/ma_upload_results.sh" || true

  if [ "$INLINE_EVAL" != "1" ]; then
    echo ">>> [dist] INLINE_EVAL=0: skip inline eval. Submit eval via:"
    echo "    bash submit_training/submit_eval_groups.sh --train-tag ${TRAIN_TAG}"
    exit 0
  fi
fi
ensure_custom_code "$EVAL_MODEL"

# ================= 评测 (仅 INLINE_EVAL=1) =================
[ -n "$ASPECT" ] && echo ">>> [dist] ASPECT=$ASPECT | benches=$BENCHES"
[ -z "$BENCHES" ] && { echo "!!! INLINE_EVAL=1 需要 BENCHES 或 ASPECT"; exit 1; }

if [ -n "${RUN_NAME:-}" ]; then
  : "${RESULT_ROOT:=$(build_result_root "$PROJECT_DIR" "$ARCH" "$ALGO" "$REF" "$RUN_NAME")}"
elif [ "$EVAL_ONLY" = "1" ] && [ -n "${RUN_TAG:-}" ]; then
  RESULT_ROOT="${PROJECT_DIR}/Eval/results/${RUN_TAG}"
else
  RESULT_ROOT=$(result_root_from_model_dir "$PROJECT_DIR" "$EVAL_MODEL")
fi
mkdir -p "$RESULT_ROOT"
echo ">>> [dist] RESULT_ROOT=$RESULT_ROOT"

echo ">>> [dist] EVAL parallel | npus=$EVAL_NPUS model=$EVAL_MODEL"
export EVAL_MODEL RESULT_ROOT BENCHES EVAL_NPUS LM_EVAL_LIMIT EVALSCOPE_LIMIT PROJECT_DIR
export EVALSCOPE_MODEL_ARGS EVAL_BASE_MODEL
export GSM8K_NUM_FEWSHOT MATH500_NUM_FEWSHOT GSM8K_MAX_GEN_TOKS MATH500_MAX_GEN_TOKS
export EVAL_PROMPT_PREVIEW EVAL_FAILFAST EVAL_FAILFAST_N
export EVAL_DEBUG_SAMPLES EVAL_LOG_FAILURES EVAL_LOG_INTERVAL EVAL_LOG_MAX_TOKEN_CASES
export UPLOAD_EACH_BENCH="${UPLOAD_TO_OBS:-true}"
export MA_UPLOAD_SCRIPT="${SCRIPT_DIR}/ma_upload_results.sh"
export OBS_OUTPUT_BASE RUN_TAG UPLOAD_TO_OBS OBS_EVAL_ID OBS_MODEL_REL
export VLLM_EVAL EVALSCOPE_TP EVALSCOPE_BATCH VLLM_PORT VLLM_GPU_UTIL VLLM_MAX_MODEL_LEN EVAL_BATCH_SIZE
set +e
bash "${PROJECT_DIR}/Eval/eval_parallel.sh"; EVAL_RC=$?
set -e

echo ">>> [dist] done (eval_rc=$EVAL_RC). results -> $RESULT_ROOT"
python3 "${PROJECT_DIR}/Eval/summarize_run.py" "$RESULT_ROOT" || true

# Upsert unified leaderboard CSV before/with OBS upload.
_UPD_CSV="${PROJECT_DIR}/Process_Results/update_eval_results_csv.py"
if [ -f "$_UPD_CSV" ]; then
  echo ">>> [dist] upsert eval_results.csv tag=${OBS_EVAL_ID:-$RUN_TAG}"
  python3 "$_UPD_CSV" --source-tag "${OBS_EVAL_ID:-$RUN_TAG}" --result-root "$RESULT_ROOT" \
    || echo "[WARN] eval_results.csv upsert failed"
fi

export EVAL_MODEL RESULT_ROOT SAVED_MODELS_ROOT
[ -n "${SAVED_ABS:-}" ] && export LORA_CKPT_DIR="$SAVED_ABS"
echo ">>> [dist] upload eval results (full)"
UPLOAD_PHASE=eval RESULT_SUBDIR="" bash "${SCRIPT_DIR}/ma_upload_results.sh"
exit "$EVAL_RC"
