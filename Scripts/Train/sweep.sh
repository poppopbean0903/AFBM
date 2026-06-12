#!/bin/bash
# 超参扫描: 对某个 config 的某个超参取多个值, 依次启动 DDP 训练。
# 每次运行把扫描值写进 ref, 输出目录 (SavedModels/<arch>/<algo>/<ref>/<run_name>/...) 可追溯。
#
# 用法示例:
#   CONFIG=../../config/DeepSeekV2Lite_ASAMWR.yaml \
#   SWEEP_KEY=model_config.asamr_rho SWEEP_VALUES="0.005 0.01 0.02" \
#   NPROC_PER_NODE=8 bash Scripts/Train/sweep.sh
set -e

# NPU / HCCL (同 train_ddp.sh)
export HCCL_CONNECT_TIMEOUT=1800
export HCCL_EXEC_TIMEOUT=1800
export HCCL_IF_IP=$(hostname -I | awk '{print $1}')
export ASCEND_LAUNCH_BLOCKING=1
export MASTER_ADDR=${MASTER_ADDR:-$(hostname -I | awk '{print $1}')}
export MASTER_PORT=${MASTER_PORT:-29500}
export RANK=${RANK:-0}
export WORLD_SIZE=${WORLD_SIZE:-1}
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export LAUNCHER=pytorch

NPROC_PER_NODE=${NPROC_PER_NODE:-8}
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-1}
DATASETS=${DATASETS:-flan,numina,glue}

# 扫描配置
CONFIG=${CONFIG:-../../config/DeepSeekV2Lite_ASAMWR.yaml}
SWEEP_KEY=${SWEEP_KEY:-model_config.asamr_rho}
SWEEP_VALUES=${SWEEP_VALUES:-"0.005 0.01 0.02"}
KEY_TAG=$(echo "$SWEEP_KEY" | sed 's/.*\.//')   # 取最后一段做目录标签

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJECT_DIR=$(cd "$SCRIPT_DIR/../.." && pwd)
MODEL_CKPT_DIR=${MODEL_CKPT_DIR:-/home/ma-user/work/cxw/model_ckpt}
ARCH=${ARCH:-ds_v2_lite}
case "$ARCH" in
  ds_v2_lite) CKPT_NAME=DeepSeek-V2-Lite ;;
  ds)         CKPT_NAME=DeepSeek-MoE-16B ;;
  kimi)       CKPT_NAME=Moonlight-16B-A3B ;;
  *) echo "!!! unknown ARCH=$ARCH"; exit 1 ;;
esac
MODEL_PATH=${MODEL_PATH:-${MODEL_CKPT_DIR}/${CKPT_NAME}}
cd "$SCRIPT_DIR"
cd ../   # -> Scripts/ , 与 train_ddp.sh 保持一致的相对路径
export MODEL_CKPT_DIR
export PYTHONPATH="${PYTHONPATH}:$(pwd):${PROJECT_DIR}"

for v in $SWEEP_VALUES; do
  echo ">>> [sweep] ${SWEEP_KEY}=${v}"
  torchrun \
    --node-rank=$RANK \
    --nnodes=$WORLD_SIZE \
    --nproc-per-node=$NPROC_PER_NODE \
    --master-addr=$MASTER_ADDR \
    --master-port=$MASTER_PORT \
    Train/batch_train.py \
      --config "$CONFIG" \
      --data_source json \
      --datasets "$DATASETS" \
      --batch_size $PER_DEVICE_BATCH_SIZE \
      --deepspeed Train/zero_stage3_config.json \
      --set "${SWEEP_KEY}=${v}" \
      --set "ref=sweep_${KEY_TAG}${v}" \
      --set "model_path=${MODEL_PATH}"
done

echo ">>> [sweep] all runs completed."
