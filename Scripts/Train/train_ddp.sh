#!/bin/bash
set -x

# NPU / HCCL
export HCCL_CONNECT_TIMEOUT=1800
export HCCL_EXEC_TIMEOUT=1800
export HCCL_IF_IP=$(hostname -I | awk '{print $1}')
export ASCEND_LAUNCH_BLOCKING=1

export MASTER_ADDR=${MASTER_ADDR:-$(hostname -I | awk '{print $1}')}
export MASTER_PORT=${MASTER_PORT:-29500}
export RANK=${RANK:-0}
export WORLD_SIZE=${WORLD_SIZE:-1}

# HuggingFace 镜像
export HF_ENDPOINT=https://hf-mirror.com

# 使用 pytorch launcher（与 torchrun 配合）
export LAUNCHER=pytorch

NPROC_PER_NODE=${NPROC_PER_NODE:-8}
PER_DEVICE_BATCH_SIZE=${PER_DEVICE_BATCH_SIZE:-1}
GRADIENT_ACC=${GRADIENT_ACC:-16}

# 项目路径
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
CONFIG=${CONFIG:-../../config/DeepSeekV2Lite_ASAMWR.yaml}

cd "$SCRIPT_DIR"
cd ../
export MODEL_CKPT_DIR
export PYTHONPATH="${PYTHONPATH}:$(pwd):${PROJECT_DIR}"

echo ">>> Starting DeepSpeed ZeRO-3 training on $NPROC_PER_NODE NPUs"
torchrun \
  --node-rank=$RANK \
  --nnodes=$WORLD_SIZE \
  --nproc-per-node=$NPROC_PER_NODE \
  --master-addr=$MASTER_ADDR \
  --master-port=$MASTER_PORT \
  Train/batch_train.py \
    --config "$CONFIG" \
    --data_source json \
    --datasets flan,numina,glue \
    --batch_size $PER_DEVICE_BATCH_SIZE \
    --deepspeed Train/zero_stage3_config.json \
    --set "model_path=${MODEL_PATH}"

echo ">>> Training completed."
