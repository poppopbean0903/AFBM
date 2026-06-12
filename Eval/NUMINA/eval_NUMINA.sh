#!/usr/bin/env bash

# 命令行参数解析
npu_id="${1:-1}"
model_name="${2:-"DeepSeek-V2-Lite"}"
llama_model_path="${3:-"../../../Models/$model_name"}"
val_tag="${4:-cot-NUM-volume-NI-val_set#cot-NUM-quantity-FV-val_set#cot-NUM-distance-FV-val_set#cot-NUM-volume-FV-val_set}"
pretrained_path=$llama_model_path
# 数据集路径配置
dataset_root="../Dataset/NUMINA-dataset"
numina_train_set_root="$dataset_root/train"
numina_val_set_root="$dataset_root/validation"

# 环境变量配置（与 run_numina.sh 保持一致）
which_python=$(which python)
export PYTHONPATH=${PYTHONPATH}:${which_python}:.
# export CUDA_VISIBLE_DEVICES=3  # NPU环境不需要此配置
export NCCL_P2P_DISABLE=1
export OMP_STACKSIZE=256M
ulimit -n 4096
export HF_ENDPOINT=https://hf-mirror.com

export ASCEND_RT_VISIBLE_DEVICES="$npu_id"
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
export NPU_VISIBLE_DEVICES=$npu_id
# NPU 精度模式配置 (避免ACL_PRECISION_MODE错误)
export ASCEND_LAUNCH_BLOCKING=1
export PRECISION_MODE="allow_fp32_to_fp16"
export HCCL_CONNECT_TIMEOUT=1200
# 评估参数
evaluate=True
cot=True
ls=False

# 打印配置信息
echo "==================== Evaluation Config ===================="
echo "LLaMA Model Path: $llama_model_path"
echo "Pretrained Path: $pretrained_path"
echo "Dataset Root: $dataset_root"
echo "Train Set Root: $numina_train_set_root"
echo "Val Set Root: $numina_val_set_root"
echo "Validation Tag: $val_tag"
echo "CoT: $cot"
echo "LS: $ls"
echo "==========================================================="

# 运行评估
cd NUMINA/benchmark/
python tasks/train_numina.py \
  scripts/config_numina.py \
  model.llama_model_path "$llama_model_path" \
  pretrained_path "$pretrained_path" \
  numina_train_set_root "$numina_train_set_root" \
  numina_val_set_root "$numina_val_set_root" \
  evaluate "$evaluate" \
  val_tag "$val_tag" \
  cot "$cot" \
  ls "$ls"
