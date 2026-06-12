#!/usr/bin/env bash
set -euo pipefail

npu_id="${1:-5}"
MODEL_IDENTIFIER="${2:-../Models/DeepSeek-V2-Lite}"

echo "=== Running TABLE benchmarks (no-dup) with NPU: ${npu_id}, Model: ${MODEL_IDENTIFIER} ==="

# ---------------- Environment ----------------
export HF_ALLOW_CODE_EVAL=1
export HF_ENDPOINT="https://hf-mirror.com"
export FLASH_ATTENTION_FORCE_DISABLE=1
export DISABLE_FLASH_ATTN=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
HF_CACHE_ROOT="$(cd "${SCRIPT_DIR}/../Dataset/hf_dataset" && pwd)"
export HF_HOME="${HF_CACHE_ROOT}"
export HF_DATASETS_CACHE="${HF_CACHE_ROOT}/datasets"
export TRANSFORMERS_CACHE="${HF_CACHE_ROOT}/transformers"
export HF_HUB_CACHE="${HF_CACHE_ROOT}/hub"

export ASCEND_RT_VISIBLE_DEVICES="${npu_id}"
export NPU_VISIBLE_DEVICES="${npu_id}"
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
export ASCEND_LAUNCH_BLOCKING=1
export PRECISION_MODE="allow_fp32_to_fp16"
export HCCL_CONNECT_TIMEOUT=1200

mkdir -p results
mkdir -p results/livebench

echo "Environment:"
echo "  HF_ENDPOINT=$HF_ENDPOINT"
echo "  HF_HOME=$HF_HOME"
echo "  HF_DATASETS_CACHE=$HF_DATASETS_CACHE"
echo "  HF_HUB_CACHE=$HF_HUB_CACHE"
echo "  ASCEND_RT_VISIBLE_DEVICES=$ASCEND_RT_VISIBLE_DEVICES"
echo ""

cd  LiveBench/livebench
echo "=== Running LiveBench Evaluation ==="
# 举例跑 coding / reasoning / math 三类
python run_livebench.py \
  --model "${MODEL_IDENTIFIER}" \
  --bench-name live_bench/coding \
  --livebench-release-option 2024-11-25

python run_livebench.py \
  --model "${MODEL_IDENTIFIER}" \
  --bench-name live_bench/math \
  --livebench-release-option 2024-11-25

python run_livebench.py \
  --model "${MODEL_IDENTIFIER}" \
  --bench-name live_bench/reasoning \
  --livebench-release-option 2024-11-25