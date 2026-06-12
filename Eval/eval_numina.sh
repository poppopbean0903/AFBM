#!/bin/bash
# Example script to evaluate MoE models on Numina benchmarks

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

npu_id="${1:-0}"
export ASCEND_RT_VISIBLE_DEVICES="$npu_id"
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
export NPU_VISIBLE_DEVICES=$npu_id
# Set your model path
MODEL_PATH="/home/ma-user/work/cxw/Auxloss-For-Advancing-Expert-Specialization/Models/DeepSeek-V2-Lite"

# Quick test (10 samples)
echo "=== Quick Test (10 samples) ==="
python run_numina_eval.py \
    --model_id $MODEL_PATH \
    --validation_set AI-MO/aimo-validation-amc \
    --max_samples 10 \
    --num_samples 32 \
    --num_generations 3 \
    --output_file quick_test.json

# Full AMC evaluation
echo "=== Full AMC Evaluation ==="
python run_numina_eval.py \
    --model_id $MODEL_PATH \
    --validation_set AI-MO/aimo-validation-amc \
    --num_samples 48 \
    --num_generations 4 \
    --temperature 0.8 \
    --output_file amc_results.json

# # AIME evaluation (harder)
# echo "=== AIME Evaluation ==="
# python run_numina_eval.py \
#     --model_id $MODEL_PATH \
#     --validation_set AI-MO/aimo-validation-aime \
#     --num_samples 64 \
#     --num_generations 5 \
#     --temperature 0.85 \
#     --output_file aime_results.json

# # MATH Level 5 (hardest)
# echo "=== MATH Level 5 Evaluation ==="
# python run_numina_eval.py \
#     --model_id $MODEL_PATH \
#     --validation_set AI-MO/aimo-validation-math-level-5 \
#     --num_samples 64 \
#     --num_generations 6 \
#     --temperature 0.9 \
#     --output_file math_level5_results.json

echo "=== All evaluations complete ==="
