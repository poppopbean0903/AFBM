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
mkdir -p results/lm_eval
mkdir -p results/evalplus
mkdir -p results/evalscope

echo "Environment:"
echo "  HF_ENDPOINT=$HF_ENDPOINT"
echo "  HF_HOME=$HF_HOME"
echo "  HF_DATASETS_CACHE=$HF_DATASETS_CACHE"
echo "  HF_HUB_CACHE=$HF_HUB_CACHE"
echo "  ASCEND_RT_VISIBLE_DEVICES=$ASCEND_RT_VISIBLE_DEVICES"
echo ""

# ---------------- Helper: check evalscope dataset availability ----------------
has_evalscope_dataset () {
  local name="$1"
  # 有些版本是 `evalscope datasets`，有些是 `evalscope list-datasets`
  if evalscope list-datasets >/dev/null 2>&1; then
    evalscope list-datasets | tr 'A-Z' 'a-z' | grep -q -E "(^|[^a-z0-9_])${name}([^a-z0-9_]|$)"
    return $?
  elif evalscope datasets >/dev/null 2>&1; then
    evalscope datasets | tr 'A-Z' 'a-z' | grep -q -E "(^|[^a-z0-9_])${name}([^a-z0-9_]|$)"
    return $?
  else
    return 1
  fi
}

# ============================================================
# A) lm_eval (FAST): GSM8K, MMLU, BBH, GLUE  (NO code tasks)
# ============================================================
echo "=== lm_eval: gsm8k, mmlu, bbh, glue ==="
lm_eval \
  --model hf \
  --model_args "pretrained=${MODEL_IDENTIFIER},attn_implementation=eager" \
  --confirm_run_unsafe_code \
  --tasks mmlu_pro,gsm8k,mmlu,bbh,glue \
  --batch_size 1 \
  --device npu:0 \
  --output_path results/lm_eval

# ============================================================
# B) EvalPlus (STANDARD): HumanEval+, MBPP+ strict pass@k
# ============================================================
echo "=== EvalPlus: humaneval, mbpp (strict pass@k) ==="
evalplus.codegen \
  --model "${MODEL_IDENTIFIER}" \
  --backend hf \
  --dataset humaneval \
  --greedy \
  --root results/evalplus

evalplus.codegen \
  --model "${MODEL_IDENTIFIER}" \
  --backend hf \
  --dataset mbpp \
  --greedy \
  --root results/evalplus

HUMEVAL_SAMPLES="$(ls -1 results/evalplus/humaneval/*.jsonl | head -n 1)"
MBPP_SAMPLES="$(ls -1 results/evalplus/mbpp/*.jsonl | head -n 1)"

echo "EvalPlus samples:"
echo "  humaneval: ${HUMEVAL_SAMPLES}"
echo "  mbpp:      ${MBPP_SAMPLES}"

evalplus.evaluate --dataset humaneval --samples "${HUMEVAL_SAMPLES}" --parallel "$(nproc)"
evalplus.evaluate --dataset mbpp     --samples "${MBPP_SAMPLES}"     --parallel "$(nproc)"

# ============================================================
# C) EvalScope: GPQA, Math500, and (if available) MMLU-pro/Livebench/Numina
# ============================================================
echo "=== EvalScope: gpqa, math_500, (optional: mmlu_pro/livebench/numina*) ==="


EVALSCOPE_DATASETS=("gpqa" "math_500")

# 尽可能覆盖表格：下面三个按“存在则跑”
# 注意：不同框架/版本 dataset id 可能不同，所以这里做探测
if has_evalscope_dataset "mmlu_pro"; then
  EVALSCOPE_DATASETS+=("mmlu_pro")
else
  echo "[SKIP] evalscope dataset not found: mmlu_pro"
fi

if has_evalscope_dataset "livebench"; then
  EVALSCOPE_DATASETS+=("livebench")
else
  echo "[SKIP] evalscope dataset not found: livebench"
fi

# NuminaTest 的 id 可能是 numina / numinatest / numina_math 等
if has_evalscope_dataset "numinatest"; then
  EVALSCOPE_DATASETS+=("numinatest")
elif has_evalscope_dataset "numina"; then
  EVALSCOPE_DATASETS+=("numina")
else
  echo "[SKIP] evalscope dataset not found: numinatest/numina"
fi

echo "EvalScope datasets to run: ${EVALSCOPE_DATASETS[*]}"

evalscope eval \
  --model "${MODEL_IDENTIFIER}" \
  --datasets "$(IFS=,; echo "${EVALSCOPE_DATASETS[*]}")" \
  --limit 100 \
  --work_dir results/evalscope