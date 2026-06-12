#!/usr/bin/env bash
set -euo pipefail


# unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY
# export HF_HUB_OFFLINE=1
# export TRANSFORMERS_OFFLINE=1
# export HF_DATASETS_OFFLINE=1
# export HF_HUB_DISABLE_TELEMETRY=1
# export HF_HUB_ENABLE_HF_TRANSFER=0
# Usage:
#   ./run_table_bench_8npu.sh "0,1,2,3,4,5,6,7" ../Models/DeepSeek-V2-Lite
# or:
#   ./run_table_bench_8npu.sh 0 ../Models/DeepSeek-V2-Lite
#       -> will use 0..7 by default (8 NPUs starting at 0)

NPU_SPEC="${1:-0}"
# MODEL_IDENTIFIER="${2:-../Models/DeepSeek-V2-Lite}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 模型目录：相对脚本位置，而不是相对当前终端位置
DEFAULT_MODEL="${SCRIPT_DIR}/../Models/DeepSeek-V2-Lite"
MODEL_IDENTIFIER="$(readlink -f "${2:-$DEFAULT_MODEL}")"

# HF cache：同理，固定到项目根目录下的 Dataset/hf_dataset
HF_CACHE_ROOT="$(readlink -f "${SCRIPT_DIR}/../Dataset/hf_dataset")"

echo "[PATH] SCRIPT_DIR=${SCRIPT_DIR}"
echo "[PATH] MODEL_IDENTIFIER=${MODEL_IDENTIFIER}"
echo "[PATH] HF_CACHE_ROOT=${HF_CACHE_ROOT}"

# export MODEL_IDENTIFIER

# python3 - <<'PY'
# import os, sys
# from pathlib import Path
# from transformers import AutoConfig, AutoTokenizer

# model_dir = Path(os.environ["MODEL_IDENTIFIER"])
# os.environ["HF_HUB_OFFLINE"]="1"
# os.environ["TRANSFORMERS_OFFLINE"]="1"

# print("[PY] preflight:", model_dir)

# try:
#     cfg = AutoConfig.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False)
#     print("[OK] config:", getattr(cfg, "model_type", None))
# except Exception as e:
#     print("[FATAL] config load failed:", e)
#     sys.exit(3)

# try:
#     tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, trust_remote_code=False, use_fast=False)
#     print("[OK] tokenizer:", tok.__class__.__name__)
# except Exception as e:
#     print("[FATAL] tokenizer load failed:", e)
#     sys.exit(3)
# PY

# exit

cd ${SCRIPT_DIR}

# ---------------- Parse NPU list ----------------
if [[ "$NPU_SPEC" =~ ^[0-9]+$ ]]; then
  # single int means start_id, use 8 cards [start..start+7]
  start="$NPU_SPEC"
  NPUS=()
  for i in {0..7}; do NPUS+=("$((start+i))"); done
else
  IFS=',' read -r -a NPUS <<< "$NPU_SPEC"
fi

if [[ "${#NPUS[@]}" -ne 8 ]]; then
  echo "[FATAL] Need exactly 8 NPUs. Got ${#NPUS[@]}: ${NPUS[*]}" >&2
  exit 1
fi

echo "=== 8-way parallel run ==="
echo "Model: ${MODEL_IDENTIFIER}"
echo "NPUs:  ${NPUS[*]}"
echo ""

# ---------------- Shared Environment (same as your script) ----------------
export HF_ALLOW_CODE_EVAL=1
export HF_ENDPOINT="https://hf-mirror.com"
export FLASH_ATTENTION_FORCE_DISABLE=1
export DISABLE_FLASH_ATTN=1

export HF_HOME="${HF_CACHE_ROOT}"
export HF_DATASETS_CACHE="${HF_CACHE_ROOT}/datasets"
export TRANSFORMERS_CACHE="${HF_CACHE_ROOT}/transformers"
export HF_HUB_CACHE="${HF_CACHE_ROOT}/hub"

export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
# NOTE: ASCEND_LAUNCH_BLOCKING=1 会明显拖慢吞吐。为了“速度最快”，这里默认关掉。
# 若你必须保守调试，可在运行前 export ASCEND_LAUNCH_BLOCKING=1 覆盖。
: "${ASCEND_LAUNCH_BLOCKING:=0}"
export ASCEND_LAUNCH_BLOCKING
export PRECISION_MODE="allow_fp32_to_fp16"
export HCCL_CONNECT_TIMEOUT=1200

mkdir -p results results/lm_eval results/evalplus results/evalscope logs
RUN_ID="$(date +%Y%m%d_%H%M%S)"
RUN_DIR="results/run_${RUN_ID}"
mkdir -p "${RUN_DIR}/lm_eval" "${RUN_DIR}/evalplus" "${RUN_DIR}/evalscope" "${RUN_DIR}/logs"

echo "Run dir: ${RUN_DIR}"
echo "ASCEND_LAUNCH_BLOCKING=${ASCEND_LAUNCH_BLOCKING}"
echo ""

# ---------------- Helpers ----------------
pids=()
names=()

cleanup() {
  echo ""
  echo "[CLEANUP] killing child processes..."
  for pid in "${pids[@]:-}"; do
    kill -TERM "$pid" >/dev/null 2>&1 || true
  done
}
trap cleanup EXIT

run_on_npu() {
  cd ${SCRIPT_DIR}
  local npu_id="$1"
  local name="$2"
  shift 2
  local log="${RUN_DIR}/logs/${name}.npu${npu_id}.log"

  (
    set -euo pipefail
    export ASCEND_RT_VISIBLE_DEVICES="${npu_id}"
    export NPU_VISIBLE_DEVICES="${npu_id}"
    export CUDA_VISIBLE_DEVICES=""  # just in case

    echo "[$(date)] START ${name} on NPU ${npu_id}"
    echo "CMD: $*"
    "$@"
    echo "[$(date)] DONE  ${name} on NPU ${npu_id}"
  ) > >(tee -a "$log") 2>&1 &

  local pid=$!
  pids+=("$pid")
  names+=("${name}@npu${npu_id}")
  echo "[LAUNCHED] ${name} on NPU ${npu_id} (pid=${pid}) -> ${log}"
}

wait_all() {
  local failed=0
  for i in "${!pids[@]}"; do
    local pid="${pids[$i]}"
    local tag="${names[$i]}"
    if wait "$pid"; then
      echo "[OK] ${tag}"
    else
      echo "[FAIL] ${tag}" >&2
      failed=1
    fi
  done
  return "$failed"
}

# ---------------- Task Assignment (fastest w/o deep sharding) ----------------
# NPU0: lm_eval mmlu (heavy)
run_on_npu "${NPUS[0]}" "lm_eval_mmlu" \
  lm_eval \
    --model hf \
    --model_args "pretrained=${MODEL_IDENTIFIER},attn_implementation=eager,local_files_only=True" \
    --confirm_run_unsafe_code \
    --tasks mmlu \
    --batch_size 1 \
    --device npu:0 \
    --output_path "${RUN_DIR}/lm_eval/mmlu"

# NPU1: lm_eval bbh (heavy)
run_on_npu "${NPUS[1]}" "lm_eval_bbh" \
  lm_eval \
    --model hf \
    --model_args "pretrained=${MODEL_IDENTIFIER},attn_implementation=eager,local_files_only=True" \
    --confirm_run_unsafe_code \
    --tasks bbh \
    --batch_size 1 \
    --device npu:0 \
    --output_path "${RUN_DIR}/lm_eval/bbh"

# NPU2: lm_eval glue (moderate)
run_on_npu "${NPUS[2]}" "lm_eval_glue" \
  lm_eval \
    --model hf \
    --model_args "pretrained=${MODEL_IDENTIFIER},attn_implementation=eager,local_files_only=True" \
    --confirm_run_unsafe_code \
    --tasks glue \
    --batch_size 1 \
    --device npu:0 \
    --output_path "${RUN_DIR}/lm_eval/glue"

# NPU3: lm_eval gsm8k + mmlu_pro (lighter, combine)
run_on_npu "${NPUS[3]}" "lm_eval_gsm8k_mmlu_pro" \
  lm_eval \
    --model hf \
    --model_args "pretrained=${MODEL_IDENTIFIER},attn_implementation=eager,local_files_only=True" \
    --confirm_run_unsafe_code \
    --tasks gsm8k,mmlu_pro \
    --batch_size 1 \
    --device npu:0 \
    --output_path "${RUN_DIR}/lm_eval/gsm8k_mmlu_pro"

# NPU4: EvalPlus codegen humaneval (NPU decode)
run_on_npu "${NPUS[4]}" "evalplus_codegen_humaneval" \
  evalplus.codegen \
    --model "${MODEL_IDENTIFIER}" \
    --backend hf \
    --dataset humaneval \
    --greedy \
    --root "${RUN_DIR}/evalplus"

# NPU5: EvalPlus codegen mbpp (NPU decode)
run_on_npu "${NPUS[5]}" "evalplus_codegen_mbpp" \
  evalplus.codegen \
    --model "${MODEL_IDENTIFIER}" \
    --backend hf \
    --dataset mbpp \
    --greedy \
    --root "${RUN_DIR}/evalplus"

# NPU6: EvalScope (limit=100, small)
# 这里沿用你原来的 dataset 探测逻辑，避免不同版本 dataset id 不一致导致报错。
run_on_npu "${NPUS[6]}" "evalscope_eval" \
  bash -lc "
    set -euo pipefail

    has_evalscope_dataset () {
      local name=\"\$1\"
      if evalscope list-datasets >/dev/null 2>&1; then
        evalscope list-datasets | tr 'A-Z' 'a-z' | grep -q -E \"(^|[^a-z0-9_])\${name}([^a-z0-9_]|$)\"
        return \$?
      elif evalscope datasets >/dev/null 2>&1; then
        evalscope datasets | tr 'A-Z' 'a-z' | grep -q -E \"(^|[^a-z0-9_])\${name}([^a-z0-9_]|$)\"
        return \$?
      else
        return 1
      fi
    }

    EVALSCOPE_DATASETS=(\"gpqa\" \"math_500\")
    if has_evalscope_dataset \"mmlu_pro\"; then EVALSCOPE_DATASETS+=(\"mmlu_pro\"); else echo \"[SKIP] evalscope dataset not found: mmlu_pro\"; fi
    if has_evalscope_dataset \"livebench\"; then EVALSCOPE_DATASETS+=(\"livebench\"); else echo \"[SKIP] evalscope dataset not found: livebench\"; fi
    if has_evalscope_dataset \"numinatest\"; then
      EVALSCOPE_DATASETS+=(\"numinatest\")
    elif has_evalscope_dataset \"numina\"; then
      EVALSCOPE_DATASETS+=(\"numina\")
    else
      echo \"[SKIP] evalscope dataset not found: numinatest/numina\"
    fi

    echo \"EvalScope datasets to run: \${EVALSCOPE_DATASETS[*]}\"
    evalscope eval \
      --model \"${MODEL_IDENTIFIER}\" \
      --datasets \"\$(IFS=,; echo \"\${EVALSCOPE_DATASETS[*]}\")\" \
      --limit 100 \
      --work_dir \"${RUN_DIR}/evalscope\"
  "

#   
echo ""
echo "=== Waiting for all NPU jobs to finish... ==="
if ! wait_all; then
  echo "[FATAL] Some jobs failed. Check logs in ${RUN_DIR}/logs" >&2
  exit 2
fi

echo ""
echo "=== EvalPlus CPU evaluation (after codegen) ==="
# Find generated sample files
HUMEVAL_SAMPLES="$(ls -1 "${RUN_DIR}/evalplus/humaneval/"*.jsonl 2>/dev/null | head -n 1 || true)"
MBPP_SAMPLES="$(ls -1 "${RUN_DIR}/evalplus/mbpp/"*.jsonl 2>/dev/null | head -n 1 || true)"

echo "EvalPlus samples:"
echo "  humaneval: ${HUMEVAL_SAMPLES:-<missing>}"
echo "  mbpp:      ${MBPP_SAMPLES:-<missing>}"

if [[ -n "${HUMEVAL_SAMPLES}" ]]; then
  evalplus.evaluate --dataset humaneval --samples "${HUMEVAL_SAMPLES}" --parallel "$(nproc)" | tee "${RUN_DIR}/logs/evalplus_eval_humaneval.cpu.log"
else
  echo "[WARN] humaneval samples missing, skip evalplus.evaluate humaneval" >&2
fi

if [[ -n "${MBPP_SAMPLES}" ]]; then
  evalplus.evaluate --dataset mbpp --samples "${MBPP_SAMPLES}" --parallel "$(nproc)" | tee "${RUN_DIR}/logs/evalplus_eval_mbpp.cpu.log"
else
  echo "[WARN] mbpp samples missing, skip evalplus.evaluate mbpp" >&2
fi

echo ""
echo "=== ALL DONE ==="
echo "Results: ${RUN_DIR}"