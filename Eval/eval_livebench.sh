#!/usr/bin/env bash
set -euo pipefail

npu_id="${1:-0}"
MODEL_IDENTIFIER="${2:?MODEL path required}"
RESULT_ROOT="${RESULT_ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/results/livebench}"
LIVEBENCH_RELEASE="${LIVEBENCH_RELEASE:-2024-11-25}"
LIVEBENCH_BENCH_NAME="${LIVEBENCH_BENCH_NAME:-live_bench/coding live_bench/math live_bench/reasoning}"
LIVEBENCH_API_BASE="${LIVEBENCH_API_BASE:-}"
LIVEBENCH_MODEL_ID="${LIVEBENCH_MODEL_ID:-${MODEL_IDENTIFIER}}"
LIVEBENCH_QUESTION_BEGIN="${LIVEBENCH_QUESTION_BEGIN:-}"
LIVEBENCH_QUESTION_END="${LIVEBENCH_QUESTION_END:-}"
# 离线用本地 jsonl (data/live_bench/**/question.jsonl); 有 HF 访问时用 huggingface
LIVEBENCH_QUESTION_SOURCE="${LIVEBENCH_QUESTION_SOURCE:-huggingface}"
LIVEBENCH_PARALLEL="${LIVEBENCH_PARALLEL:-}"
LIVEBENCH_PARALLEL_GRADING="${LIVEBENCH_PARALLEL_GRADING:-${LIVEBENCH_PARALLEL:-16}}"
LIVEBENCH_SKIP_INFERENCE="${LIVEBENCH_SKIP_INFERENCE:-0}"
LIVEBENCH_SKIP_GRADING="${LIVEBENCH_SKIP_GRADING:-0}"
LIVEBENCH_SKIP_AGG="${LIVEBENCH_SKIP_AGG:-0}"
LIVEBENCH_RESUME_GRADING="${LIVEBENCH_RESUME_GRADING:-0}"
LIVEBENCH_REMOVE_EXISTING_JUDGMENT_FILE="${LIVEBENCH_REMOVE_EXISTING_JUDGMENT_FILE:-0}"

echo "=== LiveBench | NPU=${npu_id} model=${MODEL_IDENTIFIER} out=${RESULT_ROOT} ==="

# ---------------- Environment ----------------
export HF_ALLOW_CODE_EVAL=1
export HF_ENDPOINT="https://hf-mirror.com"
export FLASH_ATTENTION_FORCE_DISABLE=1
export DISABLE_FLASH_ATTN=1

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck source=../Scripts/eval_offline_env.sh
source "${PROJECT_DIR}/Scripts/eval_offline_env.sh"
setup_eval_env "$PROJECT_DIR"

mkdir -p "${RESULT_ROOT}"

export ASCEND_RT_VISIBLE_DEVICES="${npu_id}"
export NPU_VISIBLE_DEVICES="${npu_id}"
export PYTORCH_NPU_ALLOC_CONF="expandable_segments:True"
export ASCEND_LAUNCH_BLOCKING=1
export PRECISION_MODE="allow_fp32_to_fp16"
export HCCL_CONNECT_TIMEOUT=1200

cd "${SCRIPT_DIR}/LiveBench/livebench"
export PYTHONPATH="${SCRIPT_DIR}/LiveBench:${PYTHONPATH:-}"
echo "=== Running LiveBench Evaluation ==="
cmd=(python run_livebench.py
  --model "${LIVEBENCH_MODEL_ID}"
  --bench-name ${LIVEBENCH_BENCH_NAME}
  --question-source "${LIVEBENCH_QUESTION_SOURCE}"
  --livebench-release-option "${LIVEBENCH_RELEASE}")

if [ -n "${LIVEBENCH_API_BASE}" ]; then
  cmd+=(--api-base "${LIVEBENCH_API_BASE}")
fi
if [ -n "${LIVEBENCH_PARALLEL}" ]; then
  cmd+=(--parallel-requests "${LIVEBENCH_PARALLEL}")
fi
if [ -n "${LIVEBENCH_PARALLEL_GRADING}" ]; then
  cmd+=(--parallel-grading "${LIVEBENCH_PARALLEL_GRADING}")
fi
if [ -n "${LIVEBENCH_QUESTION_BEGIN}" ]; then
  cmd+=(--question-begin "${LIVEBENCH_QUESTION_BEGIN}")
fi
if [ -n "${LIVEBENCH_QUESTION_END}" ]; then
  cmd+=(--question-end "${LIVEBENCH_QUESTION_END}")
fi
if [ "${LIVEBENCH_SKIP_INFERENCE}" = "1" ]; then
  cmd+=(--skip-inference)
fi
if [ "${LIVEBENCH_SKIP_GRADING}" = "1" ]; then
  cmd+=(--skip-grading)
fi
if [ "${LIVEBENCH_RESUME_GRADING}" = "1" ]; then
  cmd+=(--resume-grading)
fi
if [ "${LIVEBENCH_REMOVE_EXISTING_JUDGMENT_FILE}" = "1" ]; then
  cmd+=(--remove-existing-judgment-file)
fi

echo ">>> ${cmd[*]}"
"${cmd[@]}"

# 官方聚合: 类别均值 acc (规则判分 ground_truth_judgment)。--ignore-missing-judgments
# 保证个别题失败/子集运行也能出表，不会因单题缺判分整模型清空。
if [ "${LIVEBENCH_SKIP_AGG}" = "1" ]; then
  echo "=== LiveBench skip aggregation (LIVEBENCH_SKIP_AGG=1) ==="
  exit 0
fi

echo "=== LiveBench 官方聚合 (category average acc) ==="
agg=(python show_livebench_result.py
  --bench-name ${LIVEBENCH_BENCH_NAME}
  --model-list "${LIVEBENCH_MODEL_ID}"
  --question-source "${LIVEBENCH_QUESTION_SOURCE}"
  --livebench-release-option "${LIVEBENCH_RELEASE}"
  --ignore-missing-judgments)
echo ">>> ${agg[*]}"
"${agg[@]}" | tee "${RESULT_ROOT}/livebench_acc.txt"
for f in all_groups.csv all_tasks.csv; do
  [ -f "$f" ] && cp "$f" "${RESULT_ROOT}/livebench_${f}"
done
