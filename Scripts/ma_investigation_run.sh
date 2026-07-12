#!/bin/bash
# ModelArts 作业入口: 拉模型 -> 从 OBS 恢复 sweep 进度 -> run_experiment -> 回传 OBS
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck source=../submit_training/obs_paths.sh
source "${PROJECT_DIR}/submit_training/obs_paths.sh"
cd "${PROJECT_DIR}"

ARCH="${ARCH:-ds_v2_lite}"
MODEL_CKPT_DIR="${MODEL_CKPT_DIR:-/home/ma-user/work/cxw/model_ckpt}"
RUN_TAG="${RUN_TAG:-inv-sweep-v2l}"

MODEL_PATH="${MODEL_PATH:-${MODEL_CKPT_DIR}/DeepSeek-V2-Lite}"
OUTPUT_DIR="${OUTPUT_DIR:-Investigation/results/sweep}"
LOCAL_SWEEP_DIR="${PROJECT_DIR}/${OUTPUT_DIR}"

EVAL_NPUS="${EVAL_NPUS:-0,1,2,3,4,5,6,7}"
export EVAL_NPUS
export INVESTIGATION_WORKER_STAGGER_SEC="${INVESTIGATION_WORKER_STAGGER_SEC:-20}"

SWEEP_LAYERS="${SWEEP_LAYERS:-8}"
SWEEP_ALPHAS="${SWEEP_ALPHAS:-0.3}"
EVAL_TASKS="${EVAL_TASKS:-mmlu,gsm8k}"
LIMIT="${LIMIT:-500}"
MAX_SAMPLES="${MAX_SAMPLES:-500}"
UPLOAD_TO_OBS="${UPLOAD_TO_OBS:-true}"

echo "=== ma_investigation_run ==="
echo "  RUN_TAG=${RUN_TAG}"
echo "  OBS_MODEL_BASE=${OBS_MODEL_BASE}"
echo "  MODEL_PATH=${MODEL_PATH}"
echo "  OUTPUT_DIR=${OUTPUT_DIR}"
echo "  EVAL_NPUS=${EVAL_NPUS}"
echo "  SWEEP_LAYERS=${SWEEP_LAYERS} SWEEP_ALPHAS=${SWEEP_ALPHAS}"

# 1) base model
ARCH="${ARCH}" MODEL_CKPT_DIR="${MODEL_CKPT_DIR}" OBS_MODEL_BASE="${OBS_MODEL_BASE}" \
  bash "${SCRIPT_DIR}/ma_fetch_model_ckpt.sh"

# 1.5) transformers>=4.57 DynamicCache API + sync trust_remote_code modules cache
if [ -d "${MODEL_PATH}" ]; then
  bash "${SCRIPT_DIR}/restore_official_model_code.sh" "${MODEL_PATH}" "${ARCH}"
fi

# 2) restore resume state from OBS
RUN_TAG="${RUN_TAG}" OBS_OUTPUT_BASE="${OBS_OUTPUT_BASE}" LOCAL_SWEEP_DIR="${LOCAL_SWEEP_DIR}" \
  bash "${SCRIPT_DIR}/ma_investigation_sync.sh" download || true

# 3) env (PYTHONPATH / HF cache / NPU visibility)
source Investigation/eval/setup_env.sh
setup_investigation_env

# 4) prefetch datasets (offline cache on node)
python3 - <<'PY'
from Investigation.eval.dataset_cache import prefetch_eval_datasets
prefetch_eval_datasets(["mmlu", "gsm8k"])
PY

# 5) sweep (resume enabled by default in run_experiment.py)
python3 Investigation/run_experiment.py \
  --model_path "${MODEL_PATH}" \
  --output_dir "${OUTPUT_DIR}" \
  --eval_tasks "${EVAL_TASKS}" \
  --max_samples "${MAX_SAMPLES}" \
  --limit "${LIMIT}" \
  --num_fewshot 5 \
  --top_m 16 \
  --top_k 6 \
  --num_devices "${INVESTIGATION_NUM_DEVICES}" \
  --sweep \
  --sweep_layers "${SWEEP_LAYERS}" \
  --sweep_alphas "${SWEEP_ALPHAS}"

# 6) upload progress back to OBS
if [ "${UPLOAD_TO_OBS}" = "true" ]; then
  RUN_TAG="${RUN_TAG}" OBS_OUTPUT_BASE="${OBS_OUTPUT_BASE}" LOCAL_SWEEP_DIR="${LOCAL_SWEEP_DIR}" \
    bash "${SCRIPT_DIR}/ma_investigation_sync.sh" upload
fi

echo "=== ma_investigation_run done ==="
