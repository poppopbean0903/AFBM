#!/bin/bash
# 从 OBS 下载 merged 模型到本地 cache，并跑 numina/gpqa/livebench
#
# 用法:
#   bash Scripts/run_local_eval_from_obs.sh --algos asamwr
#   bash Scripts/run_local_eval_from_obs.sh --algos sft asamwr afbm
#   bash Scripts/run_local_eval_from_obs.sh --jobs AFBM-v2l-d-numina-a-sft-e-math-cxw
#   bash Scripts/run_local_eval_from_obs.sh --algos asamwr --download-only
#   bash Scripts/run_local_eval_from_obs.sh --algos asamwr --eval-only
#   BENCHES="numina gpqa" bash Scripts/run_local_eval_from_obs.sh --algos asamwr

set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJECT_DIR=$(cd "$SCRIPT_DIR/.." && pwd)

ARGS=()
[ -n "${OBS_OUTPUT_BASE:-}" ] && ARGS+=(--obs-base "$OBS_OUTPUT_BASE")
[ -n "${EVAL_NPUS:-}" ] && ARGS+=(--eval-npus "$EVAL_NPUS")
[ -n "${EVALSCOPE_LIMIT:-}" ] && ARGS+=(--evalscope-limit "$EVALSCOPE_LIMIT")
[ -n "${BENCHES:-}" ] && ARGS+=(--benches $BENCHES)

exec python3 "$SCRIPT_DIR/local_eval_from_obs.py" "${ARGS[@]}" "$@"

