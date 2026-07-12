#!/usr/bin/env bash
# Task 6: PF/RV span-reconstruction router intervention.
# One-click runner: (1) small smoke test, (2) full L19/L23 experiment.
#
# Usage:
#   bash Investigation/run_task6.sh                # smoke + full
#   SKIP_SMOKE=true bash Investigation/run_task6.sh # full only
#   SKIP_FULL=true  bash Investigation/run_task6.sh # smoke only
#   SELECTORS=... INTERVENTIONS=... WEIGHT_POLICIES=... to extend the matrix.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=eval/setup_env.sh
source "${SCRIPT_DIR}/eval/setup_env.sh"
setup_investigation_env

MODEL_PATH="${MODEL_PATH:-/home/ma-user/work/cxw/model_ckpt/DeepSeek-V2-Lite}"
RESULTS_ROOT="${RESULTS_ROOT:-Investigation/results/DeepSeek-V2-Lite/exp_geom}"
CALIB_DIR="${CALIB_DIR:-Investigation/results/DeepSeek-V2-Lite/sweep}"
PLOTS_DIR="${PLOTS_DIR:-${RESULTS_ROOT}/plots}"
OUTPUT_DIR="${OUTPUT_DIR:-${RESULTS_ROOT}/task6}"

MAX_SAMPLES="${MAX_SAMPLES:-500}"
CALIB_SAMPLES="${CALIB_SAMPLES:-500}"
MAX_LENGTH="${MAX_LENGTH:-512}"
TOP_K="${TOP_K:-6}"
RIDGE="${RIDGE:-1e-4}"
LAYERS="${LAYERS:-19,23}"

# Full experiment matrix: RV/AC/PF/PC × row / greedy_all64 / greedy_router16
SELECTORS="${SELECTORS:-pf_row_alignment,rv_row_alignment,ac_row_alignment,pc_row_alignment,pf_greedy_all64,rv_greedy_all64,ac_greedy_all64,pc_greedy_all64,pf_greedy_router16,rv_greedy_router16,ac_greedy_router16,pc_greedy_router16}"
INTERVENTIONS="${INTERVENTIONS:-replace_selected_experts,keep_router_top3_plus_recon_tail}"
WEIGHT_POLICIES="${WEIGHT_POLICIES:-router_logits_restricted_softmax,ridge_alpha_pos_norm}"

SKIP_SMOKE="${SKIP_SMOKE:-false}"
SKIP_FULL="${SKIP_FULL:-false}"

echo "=== Task 6: reconstruction router intervention ==="
echo "  Model:   ${MODEL_PATH}"
echo "  Layers:  ${LAYERS}  top_k=${TOP_K} ridge=${RIDGE}"
echo "  Output:  ${OUTPUT_DIR}"
echo "  Plots:   ${PLOTS_DIR}"

if [ "$SKIP_SMOKE" != "true" ]; then
  echo "=== [smoke] max_samples=30 ==="
  python3 Investigation/run_task6_reconstruction_router.py \
    --model_path "$MODEL_PATH" \
    --output_dir "${OUTPUT_DIR}_smoke" \
    --plots_dir "${PLOTS_DIR}/task6_smoke_plots" \
    --calib_dir "$CALIB_DIR" \
    --max_samples 30 \
    --calib_samples 64 \
    --max_length "$MAX_LENGTH" \
    --top_k "$TOP_K" \
    --ridge "$RIDGE" \
    --layers "$LAYERS" \
    --selectors "$SELECTORS" \
    --interventions "$INTERVENTIONS" \
    --weight_policies "$WEIGHT_POLICIES"
fi

if [ "$SKIP_FULL" != "true" ]; then
  echo "=== [full] max_samples=${MAX_SAMPLES} ==="
  python3 Investigation/run_task6_reconstruction_router.py \
    --model_path "$MODEL_PATH" \
    --output_dir "$OUTPUT_DIR" \
    --plots_dir "$PLOTS_DIR" \
    --calib_dir "$CALIB_DIR" \
    --max_samples "$MAX_SAMPLES" \
    --calib_samples "$CALIB_SAMPLES" \
    --max_length "$MAX_LENGTH" \
    --top_k "$TOP_K" \
    --ridge "$RIDGE" \
    --layers "$LAYERS" \
    --selectors "$SELECTORS" \
    --interventions "$INTERVENTIONS" \
    --weight_policies "$WEIGHT_POLICIES"
fi

echo "=== Task 6 done. Results -> ${OUTPUT_DIR} | Plots -> ${PLOTS_DIR}/task6 ==="
