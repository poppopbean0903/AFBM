#!/usr/bin/env bash
# Run the 16B model pair through the DeepSeek-V2-style investigation workflow.
#
# Covers per model:
#   1. calibration + Exp1 + routing sweep via run_all.sh
#   2. exp_geom capture/analysis + Task5 via run_experiment.sh
#
# By default the two 16B models run in parallel on separate NPUs:
#   DeepSeek-MoE-16B  -> EVAL_NPUS_DS (default 0, physical NPU 3)
#   Moonlight-16B-A3B -> EVAL_NPUS_ML (default 1, physical NPU 4)
#
# Examples:
#   bash Investigation/run_16b_exp.sh
#   PARALLEL=false MODEL_SPECS=DeepSeek-MoE-16B EVAL_NPUS=0 bash Investigation/run_16b_exp.sh
#   EVAL_NPUS_DS=0 EVAL_NPUS_ML=1 bash Investigation/run_16b_exp.sh
set -euo pipefail

cd /home/ma-user/work/cxw/AFBM

export MODEL_SPECS="${MODEL_SPECS:-16b}"
export RESULTS_ROOT="${RESULTS_ROOT:-Investigation/results}"
export PARALLEL="${PARALLEL:-true}"
export EVAL_NPUS_DS="${EVAL_NPUS_DS:-0}"
export EVAL_NPUS_ML="${EVAL_NPUS_ML:-1}"
export LOG_DIR="${LOG_DIR:-Investigation}"

# Shared experiment scale.
export MAX_SAMPLES="${MAX_SAMPLES:-500}"
export CALIB_SAMPLES="${CALIB_SAMPLES:-500}"
export MAX_LENGTH="${MAX_LENGTH:-512}"
export LIMIT="${LIMIT:-500}"
export NUM_FEWSHOT="${NUM_FEWSHOT:-5}"
export TOP_M="${TOP_M:-16}"
export TOP_K="${TOP_K:-6}"
export EVAL_TASKS="${EVAL_TASKS:-mmlu,gsm8k}"
export INVESTIGATION_WORKER_STAGGER_SEC="${INVESTIGATION_WORKER_STAGGER_SEC:-30}"

# Sweep settings (aligned with DeepSeek-v2-Lite sweep_layer8 matrix).
# Per layer: 1 baseline@L4 + 2 scopes × (subspace_align×3 defs + next_router) × (rerank + base_plus@α)
#   => 17 configs/layer with SWEEP_ALPHAS=0.3; 33 configs total for layers 4,8.
export INTERVENE_LAYERS="${INTERVENE_LAYERS:-4,8}"
export SWEEP_LAYERS="${SWEEP_LAYERS:-$INTERVENE_LAYERS}"
export SWEEP_ALPHAS="${SWEEP_ALPHAS:-0.3}"
export SWEEP_SIGNALS="${SWEEP_SIGNALS:-subspace_align,next_router_confidence}"
export SWEEP_DEFS="${SWEEP_DEFS:-router_visible,activation_centroid,parameter_flow}"
export SWEEP_SCORE_TYPES="${SWEEP_SCORE_TYPES:-subspace}"

# Task5 defaults.
export TASK5_LAYERS="${TASK5_LAYERS:-auto}"
export TASK5_GREEDY_LAYERS="${TASK5_GREEDY_LAYERS:-19,23}"
export TASK5_COUNTERFACTUAL_LAYERS="${TASK5_COUNTERFACTUAL_LAYERS:-19,23}"
export TASK5_COUNTERFACTUAL_INTERVENTIONS="${TASK5_COUNTERFACTUAL_INTERVENTIONS:-replace_row_topk,add_row_top3}"
export TASK5_WEIGHT_POLICIES="${TASK5_WEIGHT_POLICIES:-native_mass,renormalized}"

run_one_model_workflow() {
  local model_spec="$1"
  local eval_npus="$2"
  local log_file="$3"
  local skip_exp1="$4"

  (
    export MODEL_SPECS="$model_spec"
    export EVAL_NPUS="$eval_npus"
    export SKIP_EXP1="$skip_exp1"

    echo "=== [${model_spec}] NPU=${eval_npus} SKIP_EXP1=${skip_exp1} start $(date) ==="
    echo "=== [${model_spec} 1/2] calibration + Exp1 + sweep ==="
    bash Investigation/run_all.sh
    echo "=== [${model_spec} 2/2] AC geom queued (sweep watcher) ==="
    GEOM_PROFILE="${GEOM_PROFILE:-ac}"
    if [ "$GEOM_PROFILE" = "ac" ]; then
      WAIT_SWEEP=true SKIP_TASK6=true PHASE=capture,analyze,task5 \
        bash Investigation/scripts/run_geom_ac_all.sh
    else
      SKIP_SWEEP=true bash Investigation/run_experiment.sh
    fi
    echo "=== [${model_spec}] done $(date) ==="
  ) >>"$log_file" 2>&1
}

run_serial() {
  echo "=== [16B serial] models=${MODEL_SPECS} NPU=${EVAL_NPUS:-auto} ==="
  echo "=== [16B 1/2] calibration + Exp1 + sweep ==="
  bash Investigation/run_all.sh
  echo "=== [16B 2/2] AC geom queued (sweep watcher) ==="
  GEOM_PROFILE="${GEOM_PROFILE:-ac}"
  if [ "$GEOM_PROFILE" = "ac" ]; then
    WAIT_SWEEP=true SKIP_TASK6=true PHASE=capture,analyze,task5 \
      bash Investigation/scripts/run_geom_ac_all.sh
  else
    SKIP_SWEEP=true bash Investigation/run_experiment.sh
  fi
  echo "=== 16B investigation workflow done ==="
}

model_key="$(printf '%s' "$MODEL_SPECS" | tr '[:upper:]' '[:lower:]' | tr -d '[:space:]')"
if [ "$PARALLEL" = "true" ] && { [ "$model_key" = "16b" ] || [ "$model_key" = "both16b" ] || [ "$model_key" = "all16b" ]; }; then
  log_ds="${LOG_DIR}/run_16b_exp_DeepSeek-MoE-16B.log"
  log_ml="${LOG_DIR}/run_16b_exp_Moonlight-16B-A3B.log"
  echo "=== [16B parallel] DeepSeek-MoE-16B NPU=${EVAL_NPUS_DS} -> ${log_ds}"
  echo "=== [16B parallel] Moonlight-16B-A3B NPU=${EVAL_NPUS_ML} -> ${log_ml}"

  run_one_model_workflow DeepSeek-MoE-16B "$EVAL_NPUS_DS" "$log_ds" \
    "${SKIP_EXP1_DS:-${SKIP_EXP1:-false}}" &
  pid_ds=$!

  run_one_model_workflow Moonlight-16B-A3B "$EVAL_NPUS_ML" "$log_ml" \
    "${SKIP_EXP1_ML:-${SKIP_EXP1:-false}}" &
  pid_ml=$!

  status=0
  wait "$pid_ds" || status=$?
  wait "$pid_ml" || status=$?
  if [ "$status" -ne 0 ]; then
    echo "=== 16B parallel workflow failed (exit=${status}) ===" >&2
    exit "$status"
  fi
  echo "=== 16B parallel investigation workflow done ==="
else
  run_serial
fi
