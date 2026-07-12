#!/usr/bin/env bash
# Run AC-aware geometry pipeline (capture + analyze + optional Task5/6) for one or more models.
#
# Usage:
#   EVAL_NPUS=2,3,4,5 MODEL_SPECS=DeepSeek-V2-Lite bash Investigation/scripts/run_geom_ac_all.sh
#   MODEL_SPECS=all3 PHASE=capture,analyze,task5 bash Investigation/scripts/run_geom_ac_all.sh
#   WAIT_SWEEP=true MODEL_SPECS=DeepSeek-MoE-16B bash Investigation/scripts/run_geom_ac_all.sh
#
# Env:
#   PHASE          capture,analyze,task5,task6 (comma list, default all except task6 for 16B)
#   GEOM_SUBDIR    default exp_geom_ac
#   TASK5_PROTOTYPE default activation_centroid
#   SKIP_TASK6     true for 16B batch
set -euo pipefail

# shellcheck source=lib/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/common.sh"

# Re-apply NPU binding after common.sh (ensure child python sees ASCEND_RT_VISIBLE_DEVICES).
if [ -n "${EVAL_NPUS:-}" ]; then
  export ASCEND_RT_VISIBLE_DEVICES="${EVAL_NPUS}"
  export CUDA_VISIBLE_DEVICES="${EVAL_NPUS}"
  export INVESTIGATION_NUM_DEVICES="$(
    awk -F, '{print NF}' <<<"${EVAL_NPUS}" | tr -d ' '
  )"
fi

PHASE="${PHASE:-capture,analyze,task5,task6}"
MODEL_SPECS="${MODEL_SPECS:-DeepSeek-V2-Lite}"
WAIT_SWEEP="${WAIT_SWEEP:-false}"
SWEEP_TOTAL="${SWEEP_TOTAL:-66}"
SKIP_TASK6="${SKIP_TASK6:-false}"

phase_has() { printf ',%s,' "$PHASE" | grep -q ",$1,"; }

wait_sweep_if_needed() {
  local model_name="$1"
  local sweep_json="${RESULTS_ROOT}/${model_name}/sweep/results.jsonl"
  if [ "$WAIT_SWEEP" != "true" ]; then
    return 0
  fi
  echo "[wait] ${model_name} sweep -> ${SWEEP_TOTAL} lines in ${sweep_json}"
  while true; do
    if [ -f "$sweep_json" ]; then
      n="$(wc -l < "$sweep_json" | tr -d ' ')"
      if [ "$n" -ge "$SWEEP_TOTAL" ]; then
        echo "[wait] ${model_name} sweep done (${n}/${SWEEP_TOTAL})"
        return 0
      fi
      echo "[wait] ${model_name} sweep ${n}/${SWEEP_TOTAL} $(date)"
    else
      echo "[wait] ${model_name} sweep file missing $(date)"
    fi
    sleep 300
  done
}

run_one_model() {
  local model_name="$1"
  local model_path="$2"
  local geom_dir sweep_dir plots_dir task5_dir log_file

  wait_sweep_if_needed "$model_name"

  geom_dir="$(inv_geom_dir "$model_name")"
  sweep_dir="${RESULTS_ROOT}/${model_name}/sweep"
  plots_dir="${geom_dir}/plots"
  task5_dir="${geom_dir}/task5"
  log_file="${LOG_DIR}/geom_ac_${model_name}.log"

  echo "=== [${model_name}] geom=${geom_dir} phase=${PHASE} NPU=${ASCEND_RT_VISIBLE_DEVICES:-auto} ===" | tee -a "$log_file"

  if phase_has capture; then
    echo "=== [${model_name}] geometry capture (rv+pf+ac + shared Haar) ===" | tee -a "$log_file"
    python3 Investigation/run_geometry_capture.py \
      --model_path "$model_path" \
      --output_dir "$geom_dir" \
      --calib_dir "$sweep_dir" \
      --max_samples "$MAX_SAMPLES" \
      --calib_samples "$CALIB_SAMPLES" \
      --max_length "$MAX_LENGTH" \
      --top_k "$TOP_K" \
      --base_seed "$BASE_SEED" \
      --num_devices "${INVESTIGATION_NUM_DEVICES:-0}" \
      2>&1 | tee -a "$log_file"
  fi

  if phase_has analyze; then
    echo "=== [${model_name}] analyze Tasks 1-4 ===" | tee -a "$log_file"
    python3 Investigation/analyze_geometry.py \
      --input_dir "$geom_dir" \
      --out_dir "$plots_dir" \
      --exp1_dir "${RESULTS_ROOT}/${model_name}/exp1" \
      --n_boot "$N_BOOT" \
      2>&1 | tee -a "$log_file"
  fi

  if phase_has task5; then
    echo "=== [${model_name}] Task5 prototype=${TASK5_PROTOTYPE} ===" | tee -a "$log_file"
    python3 Investigation/run_task5_alignment_overlap.py \
      --model_path "$model_path" \
      --output_dir "$task5_dir" \
      --plots_dir "$plots_dir" \
      --calib_dir "$sweep_dir" \
      --prototype "$TASK5_PROTOTYPE" \
      --max_samples "$MAX_SAMPLES" \
      --max_length "$MAX_LENGTH" \
      --calib_samples "$CALIB_SAMPLES" \
      --top_k "$TOP_K" \
      --layers "${TASK5_LAYERS:-auto}" \
      --greedy_layers "${TASK5_GREEDY_LAYERS:-19,23}" \
      --counterfactual_layers "${TASK5_COUNTERFACTUAL_LAYERS:-19,23}" \
      --counterfactual_interventions "${TASK5_COUNTERFACTUAL_INTERVENTIONS:-replace_row_topk,add_row_top3}" \
      --weight_policies "${TASK5_WEIGHT_POLICIES:-native_mass,renormalized}" \
      2>&1 | tee -a "$log_file"
  fi

  if phase_has task6 && [ "$SKIP_TASK6" != "true" ]; then
    echo "=== [${model_name}] Task6 AC selectors ===" | tee -a "$log_file"
    SKIP_SMOKE=true \
      MODEL_PATH="$model_path" \
      RESULTS_ROOT="$geom_dir" \
      CALIB_DIR="$sweep_dir" \
      PLOTS_DIR="$plots_dir" \
      OUTPUT_DIR="${geom_dir}/task6" \
      SELECTORS="${TASK6_SELECTORS:-ac_row_alignment,ac_greedy_all64,ac_greedy_router16}" \
      bash Investigation/run_task6.sh \
      2>&1 | tee -a "$log_file"
  fi

  echo "=== [${model_name}] done $(date) ===" | tee -a "$log_file"
}

while IFS='|' read -r model_name model_path; do
  [ -n "$model_name" ] || continue
  run_one_model "$model_name" "$model_path"
done <<< "$(inv_expand_model_specs "$MODEL_SPECS")"

echo "=== geom_ac_all complete ==="
