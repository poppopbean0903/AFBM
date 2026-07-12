#!/usr/bin/env bash
# Unified Investigation pipeline: calib → geom capture → analyze → overlap → Task5/6 → cross_model.
#
# Usage:
#   MODEL_SPECS=DeepSeek-V2-Lite PHASE=capture,analyze,overlap bash Investigation/scripts/run_full_pipeline.sh
#   MODEL_SPECS=all3 PHASE=capture,analyze,overlap,task5,task6,cross bash Investigation/scripts/run_full_pipeline.sh
#
# Env:
#   PHASE          comma list: capture,analyze,overlap,task5,task6,task6b,cross
#   GEOM_SUBDIR    default exp_geom
#   TASK5_PROTOTYPES  comma list of prototypes (default all four)
#   SELECTORS      Task6 selectors override
set -euo pipefail

# shellcheck source=lib/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/common.sh"

PHASE="${PHASE:-capture,analyze,overlap,task5,task6,task6b,cross}"
MODEL_SPECS="${MODEL_SPECS:-DeepSeek-V2-Lite}"
GEOM_SUBDIR="${GEOM_SUBDIR:-exp_geom}"
export GEOM_SUBDIR
TASK5_PROTOTYPES="${TASK5_PROTOTYPES:-parameter_flow,activation_centroid,router_visible,expert_pca}"
SELECTORS="${SELECTORS:-pf_row_alignment,rv_row_alignment,ac_row_alignment,pc_row_alignment,pf_greedy_all64,rv_greedy_all64,ac_greedy_all64,pc_greedy_all64,pf_greedy_router16,rv_greedy_router16,ac_greedy_router16,pc_greedy_router16}"

phase_has() { printf ',%s,' "$PHASE" | grep -q ",$1,"; }

run_one_model() {
  local model_name="$1"
  local model_path="$2"
  local geom_dir sweep_dir plots_dir log_file

  geom_dir="${RESULTS_ROOT}/${model_name}/${GEOM_SUBDIR}"
  sweep_dir="${RESULTS_ROOT}/${model_name}/sweep"
  plots_dir="${geom_dir}/plots"
  log_file="${LOG_DIR}/full_${model_name}.log"
  mkdir -p "$geom_dir" "$sweep_dir" "$plots_dir" "$LOG_DIR"

  echo "=== [${model_name}] phase=${PHASE} geom=${geom_dir} ===" | tee -a "$log_file"

  if phase_has capture; then
    echo "=== [${model_name}] geometry capture (rv+ac+pf+pc) ===" | tee -a "$log_file"
    python3 Investigation/run_geometry_capture.py \
      --model_path "$model_path" \
      --output_dir "$geom_dir" \
      --calib_dir "$sweep_dir" \
      --max_samples "$MAX_SAMPLES" \
      --calib_samples "$CALIB_SAMPLES" \
      --max_length "$MAX_LENGTH" \
      --base_seed "$BASE_SEED" \
      2>&1 | tee -a "$log_file"
  fi

  if phase_has analyze; then
    echo "=== [${model_name}] analyze_geometry Task1-4 ===" | tee -a "$log_file"
    python3 Investigation/analyze_geometry.py \
      --input_dir "$geom_dir" \
      --out_dir "$plots_dir" \
      --n_boot "$N_BOOT" \
      2>&1 | tee -a "$log_file"
  fi

  if phase_has overlap; then
    echo "=== [${model_name}] subspace overlap ===" | tee -a "$log_file"
    python3 Investigation/analyze_subspace_overlap.py \
      --model_path "$model_path" \
      --calib_dir "$sweep_dir" \
      --output_dir "${plots_dir}/subspace_overlap" \
      --calib_samples "$CALIB_SAMPLES" \
      --max_length "$MAX_LENGTH" \
      --with_cka \
      2>&1 | tee -a "$log_file"
  fi

  if phase_has task5; then
    local proto
    IFS=',' read -ra _protos <<< "$TASK5_PROTOTYPES"
    for proto in "${_protos[@]}"; do
      proto="$(echo "$proto" | tr -d ' ')"
      [ -n "$proto" ] || continue
      echo "=== [${model_name}] Task5 prototype=${proto} ===" | tee -a "$log_file"
      python3 Investigation/run_task5_alignment_overlap.py \
        --model_path "$model_path" \
        --output_dir "${geom_dir}/task5_${proto}" \
        --plots_dir "${plots_dir}/task5_${proto}" \
        --calib_dir "$sweep_dir" \
        --prototype "$proto" \
        --max_samples "$MAX_SAMPLES" \
        --calib_samples "$CALIB_SAMPLES" \
        2>&1 | tee -a "$log_file"
    done
  fi

  if phase_has task6; then
    echo "=== [${model_name}] Task6 reconstruction ===" | tee -a "$log_file"
    python3 Investigation/run_task6_reconstruction_router.py \
      --model_path "$model_path" \
      --output_dir "${geom_dir}/task6" \
      --plots_dir "$plots_dir" \
      --calib_dir "$sweep_dir" \
      --max_samples "$MAX_SAMPLES" \
      --calib_samples "$CALIB_SAMPLES" \
      --selectors "$SELECTORS" \
      2>&1 | tee -a "$log_file"
  fi

  if phase_has task6b; then
    echo "=== [${model_name}] Task6b recon vs router ===" | tee -a "$log_file"
    python3 Investigation/analyze_task6_recon_vs_router.py \
      --offline_dir "${geom_dir}/task6/offline" \
      --plots_dir "$plots_dir" \
      2>&1 | tee -a "$log_file"
  fi
}

while IFS='|' read -r model_name model_path; do
  [ -n "${model_name:-}" ] || continue
  run_one_model "$model_name" "$model_path"
done < <(inv_expand_model_specs "$MODEL_SPECS")

if phase_has cross; then
  echo "=== cross_model aggregation ==="
  python3 Investigation/analyze_cross_model.py --results_root "$RESULTS_ROOT"
fi

echo "=== full pipeline done ==="
