#!/usr/bin/env bash
# Run missing Investigation experiments short → long. Skip if artifacts exist.
#
# Usage:
#   # dry-run (print plan only)
#   DRY_RUN=true bash Investigation/scripts/run_missing_experiments.sh
#
#   # background on free NPUs (default 3,6,7 — avoid busy 4)
#   EVAL_NPUS=3,6,7 nohup bash Investigation/scripts/run_missing_experiments.sh \
#     > Investigation/logs/missing_experiments_$(date +%Y%m%d_%H%M%S).log 2>&1 &
#
#   # only V2-Lite short+medium
#   MODEL_FILTER=v2lite MAX_ETA_MIN=300 bash Investigation/scripts/run_missing_experiments.sh
#
# Env:
#   DRY_RUN=true|false
#   EVAL_NPUS=3,6,7
#   MODEL_FILTER=all|v2lite|moonlight|moe16b
#   MAX_ETA_MIN=99999     # skip jobs with eta_min above this
#   SKIP_TASK6_CF=true    # default: skip long Task6 counterfactual
#   SKIP_SWEEP=true
#   FORCE=true            # re-run even if artifact exists
set -euo pipefail

# shellcheck source=lib/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/common.sh"

DRY_RUN="${DRY_RUN:-false}"
FORCE="${FORCE:-false}"
MODEL_FILTER="${MODEL_FILTER:-all}"
MAX_ETA_MIN="${MAX_ETA_MIN:-99999}"
SKIP_TASK6_CF="${SKIP_TASK6_CF:-true}"
SKIP_SWEEP="${SKIP_SWEEP:-true}"
EVAL_NPUS="${EVAL_NPUS:-3,6,7}"
export ASCEND_RT_VISIBLE_DEVICES="${EVAL_NPUS}"
export CUDA_VISIBLE_DEVICES="${EVAL_NPUS}"
export INVESTIGATION_NUM_DEVICES="$(awk -F, '{print NF}' <<<"${EVAL_NPUS}" | tr -d ' ')"

STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_LOG="${LOG_DIR}/missing_run_${STAMP}.log"
STATUS_MD="${RESULTS_ROOT}/experiment_status.md"
mkdir -p "$LOG_DIR" "${RESULTS_ROOT}/cross_model"

V2="DeepSeek-V2-Lite"
V2_PATH="$(inv_model_path_for_spec v2lite)"
MOE="DeepSeek-MoE-16B"
MOE_PATH="$(inv_model_path_for_spec dsmoe16b)"
MOON="Moonlight-16B-A3B"
MOON_PATH="$(inv_model_path_for_spec moonlight)"

SELECTORS_4PROTO="${SELECTORS:-pf_row_alignment,rv_row_alignment,ac_row_alignment,pc_row_alignment,pf_greedy_all64,rv_greedy_all64,ac_greedy_all64,pc_greedy_all64,pf_greedy_router16,rv_greedy_router16,ac_greedy_router16,pc_greedy_router16}"

log() { echo "[$(date '+%F %T')] $*" | tee -a "$RUN_LOG"; }

have() { [ -e "$1" ]; }

skip_or_force() {
  local artifact="$1"
  if [ "$FORCE" = "true" ]; then
    return 1
  fi
  if have "$artifact"; then
    return 0
  fi
  return 1
}

model_ok() {
  case "$MODEL_FILTER" in
    all) return 0 ;;
    v2lite) [[ "$1" == "$V2" ]] ;;
    moonlight) [[ "$1" == "$MOON" ]] ;;
    moe16b) [[ "$1" == "$MOE" ]] ;;
    *) return 0 ;;
  esac
}

# job line: eta_min|id|model|artifact|command
JOBS=()

add_job() {
  local eta="$1" id="$2" model="$3" artifact="$4" cmd="$5"
  model_ok "$model" || return 0
  [ "$eta" -le "$MAX_ETA_MIN" ] || return 0
  JOBS+=("${eta}|${id}|${model}|${artifact}|${cmd}")
}

# ---------- queue (short → long by eta) ----------

# 1) Overlap (needs model load + calib; no full corpus forward beyond calib)
add_job 30 "overlap_v2" "$V2" \
  "${RESULTS_ROOT}/${V2}/exp_geom/plots/subspace_overlap/pairwise_by_layer.csv" \
  "python3 Investigation/analyze_subspace_overlap.py --model_path '${V2_PATH}' --calib_dir '${RESULTS_ROOT}/${V2}/sweep' --output_dir '${RESULTS_ROOT}/${V2}/exp_geom/plots/subspace_overlap' --calib_samples ${CALIB_SAMPLES} --max_length ${MAX_LENGTH} --with_cka"

add_job 60 "overlap_moon" "$MOON" \
  "${RESULTS_ROOT}/${MOON}/exp_geom/plots/subspace_overlap/pairwise_by_layer.csv" \
  "python3 Investigation/analyze_subspace_overlap.py --model_path '${MOON_PATH}' --calib_dir '${RESULTS_ROOT}/${MOON}/sweep' --output_dir '${RESULTS_ROOT}/${MOON}/exp_geom/plots/subspace_overlap' --calib_samples ${CALIB_SAMPLES} --max_length ${MAX_LENGTH} --with_cka"

add_job 60 "overlap_moe" "$MOE" \
  "${RESULTS_ROOT}/${MOE}/exp_geom/plots/subspace_overlap/pairwise_by_layer.csv" \
  "python3 Investigation/analyze_subspace_overlap.py --model_path '${MOE_PATH}' --calib_dir '${RESULTS_ROOT}/${MOE}/sweep' --output_dir '${RESULTS_ROOT}/${MOE}/exp_geom/plots/subspace_overlap' --calib_samples ${CALIB_SAMPLES} --max_length ${MAX_LENGTH} --with_cka"

# 2) Geom capture + analyze (four defs incl PC) — V2 first
add_job 180 "geom_v2" "$V2" \
  "${RESULTS_ROOT}/${V2}/exp_geom/geom_meta.json" \
  "python3 Investigation/run_geometry_capture.py --model_path '${V2_PATH}' --output_dir '${RESULTS_ROOT}/${V2}/exp_geom' --calib_dir '${RESULTS_ROOT}/${V2}/sweep' --max_samples ${MAX_SAMPLES} --calib_samples ${CALIB_SAMPLES} --max_length ${MAX_LENGTH} --base_seed ${BASE_SEED} && python3 Investigation/analyze_geometry.py --input_dir '${RESULTS_ROOT}/${V2}/exp_geom' --out_dir '${RESULTS_ROOT}/${V2}/exp_geom/plots' --n_boot ${N_BOOT}"

# 3) Task5 AC/RV/PC on V2 (PF already in legacy dir; still useful under new path)
for proto in activation_centroid router_visible expert_pca parameter_flow; do
  eta=180
  add_job "$eta" "task5_${proto}_v2" "$V2" \
    "${RESULTS_ROOT}/${V2}/exp_geom/plots/task5_${proto}/task5_overlap_summary_by_layer.csv" \
    "python3 Investigation/run_task5_alignment_overlap.py --model_path '${V2_PATH}' --output_dir '${RESULTS_ROOT}/${V2}/exp_geom/task5_${proto}' --plots_dir '${RESULTS_ROOT}/${V2}/exp_geom/plots/task5_${proto}' --calib_dir '${RESULTS_ROOT}/${V2}/sweep' --prototype ${proto} --max_samples ${MAX_SAMPLES} --calib_samples ${CALIB_SAMPLES} --layers auto --greedy_layers 19,23 --counterfactual_layers 19,23"
done

# 4) Task6 offline (4 proto) + Task6b — skip CF by default
add_job 240 "task6_offline_v2" "$V2" \
  "${RESULTS_ROOT}/${V2}/exp_geom/plots/task6/task6_offline_summary.csv" \
  "python3 Investigation/run_task6_reconstruction_router.py --model_path '${V2_PATH}' --output_dir '${RESULTS_ROOT}/${V2}/exp_geom/task6' --plots_dir '${RESULTS_ROOT}/${V2}/exp_geom/plots' --calib_dir '${RESULTS_ROOT}/${V2}/sweep' --max_samples ${MAX_SAMPLES} --calib_samples ${CALIB_SAMPLES} --layers 19,23 --selectors '${SELECTORS_4PROTO}' --skip_counterfactual && python3 Investigation/analyze_task6_recon_vs_router.py --offline_dir '${RESULTS_ROOT}/${V2}/exp_geom/task6/offline' --plots_dir '${RESULTS_ROOT}/${V2}/exp_geom/plots'"

if [ "$SKIP_TASK6_CF" != "true" ]; then
  add_job 480 "task6_cf_v2" "$V2" \
    "${RESULTS_ROOT}/${V2}/exp_geom/plots/task6/task6_counterfactual_summary.csv" \
    "python3 Investigation/run_task6_reconstruction_router.py --model_path '${V2_PATH}' --output_dir '${RESULTS_ROOT}/${V2}/exp_geom/task6' --plots_dir '${RESULTS_ROOT}/${V2}/exp_geom/plots' --calib_dir '${RESULTS_ROOT}/${V2}/sweep' --max_samples ${MAX_SAMPLES} --calib_samples ${CALIB_SAMPLES} --layers 19,23 --selectors '${SELECTORS_4PROTO}' --skip_offline"
fi

# 5) Moonlight geom + task5 pf + task6 offline
add_job 360 "geom_moon" "$MOON" \
  "${RESULTS_ROOT}/${MOON}/exp_geom_pc/geom_meta.json" \
  "python3 Investigation/run_geometry_capture.py --model_path '${MOON_PATH}' --output_dir '${RESULTS_ROOT}/${MOON}/exp_geom_pc' --calib_dir '${RESULTS_ROOT}/${MOON}/sweep' --max_samples ${MAX_SAMPLES} --calib_samples ${CALIB_SAMPLES} --max_length ${MAX_LENGTH} --base_seed ${BASE_SEED} && python3 Investigation/analyze_geometry.py --input_dir '${RESULTS_ROOT}/${MOON}/exp_geom_pc' --out_dir '${RESULTS_ROOT}/${MOON}/exp_geom_pc/plots' --n_boot ${N_BOOT}"

add_job 240 "task5_pf_moon" "$MOON" \
  "${RESULTS_ROOT}/${MOON}/exp_geom/plots/task5_parameter_flow/task5_overlap_summary_by_layer.csv" \
  "python3 Investigation/run_task5_alignment_overlap.py --model_path '${MOON_PATH}' --output_dir '${RESULTS_ROOT}/${MOON}/exp_geom/task5_parameter_flow' --plots_dir '${RESULTS_ROOT}/${MOON}/exp_geom/plots/task5_parameter_flow' --calib_dir '${RESULTS_ROOT}/${MOON}/sweep' --prototype parameter_flow --max_samples ${MAX_SAMPLES} --calib_samples ${CALIB_SAMPLES} --skip_counterfactual"

add_job 300 "task6_offline_moon" "$MOON" \
  "${RESULTS_ROOT}/${MOON}/exp_geom/plots/task6/task6_offline_summary.csv" \
  "python3 Investigation/run_task6_reconstruction_router.py --model_path '${MOON_PATH}' --output_dir '${RESULTS_ROOT}/${MOON}/exp_geom/task6' --plots_dir '${RESULTS_ROOT}/${MOON}/exp_geom/plots' --calib_dir '${RESULTS_ROOT}/${MOON}/sweep' --max_samples ${MAX_SAMPLES} --calib_samples ${CALIB_SAMPLES} --layers 19,23 --selectors '${SELECTORS_4PROTO}' --skip_counterfactual && python3 Investigation/analyze_task6_recon_vs_router.py --offline_dir '${RESULTS_ROOT}/${MOON}/exp_geom/task6/offline' --plots_dir '${RESULTS_ROOT}/${MOON}/exp_geom/plots'"

# 6) MoE-16B geom + task5 + task6
add_job 360 "geom_moe" "$MOE" \
  "${RESULTS_ROOT}/${MOE}/exp_geom/geom_meta.json" \
  "python3 Investigation/run_geometry_capture.py --model_path '${MOE_PATH}' --output_dir '${RESULTS_ROOT}/${MOE}/exp_geom' --calib_dir '${RESULTS_ROOT}/${MOE}/sweep' --max_samples ${MAX_SAMPLES} --calib_samples ${CALIB_SAMPLES} --max_length ${MAX_LENGTH} --base_seed ${BASE_SEED} && python3 Investigation/analyze_geometry.py --input_dir '${RESULTS_ROOT}/${MOE}/exp_geom' --out_dir '${RESULTS_ROOT}/${MOE}/exp_geom/plots' --n_boot ${N_BOOT}"

add_job 240 "task5_pf_moe" "$MOE" \
  "${RESULTS_ROOT}/${MOE}/exp_geom/plots/task5_parameter_flow/task5_overlap_summary_by_layer.csv" \
  "python3 Investigation/run_task5_alignment_overlap.py --model_path '${MOE_PATH}' --output_dir '${RESULTS_ROOT}/${MOE}/exp_geom/task5_parameter_flow' --plots_dir '${RESULTS_ROOT}/${MOE}/exp_geom/plots/task5_parameter_flow' --calib_dir '${RESULTS_ROOT}/${MOE}/sweep' --prototype parameter_flow --max_samples ${MAX_SAMPLES} --calib_samples ${CALIB_SAMPLES} --skip_counterfactual"

add_job 300 "task6_offline_moe" "$MOE" \
  "${RESULTS_ROOT}/${MOE}/exp_geom/plots/task6/task6_offline_summary.csv" \
  "python3 Investigation/run_task6_reconstruction_router.py --model_path '${MOE_PATH}' --output_dir '${RESULTS_ROOT}/${MOE}/exp_geom/task6' --plots_dir '${RESULTS_ROOT}/${MOE}/exp_geom/plots' --calib_dir '${RESULTS_ROOT}/${MOE}/sweep' --max_samples ${MAX_SAMPLES} --calib_samples ${CALIB_SAMPLES} --layers 19,23 --selectors '${SELECTORS_4PROTO}' --skip_counterfactual && python3 Investigation/analyze_task6_recon_vs_router.py --offline_dir '${RESULTS_ROOT}/${MOE}/exp_geom/task6/offline' --plots_dir '${RESULTS_ROOT}/${MOE}/exp_geom/plots'"

# 7) cross_model always last (cheap)
add_job 1 "cross_model" "$V2" \
  "${RESULTS_ROOT}/cross_model/.stamp_${STAMP}" \
  "python3 Investigation/analyze_cross_model.py --results_root '${RESULTS_ROOT}' && touch '${RESULTS_ROOT}/cross_model/.stamp_${STAMP}'"

# sort by eta
IFS=$'\n' SORTED=($(printf '%s\n' "${JOBS[@]}" | sort -t'|' -k1,1n))
unset IFS

log "=== missing experiments planner ==="
log "NPU=${EVAL_NPUS} MODEL_FILTER=${MODEL_FILTER} MAX_ETA_MIN=${MAX_ETA_MIN} DRY_RUN=${DRY_RUN}"
log "status doc: ${STATUS_MD}"
log "jobs queued: ${#SORTED[@]}"

total_eta=0
for line in "${SORTED[@]}"; do
  IFS='|' read -r eta id model artifact cmd <<<"$line"
  if skip_or_force "$artifact"; then
    log "SKIP  eta=${eta}m id=${id} (have ${artifact})"
    continue
  fi
  log "QUEUE eta=${eta}m id=${id} model=${model}"
  log "      artifact=${artifact}"
  total_eta=$((total_eta + eta))
done
log "approx remaining wall (serial): ${total_eta} min (~$(( total_eta / 60 ))h$(( total_eta % 60 ))m)"

if [ "$DRY_RUN" = "true" ]; then
  log "DRY_RUN=true — exit without running"
  exit 0
fi

# ---------- execute ----------
for line in "${SORTED[@]}"; do
  IFS='|' read -r eta id model artifact cmd <<<"$line"
  if skip_or_force "$artifact"; then
    continue
  fi
  job_log="${LOG_DIR}/job_${id}_${STAMP}.log"
  log "START id=${id} eta~${eta}m log=${job_log}"
  t0=$(date +%s)
  set +e
  bash -c "$cmd" >"$job_log" 2>&1
  rc=$?
  set -e
  t1=$(date +%s)
  dt=$(( (t1 - t0) / 60 ))
  if [ "$rc" -eq 0 ]; then
    log "DONE  id=${id} elapsed=${dt}m rc=0"
  else
    log "FAIL  id=${id} elapsed=${dt}m rc=${rc} — see ${job_log}"
    # continue to next job
  fi
done

# final cross_model refresh
python3 Investigation/analyze_cross_model.py --results_root "$RESULTS_ROOT" >>"$RUN_LOG" 2>&1 || true
log "=== all queued jobs finished ==="
log "re-check: DRY_RUN=true bash Investigation/scripts/run_missing_experiments.sh"
