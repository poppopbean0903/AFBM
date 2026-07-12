#!/usr/bin/env bash
# Parallel missing-experiment runner: one job per free NPU.
#
# Usage:
#   FREE_NPUS=3,6,7 nohup bash Investigation/scripts/run_missing_experiments_parallel.sh \
#     > Investigation/logs/missing_parallel_main.log 2>&1 &
#
# Env:
#   FREE_NPUS     comma list of physical NPU ids (default: auto-detect idle)
#   BUSY_NPUS     never use these (default: 4)
#   DRY_RUN=true
#   FORCE=true
#   SKIP_TASK6_CF=true
#   MODEL_FILTER=all|v2lite|moonlight|moe16b
set -euo pipefail

# shellcheck source=lib/common.sh
source "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/lib/common.sh"

DRY_RUN="${DRY_RUN:-false}"
FORCE="${FORCE:-false}"
MODEL_FILTER="${MODEL_FILTER:-all}"
SKIP_TASK6_CF="${SKIP_TASK6_CF:-true}"
BUSY_NPUS="${BUSY_NPUS:-4}"
POLL_SEC="${POLL_SEC:-20}"

STAMP="$(date +%Y%m%d_%H%M%S)"
RUN_LOG="${LOG_DIR}/missing_parallel_${STAMP}.log"
STATE_DIR="${LOG_DIR}/parallel_state_${STAMP}"
mkdir -p "$LOG_DIR" "$STATE_DIR" "${RESULTS_ROOT}/cross_model"

V2="DeepSeek-V2-Lite"
V2_PATH="$(inv_model_path_for_spec v2lite)"
MOE="DeepSeek-MoE-16B"
MOE_PATH="$(inv_model_path_for_spec dsmoe16b)"
MOON="Moonlight-16B-A3B"
MOON_PATH="$(inv_model_path_for_spec moonlight)"

SELECTORS_4PROTO="${SELECTORS:-pf_row_alignment,rv_row_alignment,ac_row_alignment,pc_row_alignment,pf_greedy_all64,rv_greedy_all64,ac_greedy_all64,pc_greedy_all64,pf_greedy_router16,rv_greedy_router16,ac_greedy_router16,pc_greedy_router16}"

log() { echo "[$(date '+%F %T')] $*" | tee -a "$RUN_LOG"; }

have() { [ -e "$1" ]; }

model_ok() {
  case "$MODEL_FILTER" in
    all) return 0 ;;
    v2lite) [[ "$1" == "$V2" ]] ;;
    moonlight) [[ "$1" == "$MOON" ]] ;;
    moe16b) [[ "$1" == "$MOE" ]] ;;
    *) return 0 ;;
  esac
}

detect_free_npus() {
  if [ -n "${FREE_NPUS:-}" ]; then
    echo "$FREE_NPUS"
    return
  fi
  # Parse npu-smi: NPUs with "No running processes" are free; also exclude BUSY_NPUS.
  local busy_re
  busy_re="$(echo "$BUSY_NPUS" | tr ',' '|')"
  python3 - <<'PY' "$BUSY_NPUS"
import re, subprocess, sys
busy = set(sys.argv[1].split(",")) if sys.argv[1] else set()
try:
    out = subprocess.check_output(["npu-smi", "info"], text=True, stderr=subprocess.DEVNULL)
except Exception:
    print("3,6,7")
    raise SystemExit
# physical ids from table rows like "| 3     910B1"
ids = re.findall(r"^\|\s*(\d+)\s+910", out, flags=re.M)
# processes section: "No running processes found in NPU X" or "X       0                 | pid"
free = set()
for m in re.finditer(r"No running processes found in NPU\s+(\d+)", out):
    free.add(m.group(1))
used = set()
for m in re.finditer(r"^\|\s*(\d+)\s+0\s+\|\s+\d+\s+\|\s+\S+", out, flags=re.M):
    used.add(m.group(1))
# prefer explicit free; if parse fails, all ids minus busy/used
if not free and ids:
    free = set(ids) - used
free = sorted((free - busy), key=int)
print(",".join(free) if free else "3,6,7")
PY
}

# job: eta|id|model|artifact|cmd
JOBS=()
add_job() {
  local eta="$1" id="$2" model="$3" artifact="$4" cmd="$5"
  model_ok "$model" || return 0
  JOBS+=("${eta}|${id}|${model}|${artifact}|${cmd}")
}

add_job 30 "overlap_v2" "$V2" \
  "${RESULTS_ROOT}/${V2}/exp_geom/plots/subspace_overlap/pairwise_by_layer.csv" \
  "python3 Investigation/analyze_subspace_overlap.py --model_path '${V2_PATH}' --calib_dir '${RESULTS_ROOT}/${V2}/sweep' --output_dir '${RESULTS_ROOT}/${V2}/exp_geom/plots/subspace_overlap' --calib_samples ${CALIB_SAMPLES} --max_length ${MAX_LENGTH} --with_cka"

add_job 60 "overlap_moon" "$MOON" \
  "${RESULTS_ROOT}/${MOON}/exp_geom/plots/subspace_overlap/pairwise_by_layer.csv" \
  "python3 Investigation/analyze_subspace_overlap.py --model_path '${MOON_PATH}' --calib_dir '${RESULTS_ROOT}/${MOON}/sweep' --output_dir '${RESULTS_ROOT}/${MOON}/exp_geom/plots/subspace_overlap' --calib_samples ${CALIB_SAMPLES} --max_length ${MAX_LENGTH} --with_cka"

add_job 60 "overlap_moe" "$MOE" \
  "${RESULTS_ROOT}/${MOE}/exp_geom/plots/subspace_overlap/pairwise_by_layer.csv" \
  "python3 Investigation/analyze_subspace_overlap.py --model_path '${MOE_PATH}' --calib_dir '${RESULTS_ROOT}/${MOE}/sweep' --output_dir '${RESULTS_ROOT}/${MOE}/exp_geom/plots/subspace_overlap' --calib_samples ${CALIB_SAMPLES} --max_length ${MAX_LENGTH} --with_cka"

add_job 180 "geom_v2" "$V2" \
  "${RESULTS_ROOT}/${V2}/exp_geom/geom_meta.json" \
  "python3 Investigation/run_geometry_capture.py --model_path '${V2_PATH}' --output_dir '${RESULTS_ROOT}/${V2}/exp_geom' --calib_dir '${RESULTS_ROOT}/${V2}/sweep' --max_samples ${MAX_SAMPLES} --calib_samples ${CALIB_SAMPLES} --max_length ${MAX_LENGTH} --base_seed ${BASE_SEED} && python3 Investigation/analyze_geometry.py --input_dir '${RESULTS_ROOT}/${V2}/exp_geom' --out_dir '${RESULTS_ROOT}/${V2}/exp_geom/plots' --n_boot ${N_BOOT}"

for proto in activation_centroid router_visible expert_pca parameter_flow; do
  add_job 180 "task5_${proto}_v2" "$V2" \
    "${RESULTS_ROOT}/${V2}/exp_geom/plots/task5_${proto}/task5" \
    "python3 Investigation/run_task5_alignment_overlap.py --model_path '${V2_PATH}' --output_dir '${RESULTS_ROOT}/${V2}/exp_geom/task5_${proto}' --plots_dir '${RESULTS_ROOT}/${V2}/exp_geom/plots/task5_${proto}' --calib_dir '${RESULTS_ROOT}/${V2}/sweep' --prototype ${proto} --max_samples ${MAX_SAMPLES} --calib_samples ${CALIB_SAMPLES} --layers auto --greedy_layers 19,23 --counterfactual_layers 19,23"
done

add_job 240 "task6_offline_v2" "$V2" \
  "${RESULTS_ROOT}/${V2}/exp_geom/plots/task6/task6_offline_summary.csv" \
  "python3 Investigation/run_task6_reconstruction_router.py --model_path '${V2_PATH}' --output_dir '${RESULTS_ROOT}/${V2}/exp_geom/task6' --plots_dir '${RESULTS_ROOT}/${V2}/exp_geom/plots' --calib_dir '${RESULTS_ROOT}/${V2}/sweep' --max_samples ${MAX_SAMPLES} --calib_samples ${CALIB_SAMPLES} --layers 19,23 --selectors '${SELECTORS_4PROTO}' --skip_counterfactual && python3 Investigation/analyze_task6_recon_vs_router.py --offline_dir '${RESULTS_ROOT}/${V2}/exp_geom/task6/offline' --plots_dir '${RESULTS_ROOT}/${V2}/exp_geom/plots'"

if [ "$SKIP_TASK6_CF" != "true" ]; then
  add_job 480 "task6_cf_v2" "$V2" \
    "${RESULTS_ROOT}/${V2}/exp_geom/plots/task6/task6_counterfactual_summary.csv" \
    "python3 Investigation/run_task6_reconstruction_router.py --model_path '${V2_PATH}' --output_dir '${RESULTS_ROOT}/${V2}/exp_geom/task6' --plots_dir '${RESULTS_ROOT}/${V2}/exp_geom/plots' --calib_dir '${RESULTS_ROOT}/${V2}/sweep' --max_samples ${MAX_SAMPLES} --calib_samples ${CALIB_SAMPLES} --layers 19,23 --selectors '${SELECTORS_4PROTO}' --skip_offline"
fi

add_job 360 "geom_moon" "$MOON" \
  "${RESULTS_ROOT}/${MOON}/exp_geom_pc/geom_meta.json" \
  "python3 Investigation/run_geometry_capture.py --model_path '${MOON_PATH}' --output_dir '${RESULTS_ROOT}/${MOON}/exp_geom_pc' --calib_dir '${RESULTS_ROOT}/${MOON}/sweep' --max_samples ${MAX_SAMPLES} --calib_samples ${CALIB_SAMPLES} --max_length ${MAX_LENGTH} --base_seed ${BASE_SEED} && python3 Investigation/analyze_geometry.py --input_dir '${RESULTS_ROOT}/${MOON}/exp_geom_pc' --out_dir '${RESULTS_ROOT}/${MOON}/exp_geom_pc/plots' --n_boot ${N_BOOT}"

add_job 240 "task5_pf_moon" "$MOON" \
  "${RESULTS_ROOT}/${MOON}/exp_geom/plots/task5_parameter_flow/task5_overlap_summary_by_layer.csv" \
  "python3 Investigation/run_task5_alignment_overlap.py --model_path '${MOON_PATH}' --output_dir '${RESULTS_ROOT}/${MOON}/exp_geom/task5_parameter_flow' --plots_dir '${RESULTS_ROOT}/${MOON}/exp_geom/plots/task5_parameter_flow' --calib_dir '${RESULTS_ROOT}/${MOON}/sweep' --prototype parameter_flow --max_samples ${MAX_SAMPLES} --calib_samples ${CALIB_SAMPLES} --skip_counterfactual"

add_job 300 "task6_offline_moon" "$MOON" \
  "${RESULTS_ROOT}/${MOON}/exp_geom/plots/task6/task6_offline_summary.csv" \
  "python3 Investigation/run_task6_reconstruction_router.py --model_path '${MOON_PATH}' --output_dir '${RESULTS_ROOT}/${MOON}/exp_geom/task6' --plots_dir '${RESULTS_ROOT}/${MOON}/exp_geom/plots' --calib_dir '${RESULTS_ROOT}/${MOON}/sweep' --max_samples ${MAX_SAMPLES} --calib_samples ${CALIB_SAMPLES} --layers 19,23 --selectors '${SELECTORS_4PROTO}' --skip_counterfactual && python3 Investigation/analyze_task6_recon_vs_router.py --offline_dir '${RESULTS_ROOT}/${MOON}/exp_geom/task6/offline' --plots_dir '${RESULTS_ROOT}/${MOON}/exp_geom/plots'"

add_job 360 "geom_moe" "$MOE" \
  "${RESULTS_ROOT}/${MOE}/exp_geom/geom_meta.json" \
  "python3 Investigation/run_geometry_capture.py --model_path '${MOE_PATH}' --output_dir '${RESULTS_ROOT}/${MOE}/exp_geom' --calib_dir '${RESULTS_ROOT}/${MOE}/sweep' --max_samples ${MAX_SAMPLES} --calib_samples ${CALIB_SAMPLES} --max_length ${MAX_LENGTH} --base_seed ${BASE_SEED} && python3 Investigation/analyze_geometry.py --input_dir '${RESULTS_ROOT}/${MOE}/exp_geom' --out_dir '${RESULTS_ROOT}/${MOE}/exp_geom/plots' --n_boot ${N_BOOT}"

add_job 240 "task5_pf_moe" "$MOE" \
  "${RESULTS_ROOT}/${MOE}/exp_geom/plots/task5_parameter_flow/task5_overlap_summary_by_layer.csv" \
  "python3 Investigation/run_task5_alignment_overlap.py --model_path '${MOE_PATH}' --output_dir '${RESULTS_ROOT}/${MOE}/exp_geom/task5_parameter_flow' --plots_dir '${RESULTS_ROOT}/${MOE}/exp_geom/plots/task5_parameter_flow' --calib_dir '${RESULTS_ROOT}/${MOE}/sweep' --prototype parameter_flow --max_samples ${MAX_SAMPLES} --calib_samples ${CALIB_SAMPLES} --skip_counterfactual"

add_job 300 "task6_offline_moe" "$MOE" \
  "${RESULTS_ROOT}/${MOE}/exp_geom/plots/task6/task6_offline_summary.csv" \
  "python3 Investigation/run_task6_reconstruction_router.py --model_path '${MOE_PATH}' --output_dir '${RESULTS_ROOT}/${MOE}/exp_geom/task6' --plots_dir '${RESULTS_ROOT}/${MOE}/exp_geom/plots' --calib_dir '${RESULTS_ROOT}/${MOE}/sweep' --max_samples ${MAX_SAMPLES} --calib_samples ${CALIB_SAMPLES} --layers 19,23 --selectors '${SELECTORS_4PROTO}' --skip_counterfactual && python3 Investigation/analyze_task6_recon_vs_router.py --offline_dir '${RESULTS_ROOT}/${MOE}/exp_geom/task6/offline' --plots_dir '${RESULTS_ROOT}/${MOE}/exp_geom/plots'"

# Prefer short jobs first, but also diversify models across cards:
# sort by eta, then schedule with model affinity (avoid 2 jobs same model if others pending).
IFS=$'\n' SORTED=($(printf '%s\n' "${JOBS[@]}" | sort -t'|' -k1,1n))
unset IFS

NPUS_CSV="$(detect_free_npus)"
IFS=',' read -ra NPUS <<< "$NPUS_CSV"

# Empirically verified on this host (PLATFORM_VIS=4,6,7,3):
#   RT=1→phys4 (busy), RT=2→phys6, RT=3→phys7, RT=4→error
#   isolate VIS=3 RT=0 → phys3; isolate VIS=6/7 remaps wrongly (→3/4)
# So: phys3=isolate; phys6/7=platform+1-based RT index.
PLATFORM_VIS="${ASCEND_VISIBLE_DEVICES:-${NPU_VISIBLE_DEVICES:-}}"
if [ -z "$PLATFORM_VIS" ]; then
  PLATFORM_VIS="$(printenv 'NPU-VISIBLE-DEVICES' 2>/dev/null || true)"
fi
phys_to_rt() {
  local phys="$1"
  [ -n "$PLATFORM_VIS" ] || { echo "$phys"; return; }
  local i=0 IFS=',' id
  for id in $PLATFORM_VIS; do
    id="$(echo "$id" | tr -d ' ')"
    if [ "$id" = "$phys" ]; then echo $((i + 1)); return; fi
    i=$((i + 1))
  done
  echo "$phys"
}

log "=== parallel missing experiments ==="
log "FREE_NPUS=${NPUS_CSV} (n=${#NPUS[@]}) BUSY_NPUS=${BUSY_NPUS} DRY_RUN=${DRY_RUN}"
log "PLATFORM_VIS=${PLATFORM_VIS:-<none>} bind_mode=hybrid_phys3_isolate"
log "state=${STATE_DIR}"

PENDING=()
for line in "${SORTED[@]}"; do
  IFS='|' read -r eta id model artifact cmd <<<"$line"
  if [ "$FORCE" != "true" ] && have "$artifact"; then
    log "SKIP  id=${id} (have ${artifact})"
    continue
  fi
  PENDING+=("$line")
  log "QUEUE eta=${eta}m id=${id} model=${model}"
done
log "pending=${#PENDING[@]} workers=${#NPUS[@]}"

if [ "$DRY_RUN" = "true" ]; then
  log "DRY_RUN — exit"
  exit 0
fi

# worker slot files: $STATE_DIR/slot_${npu}.{pid,id,model}
launch_on() {
  local npu="$1" line="$2"
  IFS='|' read -r eta id model artifact cmd <<<"$line"
  local job_log="${LOG_DIR}/job_${id}_npu${npu}_${STAMP}.log"
  local bind_mode npu_vis_env rt
  if [ "$npu" = "3" ] || [ -z "$PLATFORM_VIS" ]; then
    bind_mode="isolate"
    npu_vis_env="$npu"
    rt=0
  else
    bind_mode="platform_rt"
    npu_vis_env="$PLATFORM_VIS"
    rt="$(phys_to_rt "$npu")"
  fi
  log "START id=${id} phys=${npu} bind=${bind_mode} rt=${rt} eta~${eta}m log=${job_log}"
  echo "pending" >"${STATE_DIR}/slot_${npu}.pid"
  echo "$id" >"${STATE_DIR}/slot_${npu}.id"
  echo "$model" >"${STATE_DIR}/slot_${npu}.model"
  (
    unset EVAL_NPUS || true
    export ASCEND_VISIBLE_DEVICES="$npu_vis_env"
    export NPU_VISIBLE_DEVICES="$npu_vis_env"
    export ASCEND_RT_VISIBLE_DEVICES="$rt"
    export CUDA_VISIBLE_DEVICES="$rt"
    export INVESTIGATION_NUM_DEVICES=1
    export DEVICE_ID=0
    # brief settle so previous job on this NPU can release HBM
    sleep 20
    t0=$(date +%s)
    set +e
    env "NPU-VISIBLE-DEVICES=${npu_vis_env}" bash -c "$cmd" >"$job_log" 2>&1
    rc=$?
    set -e
    t1=$(date +%s)
    dt=$(( (t1 - t0) / 60 ))
    if [ "$rc" -eq 0 ]; then
      echo "DONE id=${id} phys=${npu} bind=${bind_mode} rt=${rt} elapsed=${dt}m" >>"$RUN_LOG"
    else
      echo "FAIL id=${id} phys=${npu} bind=${bind_mode} rt=${rt} elapsed=${dt}m rc=${rc} log=${job_log}" >>"$RUN_LOG"
    fi
    rm -f "${STATE_DIR}/slot_${npu}.pid" "${STATE_DIR}/slot_${npu}.id" "${STATE_DIR}/slot_${npu}.model"
  ) &
  echo $! >"${STATE_DIR}/slot_${npu}.pid"
}

slot_busy() {
  local npu="$1"
  local pf="${STATE_DIR}/slot_${npu}.pid"
  [ -f "$pf" ] || return 1
  local p
  p="$(cat "$pf" 2>/dev/null || true)"
  [ -n "$p" ] || return 0   # "pending" marker or empty -> treat busy
  if [ "$p" = "pending" ]; then
    return 0
  fi
  kill -0 "$p" 2>/dev/null
}

running_models() {
  local m=""
  local npu
  for npu in "${NPUS[@]}"; do
    if [ -f "${STATE_DIR}/slot_${npu}.model" ] && slot_busy "$npu"; then
      m="${m} $(cat "${STATE_DIR}/slot_${npu}.model")"
    fi
  done
  echo "$m"
}

pick_next() {
  # Prefer a pending job whose model is not already running; else first pending.
  local running
  running="$(running_models)"
  local i line model
  for i in "${!PENDING[@]}"; do
    line="${PENDING[$i]}"
    IFS='|' read -r _eta _id model _art _cmd <<<"$line"
    if [[ " $running " != *" $model "* ]]; then
      echo "$i"
      return
    fi
  done
  if [ "${#PENDING[@]}" -gt 0 ]; then
    echo 0
  fi
}

# main schedule loop
while [ "${#PENDING[@]}" -gt 0 ]; do
  for npu in "${NPUS[@]}"; do
    if slot_busy "$npu"; then
      continue
    fi
    idx="$(pick_next || true)"
    [ -n "${idx:-}" ] || break
    line="${PENDING[$idx]}"
    NEW_PENDING=()
    for i in "${!PENDING[@]}"; do
      [ "$i" = "$idx" ] && continue
      NEW_PENDING+=("${PENDING[$i]}")
    done
    PENDING=("${NEW_PENDING[@]+"${NEW_PENDING[@]}"}")
    launch_on "$npu" "$line"
  done
  status=""
  for npu in "${NPUS[@]}"; do
    if slot_busy "$npu"; then
      status="${status} npu${npu}=$(cat "${STATE_DIR}/slot_${npu}.id" 2>/dev/null || echo '?')"
    else
      status="${status} npu${npu}=idle"
    fi
  done
  log "TICK pending=${#PENDING[@]} ${status}"
  if [ "${#PENDING[@]}" -eq 0 ]; then
    break
  fi
  sleep "$POLL_SEC"
done

log "waiting for workers to finish..."
wait || true

python3 Investigation/analyze_cross_model.py --results_root "$RESULTS_ROOT" >>"$RUN_LOG" 2>&1 || true
log "=== parallel queue finished ==="
