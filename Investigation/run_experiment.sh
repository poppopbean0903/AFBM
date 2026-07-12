#!/usr/bin/env bash
# Distributed sweep + geometry + Task5 follow-up.
# Usage:
#   bash Investigation/run_experiment.sh [MODEL_PATH] [OUTPUT_DIR]
#   MODEL_SPECS=16b bash Investigation/run_experiment.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=eval/setup_env.sh
source "${SCRIPT_DIR}/eval/setup_env.sh"
setup_investigation_env
# shellcheck source=model_presets.sh
source "${SCRIPT_DIR}/model_presets.sh"

ARG_MODEL_SPEC="${1:-}"
ARG_OUTPUT_DIR="${2:-}"
RESULTS_ROOT="${RESULTS_ROOT:-Investigation/results}"

if [ -n "${MODEL_SPECS:-}" ]; then
  MULTI_MODEL_MODE="true"
  MODEL_RUNS="$(inv_expand_model_specs "$MODEL_SPECS")"
else
  case "$(printf '%s' "$ARG_MODEL_SPEC" | tr '[:upper:]' '[:lower:]' | tr -d '[:space:]')" in
    16b|both16b|all16b|*,*)
      MULTI_MODEL_MODE="true"
      MODEL_RUNS="$(inv_expand_model_specs "$ARG_MODEL_SPEC")"
      ;;
    *)
      MULTI_MODEL_MODE="false"
      MODEL_PATH="${ARG_MODEL_SPEC:-${MODEL_PATH:-/home/ma-user/work/cxw/model_ckpt/DeepSeek-V2-Lite}}"
      MODEL_RUNS="$(inv_model_name_for_path "$MODEL_PATH")|$MODEL_PATH"
      ;;
  esac
fi

# Geometry dirs (override via env vars)
MAX_SAMPLES="${MAX_SAMPLES:-500}"
CALIB_SAMPLES="${CALIB_SAMPLES:-500}"
MAX_LENGTH="${MAX_LENGTH:-512}"
TOP_K="${TOP_K:-6}"
BASE_SEED="${BASE_SEED:-1234}"
N_BOOT="${N_BOOT:-300}"
EVAL_TASKS="${EVAL_TASKS:-mmlu,gsm8k}"
LIMIT="${LIMIT:-500}"
NUM_FEWSHOT="${NUM_FEWSHOT:-5}"
TOP_M="${TOP_M:-16}"
SWEEP_LAYERS="${SWEEP_LAYERS:-${INTERVENE_LAYERS:-8}}"
SWEEP_ALPHAS="${SWEEP_ALPHAS:-0.3}"
SWEEP_SIGNALS="${SWEEP_SIGNALS:-}"
SWEEP_DEFS="${SWEEP_DEFS:-router_visible,activation_centroid,parameter_flow}"
SWEEP_SCORE_TYPES="${SWEEP_SCORE_TYPES:-subspace}"
SKIP_SWEEP="${SKIP_SWEEP:-false}"
SKIP_CAPTURE="${SKIP_CAPTURE:-false}"
SKIP_ANALYSIS="${SKIP_ANALYSIS:-false}"
SKIP_TASK5="${SKIP_TASK5:-false}"
TASK5_LAYERS="${TASK5_LAYERS:-auto}"
TASK5_GREEDY_LAYERS="${TASK5_GREEDY_LAYERS:-19,23}"
TASK5_COUNTERFACTUAL_LAYERS="${TASK5_COUNTERFACTUAL_LAYERS:-19,23}"
TASK5_COUNTERFACTUAL_INTERVENTIONS="${TASK5_COUNTERFACTUAL_INTERVENTIONS:-replace_row_topk,add_row_top3}"
TASK5_WEIGHT_POLICIES="${TASK5_WEIGHT_POLICIES:-native_mass,renormalized}"
TASK5_EXTRA_ARGS="${TASK5_EXTRA_ARGS:-}"
export INVESTIGATION_WORKER_STAGGER_SEC="${INVESTIGATION_WORKER_STAGGER_SEC:-20}"
# Per-layer sweep dirs (sweep -> sweep_layer8); set false to keep a shared output_dir.
SWEEP_LAYER_DIRS="${SWEEP_LAYER_DIRS:-true}"

inv_output_dir_has_layer_marker() {
  [[ "$1" =~ sweep_layer[0-9]+(/|$) ]]
}

# Map base sweep dir + intervene layer -> non-overlapping path (matches sweep_layer8 layout).
inv_sweep_output_for_layer() {
  local base="$1"
  local layer="$2"
  if inv_output_dir_has_layer_marker "$base"; then
    printf '%s\n' "$base"
  elif [[ "$base" == */sweep ]]; then
    printf '%s_layer%s\n' "$base" "$layer"
  else
    printf '%s/sweep_layer%s\n' "${base%/}" "$layer"
  fi
}

inv_parse_sweep_layers() {
  printf '%s' "$SWEEP_LAYERS" | tr ',' '\n' | sed 's/^[[:space:]]*//;s/[[:space:]]*$//' | sed '/^$/d'
}

run_sweep() {
  local model_path="$1"
  local base_output_dir="$2"
  local layer layer_dir

  if [ "$SWEEP_LAYER_DIRS" = "true" ] && ! inv_output_dir_has_layer_marker "$base_output_dir"; then
    while IFS= read -r layer; do
      [ -n "$layer" ] || continue
      layer_dir="$(inv_sweep_output_for_layer "$base_output_dir" "$layer")"
      echo "[sweep] L${layer} -> ${layer_dir}"
      python Investigation/run_experiment.py \
        --model_path "${model_path}" \
        --eval_tasks "$EVAL_TASKS" \
        --max_samples "$MAX_SAMPLES" \
        --limit "$LIMIT" \
        --num_fewshot "$NUM_FEWSHOT" \
        --top_m "$TOP_M" \
        --top_k "$TOP_K" \
        --num_devices "${INVESTIGATION_NUM_DEVICES}" \
        --output_dir "${layer_dir}" \
        --sweep \
        --sweep_layers "$layer" \
        --sweep_alphas "$SWEEP_ALPHAS" \
        --sweep_signals "$SWEEP_SIGNALS" \
        --sweep_defs "$SWEEP_DEFS" \
        --sweep_score_types "$SWEEP_SCORE_TYPES"
    done < <(inv_parse_sweep_layers)
    return
  fi

  python Investigation/run_experiment.py \
    --model_path "${model_path}" \
    --eval_tasks "$EVAL_TASKS" \
    --max_samples "$MAX_SAMPLES" \
    --limit "$LIMIT" \
    --num_fewshot "$NUM_FEWSHOT" \
    --top_m "$TOP_M" \
    --top_k "$TOP_K" \
    --num_devices "${INVESTIGATION_NUM_DEVICES}" \
    --output_dir "${base_output_dir}" \
    --sweep \
    --sweep_layers "$SWEEP_LAYERS" \
    --sweep_alphas "$SWEEP_ALPHAS" \
    --sweep_signals "$SWEEP_SIGNALS" \
    --sweep_defs "$SWEEP_DEFS" \
    --sweep_score_types "$SWEEP_SCORE_TYPES"
}

echo "=== Routing Intervention Sweep + Geometry (DP x${INVESTIGATION_NUM_DEVICES}) ==="
echo "  HF:      ${HF_ENDPOINT}"
echo "  Devices: ${ASCEND_RT_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-auto}} (count=${INVESTIGATION_NUM_DEVICES})"
echo "[models]"
printf '%s\n' "$MODEL_RUNS" | sed 's/^/  /'

python3 - "$EVAL_TASKS" <<'PY'
import sys
from Investigation.eval.dataset_cache import prefetch_eval_datasets
tasks = [t.strip() for t in sys.argv[1].split(",") if t.strip()]
prefetch_eval_datasets(tasks)
print("[data] ready:", tasks)
PY
# prefetch runs in an isolated python subprocess; HF_HUB_OFFLINE set there doesn't
# propagate here, so re-export it to stop later subprocesses hitting the network
# (and hf-mirror proxy) for datasets already cached locally.
export HF_HUB_OFFLINE=1
export HF_DATASETS_OFFLINE=1

run_one_model() {
  local model_name="$1"
  local model_path="$2"
  local output_dir geom_dir exp1_dir model_result_dir geom_plots_dir task5_dir

  if [ "$MULTI_MODEL_MODE" = "true" ]; then
    model_result_dir="${RESULTS_ROOT}/${model_name}"
    output_dir="${model_result_dir}/sweep"
    geom_dir="${model_result_dir}/exp_geom"
    exp1_dir="${model_result_dir}/exp1"
  else
    output_dir="${ARG_OUTPUT_DIR:-${OUTPUT_DIR:-Investigation/results/sweep}}"
    geom_dir="${GEOM_DIR:-Investigation/results/exp_geom}"
    exp1_dir="${EXP1_DIR:-Investigation/results/exp1}"
  fi
  geom_plots_dir="${geom_dir}/plots"
  task5_dir="${geom_dir}/task5"

  echo
  echo "=== Model: ${model_name} ==="
  echo "  Path: ${model_path}"
  echo "  Sweep/calib out: ${output_dir}"
  echo "  Geometry out: ${geom_dir}"
  echo "  Exp1 reference: ${exp1_dir}"
  echo "  Task5 out: ${task5_dir}"

  if [ "$SKIP_SWEEP" != "true" ]; then
    run_sweep "${model_path}" "${output_dir}"
  fi

  echo "=== [1/2] geometry capture (global / selected-top${TOP_K} / Haar-random) ==="
  echo "[env] HF_ENDPOINT=${HF_ENDPOINT} devices=${INVESTIGATION_NUM_DEVICES} stagger=${INVESTIGATION_WORKER_STAGGER_SEC}s"

  if [ "$SKIP_CAPTURE" != "true" ]; then
    python3 Investigation/run_geometry_capture.py \
      --model_path "$model_path" --output_dir "$geom_dir" --calib_dir "$output_dir" \
      --max_samples "$MAX_SAMPLES" --calib_samples "$CALIB_SAMPLES" \
      --max_length "$MAX_LENGTH" --top_k "$TOP_K" --base_seed "$BASE_SEED" \
      --num_devices "${INVESTIGATION_NUM_DEVICES:-0}"
  fi

  if [ "$SKIP_ANALYSIS" != "true" ]; then
    echo "=== [2/2] analysis + plots (Tasks 1-4) ==="
    python3 Investigation/analyze_geometry.py \
      --input_dir "$geom_dir" --out_dir "$geom_plots_dir" \
      --exp1_dir "$exp1_dir" --n_boot "$N_BOOT"
  fi

  if [ "$SKIP_TASK5" != "true" ]; then
    echo "=== [3/3] Task5: alignment overlap + routing counterfactuals ==="
    python3 Investigation/run_task5_alignment_overlap.py \
      --model_path "$model_path" \
      --output_dir "$task5_dir" \
      --plots_dir "$geom_plots_dir" \
      --calib_dir "$output_dir" \
      --max_samples "$MAX_SAMPLES" \
      --max_length "$MAX_LENGTH" \
      --calib_samples "$CALIB_SAMPLES" \
      --top_k "$TOP_K" \
      --layers "$TASK5_LAYERS" \
      --greedy_layers "$TASK5_GREEDY_LAYERS" \
      --counterfactual_layers "$TASK5_COUNTERFACTUAL_LAYERS" \
      --counterfactual_interventions "$TASK5_COUNTERFACTUAL_INTERVENTIONS" \
      --weight_policies "$TASK5_WEIGHT_POLICIES" \
      --prototype "${TASK5_PROTOTYPE:-parameter_flow}" \
      $TASK5_EXTRA_ARGS
  fi

  echo "=== Done for ${model_name}. Sweep -> ${output_dir} | Geometry -> ${geom_plots_dir} | Task5 -> ${geom_plots_dir}/task5 ==="
}

while IFS='|' read -r model_name model_path; do
  [ -n "$model_name" ] || continue
  run_one_model "$model_name" "$model_path"
done <<< "$MODEL_RUNS"

echo "=== all requested models done ==="

# ModelArts 提交 (8×NPU, OBS resume):
#   cd submit_training && bash run_investigation_from_obs.sh
# 仅上传本地进度到 OBS:
#   bash submit_training/run_investigation_from_obs.sh --upload-only
# 作业完成后本地续跑:
#   RUN_TAG=inv-sweep-v2l bash Scripts/ma_investigation_sync.sh download
#   bash Investigation/run_experiment.sh
