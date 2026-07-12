#!/usr/bin/env bash
# One-click: dataset download -> subspace calibration -> Exp1 (correlation+plots)
# -> Exp2 (routing-variant sweep) -> Task5 alignment/counterfactual.
# Run: bash Investigation/run_all.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=eval/setup_env.sh
source "${SCRIPT_DIR}/eval/setup_env.sh"
setup_investigation_env
# shellcheck source=model_presets.sh
source "${SCRIPT_DIR}/model_presets.sh"

# ===== configurable =====
RESULTS_ROOT="${RESULTS_ROOT:-Investigation/results}"
SUBSPACE_DEF="${SUBSPACE_DEF:-router_visible}"
SCORE_TYPE="${SCORE_TYPE:-subspace}"
INTERVENE_LAYERS="${INTERVENE_LAYERS:-4,8}"
SWEEP_DEFS="${SWEEP_DEFS:-router_visible,activation_centroid,parameter_flow}"
SWEEP_SCORE_TYPES="${SWEEP_SCORE_TYPES:-subspace}"
SWEEP_SIGNALS="${SWEEP_SIGNALS:-subspace_align,next_router_confidence}"
SWEEP_ALPHAS="${SWEEP_ALPHAS:-0.3}"
TOP_M="${TOP_M:-16}"
TOP_K="${TOP_K:-6}"
MAX_SAMPLES="${MAX_SAMPLES:-500}"     # exp1 wikitext + ppl
CALIB_SAMPLES="${CALIB_SAMPLES:-500}"
MAX_LENGTH="${MAX_LENGTH:-512}"
LIMIT="${LIMIT:-100}"                  # lm-eval per-task limit
NUM_FEWSHOT="${NUM_FEWSHOT:-5}"
EVAL_TASKS="${EVAL_TASKS:-wikitext,mmlu,gsm8k}"
SAMPLE_RATE="${SAMPLE_RATE:-1.0}"
SKIP_EXP1="${SKIP_EXP1:-false}"
SKIP_EXP2="${SKIP_EXP2:-false}"
SKIP_TASK5="${SKIP_TASK5:-false}"
TASK5_LAYERS="${TASK5_LAYERS:-auto}"
TASK5_GREEDY_LAYERS="${TASK5_GREEDY_LAYERS:-19,23}"
TASK5_COUNTERFACTUAL_LAYERS="${TASK5_COUNTERFACTUAL_LAYERS:-19,23}"
TASK5_COUNTERFACTUAL_INTERVENTIONS="${TASK5_COUNTERFACTUAL_INTERVENTIONS:-replace_row_topk,add_row_top3}"
TASK5_WEIGHT_POLICIES="${TASK5_WEIGHT_POLICIES:-native_mass,renormalized}"
TASK5_EXTRA_ARGS="${TASK5_EXTRA_ARGS:-}"

if [ -n "${MODEL_SPECS:-}" ]; then
  MULTI_MODEL_MODE="true"
  MODEL_RUNS="$(inv_expand_model_specs "$MODEL_SPECS")"
else
  MULTI_MODEL_MODE="false"
  MODEL_PATH="${MODEL_PATH:-/home/ma-user/work/cxw/model_ckpt/DeepSeek-V2-Lite}"
  MODEL_RUNS="$(inv_model_name_for_path "$MODEL_PATH")|$MODEL_PATH"
fi

run_one_model() {
  local model_name="$1"
  local model_path="$2"
  local model_result_dir output_dir exp1_dir geom_dir geom_plots_dir task5_dir

  if [ "$MULTI_MODEL_MODE" = "true" ]; then
    model_result_dir="${RESULTS_ROOT}/${model_name}"
    output_dir="${model_result_dir}/sweep"
    exp1_dir="${model_result_dir}/exp1"
    geom_dir="${model_result_dir}/exp_geom"
  else
    output_dir="${OUTPUT_DIR:-Investigation/results/sweep}"
    exp1_dir="${EXP1_DIR:-Investigation/results/exp1}"
    geom_dir="${GEOM_DIR:-Investigation/results/exp_geom}"
  fi
  geom_plots_dir="${geom_dir}/plots"
  task5_dir="${geom_dir}/task5"

  echo
  echo "=== Model: ${model_name} ==="
  echo "  Path: ${model_path}"
  echo "  Sweep/calib out: ${output_dir}"
  echo "  Exp1 out: ${exp1_dir}"
  echo "  Task5 out: ${task5_dir}"

  echo "=== [1/4] calibration (activation_centroid / parameter_flow subspaces) ==="
  python3 Investigation/calibration.py \
    --model_path "$model_path" --output_dir "$output_dir" \
    --max_samples "$CALIB_SAMPLES" --max_length "$MAX_LENGTH" \
    --num_devices "$INVESTIGATION_NUM_DEVICES"

  if [ "$SKIP_EXP1" != "true" ]; then
    echo "=== [2/4] Exp1: per-token subspace-alignment vs loss/correctness ==="
    python3 Investigation/run_correlation.py \
      --model_path "$model_path" --output_dir "$exp1_dir" --calib_dir "$output_dir" \
      --max_samples "$MAX_SAMPLES" --calib_samples "$CALIB_SAMPLES" \
      --max_length "$MAX_LENGTH" --sample_rate "$SAMPLE_RATE" \
      --num_devices "$INVESTIGATION_NUM_DEVICES"

    echo "=== [3/4] Exp1 analysis + plots ==="
    python3 Investigation/analyze_correlation.py \
      --input_dir "$exp1_dir" --out_dir "$exp1_dir/plots"
  fi

  if [ "$SKIP_EXP2" != "true" ]; then
    echo "=== [4/4] Exp2: routing-variant sweep (baseline + Signal-Rerank + base_plus_signal) ==="
    python3 Investigation/run_experiment.py \
      --model_path "$model_path" --output_dir "$output_dir" --sweep \
      --eval_tasks "$EVAL_TASKS" \
      --sweep_layers "$INTERVENE_LAYERS" --sweep_alphas "$SWEEP_ALPHAS" \
      --sweep_signals "$SWEEP_SIGNALS" --sweep_defs "$SWEEP_DEFS" \
      --sweep_score_types "$SWEEP_SCORE_TYPES" \
      --top_m "$TOP_M" --top_k "$TOP_K" \
      --num_devices "$INVESTIGATION_NUM_DEVICES" \
      --max_samples "$MAX_SAMPLES" --calib_samples "$CALIB_SAMPLES" \
      --max_length "$MAX_LENGTH" --limit "$LIMIT" --num_fewshot "$NUM_FEWSHOT"
  fi

  if [ "$SKIP_TASK5" != "true" ]; then
    echo "=== [5/5] Task5: alignment overlap + routing counterfactuals ==="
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
      $TASK5_EXTRA_ARGS
  fi

  echo "=== done for ${model_name}. Exp1 -> ${exp1_dir}/plots, Exp2 -> ${output_dir}/results.csv, Task5 -> ${geom_plots_dir}/task5 ==="
}

echo "[env] HF_ENDPOINT=${HF_ENDPOINT} devices=${INVESTIGATION_NUM_DEVICES} visible=${ASCEND_RT_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-auto}}"
echo "[models]"
printf '%s\n' "$MODEL_RUNS" | sed 's/^/  /'

echo "=== [0/4] download / cache datasets (WikiText-2 + benchmarks) ==="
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

while IFS='|' read -r model_name model_path; do
  [ -n "$model_name" ] || continue
  run_one_model "$model_name" "$model_path"
done <<< "$MODEL_RUNS"

echo "=== all requested models done ==="
