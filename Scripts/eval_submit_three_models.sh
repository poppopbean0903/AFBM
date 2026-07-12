#!/usr/bin/env bash
# Submit or dry-run ModelArts evaluation jobs for the three base checkpoints.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
SUBMIT_DIR="${PROJECT_DIR}/submit_training"
SUBMIT_PY="${SUBMIT_DIR}/modelarts_assign_tasks.py"
CONFIG_FILE="${CONFIG_FILE:-${SUBMIT_DIR}/modelarts_config_train_dist.json}"
# shellcheck source=../submit_training/ma_job_tags.sh
source "${SUBMIT_DIR}/ma_job_tags.sh"
# shellcheck source=../submit_training/obs_paths.sh
source "${SUBMIT_DIR}/obs_paths.sh"

UPLOAD_TO_OBS="${UPLOAD_TO_OBS:-true}"
UPLOAD_EACH_BENCH="${UPLOAD_EACH_BENCH:-true}"

RUN_ID="${RUN_ID:-three_model_eval_$(date +%Y%m%d_%H%M%S)}"
RUN_ROOT="${RUN_ROOT:-/home/ma-user/work/cxw/AFBM/logs/eval_runs/${RUN_ID}}"
BENCHES="${BENCHES:-gsm8k mmlu mmlu_pro bbh glue}"
EVAL_NPUS="${EVAL_NPUS:-0,1,2,3,4,5,6,7}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-1}"
LM_EVAL_LIMIT="${LM_EVAL_LIMIT:-}"
EVALSCOPE_LIMIT="${EVALSCOPE_LIMIT:-}"
VLLM_EVAL="${VLLM_EVAL:-0}"
EVALSCOPE_TP="${EVALSCOPE_TP:-2}"
FETCH_MODEL_CKPT="${FETCH_MODEL_CKPT:-1}"
UPLOAD_CODE="${UPLOAD_CODE:-true}"
DRY_RUN="${DRY_RUN:-1}"
FORCE_REEVAL="${FORCE_REEVAL:-0}"
USER_IMAGE_URL="${USER_IMAGE_URL:-yw-2030lab-extern/cxw_rl:v6_vllm2}"
SUBMIT_DELAY="${SUBMIT_DELAY:-5}"
FETCH_EVAL_DATASETS="${FETCH_EVAL_DATASETS:-1}"

MODEL_NAMES=(
  "DeepSeek-MoE-16B"
  "DeepSeek-V2-Lite"
  "Moonlight-16B-A3B"
)
MODEL_PATHS=(
  "/home/ma-user/work/cxw/model_ckpt/DeepSeek-MoE-16B"
  "/home/ma-user/work/cxw/model_ckpt/DeepSeek-V2-Lite"
  "/home/ma-user/work/cxw/model_ckpt/Moonlight-16B-A3B"
)
MODEL_ARCHS=(
  "ds"
  "ds_v2_lite"
  "kimi"
)

if [ "$UPLOAD_CODE" = "true" ] && [ "$DRY_RUN" != "1" ]; then
  echo ">>> [eval_submit_three_models] upload code ${PROJECT_DIR} -> ${OBS_DIR}"
  python3 "$MOX_UPLOAD_PY" --local_path "$PROJECT_DIR" --obs_path "$OBS_DIR" --force \
    --exclude Investigation Output logs ascend_training_work_logs kernel_meta \
    hf_dataset canonical raw mixtures json_dataset Process_Results STAR \
    .cache .pytest_cache __pycache__ .git model_answer model_judgment || \
  python3 "$MOX_UPLOAD_PY" --local_path "$PROJECT_DIR" --obs_path "$OBS_DIR" --force
fi

submit_one() {
  local model_name="$1"
  local model_path="$2"
  local model_arch="$3"
  local job_name description user_command bench_tag model_tag obs_eval_id

  model_tag="$(short_model_tag "$model_name")"
  obs_eval_id="$(build_pretrained_eval_root_name "$model_tag")"
  job_name="$(build_ma_base_eval_job_name "$RUN_ID" "$model_name" "$BENCHES")"
  description="$(build_ma_eval_description base "$obs_eval_id" "$model_name" "$BENCHES")"
  bench_tag="$(build_bench_tag "$BENCHES")"

  if [ "$FORCE_REEVAL" = "1" ] && [ "$DRY_RUN" != "1" ]; then
    BENCHES_TO_DELETE="$BENCHES" OBS_EVAL_ID_TO_DELETE="$obs_eval_id" OBS_OUTPUT_BASE_TO_DELETE="$OBS_OUTPUT_BASE" python3 - <<'PY' || true
import os
try:
    import moxing as mox
except Exception as exc:
    print(f"[warn] moxing unavailable; skip FORCE_REEVAL cleanup: {exc}")
    raise SystemExit(0)

base = os.environ["OBS_OUTPUT_BASE_TO_DELETE"].rstrip("/")
eval_id = os.environ["OBS_EVAL_ID_TO_DELETE"]
for bench in os.environ["BENCHES_TO_DELETE"].split():
    path = f"{base}/eval_results/{eval_id}/{bench}/"
    try:
        if mox.file.exists(path):
            mox.file.remove(path, recursive=True)
            print("deleted", path)
        else:
            print("no path", path)
    except Exception as exc:
        print(f"[warn] failed to delete {path}: {exc}")
PY
  fi

  # ModelArts 节点上 MA_WORKING_DIR=/home/ma-user/work/cxw/AFBM/Scripts 可用;
  # MA_CODE_DIR/Scripts 在 user-job-dir 下通常不存在, 勿优先使用。
  user_command="cd \${MA_WORKING_DIR:-/home/ma-user/work/cxw/AFBM/Scripts}"
  if [ "$FETCH_MODEL_CKPT" = "1" ]; then
    user_command="${user_command} && OBS_MODEL_BASE=${OBS_MODEL_BASE} MODEL_CKPT_DIR=/home/ma-user/work/cxw/model_ckpt ARCH=${model_arch} bash ma_fetch_model_ckpt.sh"
  fi
  # 节点无外网: 从 OBS 拉取评测数据集缓存 (modelscope: gpqa/math500/lcb; evalplus: humaneval/mbpp)
  if [ "$FETCH_EVAL_DATASETS" = "1" ]; then
    user_command="${user_command} && OBS_EVAL_DATA_BASE=${OBS_EVAL_DATA_BASE} bash ma_fetch_eval_datasets.sh"
  fi
  user_command="${user_command} && PROJECT_DIR=/home/ma-user/work/cxw/AFBM RUN_ID=${RUN_ID} RUN_ROOT=${RUN_ROOT} MODEL_NAME=${model_name} EVAL_MODEL=${model_path} EVAL_ARCH=${model_arch} BENCHES='${BENCHES}' EVAL_NPUS=${EVAL_NPUS} EVAL_BATCH_SIZE=${EVAL_BATCH_SIZE} EVAL_BASE_MODEL=1 VLLM_EVAL=${VLLM_EVAL} EVALSCOPE_TP=${EVALSCOPE_TP} UPLOAD_TO_OBS=${UPLOAD_TO_OBS} UPLOAD_EACH_BENCH=${UPLOAD_EACH_BENCH} OBS_OUTPUT_BASE=${OBS_OUTPUT_BASE} RUN_TAG=${obs_eval_id} OBS_EVAL_ID=${obs_eval_id}"
  [ -n "$LM_EVAL_LIMIT" ] && user_command="${user_command} LM_EVAL_LIMIT=${LM_EVAL_LIMIT}"
  [ -n "$EVALSCOPE_LIMIT" ] && user_command="${user_command} EVALSCOPE_LIMIT=${EVALSCOPE_LIMIT}"
  [ -n "${NUMINA_MAX_SAMPLES:-}" ] && user_command="${user_command} NUMINA_MAX_SAMPLES=${NUMINA_MAX_SAMPLES}"
  [ -n "${NUMINA_NUM_SAMPLES:-}" ] && user_command="${user_command} NUMINA_NUM_SAMPLES=${NUMINA_NUM_SAMPLES}"
  [ -n "${NUMINA_NUM_GENERATIONS:-}" ] && user_command="${user_command} NUMINA_NUM_GENERATIONS=${NUMINA_NUM_GENERATIONS}"
  [ -n "${NUMINA_VALIDATION_SET:-}" ] && user_command="${user_command} NUMINA_VALIDATION_SET=${NUMINA_VALIDATION_SET}"
  [ -n "${NUMINA_TEMPERATURE:-}" ] && user_command="${user_command} NUMINA_TEMPERATURE=${NUMINA_TEMPERATURE}"
  if [ -n "${EVAL_RESUME:-}" ]; then
    user_command="${user_command} EVAL_RESUME=${EVAL_RESUME}"
  elif [ "$FORCE_REEVAL" = "1" ]; then
    user_command="${user_command} EVAL_RESUME=0"
  fi
  for _livebench_var in \
    LIVEBENCH_SHARDED_API LIVEBENCH_SERVER_TP LIVEBENCH_DATA_PARALLEL \
    LIVEBENCH_PARALLEL LIVEBENCH_PARALLEL_GRADING LIVEBENCH_QUESTION_SOURCE \
    LIVEBENCH_BENCH_NAME LIVEBENCH_RELEASE LIVEBENCH_MAX_TOKENS \
    LIVEBENCH_FORCE_TEMPERATURE LIVEBENCH_NUM_CHOICES LIVEBENCH_STREAM \
    LIVEBENCH_REMOVE_EXISTING_JUDGMENT_FILE LIVEBENCH_RESUME_GRADING; do
    if [ -n "${!_livebench_var:-}" ]; then
      user_command="${user_command} ${_livebench_var}=$(printf '%q' "${!_livebench_var}")"
    fi
  done
  user_command="${user_command} bash eval_model_suite.sh"

  echo ""
  echo "=== ${model_name} ==="
  echo "job_name   : ${job_name}"
  echo "bench_tag  : ${bench_tag}"
  echo "description: ${description}"
  echo "obs_out    : ${OBS_OUTPUT_BASE}/eval_results/${obs_eval_id}/"
  echo "command    : ${user_command}"

  if [ "$DRY_RUN" = "1" ]; then
    return 0
  fi

  local submit_args=(
    --config "$CONFIG_FILE"
    --user_command "$user_command"
    --job_name "$job_name"
    --description "$description"
  )
  [ -n "$USER_IMAGE_URL" ] && submit_args+=(--user_image_url "$USER_IMAGE_URL")

  local submit_log
  submit_log=$(mktemp /tmp/ma_submit_XXXXXX.log)
  if (
    cd "$SUBMIT_DIR"
    python3 "$SUBMIT_PY" "${submit_args[@]}"
  ) 2>&1 | tee "$submit_log"; then
    python3 "${SUBMIT_DIR}/record_ma_job.py" --append \
      --job-type eval --status submitted \
      --ma-job-name "$job_name" --run-id "$RUN_ID" --run-tag "$obs_eval_id" \
      --arch "$model_arch" --algorithm base \
      --eval-benches "$BENCHES" \
      --obs-model-path "${OBS_MODEL_BASE}/${model_name}" \
      --obs-output-path "${OBS_OUTPUT_BASE}/eval_results/${obs_eval_id}/" \
      --submit-script "Scripts/eval_submit_three_models.sh" \
      --parse-submit-output "$submit_log" \
      --notes "base model ${model_name}" \
      || echo "[warn] record_ma_job failed"
  fi
  rm -f "$submit_log"
}

echo ">>> [eval_submit_three_models] run_id=${RUN_ID}"
echo ">>> [eval_submit_three_models] run_root=${RUN_ROOT}"
echo ">>> [eval_submit_three_models] benches=${BENCHES}"
echo ">>> [eval_submit_three_models] evalscope_tp=${EVALSCOPE_TP}"
echo ">>> [eval_submit_three_models] dry_run=${DRY_RUN} force_reeval=${FORCE_REEVAL}"

SELECT_MODELS="${SELECT_MODELS:-}"
for i in "${!MODEL_NAMES[@]}"; do
  if [ -n "$SELECT_MODELS" ]; then
    case " ${SELECT_MODELS} " in
      *" ${MODEL_NAMES[$i]} "*) ;;
      *) continue ;;
    esac
  fi
  submit_one "${MODEL_NAMES[$i]}" "${MODEL_PATHS[$i]}" "${MODEL_ARCHS[$i]}"
  [ "$DRY_RUN" = "1" ] || sleep "$SUBMIT_DELAY"
done

if [ "$DRY_RUN" = "1" ]; then
  echo ""
  echo ">>> [eval_submit_three_models] dry run only. Set DRY_RUN=0 to submit ModelArts jobs."
fi
