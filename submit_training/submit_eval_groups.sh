#!/bin/bash
# Submit G1–G6 (or BENCHES=) eval jobs for a trained / pretrained model.
#
#   bash submit_eval_groups.sh --train-tag Train_Model-dsv2lite_Alg-sft-Data_balanced_20k_lr...
#   EVAL_GROUPS="G1 G3" bash submit_eval_groups.sh --train-tag ...
#   BENCHES="gsm8k" bash submit_eval_groups.sh --train-tag ...
#   FORCE_REEVAL=1 bash submit_eval_groups.sh --train-tag ...
#   bash submit_eval_groups.sh --pretrained --model DeepSeek-V2-Lite
set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
SCRIPT_DIR="$PWD"
# shellcheck source=ma_job_tags.sh
source "${SCRIPT_DIR}/ma_job_tags.sh"

# shellcheck source=obs_paths.sh
source "${SCRIPT_DIR}/obs_paths.sh"
FORCE_REEVAL="${FORCE_REEVAL:-0}"
DRY_RUN="${DRY_RUN:-0}"
EVAL_NPUS="${EVAL_NPUS:-0,1,2,3,4,5,6,7}"
UPLOAD_CODE="${UPLOAD_CODE:-true}"
TRAIN_TAG=""
PRETRAINED=0
MODEL_NAME=""
ARCH=""

while [ $# -gt 0 ]; do
  case "$1" in
    --train-tag) TRAIN_TAG="$2"; shift 2 ;;
    --pretrained) PRETRAINED=1; shift ;;
    --model) MODEL_NAME="$2"; shift 2 ;;
    --arch) ARCH="$2"; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "unknown arg: $1"; exit 1 ;;
  esac
done

if [ "$PRETRAINED" = "1" ]; then
  [ -n "$MODEL_NAME" ] || { echo "!!! --pretrained needs --model"; exit 1; }
  MODEL_TAG=$(short_model_tag "$MODEL_NAME")
  OBS_EVAL_ID=$(build_pretrained_eval_root_name "$MODEL_TAG")
  case "$MODEL_TAG" in
    dsv2lite) ARCH=${ARCH:-ds_v2_lite} ;;
    ds16b) ARCH=${ARCH:-ds} ;;
    moon16b) ARCH=${ARCH:-kimi} ;;
  esac
  OBS_MODEL_PATH="${OBS_MODEL_BASE}/${MODEL_NAME}"
else
  [ -n "$TRAIN_TAG" ] || { echo "!!! need --train-tag or --pretrained"; exit 1; }
  OBS_EVAL_ID="$TRAIN_TAG"
  # parse for arch hint
  eval "$(parse_source_tag "$TRAIN_TAG" | sed 's/^/TAG_/')"
  case "${TAG_model:-}" in
    dsv2lite) ARCH=${ARCH:-ds_v2_lite}; MODEL_NAME=${MODEL_NAME:-DeepSeek-V2-Lite} ;;
    ds16b) ARCH=${ARCH:-ds}; MODEL_NAME=${MODEL_NAME:-DeepSeek-MoE-16B} ;;
    moon16b) ARCH=${ARCH:-kimi}; MODEL_NAME=${MODEL_NAME:-Moonlight-16B-A3B} ;;
    *) ARCH=${ARCH:-ds_v2_lite}; MODEL_NAME=${MODEL_NAME:-DeepSeek-V2-Lite} ;;
  esac
  # SavedModels graded path: hparams always starts with lr
  if [[ "$TRAIN_TAG" =~ ^Train_Model-(.+)_Alg-(.+)-Data_(.+)_lr(.+)$ ]]; then
    FAMILY="Train_Model-${BASH_REMATCH[1]}_Alg-${BASH_REMATCH[2]}-Data_${BASH_REMATCH[3]}"
    HPARAMS="lr${BASH_REMATCH[4]}"
    OBS_MODEL_PATH="${OBS_OUTPUT_BASE}/SavedModels/${FAMILY}/${HPARAMS}/model/"
  else
    OBS_MODEL_PATH="${OBS_OUTPUT_BASE}/SavedModels/${TRAIN_TAG}/model/"
  fi
fi

bench_done_on_obs() {
  local bench="$1"
  local marker="${OBS_OUTPUT_BASE}/eval_results/${OBS_EVAL_ID}/${bench}/.eval_done"
  python3 - <<PY
import sys
try:
    import moxing as mox
except ImportError:
    sys.exit(2)
sys.exit(0 if mox.file.exists("${marker}") else 1)
PY
}

print_bench_score() {
  local bench="$1"
  echo "[exists] ${OBS_EVAL_ID}/${bench} (done)"
}

delete_bench_on_obs() {
  local bench="$1"
  local path="${OBS_OUTPUT_BASE}/eval_results/${OBS_EVAL_ID}/${bench}/"
  python3 - <<PY
import moxing as mox
p = "${path}"
if mox.file.exists(p):
    mox.file.remove(p, recursive=True)
    print("deleted", p)
else:
    print("no path", p)
PY
}

LOCAL_DIR="/home/ma-user/work/cxw/AFBM"
if [ "$UPLOAD_CODE" = "true" ] && [ "$DRY_RUN" != "1" ]; then
  python3 "$MOX_UPLOAD_PY" --local_path "$LOCAL_DIR" --obs_path "$OBS_DIR" --force \
    --exclude Investigation Output logs ascend_training_work_logs kernel_meta \
    hf_dataset canonical raw mixtures json_dataset Process_Results STAR \
    .cache .pytest_cache __pycache__ .git model_answer model_judgment
fi

echo "OBS_EVAL_ID=$OBS_EVAL_ID"
echo "OBS_MODEL_PATH=$OBS_MODEL_PATH"
echo "FORCE_REEVAL=$FORCE_REEVAL DRY_RUN=$DRY_RUN"

while IFS='|' read -r group benches; do
  [ -n "$group" ] || continue
  suffix=$(group_job_suffix "$group" "$benches")
  if [ "$PRETRAINED" = "1" ]; then
    eval_tag=$(build_eval_tag_pretrained "$(short_model_tag "$MODEL_NAME")" "$suffix")
  else
    eval_tag=$(build_eval_tag_trained "$TRAIN_TAG" "$suffix")
  fi

  pending=()
  for b in $benches; do
    if [ "$FORCE_REEVAL" = "1" ]; then
      [ "$DRY_RUN" = "1" ] || delete_bench_on_obs "$b" || true
      pending+=("$b")
      continue
    fi
    if bench_done_on_obs "$b"; then
      print_bench_score "$b"
    else
      pending+=("$b")
    fi
  done

  if [ "${#pending[@]}" -eq 0 ]; then
    echo "[skip job] $eval_tag — all benches done"
    continue
  fi

  pending_str="${pending[*]}"
  echo "[submit] $eval_tag benches=$pending_str"

  # Reuse run_eval_from_obs style: fetch model + eval_model_suite
  RUN_ROOT="/cache/eval_runs/${OBS_EVAL_ID}/${suffix}"
  USER_COMMAND="cd /home/ma-user/work/cxw/AFBM/Scripts"
  USER_COMMAND="${USER_COMMAND} && OBS_OUTPUT_BASE=${OBS_OUTPUT_BASE} OBS_MODEL_PATH=${OBS_MODEL_PATH} RUN_TAG=${TRAIN_TAG:-$OBS_EVAL_ID} OBS_EVAL_ID=${OBS_EVAL_ID} bash ma_fetch_saved_model.sh"
  EVAL_ENV="PROJECT_DIR=/home/ma-user/work/cxw/AFBM"
  EVAL_ENV="${EVAL_ENV} RUN_ID=${suffix} RUN_ROOT=${RUN_ROOT}"
  EVAL_ENV="${EVAL_ENV} MODEL_NAME=${MODEL_NAME} EVAL_ARCH=${ARCH}"
  EVAL_ENV="${EVAL_ENV} BENCHES='${pending_str}' EVAL_NPUS=${EVAL_NPUS}"
  EVAL_RESUME_VALUE="$([ "$FORCE_REEVAL" = "1" ] && echo 0 || echo 1)"
  EVAL_ENV="${EVAL_ENV} UPLOAD_TO_OBS=true UPLOAD_EACH_BENCH=true EVAL_RESUME=${EVAL_RESUME_VALUE}"
  EVAL_ENV="${EVAL_ENV} OBS_OUTPUT_BASE=${OBS_OUTPUT_BASE} OBS_EVAL_ID=${OBS_EVAL_ID} RUN_TAG=${OBS_EVAL_ID}"
  for _livebench_var in \
    LIVEBENCH_SHARDED_API LIVEBENCH_SERVER_TP LIVEBENCH_DATA_PARALLEL \
    LIVEBENCH_PARALLEL LIVEBENCH_PARALLEL_GRADING LIVEBENCH_QUESTION_SOURCE \
    LIVEBENCH_BENCH_NAME LIVEBENCH_RELEASE LIVEBENCH_MAX_TOKENS \
    LIVEBENCH_FORCE_TEMPERATURE LIVEBENCH_NUM_CHOICES LIVEBENCH_STREAM \
    LIVEBENCH_REMOVE_EXISTING_JUDGMENT_FILE LIVEBENCH_RESUME_GRADING; do
    if [ -n "${!_livebench_var:-}" ]; then
      EVAL_ENV="${EVAL_ENV} ${_livebench_var}=$(printf '%q' "${!_livebench_var}")"
    fi
  done
  if [ "$PRETRAINED" = "1" ]; then
    USER_COMMAND="${USER_COMMAND} && OBS_MODEL_BASE=${OBS_MODEL_BASE} ARCH=${ARCH} bash ma_fetch_model_ckpt.sh"
    EVAL_ENV="${EVAL_ENV} EVAL_BASE_MODEL=1 EVAL_MODEL=/home/ma-user/work/cxw/model_ckpt/${MODEL_NAME}"
  else
    EVAL_ENV="${EVAL_ENV} EVAL_MODEL=/cache/SavedModels/model"
  fi
  # eval_model_suite.sh upserts eval_results.csv (local+OBS) after aggregate.
  USER_COMMAND="${USER_COMMAND} && ${EVAL_ENV} bash eval_model_suite.sh"
  echo "Command  : $USER_COMMAND"

  if [ "$DRY_RUN" = "1" ]; then
    continue
  fi

  python3 modelarts_assign_tasks.py \
    --config modelarts_config_train_dist.json \
    --user_command "$USER_COMMAND" \
    --job_name "$eval_tag" \
    --description "AFBM eval ${OBS_EVAL_ID} ${suffix}" \
    || echo "[warn] submit failed for $eval_tag"
done < <(resolve_eval_targets)
