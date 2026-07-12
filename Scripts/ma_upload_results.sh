#!/bin/bash
# ModelArts 作业: 上传微调模型 / 评测结果 / 训练日志 / TensorBoard / MoE metrics 到 OBS
# UPLOAD_PHASE=model|eval|train|all|job_logs|tensorboard|moe_metrics  (默认 all)
#
# OBS layout:
#   SavedModels/Train_Model-...-Data_{data}/{hparams}/model/
#   eval_results/Train_Model-...-Data_{data}_{hparams}/{bench}/
#   eval_results/Pretrained_Model-{model}/{bench}/
#   eval_results/moe_metrics.csv
#   eval_results/moe_metrics/{train_tag}.json
#   tensorboard/{model}/{data}/{algo}/{hparams}/
#   job_logs/{success|fail}/{train|eval}/{train_tag|eval_tag}/
set -e
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_DIR=${PROJECT_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}
# shellcheck source=../submit_training/obs_paths.sh
source "${PROJECT_DIR}/submit_training/obs_paths.sh"

UPLOAD_TO_OBS=${UPLOAD_TO_OBS:-true}
UPLOAD_PHASE=${UPLOAD_PHASE:-all}
RUN_TAG=${RUN_TAG:-${MA_VJ_NAME:-$(date +%Y%m%d_%H%M%S)}}
JOB_STATUS=${JOB_STATUS:-success}   # success|fail
JOB_TYPE=${JOB_TYPE:-train}         # train|eval|investigation
LOG_TAG=${LOG_TAG:-$RUN_TAG}        # train_tag or eval_tag for job_logs leaf

[ "$UPLOAD_TO_OBS" = "true" ] || { echo ">>> [ma_upload] skip (UPLOAD_TO_OBS=$UPLOAD_TO_OBS)"; exit 0; }

case "$UPLOAD_PHASE" in
  model|eval|train|all|job_logs|tensorboard|moe_metrics) ;;
  *) echo "!!! [ma_upload] unknown UPLOAD_PHASE=$UPLOAD_PHASE"; exit 1 ;;
esac

SAVED_MODELS_ROOT=${SAVED_MODELS_ROOT:-/cache/SavedModels}
EVAL_MODEL=${EVAL_MODEL:-}
RESULT_ROOT=${RESULT_ROOT:-}
LORA_CKPT_DIR=${LORA_CKPT_DIR:-}
TRAIN_LOG=${TRAIN_LOG:-}
RESULT_SUBDIR=${RESULT_SUBDIR:-}
OBS_MODEL_REL=${OBS_MODEL_REL:-}
OBS_EVAL_ID=${OBS_EVAL_ID:-$RUN_TAG}
TB_LOGGING_DIR=${TB_LOGGING_DIR:-}
OBS_TB_REL=${OBS_TB_REL:-}
MOE_METRICS_JSON=${MOE_METRICS_JSON:-}

_want_model=0; _want_eval=0; _want_train=0; _want_logs=0; _want_tb=0; _want_moe=0
case "$UPLOAD_PHASE" in
  model) _want_model=1 ;;
  eval)  _want_eval=1 ;;
  train) _want_train=1 ;;
  job_logs) _want_logs=1 ;;
  tensorboard) _want_tb=1 ;;
  moe_metrics) _want_moe=1 ;;
  all)   _want_model=1; _want_eval=1; _want_train=1; _want_logs=1; _want_tb=1; _want_moe=1 ;;
esac

if [ -z "$TRAIN_LOG" ] && [ -n "$RESULT_ROOT" ] && [ -f "${RESULT_ROOT}/train.log" ]; then
  TRAIN_LOG="${RESULT_ROOT}/train.log"
fi

if [ -z "$MOE_METRICS_JSON" ] && [ -n "$TB_LOGGING_DIR" ] && [ -f "${TB_LOGGING_DIR}/moe_metrics_final.json" ]; then
  MOE_METRICS_JSON="${TB_LOGGING_DIR}/moe_metrics_final.json"
fi
if [ -z "$MOE_METRICS_JSON" ] && [ -n "${EVAL_MODEL:-}" ] && [ -f "${EVAL_MODEL}/moe_metrics_final.json" ]; then
  MOE_METRICS_JSON="${EVAL_MODEL}/moe_metrics_final.json"
fi
if [ -z "$MOE_METRICS_JSON" ] && [ -n "${LORA_CKPT_DIR:-}" ] && [ -f "${LORA_CKPT_DIR}/moe_metrics_final.json" ]; then
  MOE_METRICS_JSON="${LORA_CKPT_DIR}/moe_metrics_final.json"
fi

OBS_BASE="${OBS_OUTPUT_BASE%/}"
if [ -n "$OBS_MODEL_REL" ]; then
  OBS_SAVED_MODELS="${OBS_BASE}/${OBS_MODEL_REL%/}/"
else
  OBS_SAVED_MODELS="${OBS_BASE}/SavedModels/${RUN_TAG}/"
fi
OBS_EVAL_RESULTS="${OBS_BASE}/eval_results/${OBS_EVAL_ID}/"
OBS_JOB_LOGS="${OBS_BASE}/job_logs/${JOB_STATUS}/${JOB_TYPE}/${LOG_TAG}/"
if [ -n "$OBS_TB_REL" ]; then
  OBS_TB="${OBS_BASE}/${OBS_TB_REL%/}/"
elif [ -n "$TB_LOGGING_DIR" ]; then
  _rel="${TB_LOGGING_DIR#./}"
  _rel="${_rel#Output/Tensorboard/}"
  OBS_TB="${OBS_BASE}/tensorboard/${_rel%/}/"
else
  OBS_TB="${OBS_BASE}/tensorboard/${LOG_TAG}/"
fi

echo ">>> [ma_upload] phase=$UPLOAD_PHASE RUN_TAG=$RUN_TAG OBS_EVAL_ID=$OBS_EVAL_ID"
echo ">>> [ma_upload] SavedModels -> ${OBS_SAVED_MODELS}"
echo ">>> [ma_upload] eval_results -> ${OBS_EVAL_RESULTS}"
echo ">>> [ma_upload] job_logs -> ${OBS_JOB_LOGS}"
echo ">>> [ma_upload] tensorboard -> ${OBS_TB}"
echo ">>> [ma_upload] moe_metrics_json -> ${MOE_METRICS_JSON:-none}"

python3 << EOF
import os, sys, json, subprocess

try:
    import moxing as mox
except ImportError:
    print(">>> [ma_upload] moxing not available, skip")
    sys.exit(0)

obs_saved_models = "${OBS_SAVED_MODELS}".rstrip("/") + "/"
obs_eval_results = "${OBS_EVAL_RESULTS}".rstrip("/") + "/"
obs_job_logs = "${OBS_JOB_LOGS}".rstrip("/") + "/"
obs_tb = "${OBS_TB}".rstrip("/") + "/"
result_root = "${RESULT_ROOT}".rstrip("/")
result_subdir = "${RESULT_SUBDIR}".strip("/")
train_log = "${TRAIN_LOG}".strip()
tb_dir = "${TB_LOGGING_DIR}".strip()
moe_json = "${MOE_METRICS_JSON}".strip()
log_tag = "${LOG_TAG}".strip()
want_model = "${_want_model}" == "1"
want_eval = "${_want_eval}" == "1"
want_train = "${_want_train}" == "1"
want_logs = "${_want_logs}" == "1"
want_tb = "${_want_tb}" == "1"
want_moe = "${_want_moe}" == "1"
project_dir = "${PROJECT_DIR}"
obs_base = "${OBS_BASE}"
phase = "${UPLOAD_PHASE}"


def upload_dir(local_path, obs_path, label):
    local_path = local_path.rstrip("/")
    obs_path = obs_path.rstrip("/") + "/"
    if not local_path or not os.path.isdir(local_path):
        print(f">>> [ma_upload] skip {label}: missing {local_path}")
        return
    print(f">>> [ma_upload] {label}: {local_path} -> {obs_path}")
    try:
        mox.file.copy_parallel(local_path + "/", obs_path, threads=16)
    except Exception as e:
        print(f">>> [ma_upload] copy_parallel failed ({e}), fallback to copy")
        mox.file.copy(local_path + "/", obs_path)
    print(f">>> [ma_upload] {label} done")


def upload_file(local_path, obs_path, label):
    local_path = local_path.strip()
    obs_path = obs_path.rstrip("/")
    if not local_path or not os.path.isfile(local_path):
        print(f">>> [ma_upload] skip {label}: missing {local_path}")
        return
    print(f">>> [ma_upload] {label}: {local_path} -> {obs_path}")
    mox.file.copy(local_path, obs_path)
    print(f">>> [ma_upload] {label} done")


if want_model:
    upload_dir("${EVAL_MODEL}", obs_saved_models + "model", "eval_model")
    upload_dir("${LORA_CKPT_DIR}", obs_saved_models + "lora_ckpt", "lora_ckpt")
    if not "${EVAL_MODEL}".strip() and not "${LORA_CKPT_DIR}".strip():
        upload_dir("${SAVED_MODELS_ROOT}", obs_saved_models, "saved_models")

if want_eval:
    if result_subdir:
        upload_dir(os.path.join(result_root, result_subdir),
                   obs_eval_results + result_subdir,
                   "eval_results/" + result_subdir)
    else:
        upload_dir(result_root, obs_eval_results, "eval_results")
        # Full-suite upload: upsert unified eval_results.csv leaderboard.
        upd = os.path.join(project_dir, "Process_Results", "update_eval_results_csv.py")
        obs_eval_id = "${OBS_EVAL_ID}".strip()
        if os.path.isfile(upd) and result_root and obs_eval_id:
            cmd = [
                sys.executable, upd,
                "--source-tag", obs_eval_id,
                "--result-root", result_root,
            ]
            print(">>> [ma_upload] upsert eval_results.csv:", " ".join(cmd))
            try:
                subprocess.check_call(cmd)
            except Exception as e:
                print(f">>> [ma_upload] eval_results.csv upsert failed: {e}")

if want_train:
    upload_file(train_log, obs_job_logs + "train.log", "train.log")

if want_tb and tb_dir:
    upload_dir(tb_dir, obs_tb, "tensorboard")

if want_moe and moe_json and os.path.isfile(moe_json):
    detail_obs = obs_base.rstrip("/") + f"/eval_results/moe_metrics/{log_tag}.json"
    upload_file(moe_json, detail_obs, "moe_metrics_detail")
    upd = os.path.join(project_dir, "Process_Results", "update_moe_metrics_csv.py")
    if os.path.isfile(upd):
        cmd = [sys.executable, upd, "--source-tag", log_tag, "--metrics-json", moe_json]
        print(">>> [ma_upload] upsert moe_metrics.csv:", " ".join(cmd))
        try:
            subprocess.check_call(cmd)
        except Exception as e:
            print(f">>> [ma_upload] moe csv upsert failed: {e}")

if want_logs:
    meta = {
        "run_tag": "${RUN_TAG}",
        "obs_eval_id": "${OBS_EVAL_ID}",
        "job_status": "${JOB_STATUS}",
        "job_type": "${JOB_TYPE}",
        "log_tag": "${LOG_TAG}",
        "obs_saved_models": obs_saved_models,
        "obs_eval_results": obs_eval_results,
        "obs_tb": obs_tb,
        "tb_logging_dir": tb_dir,
        "moe_metrics_json": moe_json,
        "ma_job_name": os.environ.get("MA_VJ_NAME", ""),
        "exit_code": os.environ.get("JOB_EXIT_CODE", ""),
    }
    local_meta = "/tmp/afbm_job_meta.json"
    with open(local_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    upload_file(local_meta, obs_job_logs + "meta.json", "meta.json")
    if train_log:
        upload_file(train_log, obs_job_logs + "train.log", "train.log")

print(f">>> [ma_upload] phase {phase} done")
EOF
