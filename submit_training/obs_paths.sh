#!/usr/bin/env bash
# Canonical OBS roots for AFBM. Source this file; do not hardcode paths elsewhere.
#
#   OBS_CODE_DIR      ModelArts code tree (boot + Scripts/Eval/...)
#   OBS_OUTPUT_BASE   artifacts: SavedModels / eval_results/{train_tag|Pretrained_Model-*} / job_logs / investigation / tensorboard
#   OBS_MODEL_BASE    pretrained base checkpoints
#   OBS_EVAL_DATA_BASE offline eval dataset cache
#
# See Docs/experiment_management.md

: "${OBS_CODE_DIR:=obs://yw-2030-extern/Partner_Huang/CXW_WORK/AFBM}"
: "${OBS_DIR:=${OBS_CODE_DIR%/}/}"
: "${OBS_OUTPUT_BASE:=obs://yw-2030-extern/Partner_Huang/outputs/cxw/AFBM}"
: "${OBS_MODEL_BASE:=obs://yw-2030-extern/Partner_Huang/CXW_WORK/model_ckpt}"
: "${OBS_EVAL_DATA_BASE:=obs://yw-2030-extern/Partner_Huang/CXW_WORK/eval_datasets}"
: "${OBS_RESUME_BASE:=${OBS_OUTPUT_BASE%/}/eval_resume}"
: "${OBS_EVAL_RESULTS_CSV:=${OBS_OUTPUT_BASE%/}/eval_results/eval_results.csv}"
: "${OBS_MOE_METRICS_CSV:=${OBS_OUTPUT_BASE%/}/eval_results/moe_metrics.csv}"
: "${MOX_UPLOAD_PY:=/home/ma-user/work/cxw/download_data/mox_upload.py}"

# Normalize trailing slash for code dir (mox upload expects trailing / for dirs).
OBS_CODE_DIR="${OBS_CODE_DIR%/}"
OBS_DIR="${OBS_CODE_DIR}/"
OBS_OUTPUT_BASE="${OBS_OUTPUT_BASE%/}"
OBS_MODEL_BASE="${OBS_MODEL_BASE%/}"
OBS_EVAL_DATA_BASE="${OBS_EVAL_DATA_BASE%/}"
OBS_RESUME_BASE="${OBS_RESUME_BASE%/}"

export OBS_CODE_DIR OBS_DIR OBS_OUTPUT_BASE OBS_MODEL_BASE OBS_EVAL_DATA_BASE
export OBS_RESUME_BASE OBS_EVAL_RESULTS_CSV OBS_MOE_METRICS_CSV MOX_UPLOAD_PY
