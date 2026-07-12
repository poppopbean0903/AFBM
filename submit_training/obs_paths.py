"""Canonical OBS roots for AFBM (Python). Keep in sync with obs_paths.sh."""

from __future__ import annotations

import os

OBS_CODE_DIR = os.environ.get(
    "OBS_CODE_DIR", "obs://yw-2030-extern/Partner_Huang/CXW_WORK/AFBM"
).rstrip("/")
OBS_DIR = OBS_CODE_DIR + "/"
OBS_OUTPUT_BASE = os.environ.get(
    "OBS_OUTPUT_BASE", "obs://yw-2030-extern/Partner_Huang/outputs/cxw/AFBM"
).rstrip("/")
OBS_MODEL_BASE = os.environ.get(
    "OBS_MODEL_BASE", "obs://yw-2030-extern/Partner_Huang/CXW_WORK/model_ckpt"
).rstrip("/")
OBS_EVAL_DATA_BASE = os.environ.get(
    "OBS_EVAL_DATA_BASE", "obs://yw-2030-extern/Partner_Huang/CXW_WORK/eval_datasets"
).rstrip("/")
OBS_RESUME_BASE = os.environ.get(
    "OBS_RESUME_BASE", f"{OBS_OUTPUT_BASE}/eval_resume"
).rstrip("/")
OBS_EVAL_RESULTS_CSV = os.environ.get(
    "OBS_EVAL_RESULTS_CSV", f"{OBS_OUTPUT_BASE}/eval_results/eval_results.csv"
)
OBS_MOE_METRICS_CSV = os.environ.get(
    "OBS_MOE_METRICS_CSV", f"{OBS_OUTPUT_BASE}/eval_results/moe_metrics.csv"
)
MOX_UPLOAD_PY = os.environ.get(
    "MOX_UPLOAD_PY", "/home/ma-user/work/cxw/download_data/mox_upload.py"
)


def eval_results_root(eval_id: str) -> str:
    return f"{OBS_OUTPUT_BASE}/eval_results/{eval_id.strip('/')}/"


def saved_models_root(rel_or_tag: str) -> str:
    rel = rel_or_tag.strip("/")
    if rel.startswith("SavedModels/"):
        return f"{OBS_OUTPUT_BASE}/{rel}/"
    return f"{OBS_OUTPUT_BASE}/SavedModels/{rel}/"


def pretrained_ckpt(model_name: str) -> str:
    return f"{OBS_MODEL_BASE}/{model_name.strip('/')}/"
