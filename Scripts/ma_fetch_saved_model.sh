#!/bin/bash
# ModelArts: fetch trained merged model from OBS graded SavedModels path.
# Prefers OBS_MODEL_REL; else OBS_MODEL_PATH; else SavedModels/{RUN_TAG}/model/
set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJECT_DIR=${PROJECT_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}
# shellcheck source=../submit_training/obs_paths.sh
source "${PROJECT_DIR}/submit_training/obs_paths.sh"

EVAL_MODEL_DIR=${EVAL_MODEL_DIR:-/cache/SavedModels/model}
ARCH=${ARCH:-ds_v2_lite}

if [ -n "${OBS_MODEL_PATH:-}" ]; then
  OBS_MODEL="${OBS_MODEL_PATH}"
elif [ -n "${OBS_MODEL_REL:-}" ]; then
  OBS_MODEL="${OBS_OUTPUT_BASE%/}/${OBS_MODEL_REL%/}/model/"
elif [ -n "${RUN_TAG:-}" ]; then
  OBS_MODEL="${OBS_OUTPUT_BASE%/}/SavedModels/${RUN_TAG}/model/"
else
  echo "!!! need OBS_MODEL_PATH or OBS_MODEL_REL or RUN_TAG"; exit 1
fi

if [ -f "${EVAL_MODEL_DIR}/config.json" ]; then
  echo ">>> [ma_fetch_saved] model ready: ${EVAL_MODEL_DIR}"
else
  echo ">>> [ma_fetch_saved] download ${OBS_MODEL} -> ${EVAL_MODEL_DIR}"
  mkdir -p "$EVAL_MODEL_DIR"
  python3 << EOF
import os, sys
try:
    import moxing as mox
except ImportError:
    sys.exit("moxing not available")

src = "${OBS_MODEL}".rstrip("/") + "/"
dst = "${EVAL_MODEL_DIR}".rstrip("/") + "/"
if not mox.file.exists(src):
    sys.exit(f"OBS model not found: {src}")
print(f">>> [ma_fetch_saved] copy {src} -> {dst}")
try:
    mox.file.copy_parallel(src, dst, threads=16)
except Exception as e:
    print(f"copy_parallel failed ({e}), fallback to copy")
    mox.file.copy(src, dst)
if not os.path.isfile(os.path.join(dst, "config.json")):
    sys.exit("download incomplete: missing config.json")
print(">>> [ma_fetch_saved] download done")
EOF
fi

if [ -d "${PROJECT_DIR}/Model/${ARCH}" ]; then
  for f in modeling_deepseek.py configuration_deepseek.py; do
    [ -f "${PROJECT_DIR}/Model/${ARCH}/${f}" ] && cp -f "${PROJECT_DIR}/Model/${ARCH}/${f}" "${EVAL_MODEL_DIR}/${f}"
  done
fi

echo ">>> [ma_fetch_saved] patch train chat template -> ${EVAL_MODEL_DIR}"
python3 "${PROJECT_DIR}/Scripts/Inference/chat_template.py" "$EVAL_MODEL_DIR"
