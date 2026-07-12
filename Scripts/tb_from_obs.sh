#!/usr/bin/env bash
# Download TensorBoard events for a project (model x data) from OBS and print view command.
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_DIR=${PROJECT_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}
# shellcheck source=../submit_training/obs_paths.sh
source "${PROJECT_DIR}/submit_training/obs_paths.sh"

MODEL=""
DATA=""
ALGO=""
HPARAMS=""
LOCAL_ROOT="${PROJECT_DIR}/Output/Tensorboard"

usage() {
  echo "Usage: $0 --model dsv2lite --data balanced_20k [--algo asamwr] [--hparams ...] [--local-root DIR]"
  exit 1
}

while [ $# -gt 0 ]; do
  case "$1" in
    --model) MODEL="$2"; shift 2 ;;
    --data) DATA="$2"; shift 2 ;;
    --algo) ALGO="$2"; shift 2 ;;
    --hparams) HPARAMS="$2"; shift 2 ;;
    --local-root) LOCAL_ROOT="$2"; shift 2 ;;
    -h|--help) usage ;;
    *) echo "unknown arg: $1"; usage ;;
  esac
done

[ -n "$MODEL" ] && [ -n "$DATA" ] || usage

if [ -n "$ALGO" ] && [ -n "$HPARAMS" ]; then
  REL="${MODEL}/${DATA}/${ALGO}/${HPARAMS}"
else
  REL="${MODEL}/${DATA}"
fi

OBS_SRC="${OBS_OUTPUT_BASE%/}/tensorboard/${REL}"
LOCAL_DST="${LOCAL_ROOT%/}/${REL}"
mkdir -p "$LOCAL_DST"

echo ">>> [tb_from_obs] ${OBS_SRC} -> ${LOCAL_DST}"
python3 - <<EOF
import os, sys
try:
    import moxing as mox
except ImportError:
    print("moxing not available", file=sys.stderr)
    sys.exit(1)
src = "${OBS_SRC}".rstrip("/") + "/"
dst = "${LOCAL_DST}".rstrip("/") + "/"
if not mox.file.exists(src.rstrip("/")) and not mox.file.exists(src):
    print(f"OBS path missing: {src}", file=sys.stderr)
    sys.exit(2)
mox.file.copy_parallel(src, dst, threads=16)
print("done")
EOF

echo ">>> view:"
echo "tensorboard --logdir ${LOCAL_ROOT%/}/${MODEL}/${DATA}"
