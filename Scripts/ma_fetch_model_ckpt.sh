#!/bin/bash
# ModelArts 作业启动前: 从 OBS 拉取基座模型到 MODEL_CKPT_DIR (与 train_dist.sh 路径一致)
set -e
SCRIPT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
PROJECT_DIR=${PROJECT_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}
# shellcheck source=../submit_training/obs_paths.sh
source "${PROJECT_DIR}/submit_training/obs_paths.sh"

MODEL_CKPT_DIR=${MODEL_CKPT_DIR:-/home/ma-user/work/cxw/model_ckpt}
ARCH=${ARCH:-ds_v2_lite}

case "$ARCH" in
  ds_v2_lite) CKPT_NAME=DeepSeek-V2-Lite ;;
  ds)         CKPT_NAME=DeepSeek-MoE-16B ;;
  kimi)       CKPT_NAME=Moonlight-16B-A3B ;;
  *) echo "!!! unknown ARCH=$ARCH"; exit 1 ;;
esac

LOCAL="${MODEL_CKPT_DIR%/}/${CKPT_NAME}"
OBS="${OBS_MODEL_BASE%/}/${CKPT_NAME}/"

if [ -f "${LOCAL}/config.json" ]; then
  echo ">>> [ma_fetch] model ready: ${LOCAL}"
  exit 0
fi

echo ">>> [ma_fetch] download ${OBS} -> ${LOCAL}"
mkdir -p "${MODEL_CKPT_DIR}"

python3 << EOF
import os, shutil, sys

try:
    import moxing as mox
except ImportError:
    sys.exit("moxing not available")

obs = "${OBS}"
local = "${LOCAL}"
ckpt_name = "${CKPT_NAME}"
model_ckpt_dir = "${MODEL_CKPT_DIR%/}"


def obs_dirs():
    base = "${OBS_MODEL_BASE%/}"
    name = ckpt_name
    return [
        f"{base}/{name}/",
        f"{base}/{name}",
        f"{base}/",
    ]


def has_config(path):
    return os.path.isfile(os.path.join(path, "config.json"))


def normalize_local_root():
    """moxing 下载后常见多一层 CKPT_NAME，展平到 train_dist 期望路径。"""
    if has_config(local):
        return local

    nested = os.path.join(local, ckpt_name)
    if has_config(nested):
        tmp = local + ".__mv__"
        if os.path.exists(tmp):
            shutil.rmtree(tmp)
        shutil.move(nested, tmp)
        if os.path.isdir(local):
            shutil.rmtree(local)
        shutil.move(tmp, local)
        return local

    # OBS 直接落在 model_ckpt/ 下（无子目录名）
    flat = os.path.join(model_ckpt_dir, ckpt_name)
    if flat != local and has_config(flat):
        return flat

    return None


def download_from_obs(src):
    src = src.rstrip("/") + "/"
    dst = local.rstrip("/") + "/"
    if os.path.isdir(dst):
        shutil.rmtree(dst)
    os.makedirs(os.path.dirname(dst.rstrip("/")), exist_ok=True)
    os.makedirs(dst, exist_ok=True)
    print(f">>> [ma_fetch] copy {src} -> {dst}")
    try:
        mox.file.copy_parallel(src, dst, threads=16)
    except Exception as e:
        print(f"copy_parallel failed ({e}), fallback to copy")
        mox.file.copy(src, dst)


src = None
for cand in obs_dirs():
    try:
        if mox.file.is_directory(cand):
            src = cand.rstrip("/") + "/"
            break
    except Exception:
        continue

if not src:
    sys.exit(f"OBS model not found under ${OBS_MODEL_BASE%/} (tried {obs_dirs()})")

download_from_obs(src)
resolved = normalize_local_root()
if not resolved or not has_config(resolved):
    print(">>> [ma_fetch] download finished but config.json missing")
    for root, dirs, files in os.walk(model_ckpt_dir):
        depth = root[len(model_ckpt_dir):].count(os.sep)
        if depth > 3:
            dirs[:] = []
            continue
        if "config.json" in files:
            print(f"  found config.json at: {root}")
    sys.exit(f"download incomplete, missing config.json in {local}")

print(f">>> [ma_fetch] done: {resolved}")
EOF
