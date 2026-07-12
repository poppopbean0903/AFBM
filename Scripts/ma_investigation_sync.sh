#!/bin/bash
# Investigation sweep <-> OBS 双向同步 (resume 所需: results.jsonl + _tmp_* + subspaces/)
#
# 用法:
#   RUN_TAG=inv-sweep-v2l bash ma_investigation_sync.sh upload
#   RUN_TAG=inv-sweep-v2l bash ma_investigation_sync.sh download
#   RUN_TAG=inv-sweep-v2l bash ma_investigation_sync.sh status
set -euo pipefail

ACTION="${1:-status}"
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
# shellcheck source=../submit_training/obs_paths.sh
source "${PROJECT_DIR}/submit_training/obs_paths.sh"

RUN_TAG="${RUN_TAG:-inv-sweep-v2l}"
OBS_SWEEP_ROOT="${OBS_INVESTIGATION_BASE:-${OBS_OUTPUT_BASE}/investigation}/${RUN_TAG}/sweep"

LOCAL_SWEEP_DIR="${LOCAL_SWEEP_DIR:-${PROJECT_DIR}/Investigation/results/sweep}"

echo ">>> [inv_sync] action=${ACTION}"
echo ">>> [inv_sync] local =${LOCAL_SWEEP_DIR}"
echo ">>> [inv_sync] obs   =${OBS_SWEEP_ROOT}"

python3 << EOF
import os, sys, json

try:
    import moxing as mox
except ImportError:
    sys.exit("moxing not available")

action = "${ACTION}"
local_root = "${LOCAL_SWEEP_DIR}".rstrip("/")
obs_root = "${OBS_SWEEP_ROOT}".rstrip("/") + "/"

RESUME_PATHS = (
    "results.jsonl",
    "results.csv",
    "subspaces",
    "_tmp_mmlu",
    "_tmp_gsm8k",
    "_tmp_ppl",
)


def obs_exists(path):
    try:
        return mox.file.exists(path)
    except Exception:
        return False


def upload_file(local_path, obs_path):
    if not os.path.isfile(local_path):
        return False
    print(f"[upload] {local_path} -> {obs_path}")
    try:
        mox.file.copy_parallel(local_path, obs_path, threads=8)
    except Exception as e:
        print(f"[warn] copy_parallel failed ({e}), fallback")
        mox.file.copy(local_path, obs_path)
    return True


def upload_dir(local_path, obs_path):
    if not os.path.isdir(local_path):
        return False
    obs_path = obs_path.rstrip('/') + '/'
    print(f"[upload] {local_path}/ -> {obs_path}")
    try:
        mox.file.copy_parallel(local_path.rstrip('/') + '/', obs_path.rstrip('/') + '/', threads=16)
    except Exception as e:
        print(f"[warn] copy_parallel failed ({e}), fallback")
        mox.file.copy(local_path.rstrip('/') + '/', obs_path.rstrip('/') + '/')
    return True


def download_file(obs_path, local_path):
    if not obs_exists(obs_path):
        return False
    os.makedirs(os.path.dirname(local_path), exist_ok=True)
    print(f"[download] {obs_path} -> {local_path}")
    try:
        mox.file.copy_parallel(obs_path, local_path, threads=8)
    except Exception as e:
        print(f"[warn] copy_parallel failed ({e}), fallback")
        mox.file.copy(obs_path, local_path)
    return True


def download_dir(obs_path, local_path):
    if not obs_exists(obs_path):
        return False
    if os.path.isdir(local_path):
        import shutil
        shutil.rmtree(local_path)
    os.makedirs(os.path.dirname(local_path.rstrip('/')), exist_ok=True)
    print(f"[download] {obs_path} -> {local_path}/")
    try:
        mox.file.copy_parallel(obs_path.rstrip('/') + '/', local_path.rstrip('/') + '/', threads=16)
    except Exception as e:
        print(f"[warn] copy_parallel failed ({e}), fallback")
        mox.file.copy(obs_path.rstrip('/') + '/', local_path.rstrip('/') + '/')
    return True


def count_jsonl(path):
    if not os.path.isfile(path):
        return 0
    n = 0
    with open(path, encoding='utf-8') as f:
        for line in f:
            if line.strip():
                n += 1
    return n


def status():
    loc_n = count_jsonl(os.path.join(local_root, 'results.jsonl'))
    print(f"[status] local results.jsonl rows: {loc_n}")
    obs_jsonl = obs_root + 'results.jsonl'
    if obs_exists(obs_jsonl):
        import tempfile
        tmp = tempfile.NamedTemporaryFile(delete=False)
        tmp.close()
        download_file(obs_jsonl, tmp.name)
        obs_n = count_jsonl(tmp.name)
        os.unlink(tmp.name)
        print(f"[status] obs   results.jsonl rows: {obs_n}")
    else:
        print("[status] obs results.jsonl: (missing)")
    for name in ('_tmp_mmlu', '_tmp_gsm8k', '_tmp_ppl', 'subspaces'):
        loc = os.path.join(local_root, name)
        obs = obs_root + name + '/'
        print(f"[status] {name}: local={'yes' if os.path.exists(loc) else 'no'} obs={'yes' if obs_exists(obs) else 'no'}")


def upload():
    os.makedirs(local_root, exist_ok=True)
    meta = {
        'run_tag': '${RUN_TAG}',
        'local_sweep_dir': local_root,
        'obs_sweep_root': obs_root.rstrip('/'),
    }
    meta_local = os.path.join(local_root, '.obs_sync_meta.json')
    with open(meta_local, 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)
    upload_file(meta_local, obs_root + '.obs_sync_meta.json')

    n_up = 0
    for rel in RESUME_PATHS:
        loc = os.path.join(local_root, rel)
        if os.path.isfile(loc):
            if upload_file(loc, obs_root + rel):
                n_up += 1
        elif os.path.isdir(loc):
            if upload_dir(loc, obs_root + rel):
                n_up += 1
        else:
            print(f"[skip] missing local {rel}")
    print(f"[upload] done ({n_up} paths)")


def download():
    os.makedirs(local_root, exist_ok=True)
    n_down = 0
    for rel in RESUME_PATHS:
        loc = os.path.join(local_root, rel)
        obs = obs_root + rel
        if rel.endswith('.jsonl') or rel.endswith('.csv'):
            if download_file(obs, loc):
                n_down += 1
            else:
                print(f"[skip] missing obs {rel}")
        else:
            if download_dir(obs + ('/' if not obs.endswith('/') else ''), loc):
                n_down += 1
            else:
                print(f"[skip] missing obs {rel}")
    meta_obs = obs_root + '.obs_sync_meta.json'
    if obs_exists(meta_obs):
        download_file(meta_obs, os.path.join(local_root, '.obs_sync_meta.json'))
    print(f"[download] done ({n_down} paths); local rows={count_jsonl(os.path.join(local_root, 'results.jsonl'))}")


if action == 'upload':
    upload()
elif action == 'download':
    download()
elif action == 'status':
    status()
else:
    sys.exit(f"unknown action: {action}")
EOF

echo ">>> [inv_sync] ${ACTION} finished"
