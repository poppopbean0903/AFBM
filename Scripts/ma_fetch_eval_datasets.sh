#!/bin/bash
# ModelArts 作业启动前: 从 OBS 拉取评测数据集缓存 (节点无外网)
#   - hf_dataset: mmlu / bbh / glue / gsm8k / gpqa (lm-eval 离线)
#   - modelscope: gpqa_diamond / MATH-500 / code_generation_lite (evalscope)
#   - evalplus:   HumanEvalPlus / MbppPlus jsonl + pkl
set -e

PROJECT_DIR=${PROJECT_DIR:-/home/ma-user/work/cxw/AFBM}
# shellcheck source=../submit_training/obs_paths.sh
source "${PROJECT_DIR}/submit_training/obs_paths.sh"
HF_LOCAL="${PROJECT_DIR}/Dataset/hf_dataset"
MS_LOCAL="${HOME}/.cache/modelscope/hub/datasets/AI-ModelScope"
EP_LOCAL="${HOME}/.cache/evalplus"

# numina 用 AI-MO/aimo-validation-*; gsm8k/gpqa 为 lm-eval 离线必需
HF_DATASET_SUBDIRS="SaylorTwift___bbh cais___mmlu nyu-mll___glue openai___gsm8k Idavidrein___gpqa AI-MO___aimo-validation-amc AI-MO___aimo-validation-aime"
HF_HUB_SUBDIRS="datasets--openai--gsm8k datasets--Idavidrein--gpqa datasets--AI-MO--aimo-validation-amc datasets--AI-MO--aimo-validation-aime"

python3 << EOF
import os, sys
try:
    import moxing as mox
except ImportError:
    sys.exit("moxing not available")

base = "${OBS_EVAL_DATA_BASE}".rstrip("/")
hf_local = "${HF_LOCAL}".rstrip("/")
hf_subdirs = "${HF_DATASET_SUBDIRS}".split()
hf_hub_subdirs = "${HF_HUB_SUBDIRS}".split()

def fetch(src, dst):
    src = src.rstrip("/") + "/"
    dst = dst.rstrip("/") + "/"
    if not mox.file.is_directory(src):
        print(f">>> [ma_fetch_ds] skip (missing on OBS): {src}")
        return False
    os.makedirs(dst, exist_ok=True)
    print(f">>> [ma_fetch_ds] {src} -> {dst}")
    try:
        mox.file.copy_parallel(src, dst, threads=16)
    except Exception as e:
        print(f"copy_parallel failed ({e}), fallback to copy")
        mox.file.copy(src, dst)
    return True

for sub in hf_subdirs:
    fetch(f"{base}/hf_dataset/datasets/{sub}", f"{hf_local}/datasets/{sub}")

for sub in hf_hub_subdirs:
    fetch(f"{base}/hf_dataset/hub/{sub}", f"{hf_local}/hub/{sub}")

fetch(f"{base}/modelscope/AI-ModelScope", "${MS_LOCAL}")
fetch(f"{base}/evalplus", "${EP_LOCAL}")

# 离线加载探针: 缺文件则 fail-fast, 避免 8 卡 lm-eval 跑起来才崩
os.environ["HF_DATASETS_OFFLINE"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["HF_HOME"] = hf_local
os.environ["HF_HUB_CACHE"] = f"{hf_local}/hub"
os.environ["HF_DATASETS_CACHE"] = f"{hf_local}/datasets"
from datasets import load_dataset

probes = [
    ("SaylorTwift/bbh", "boolean_expressions", "test"),
    ("cais/mmlu", "abstract_algebra", "test"),
    ("nyu-mll/glue", "cola", "validation"),
    ("openai/gsm8k", "main", "test"),
    ("Idavidrein/gpqa", "gpqa_diamond", "train"),
    ("AI-MO/aimo-validation-amc", None, "train"),
]
for item in probes:
    repo, cfg, split = item
    try:
        if cfg is None:
            load_dataset(repo, split=split)
            print(f">>> [ma_fetch_ds] probe ok: {repo}/{split}")
        else:
            load_dataset(repo, cfg, split=split)
            print(f">>> [ma_fetch_ds] probe ok: {repo}/{cfg}")
    except Exception as e:
        # aimo 仅 numina 需要; 缺省时警告不阻断其它 bench
        if repo.startswith("AI-MO/"):
            print(f"!!! [ma_fetch_ds] probe warn {repo}: {e}")
        else:
            print(f"!!! [ma_fetch_ds] probe failed {repo}/{cfg}: {e}")
            sys.exit(1)

print(">>> [ma_fetch_ds] done")
EOF

echo ">>> [ma_fetch_ds] hf_dataset:"; ls "${HF_LOCAL}/datasets" 2>/dev/null | head -10 || true
echo ">>> [ma_fetch_ds] modelscope:"; ls "${MS_LOCAL}" 2>/dev/null || true
echo ">>> [ma_fetch_ds] evalplus:";   ls "${EP_LOCAL}" 2>/dev/null || true
