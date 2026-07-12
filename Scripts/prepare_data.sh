#!/bin/bash
# 一键准备 AFBM 全部数据 (训练集 + 评测 benchmark)。
#
# 目标布局 (训练/评测脚本都按这里查找):
#   AFBM/Dataset/hf_dataset/{hub,datasets,transformers}   <- HF 缓存 (eval_*.sh 的 HF_HOME)
#   AFBM/Dataset/json_dataset/{flan,numina,glue,gsm8k}/*_train.jsonl  <- batch_train.py json 训练源
#
# 策略:
#   1) 复用 ~/.cache/huggingface -> 默认软链; MATERIALIZE_CACHE=1 时 rsync 实体化 (OBS 上传用);
#   2) 导出训练集为 JSONL;
#   3) 预取评测 benchmark 到同一 HF 缓存。
#
# 用法:
#   bash Scripts/prepare_data.sh                 # 全部 (train+eval)
#   TASKS=train bash Scripts/prepare_data.sh     # 只训练集
#   TASKS=eval  bash Scripts/prepare_data.sh     # 只评测集
#   MAX_PER_SET=6000 bash Scripts/prepare_data.sh   # 每个训练集样本上限 (论文=6000; 0=全量)
#   DO_LIVEBENCH=1 bash Scripts/prepare_data.sh  # 额外安装 LiveBench 并拉题
set -u

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJECT_DIR=$(cd "$SCRIPT_DIR/.." && pwd)
DATA_ROOT="${PROJECT_DIR}/Dataset"
HF_CACHE="${DATA_ROOT}/hf_dataset"
JSON_DIR="${DATA_ROOT}/json_dataset"

TASKS=${TASKS:-all}                 # train | eval | all
MAX_PER_SET=${MAX_PER_SET:-6000}    # 训练集每个 source 的样本上限; 0 = 全量
MATERIALIZE_CACHE=${MATERIALIZE_CACHE:-0}  # 1=软链改实体复制 (提交 ModelArts 前执行)
GLOBAL_HF="${HOME}/.cache/huggingface"

export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}
export HF_HOME="${HF_CACHE}"
export HF_HUB_CACHE="${HF_CACHE}/hub"
export HF_DATASETS_CACHE="${HF_CACHE}/datasets"
export TRANSFORMERS_CACHE="${HF_CACHE}/transformers"
export HF_HUB_ENABLE_HF_TRANSFER=${HF_HUB_ENABLE_HF_TRANSFER:-0}

echo "=== prepare_data | TASKS=$TASKS  MAX_PER_SET=$MAX_PER_SET  cache=$HF_CACHE ==="

# -------- 0. 目录 + 复用已有全局缓存 --------
mkdir -p "${HF_CACHE}/transformers" "${JSON_DIR}/flan" "${JSON_DIR}/numina" "${JSON_DIR}/glue" "${JSON_DIR}/gsm8k"
materialize_hf_subdir() {
  local sub="$1" dst="${HF_CACHE}/${sub}" src="${GLOBAL_HF}/${sub}"
  mkdir -p "${GLOBAL_HF}/${sub}"
  if [ "${MATERIALIZE_CACHE}" = "1" ]; then
    if [ -L "${dst}" ]; then rm -f "${dst}"; fi
    mkdir -p "${dst}"
    echo "[materialize] ${src} -> ${dst}"
    rsync -a "${src}/" "${dst}/"
    return
  fi
  if [ ! -e "${dst}" ]; then
    ln -s "${src}" "${dst}"
    echo "[link] ${dst} -> ${src}"
  fi
}
for sub in hub datasets; do
  materialize_hf_subdir "$sub"
done
# 已有的 gsm8k_train.json 直接落到 json_dataset (它已是 JSONL)
if [ -f "${DATA_ROOT}/gsm8k_train.json" ] && [ ! -f "${JSON_DIR}/gsm8k/gsm8k_train.jsonl" ]; then
  cp -f "${DATA_ROOT}/gsm8k_train.json" "${JSON_DIR}/gsm8k/gsm8k_train.jsonl"
  echo "[copy] gsm8k_train.json -> json_dataset/gsm8k/gsm8k_train.jsonl"
fi

# ================= 训练集导出 =================
if [ "$TASKS" = "train" ] || [ "$TASKS" = "all" ]; then
echo "=== [TRAIN] exporting training sets to ${JSON_DIR} ==="
JSON_DIR="$JSON_DIR" MAX_PER_SET="$MAX_PER_SET" FLAN_HF_ID="${FLAN_HF_ID:-Open-Orca/FLAN}" python - <<'PY'
import os, json
from datasets import load_dataset

JSON_DIR = os.environ["JSON_DIR"]
N = int(os.environ["MAX_PER_SET"])
GLUE = ["cola","sst2","mrpc","stsb","mnli","qnli","rte","wnli"]

def cap(ds):
    return ds.select(range(min(N, len(ds)))) if N > 0 else ds

def dump(ds, path):
    ds.to_json(path, lines=True, force_ascii=False)
    print(f"[export] {path}  ({len(ds)} rows)")

# gsm8k (列: question/answer)
try:
    ds = cap(load_dataset("openai/gsm8k", "main", split="train"))
    dump(ds, f"{JSON_DIR}/gsm8k/gsm8k_train.jsonl")
except Exception as e:
    print("[WARN] gsm8k:", e)

# glue (每个 task 保留原始列: label + sentence/sentence1.. )
for t in GLUE:
    try:
        ds = cap(load_dataset("nyu-mll/glue", t, split="train"))
        dump(ds, f"{JSON_DIR}/glue/glue_{t}_train.jsonl")
    except Exception as e:
        print(f"[WARN] glue/{t}:", e)

# numina (列: problem/solution)
try:
    ds = cap(load_dataset("AI-MO/NuminaMath-CoT", split="train"))
    dump(ds, f"{JSON_DIR}/numina/numina_train.jsonl")
except Exception as e:
    print("[WARN] numina:", e)

# flan (列: inputs/targets) —— 全量极大, 用 streaming 取前 N
try:
    n = N if N > 0 else 6000
    it = load_dataset(os.environ["FLAN_HF_ID"], split="train", streaming=True)
    rows, cols = [], None
    for i, ex in enumerate(it):
        if i >= n: break
        rows.append(ex); cols = cols or list(ex.keys())
    path = f"{JSON_DIR}/flan/flan_train.jsonl"
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"[export] {path}  ({len(rows)} rows, cols={cols})")
except Exception as e:
    print("[WARN] flan (set FLAN_HF_ID to a reachable flan repo):", e)
PY
fi

# ================= 评测 benchmark 预取 =================
if [ "$TASKS" = "eval" ] || [ "$TASKS" = "all" ]; then
echo "=== [EVAL] prefetching benchmark datasets into ${HF_CACHE} ==="
python - <<'PY'
from datasets import load_dataset

# (repo_id, config, split)  —— 失败不致命, 逐个 try
ITEMS = [
    ("openai/gsm8k", "main", "test"),
    ("cais/mmlu", "all", "test"),
    ("TIGER-Lab/MMLU-Pro", None, "test"),
    ("lukaemon/bbh", None, None),                 # bbh: 多子集, 仅触发下载
    ("HuggingFaceH4/MATH-500", None, "test"),
    ("Idavidrein/gpqa", "gpqa_main", "train"),
    ("openai_humaneval", None, "test"),
    ("google-research-datasets/mbpp", "full", "test"),
    ("AI-MO/aimo-validation-amc", None, "train"),
    ("AI-MO/aimo-validation-aime", None, "train"),
]
for repo, cfg, split in ITEMS:
    try:
        kw = {}
        if cfg: kw["name"] = cfg
        if split: kw["split"] = split
        load_dataset(repo, **kw)
        print(f"[ok] {repo} {cfg or ''} {split or ''}")
    except Exception as e:
        print(f"[WARN] {repo}: {str(e)[:160]}")
PY
echo "[note] lm_eval/evalplus/evalscope 仍会按各自任务 id 在首次运行时补拉到同一缓存"

# bbh(SaylorTwift/bbh) + glue(nyu-mll/glue): hf-mirror 无这两个 repo, 必须走 huggingface.co。
# 离线评测 (bbh/glue) 依赖这些子集已落到 HF 缓存, 否则 OfflineModeIsEnabled 报 ConnectionError。
echo "=== [EVAL] prefetching bbh + glue (via huggingface.co) ==="
HF_ENDPOINT=https://huggingface.co python - <<'PY'
from datasets import load_dataset
BBH = ["boolean_expressions","causal_judgement","date_understanding","disambiguation_qa",
"dyck_languages","formal_fallacies","geometric_shapes","hyperbaton","logical_deduction_five_objects",
"logical_deduction_seven_objects","logical_deduction_three_objects","movie_recommendation",
"multistep_arithmetic_two","navigate","object_counting","penguins_in_a_table",
"reasoning_about_colored_objects","ruin_names","salient_translation_error_detection","snarks",
"sports_understanding","temporal_sequences","tracking_shuffled_objects_five_objects",
"tracking_shuffled_objects_seven_objects","tracking_shuffled_objects_three_objects",
"web_of_lies","word_sorting"]
GLUE = ["cola","sst2","mrpc","qqp","mnli","qnli","rte","wnli"]
for c in BBH:
    try: load_dataset("SaylorTwift/bbh", c); print(f"[ok] bbh/{c}")
    except Exception as e: print(f"[WARN] bbh/{c}: {str(e)[:120]}")
for c in GLUE:
    try: load_dataset("nyu-mll/glue", c); print(f"[ok] glue/{c}")
    except Exception as e: print(f"[WARN] glue/{c}: {str(e)[:120]}")
PY
fi

# ================= LiveBench (可选) =================
if [ "${DO_LIVEBENCH:-0}" = "1" ]; then
  echo "=== [LiveBench] install + download questions ==="
  pip install -e "${PROJECT_DIR}/Eval/LiveBench" >/dev/null 2>&1 || echo "[WARN] LiveBench install failed"
  python - <<'PY'
try:
    from livebench.download_questions import download_questions   # noqa
    print("[LiveBench] use: python Eval/LiveBench/livebench/download_questions.py 或运行 eval_livebench.sh 自动拉题")
except Exception as e:
    print("[LiveBench] 题库在 run_livebench.py --livebench-release-option 时自动下载:", str(e)[:120])
PY
fi

echo "=== prepare_data done. 训练源: ${JSON_DIR}  评测缓存: ${HF_CACHE} ==="
echo "训练用:  data_source=json datasets=gsm8k|glue|numina|flan"
echo "评测用:  eval_*.sh / run_experiment.sh 会读取 ${HF_CACHE}"
if [ "${MATERIALIZE_CACHE}" != "1" ]; then
  echo "[hint] 提交 ModelArts 前: MATERIALIZE_CACHE=1 TASKS=eval bash Scripts/prepare_data.sh"
fi
