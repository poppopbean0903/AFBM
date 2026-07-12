#!/usr/bin/env python3
"""List / filter SavedModels job folders on OBS + 维护评估记录文件 (eval_status.json)。

记录文件: {OBS_BASE}/SavedModels/eval_status.json
  {"run_tag": {"status": "submitted|done", "updated_at": "...", "job_name": "..."}}
默认列出 "未评估" 的文件夹; 记录文件不存在时, 视为全部未评估 (评估全部)。
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time

from obs_paths import OBS_OUTPUT_BASE as DEFAULT_OBS_BASE
STATUS_NAME = "eval_status.json"
JOB_RE = re.compile(r"^AFBM-.+-cxw$")

ALGO_PATTERNS: dict[str, list[str]] = {
    "sft": ["-a-sft-"],
    "asamwr": ["-a-asamwr-", "-a-deepseekv2_asamwr-"],
    "asamr": ["-a-asamr-", "-a-deepseekv2_asamr-"],
    "awr": ["-a-awr-", "-a-deepseekv2_awr-"],
    "afbm": ["-a-afbm-", "-a-deepseekv2_afbm-"],
    "auxloss": ["-a-auxloss-", "-a-deepseekv2_auxloss-"],
    "lossfree": ["-a-lossfree-", "-a-deepseekv2_lossfree-"],
    "gshard": ["-a-gshard-", "-a-deepseekv2_gshard-"],
    "stmoe": ["-a-stmoe-", "-a-deepseekv2_stmoe-"],
}


def setup_moxing():
    import moxing as mox

    ak = os.environ.get("OBS_ACCESS_KEY_OVERRIDE") or "HPUAEX8MXPRBJAVSAVSP"
    sk = os.environ.get("OBS_SECRET_KEY_OVERRIDE") or "p7Sz1Ua2tTx8GVao8ZLNPawXIAEW2IKOrk2nvU9u"
    mox.file.set_auth(ak=ak, sk=sk)
    return mox


def status_path(obs_base: str) -> str:
    return f"{obs_base.rstrip('/')}/SavedModels/{STATUS_NAME}"


def read_status(mox, obs_base: str) -> dict:
    path = status_path(obs_base)
    if not mox.file.exists(path):
        return {}
    try:
        with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as tf:
            tmp = tf.name
        mox.file.copy(path, tmp)
        with open(tmp, encoding="utf-8") as f:
            data = json.load(f)
        os.unlink(tmp)
        return data if isinstance(data, dict) else {}
    except Exception as e:
        print(f"[warn] read eval_status failed: {e}", file=sys.stderr)
        return {}


def write_status(mox, obs_base: str, data: dict) -> None:
    path = status_path(obs_base)
    with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
        json.dump(data, tf, indent=2, ensure_ascii=False)
        tmp = tf.name
    mox.file.copy(tmp, path)
    os.unlink(tmp)


def mark_status(mox, obs_base: str, run_tag: str, status: str, job_name: str | None) -> dict:
    data = read_status(mox, obs_base)
    entry = data.get(run_tag, {})
    entry["status"] = status
    entry["updated_at"] = time.strftime("%Y-%m-%dT%H:%M:%S")
    if job_name:
        entry["job_name"] = job_name
    data[run_tag] = entry
    write_status(mox, obs_base, data)
    return data


def is_evaluated(status_data: dict, run_tag: str) -> bool:
    """记录中存在且 status != pending 视为已评估 (submitted/done 都算)。"""
    entry = status_data.get(run_tag)
    if not entry:
        return False
    return str(entry.get("status", "")).lower() in ("submitted", "done")


def list_model_jobs(mox, obs_base: str) -> list[str]:
    obs_base = obs_base.rstrip("/") + "/"
    saved_root = f"{obs_base}SavedModels/"
    if not mox.file.exists(saved_root):
        return []
    jobs = []
    for name in mox.file.list_directory(saved_root):
        name = name.rstrip("/")
        if not JOB_RE.match(name):
            continue
        model_obs = f"{saved_root}{name}/model/"
        if mox.file.exists(model_obs):
            jobs.append(name)
    return sorted(jobs)


def infer_aspect(run_tag: str) -> str:
    if re.search(r"-e-math-", run_tag):
        return "math"
    if re.search(r"-e-md-", run_tag):
        return "multi-domain"
    if re.search(r"-e-code-", run_tag):
        return "code"
    if re.search(r"-e-all11-", run_tag):
        return "all"
    return "math"


def infer_datasets(run_tag: str) -> str:
    m = re.search(r"-d-([^-]+(?:-[^-]+)*)-a-", run_tag)
    return m.group(1).replace("-", ",") if m else "numina"


def _normalize_algo(name: str) -> str:
    key = name.strip().lower().replace("-", "_")
    if key.startswith("deepseekv2_"):
        key = key[len("deepseekv2_") :]
    return key


def _algo_patterns(name: str) -> list[str]:
    key = _normalize_algo(name)
    if key in ALGO_PATTERNS:
        return ALGO_PATTERNS[key]
    slug = re.sub(r"[^a-z0-9]+", "_", key).strip("_")
    return [f"-a-{slug}-", f"-a-deepseekv2_{slug}-", f"-a-{key}-"]


def filter_jobs(jobs: list[str], datasets: list[str] | None, algos: list[str] | None) -> list[str]:
    out = jobs
    if datasets:
        ds_tags = {d.replace(",", "_").lower() for d in datasets}
        out = [j for j in out if any(f"-d-{ds}-" in j for ds in ds_tags)]
    if algos:
        out = [j for j in out if any(any(p in j for p in _algo_patterns(a)) for a in algos)]
    return out


def build_base_run_tag(arch: str = "ds_v2_lite", aspect: str = "math") -> str:
    arch_tag = {"ds_v2_lite": "v2l", "ds": "ds16b", "kimi": "kimi"}.get(arch, arch[:6])
    eval_tag = {
        "math": "math",
        "multi-domain": "md",
        "code": "code",
        "all": "all11",
    }.get(aspect, aspect[:8])
    return f"AFBM-{arch_tag}-d-base-a-sft-e-{eval_tag}-cxw"


def main() -> None:
    p = argparse.ArgumentParser(description="List OBS SavedModels job folders / eval status")
    p.add_argument("--obs-base", default=os.environ.get("OBS_OUTPUT_BASE", DEFAULT_OBS_BASE))
    p.add_argument("--datasets", nargs="*", help="filter by data tag, e.g. numina glue")
    p.add_argument("--algos", nargs="*", help="filter by algo short name, e.g. sft asamwr")
    p.add_argument("--jobs", nargs="*", help="exact RUN_TAG list (skip list/filter)")
    p.add_argument("--all", action="store_true", help="列出全部 (含已评估), 否则只列未评估")
    p.add_argument("--include-base-tag", action="store_true", help="also print base model RUN_TAG")
    p.add_argument("--arch", default=os.environ.get("ARCH", "ds_v2_lite"))
    p.add_argument("--base-aspect", default=os.environ.get("BASE_ASPECT", "math"))
    p.add_argument("--mark", metavar="RUN_TAG", help="标记某 RUN_TAG 评估状态并退出")
    p.add_argument("--status", default="submitted", help="--mark 写入的状态 (submitted|done)")
    p.add_argument("--job-name", default=None, help="--mark 时附带的 MA 作业名")
    p.add_argument("--show-status", action="store_true", help="打印记录文件 JSON 并退出")
    args = p.parse_args()

    if args.mark:
        mox = setup_moxing()
        mark_status(mox, args.obs_base, args.mark, args.status, args.job_name)
        print(f"[eval_status] {args.mark} -> {args.status}")
        return

    if args.show_status:
        mox = setup_moxing()
        print(json.dumps(read_status(mox, args.obs_base), indent=2, ensure_ascii=False))
        return

    if args.jobs:
        jobs = list(args.jobs)
    else:
        mox = setup_moxing()
        all_jobs = filter_jobs(list_model_jobs(mox, args.obs_base), args.datasets, args.algos)
        if args.all:
            jobs = all_jobs
        else:
            status_data = read_status(mox, args.obs_base)
            jobs = [j for j in all_jobs if not is_evaluated(status_data, j)]

    if not jobs and not args.include_base_tag:
        print("No matching SavedModels/{RUN_TAG}/model/ on OBS (or all evaluated).", file=sys.stderr)
        sys.exit(1)

    for j in jobs:
        print(j)

    if args.include_base_tag:
        print(build_base_run_tag(args.arch, args.base_aspect))


if __name__ == "__main__":
    main()
