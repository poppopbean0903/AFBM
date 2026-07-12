#!/usr/bin/env python3
"""从 OBS 下载训练好的 merged 模型，并在本地跑 numina/gpqa/livebench 评测。"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "submit_training"))
from obs_paths import OBS_OUTPUT_BASE as DEFAULT_OBS_BASE  # noqa: E402
DEFAULT_CACHE = Path(__file__).resolve().parents[1] / "Process_Results" / "model_cache"
DEFAULT_LOCAL_BENCHES = ("numina", "gpqa", "livebench")

# 短算法名 -> job 名匹配片段 (与 run_training_train_dist.sh short_algo_tag 对齐)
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

JOB_RE = re.compile(r"^AFBM-.+-cxw")


def _setup_moxing():
    import moxing as mox

    # 与 download_data/mox_download.py::MoxingIntegration 默认凭证一致。
    # notebook 常注入无效临时 OBS_ACCESS_KEY，不能直接用环境变量。
    ak = os.environ.get("OBS_ACCESS_KEY_OVERRIDE") or "HPUAEX8MXPRBJAVSAVSP"
    sk = os.environ.get("OBS_SECRET_KEY_OVERRIDE") or "p7Sz1Ua2tTx8GVao8ZLNPawXIAEW2IKOrk2nvU9u"
    mox.file.set_auth(ak=ak, sk=sk)
    return mox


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


def _job_matches_algos(job: str, algos: list[str] | None) -> bool:
    if not algos:
        return True
    for algo in algos:
        for pat in _algo_patterns(algo):
            if pat in job:
                return True
    return False


def list_model_jobs(mox, obs_base: str) -> list[str]:
    """列出 OBS 上 SavedModels/{job}/model/ 存在的作业名。"""
    obs_base = obs_base.rstrip("/") + "/"
    saved_root = f"{obs_base}SavedModels/"
    if not mox.file.exists(saved_root):
        return []
    names = mox.file.list_directory(saved_root)
    jobs = []
    for name in names:
        name = name.rstrip("/")
        if not JOB_RE.match(name):
            continue
        model_obs = f"{saved_root}{name}/model/"
        if mox.file.exists(model_obs):
            jobs.append(name)
    return sorted(jobs)


def download_model(mox, obs_base: str, job: str, cache_dir: Path, force: bool = False) -> Path | None:
    obs_base = obs_base.rstrip("/") + "/"
    model_obs = f"{obs_base}SavedModels/{job}/model/"
    local = cache_dir / job / "model"
    if local.is_dir() and (local / "config.json").is_file() and not force:
        print(f"[skip] {job} model already at {local}")
        return local
    if local.is_dir() and force:
        shutil.rmtree(local)
    local.parent.mkdir(parents=True, exist_ok=True)
    print(f"[download] {model_obs} -> {local}")
    try:
        mox.file.copy_parallel(model_obs, str(local), threads=16)
    except Exception:
        mox.file.copy(model_obs, str(local))
    if not (local / "config.json").is_file():
        print(f"[warn] {job}: no config.json after download")
        return None
    return local


def run_local_evals(
    project_dir: Path,
    model_dir: Path,
    job: str,
    benches: tuple[str, ...],
    eval_npus: str,
    evalscope_limit: str,
) -> int:
    result_root = project_dir / "Eval" / "results" / "local_from_obs" / job
    result_root.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(
        {
            "PROJECT_DIR": str(project_dir),
            "EVAL_MODEL": str(model_dir),
            "RESULT_ROOT": str(result_root),
            "BENCHES": " ".join(benches),
            "RUN_LOCAL_EVAL": "1",
            "EVAL_NPUS": eval_npus,
            "EVALSCOPE_LIMIT": evalscope_limit,
        }
    )
    cmd = ["bash", str(project_dir / "Eval" / "eval_parallel.sh")]
    print(f"[eval] job={job} model={model_dir} benches={' '.join(benches)}")
    proc = subprocess.run(cmd, cwd=str(project_dir), env=env)
    return proc.returncode


def main() -> None:
    p = argparse.ArgumentParser(description="Download OBS models and run local-only AFBM evals.")
    p.add_argument("--obs-base", default=os.environ.get("OBS_OUTPUT_BASE", DEFAULT_OBS_BASE))
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    p.add_argument(
        "--algos",
        nargs="+",
        help="算法短名过滤, 如: asamwr sft (匹配 AFBM-*-a-asamwr-*-cxw)",
    )
    p.add_argument("--jobs", nargs="*", help="只处理这些 RUN_TAG / job 名 (优先于 --algos)")
    p.add_argument(
        "--benches",
        nargs="+",
        default=list(DEFAULT_LOCAL_BENCHES),
        help=f"本地评测 bench, 默认: {' '.join(DEFAULT_LOCAL_BENCHES)}",
    )
    p.add_argument("--eval-npus", default=os.environ.get("EVAL_NPUS", "0"))
    p.add_argument("--evalscope-limit", default=os.environ.get("EVALSCOPE_LIMIT", ""))
    p.add_argument("--download-only", action="store_true")
    p.add_argument("--eval-only", action="store_true", help="跳过下载, 仅用 cache 里已有模型")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    project_dir = Path(__file__).resolve().parents[1]
    mox = _setup_moxing()

    if args.jobs:
        jobs = list(args.jobs)
    else:
        jobs = [j for j in list_model_jobs(mox, args.obs_base) if _job_matches_algos(j, args.algos)]

    if not jobs:
        print("No matching jobs with SavedModels/.../model/ on OBS.")
        if args.algos:
            print(f"  algos={args.algos}")
        sys.exit(1)

    print(f"Matched {len(jobs)} job(s): {', '.join(jobs)}")
    args.cache.mkdir(parents=True, exist_ok=True)

    failed = 0
    for job in jobs:
        model_dir = args.cache / job / "model"
        if not args.eval_only:
            got = download_model(mox, args.obs_base, job, args.cache, force=args.force)
            if got is None:
                failed += 1
                continue
            model_dir = got
        elif not (model_dir / "config.json").is_file():
            print(f"[skip] {job}: no cached model at {model_dir}")
            failed += 1
            continue

        if args.download_only:
            continue

        rc = run_local_evals(
            project_dir,
            model_dir,
            job,
            tuple(args.benches),
            args.eval_npus,
            args.evalscope_limit,
        )
        if rc != 0:
            failed += 1

    if failed:
        print(f"Done with {failed} failure(s).")
        sys.exit(1)
    print("All done.")


if __name__ == "__main__":
    main()
