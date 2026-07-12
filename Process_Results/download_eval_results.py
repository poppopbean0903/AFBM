#!/usr/bin/env python3
"""Download eval_results from OBS job folders into local cache."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_SUBMIT = Path(__file__).resolve().parents[1] / "submit_training"
sys.path.insert(0, str(_SUBMIT))
from obs_paths import OBS_OUTPUT_BASE  # noqa: E402

DEFAULT_OBS_BASE = f"{OBS_OUTPUT_BASE}/"
DEFAULT_CACHE = Path(__file__).resolve().parent / "cache"


def _setup_moxing():
    import moxing as mox

    ak = __import__("os").environ.get("OBS_ACCESS_KEY")
    sk = __import__("os").environ.get("OBS_SECRET_KEY")
    if ak and sk:
        mox.file.set_auth(ak=ak, sk=sk)
        return mox
    utils_dir = Path(__file__).resolve().parents[2] / "cxw_based_lyh_moe/internvl_chat_gpt_oss/internvl/train"
    if utils_dir.is_dir():
        sys.path.insert(0, str(utils_dir))
        from utils import MoxingIntegration

        MoxingIntegration()
    return mox


def list_job_dirs(mox, obs_base: str) -> list[str]:
    obs_base = obs_base.rstrip("/") + "/"
    names = mox.file.list_directory(obs_base)
    jobs = []
    for name in names:
        if not name.startswith("AFBM-"):
            continue
        job_root = f"{obs_base}{name}/"
        eval_obs = f"{job_root}eval_results/"
        if mox.file.exists(eval_obs):
            jobs.append(name)
    return sorted(jobs)


def download_job(mox, obs_base: str, job: str, cache_dir: Path, force: bool = False) -> Path | None:
    obs_base = obs_base.rstrip("/") + "/"
    eval_obs = f"{obs_base}{job}/eval_results/"
    local = cache_dir / job / "eval_results"
    if local.is_dir() and any(local.rglob("*")) and not force:
        print(f"[skip] {job} (cache exists)")
        return local
    local.parent.mkdir(parents=True, exist_ok=True)
    if local.is_dir() and force:
        import shutil

        shutil.rmtree(local)
    print(f"[download] {eval_obs} -> {local}")
    try:
        mox.file.copy_parallel(eval_obs, str(local), threads=16)
    except Exception:
        mox.file.copy(eval_obs, str(local))
    return local


def main() -> None:
    p = argparse.ArgumentParser(description="Download AFBM eval_results from OBS.")
    p.add_argument("--obs-base", default=DEFAULT_OBS_BASE)
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--jobs", nargs="*", help="Only download these job folder names")
    p.add_argument("--force", action="store_true")
    args = p.parse_args()

    mox = _setup_moxing()
    jobs = args.jobs or list_job_dirs(mox, args.obs_base)
    if not jobs:
        print("No job folders with eval_results found.")
        return

    args.cache.mkdir(parents=True, exist_ok=True)
    ok = 0
    for job in jobs:
        path = download_job(mox, args.obs_base, job, args.cache, force=args.force)
        if path:
            ok += 1
    print(f"Done: {ok}/{len(jobs)} job(s) -> {args.cache}")


if __name__ == "__main__":
    main()
