#!/usr/bin/env python3
"""Download OBS eval_results and build Table-1 style CSV/Markdown."""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

_SUBMIT = Path(__file__).resolve().parents[1] / "submit_training"
sys.path.insert(0, str(_SUBMIT))
from obs_paths import OBS_OUTPUT_BASE  # noqa: E402

EVAL_DIR = Path(__file__).resolve().parents[1] / "Eval"
sys.path.insert(0, str(EVAL_DIR))
from collect_table1_results import (  # noqa: E402
    TABLE1_COLUMNS,
    collect_run,
    runs_to_rows,
    write_csv,
)

DEFAULT_CACHE = Path(__file__).resolve().parent / "cache"
DEFAULT_OUT = Path(__file__).resolve().parent / "tables"

ARCH_TAG_TO_MODEL = {
    "v2l": "DeepSeek-V2-Lite",
    "ds16b": "DeepSeek-MoE-16B",
    "kimi": "Moonlight-16B-A3B",
}

ALGO_TAG_TO_METHOD = {
    "sft": "SFT",
    "asamwr": "ASAMWR",
    "deepseekv2_asamwr": "ASAMWR",
    "deepseekv2_afbm": "AFBM",
    "afbm": "AFBM",
    "deepseekv2_auxloss": "With Aux Loss",
    "auxloss": "With Aux Loss",
    "deepseekv2_lossfree": "Loss-Free Balancing",
    "lossfree": "Loss-Free Balancing",
    "deepseekv2_gshard": "GShard",
    "gshard": "GShard",
    "deepseekv2_stmoe": "ST-MOE",
    "stmoe": "ST-MOE",
    "deepseekv2_awr": "AWR",
    "awr": "AWR",
}

METHOD_ORDER = [
    "SFT",
    "With Aux Loss",
    "Loss-Free Balancing",
    "GShard",
    "ST-MOE",
    "AWR",
    "ASAMWR",
    "AFBM",
]

JOB_RE = re.compile(
    r"^AFBM-(?P<arch>[^-]+)-d-(?P<data>[^-]+)-a-(?P<algo>.+?)-(?P<eval>(?:e|b)-.+)-cxw$"
)


def parse_job_name(job: str) -> tuple[str, str, str]:
    m = JOB_RE.match(job)
    if not m:
        return job, "unknown", job
    arch = m.group("arch")
    algo = m.group("algo")
    model = ARCH_TAG_TO_MODEL.get(arch, arch)
    method = ALGO_TAG_TO_METHOD.get(algo, ALGO_TAG_TO_METHOD.get(algo.split("_")[-1], algo))
    return method, model, m.group("eval")


def discover_runs(cache_dir: Path) -> list[tuple[Path, str, str, str]]:
    runs: list[tuple[Path, str, str, str]] = []
    if not cache_dir.is_dir():
        return runs
    for job_dir in sorted(cache_dir.iterdir()):
        if not job_dir.is_dir():
            continue
        eval_root = job_dir / "eval_results"
        if not eval_root.is_dir():
            continue
        method, model, eval_tag = parse_job_name(job_dir.name)
        runs.append((eval_root, method, model, eval_tag))
    return runs


def sort_key(row: dict[str, str]) -> tuple:
    model = row["Model"]
    method = row["Method"]
    mi = METHOD_ORDER.index(method) if method in METHOD_ORDER else 999
    return (model, mi, method)


def write_markdown(rows: list[dict[str, str]], out: Path) -> None:
    cols = TABLE1_COLUMNS
    out.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "# Table 1: Performance on different downstream tasks",
        "",
        "| " + " | ".join(cols) + " |",
        "| " + " | ".join(["---"] * len(cols)) + " |",
    ]
    for row in sorted(rows, key=sort_key):
        lines.append("| " + " | ".join(row.get(c, "") for c in cols) + " |")
    out.write_text("\n".join(lines) + "\n", encoding="utf-8")


def maybe_download(skip: bool, obs_base: str, cache: Path, force: bool) -> None:
    if skip:
        return
    script = Path(__file__).resolve().parent / "download_eval_results.py"
    cmd = [sys.executable, str(script), "--obs-base", obs_base, "--cache", str(cache)]
    if force:
        cmd.append("--force")
    subprocess.check_call(cmd)


def main() -> None:
    p = argparse.ArgumentParser(description="Collect OBS eval results into Table-1 CSV/Markdown.")
    p.add_argument("--cache", type=Path, default=DEFAULT_CACHE)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    p.add_argument("--obs-base", default=f"{OBS_OUTPUT_BASE}/eval_results/")
    p.add_argument("--skip-download", action="store_true")
    p.add_argument("--force-download", action="store_true")
    p.add_argument("--format", choices=["display", "score", "stderr"], default="display")
    args = p.parse_args()

    maybe_download(args.skip_download, args.obs_base, args.cache, args.force_download)

    discovered = discover_runs(args.cache)
    if not discovered:
        print(f"No eval_results under {args.cache}")
        return

    runs = [collect_run(root, method=method, model=model) for root, method, model, _ in discovered]
    rows = runs_to_rows(runs, args.format)
    for row, (_, _, _, eval_tag) in zip(rows, discovered):
        row["_job_eval"] = eval_tag

    rows.sort(key=sort_key)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_dir / "table1_results.csv"
    md_path = args.out_dir / "table1_results.md"
    write_csv(rows, csv_path, args.format)
    write_markdown(rows, md_path)
    print(f"Wrote {len(rows)} row(s) -> {csv_path}")
    print(f"Wrote {len(rows)} row(s) -> {md_path}")


if __name__ == "__main__":
    main()
