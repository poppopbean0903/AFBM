#!/usr/bin/env python3
"""Upsert benchmark scores into OBS/local eval_results.csv."""

from __future__ import annotations

import argparse
import csv
import re
import sys
import time
from pathlib import Path

_SUBMIT = Path(__file__).resolve().parents[1] / "submit_training"
sys.path.insert(0, str(_SUBMIT))
from obs_paths import OBS_EVAL_RESULTS_CSV  # noqa: E402

COLUMNS = [
    "model",
    "method",
    "data",
    "hparams",
    "mmlu",
    "mmlu_pro",
    "glue",
    "bbh",
    "gpqa",
    "livebench",
    "gsm8k",
    "math500",
    "humaneval",
    "humaneval_plus",
    "mbpp",
    "mbpp_plus",
    "livecodebench",
    "swe_bench_verified",
    "notes",
    "source_tag",
]

BENCH_TO_COL = {
    "mmlu": "mmlu",
    "mmlu_pro": "mmlu_pro",
    "glue": "glue",
    "bbh": "bbh",
    "gpqa": "gpqa",
    "livebench": "livebench",
    "gsm8k": "gsm8k",
    "math500": "math500",
    "humaneval": "humaneval_plus",
    "mbpp": "mbpp_plus",
    "live_code_bench": "livecodebench",
    "swe_bench_verified": "swe_bench_verified",
}

TRAIN_RE = re.compile(
    r"^Train_Model-(?P<model>.+)_Alg-(?P<algo>.+)-Data_(?P<data>[^_]+)_(?P<hparams>.+)$"
)
PRE_RE = re.compile(r"^Pretrained_Model-(?P<model>.+)$")


def parse_source_tag(tag: str) -> dict[str, str]:
    m = TRAIN_RE.match(tag)
    if m:
        return {
            "model": m.group("model"),
            "method": m.group("algo"),
            "data": m.group("data"),
            "hparams": m.group("hparams"),
            "source_tag": tag,
        }
    m = PRE_RE.match(tag)
    if m:
        return {
            "model": m.group("model"),
            "method": "pretrained",
            "data": "",
            "hparams": "",
            "source_tag": tag,
        }
    return {
        "model": "",
        "method": "",
        "data": "",
        "hparams": "",
        "source_tag": tag,
    }


def empty_row(tag: str) -> dict[str, str]:
    row = {c: "" for c in COLUMNS}
    row.update(parse_source_tag(tag))
    return row


def read_csv(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return [{c: r.get(c, "") for c in COLUMNS} for r in csv.DictReader(f)]


def write_csv(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in COLUMNS})


def upsert(rows: list[dict[str, str]], tag: str, scores: dict[str, str]) -> list[dict[str, str]]:
    by_tag = {r.get("source_tag", ""): r for r in rows}
    row = by_tag.get(tag) or empty_row(tag)
    row.update(parse_source_tag(tag))
    for k, v in scores.items():
        if v is None or v == "":
            continue
        row[k] = v
    by_tag[tag] = row
    # stable-ish order: pretrained first then train tags
    return sorted(by_tag.values(), key=lambda r: (r.get("model", ""), r.get("method", ""), r.get("source_tag", "")))


def collect_scores_from_result_root(result_root: Path) -> dict[str, str]:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "Eval"))
    from collect_table1_results import collect_run  # noqa: WPS433

    run = collect_run(result_root, method="", model="")
    out: dict[str, str] = {}
    # map display names used by collector
    name_map = {
        "MMLU": "mmlu",
        "MMLU-pro": "mmlu_pro",
        "GLUE": "glue",
        "BBH": "bbh",
        "GPQA": "gpqa",
        "Livebench": "livebench",
        "GSM8K": "gsm8k",
        "MATH500": "math500",
        "HumanEval": "humaneval_plus",
        "MBPP": "mbpp_plus",
    }
    scores = getattr(run, "scores", None) or {}
    for disp, col in name_map.items():
        sc = scores.get(disp)
        if sc is None:
            continue
        val = sc.pct() if hasattr(sc, "pct") else None
        if val is None and hasattr(sc, "value") and sc.value is not None:
            val = sc.value * 100 if sc.value <= 1 else sc.value
        if val is not None:
            out[col] = f"{val:.2f}"
    return out


def mox_download(obs_path: str, local: Path) -> bool:
    try:
        import moxing as mox
    except ImportError:
        return False
    if not mox.file.exists(obs_path):
        return False
    local.parent.mkdir(parents=True, exist_ok=True)
    mox.file.copy(obs_path, str(local))
    return True


def mox_upload(local: Path, obs_path: str) -> None:
    import moxing as mox

    mox.file.copy(str(local), obs_path)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source-tag", required=True)
    p.add_argument("--result-root", type=Path, default=None)
    p.add_argument("--scores", nargs="*", default=[], help="col=value pairs")
    p.add_argument("--local-csv", type=Path, default=Path(__file__).resolve().parent / "tables" / "eval_results.csv")
    p.add_argument("--obs-csv", default=OBS_EVAL_RESULTS_CSV)
    p.add_argument("--retries", type=int, default=5)
    p.add_argument("--seed-only", action="store_true", help="write local seed CSV only")
    args = p.parse_args()

    scores: dict[str, str] = {}
    for item in args.scores:
        if "=" in item:
            k, v = item.split("=", 1)
            scores[k] = v
    if args.result_root:
        scores.update(collect_scores_from_result_root(args.result_root))

    if args.seed_only:
        rows = upsert(read_csv(args.local_csv), args.source_tag, scores)
        write_csv(args.local_csv, rows)
        print(f"seeded {args.local_csv}")
        return

    tmp = Path("/tmp/afbm_eval_results.csv")
    for attempt in range(args.retries):
        rows: list[dict[str, str]] = []
        if mox_download(args.obs_csv, tmp):
            rows = read_csv(tmp)
        elif args.local_csv.is_file():
            rows = read_csv(args.local_csv)
        rows = upsert(rows, args.source_tag, scores)
        write_csv(tmp, rows)
        write_csv(args.local_csv, rows)
        try:
            mox_upload(tmp, args.obs_csv)
            print(f"updated {args.obs_csv} (attempt {attempt + 1})")
            return
        except Exception as e:
            print(f"[warn] upload failed ({e}), retry...")
            time.sleep(1 + attempt)
    print("!!! failed to update OBS csv", file=sys.stderr)
    sys.exit(1)


if __name__ == "__main__":
    main()
