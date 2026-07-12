#!/usr/bin/env python3
"""Upsert MoE end-of-train metrics into OBS/local moe_metrics.csv."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from pathlib import Path

_SUBMIT = Path(__file__).resolve().parents[1] / "submit_training"
sys.path.insert(0, str(_SUBMIT))
from obs_paths import OBS_OUTPUT_BASE, OBS_MOE_METRICS_CSV  # noqa: E402

COLUMNS = [
    "model",
    "method",
    "data",
    "hparams",
    "source_tag",
    "maxvio_global",
    "routing_variance",
    "hard_gini",
    "hard_cv",
    "utilization",
    "dead_experts",
    "routing_entropy",
    "silhouette",
    "expert_overlap",
    "n_samples",
    "notes",
]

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


def fmt(v) -> str:
    if v is None or v == "":
        return ""
    try:
        fv = float(v)
        if fv != fv:  # nan
            return ""
        return f"{fv:.6g}"
    except Exception:
        return str(v)


def scores_from_aggregate(agg: dict) -> dict[str, str]:
    keys = [
        "maxvio_global",
        "routing_variance",
        "hard_gini",
        "hard_cv",
        "utilization",
        "dead_experts",
        "routing_entropy",
        "silhouette",
        "expert_overlap",
        "n_samples",
    ]
    return {k: fmt(agg.get(k)) for k in keys if k in agg}


def upsert(rows: list[dict[str, str]], tag: str, scores: dict[str, str]) -> list[dict[str, str]]:
    by_tag = {r.get("source_tag", ""): r for r in rows}
    row = by_tag.get(tag) or empty_row(tag)
    row.update(parse_source_tag(tag))
    for k, v in scores.items():
        if v is None or v == "":
            continue
        row[k] = v
    by_tag[tag] = row
    return sorted(by_tag.values(), key=lambda r: (r.get("model", ""), r.get("method", ""), r.get("source_tag", "")))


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
    p.add_argument("--metrics-json", type=Path, default=None)
    p.add_argument("--scores", nargs="*", default=[], help="col=value pairs")
    p.add_argument(
        "--local-csv",
        type=Path,
        default=Path(__file__).resolve().parent / "tables" / "moe_metrics.csv",
    )
    p.add_argument("--obs-csv", default=OBS_MOE_METRICS_CSV)
    p.add_argument("--no-obs", action="store_true")
    p.add_argument("--notes", default="")
    args = p.parse_args()

    scores: dict[str, str] = {}
    if args.metrics_json and args.metrics_json.is_file():
        payload = json.loads(args.metrics_json.read_text(encoding="utf-8"))
        agg = payload.get("aggregate", payload)
        scores.update(scores_from_aggregate(agg))
    for pair in args.scores:
        if "=" not in pair:
            continue
        k, v = pair.split("=", 1)
        scores[k] = v
    if args.notes:
        scores["notes"] = args.notes

    local = args.local_csv
    if not args.no_obs:
        mox_download(args.obs_csv, local)

    rows = read_csv(local)
    rows = upsert(rows, args.source_tag, scores)
    write_csv(local, rows)
    print(f"[moe_metrics_csv] wrote {local} rows={len(rows)} tag={args.source_tag}")

    if not args.no_obs:
        try:
            mox_upload(local, args.obs_csv)
            print(f"[moe_metrics_csv] uploaded {args.obs_csv}")
        except Exception as e:
            print(f"[moe_metrics_csv] OBS upload failed: {e}")


if __name__ == "__main__":
    main()
