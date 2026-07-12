#!/usr/bin/env python3
"""Append ModelArts job submissions to AFBM/Docs/ma_jobs_registry.csv."""

from __future__ import annotations

import argparse
import csv
import re
import sys
from datetime import datetime, timezone, timedelta
from pathlib import Path

TZ = timezone(timedelta(hours=8))
DEFAULT_CSV = Path(__file__).resolve().parent.parent / "Docs" / "ma_jobs_registry.csv"

try:
    from obs_paths import OBS_MODEL_BASE, OBS_OUTPUT_BASE, OBS_RESUME_BASE
except ImportError:  # pragma: no cover
    OBS_OUTPUT_BASE = "obs://yw-2030-extern/Partner_Huang/outputs/cxw/AFBM"
    OBS_MODEL_BASE = "obs://yw-2030-extern/Partner_Huang/CXW_WORK/model_ckpt"
    OBS_RESUME_BASE = f"{OBS_OUTPUT_BASE}/eval_resume"

OBS_BASE = OBS_OUTPUT_BASE.rstrip("/")

FIELDS = [
    "submitted_at",
    "job_type",
    "status",
    "ma_job_id",
    "ma_job_name",
    "run_tag",
    "run_id",
    "arch",
    "algorithm",
    "train_datasets",
    "eval_benches",
    "aspect",
    "obs_model_path",
    "obs_output_path",
    "submit_script",
    "submit_log",
    "notes",
]

JOB_ID_RE = re.compile(
    r"(?:训练作业提交成功! ID:|trainingJobBeta/)([0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12})",
    re.I,
)
RUN_TAG_RE = re.compile(r"AFBM-[a-z0-9_.-]+-cxw")
BENCHES_RE = re.compile(r"BENCHES=['\"]([^'\"]+)['\"]|benches=([^\s]+)")


def now_iso() -> str:
    return datetime.now(TZ).strftime("%Y-%m-%dT%H:%M:%S%z").replace("+0800", "+08:00")


def read_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def append_row(path: Path, row: dict) -> None:
    rows = read_rows(path)
    full = {k: row.get(k, "") or "" for k in FIELDS}
    if not full["submitted_at"]:
        full["submitted_at"] = now_iso()
    rows.append(full)
    write_rows(path, rows)
    print(f"[record_ma_job] appended -> {path}")


def parse_job_id(text: str) -> str:
    m = JOB_ID_RE.search(text)
    return m.group(1) if m else ""


def infer_algo_from_tag(run_tag: str) -> str:
    m = re.search(r"-a-([^-]+)-e-", run_tag)
    if not m:
        return ""
    slug = m.group(1)
    mapping = {
        "sft": "SFT",
        "deepseekv2_auxloss": "DeepSeekV2_AuxLoss",
        "deepseekv2_lossfree": "DeepSeekV2_LossFree",
        "deepseekv2_stmoe": "DeepSeekV2_STMoE",
        "deepseekv2_gshard": "DeepSeekV2_GShard",
        "deepseekv2_afbm": "DeepSeekV2_AFBM",
        "deepseekv2_awr": "DeepSeekV2_AWR",
        "deepseekv2_asamr": "DeepSeekV2_ASAMR",
        "deepseekv2_asamwr": "DeepSeekV2_ASAMWR",
        "asamwr": "DeepSeekV2_ASAMWR",
    }
    return mapping.get(slug, slug.replace("_", " ").title())


def infer_datasets_from_tag(run_tag: str) -> str:
    m = re.search(r"-d-([^-]+)-a-", run_tag)
    return m.group(1).replace("_", ",") if m else ""


def infer_aspect_from_tag(run_tag: str) -> str:
    if "-e-math-" in run_tag:
        return "math"
    if "-e-md-" in run_tag:
        return "multi-domain"
    if "-e-code-" in run_tag:
        return "code"
    if "-e-all11-" in run_tag:
        return "all"
    return ""


def backfill_from_logs(csv_path: Path, log_dirs: list[Path]) -> int:
    existing = {(r.get("ma_job_id"), r.get("run_tag"), r.get("submit_log")) for r in read_rows(csv_path)}
    added = 0

    train_logs = {
        "auxloss.log": ("DeepSeekV2_AuxLoss", "AFBM-v2l-d-numina-a-deepseekv2_auxloss-e-math-cxw"),
        "lossfree.log": ("DeepSeekV2_LossFree", "AFBM-v2l-d-numina-a-deepseekv2_lossfree-e-math-cxw"),
        "stmoe.log": ("DeepSeekV2_STMoE", "AFBM-v2l-d-numina-a-deepseekv2_stmoe-e-math-cxw"),
        "gshard.log": ("DeepSeekV2_GShard", "AFBM-v2l-d-numina-a-deepseekv2_gshard-e-math-cxw"),
        "afbm.log": ("DeepSeekV2_AFBM", "AFBM-v2l-d-numina-a-deepseekv2_afbm-e-math-cxw"),
        "awr.log": ("DeepSeekV2_AWR", "AFBM-v2l-d-numina-a-deepseekv2_awr-e-math-cxw"),
        "asamr.log": ("DeepSeekV2_ASAMR", "AFBM-v2l-d-numina-a-deepseekv2_asamr-e-math-cxw"),
        "asamwr.log": ("DeepSeekV2_ASAMWR", "AFBM-v2l-d-numina-a-asamwr-e-math-cxw"),
        "sft.log": ("SFT", "AFBM-v2l-d-numina-a-sft-e-math-cxw"),
    }

    pr_logs = log_dirs[0] if log_dirs else Path(__file__).resolve().parent.parent / "Process_Results" / "logs"
    for fname, (algo, run_tag) in train_logs.items():
        p = pr_logs / fname
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        key = ("", run_tag, str(p))
        if key in existing:
            continue
        ts_m = re.search(r'time="(\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2})', text)
        submitted = f"{ts_m.group(1)}+08:00" if ts_m else "2026-06-16T12:33:00+08:00"
        append_row(csv_path, {
            "submitted_at": submitted,
            "job_type": "train",
            "status": "done",
            "run_tag": run_tag,
            "arch": "ds_v2_lite",
            "algorithm": algo,
            "train_datasets": "numina",
            "eval_benches": "gsm8k math500",
            "aspect": "math",
            "obs_model_path": f"{OBS_BASE}/SavedModels/{run_tag}/model/",
            "obs_output_path": f"{OBS_BASE}/eval_results/{run_tag}/",
            "submit_script": "submit_training/run_training_train_dist.sh",
            "submit_log": str(p),
            "notes": "inline eval during training; mmlu/bbh/glue not run",
        })
        existing.add(key)
        added += 1

    eval_logs = [
        Path(__file__).resolve().parent.parent / "logs" / "three_model_resubmit_20260703.log",
        Path(__file__).resolve().parent.parent / "logs" / "eval_resubmit_20260703.log",
        Path(__file__).resolve().parent.parent / "logs" / "eval_resubmit_v2lite_20260703_212800.log",
        Path(__file__).resolve().parent.parent / "logs" / "eval_submit_20260703b.log",
        Path(__file__).resolve().parent.parent / "logs" / "eval_submit_three_model_livebench_20260704_000954.log",
        Path(__file__).resolve().parent.parent / "logs" / "eval_submit_.log",
    ]
    model_map = {
        "DeepSeek-MoE-16B": ("ds", "DeepSeek-MoE-16B"),
        "DeepSeek-V2-Lite": ("ds_v2_lite", "DeepSeek-V2-Lite"),
        "Moonlight-16B-A3B": ("kimi", "Moonlight-16B-A3B"),
    }
    for p in eval_logs:
        if not p.exists():
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        run_id_m = re.search(r"run_id=([^\s]+)", text)
        run_id = run_id_m.group(1) if run_id_m else p.stem
        benches_m = BENCHES_RE.search(text)
        benches = (benches_m.group(1) or benches_m.group(2) or "").replace(",", " ")
        for model_name, (arch, _) in model_map.items():
            if model_name not in text:
                continue
            block_start = text.find(f"=== {model_name} ===")
            if block_start < 0:
                continue
            block = text[block_start:block_start + 4000]
            job_id = parse_job_id(block)
            key = (job_id, "", str(p))
            if key in existing and job_id:
                continue
            if not job_id and any(r.get("submit_log") == str(p) and model_name in r.get("notes", "") for r in read_rows(csv_path)):
                continue
            append_row(csv_path, {
                "job_type": "eval",
                "status": "submitted" if job_id else "unknown",
                "ma_job_id": job_id,
                "ma_job_name": f"eval-{model_name.lower().replace(' ', '-')[:40]}",
                "run_id": run_id,
                "arch": arch,
                "algorithm": "base",
                "eval_benches": benches,
                "aspect": "multi-domain" if "mmlu" in benches else "",
                "obs_model_path": f"{OBS_MODEL_BASE.rstrip('/')}/{model_name}",
                "obs_output_path": f"{OBS_RESUME_BASE.rstrip('/')}/{model_name}/",
                "submit_script": "Scripts/eval_submit_three_models.sh",
                "submit_log": str(p),
                "notes": f"base model {model_name}",
            })
            existing.add(key)
            added += 1

    return added


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(DEFAULT_CSV))
    ap.add_argument("--append", action="store_true")
    ap.add_argument("--backfill-logs", action="store_true")
    ap.add_argument("--parse-submit-output", help="file path with modelarts_assign_tasks output")
    for f in FIELDS:
        ap.add_argument(f"--{f.replace('_', '-')}", default="")
    args = ap.parse_args()
    csv_path = Path(args.csv)

    if args.backfill_logs:
        n = backfill_from_logs(csv_path, [])
        print(f"[record_ma_job] backfill added {n} rows")
        return

    if args.append:
        row = {}
        for f in FIELDS:
            val = getattr(args, f, "")
            row[f] = val if val else ""
        if args.parse_submit_output:
            src = Path(args.parse_submit_output)
            text = src.read_text(encoding="utf-8") if src.is_file() else args.parse_submit_output
            if not row["ma_job_id"]:
                row["ma_job_id"] = parse_job_id(text)
        append_row(csv_path, row)
        return

    ap.print_help()
    sys.exit(1)


if __name__ == "__main__":
    main()
