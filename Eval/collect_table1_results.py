#!/usr/bin/env python3
"""Extract paper Table-1 style benchmark scores from AFBM eval result dirs."""

from __future__ import annotations

import argparse
import csv
import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

TABLE1_COLUMNS = [
    "Method",
    "Model",
    "Multi-Domain (Avg.)",
    "MMLU",
    "MMLU-pro",
    "BBH",
    "GLUE",
    "Livebench",
    "GPQA",
    "HumanEval",
    "MBPP",
    "GSM8K",
    "MATH500",
    "NuminaTest",
]

MULTIDOMAIN = ["MMLU", "MMLU-pro", "BBH", "GLUE", "Livebench", "GPQA"]
CODE = ["HumanEval", "MBPP"]
MATH = ["GSM8K", "MATH500", "NuminaTest"]

ARCH_TO_MODEL = {
    "ds_v2_lite": "DeepSeek-V2-Lite",
    "ds": "DeepSeek-MoE-16B",
    "kimi": "Moonlight-16B-A3B",
}

BENCH_DIR = {
    "MMLU": "mmlu",
    "MMLU-pro": "mmlu_pro",
    "BBH": "bbh",
    "GLUE": "glue",
    "Livebench": "livebench",
    "GPQA": "gpqa",
    "HumanEval": "humaneval",
    "MBPP": "mbpp",
    "GSM8K": "gsm8k",
    "MATH500": "math500",
    "NuminaTest": "numina",
}

EVALSCOPE_ALIASES = {
    "gpqa": ["gpqa", "gpqa_diamond"],
    "math500": ["math_500", "math500"],
    "numina": ["numina_math", "numina", "numinatest", "competition_math"],
    "livebench": ["livebench", "live_code_bench"],
}


@dataclass
class Score:
    value: float | None = None
    stderr: float | None = None

    def pct(self) -> float | None:
        if self.value is None:
            return None
        return self.value * 100 if self.value <= 1.0 else self.value

    def display(self) -> str:
        p = self.pct()
        if p is None:
            return ""
        if self.stderr is None:
            return f"{p:.2f}"
        s = self.stderr * 100 if self.stderr <= 1.0 else self.stderr
        return f"{p:.2f} ± {s:.2f}"


@dataclass
class RunResult:
    method: str
    model: str
    result_root: Path
    scores: dict[str, Score] = field(default_factory=dict)

    def avg(self, names: list[str]) -> Score:
        vals = [self.scores[n].pct() for n in names if self.scores.get(n) and self.scores[n].pct() is not None]
        if not vals:
            return Score()
        return Score(value=sum(vals) / len(vals) / 100.0)


def _latest(paths: list[Path]) -> Path | None:
    return max(paths, key=lambda p: p.stat().st_mtime) if paths else None


def _load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _has_diagnostics_failure(bench_dir: Path) -> bool:
    return (bench_dir / "diagnostics_failure.json").is_file()


def _stderr_for(task_res: dict[str, Any], key: str) -> float | None:
    if "," in key:
        base, filt = key.split(",", 1)
        candidates = [f"{base}_stderr,{filt}", f"{base},stderr,{filt}"]
    else:
        candidates = [f"{key}_stderr"]
    candidates.append(key.replace(",none", "_stderr,none"))
    for sk in candidates:
        if sk in task_res:
            return task_res[sk]
    return None


def _pick_metric(task_res: dict[str, Any], preferred: list[str]) -> tuple[float | None, float | None]:
    for key in preferred:
        if key in task_res:
            return task_res[key], _stderr_for(task_res, key)
    for key, val in task_res.items():
        if "stderr" in key or not isinstance(val, (int, float)):
            continue
        if ",none" in key or ",strict-match" in key or ",flexible-extract" in key or ",get-answer" in key:
            return val, _stderr_for(task_res, key)
    return None, None


def _glue_score(results: dict[str, Any]) -> Score:
    task_scores: list[float] = []
    stderrs: list[float] = []
    for task, res in results.items():
        if task == "glue" or not isinstance(res, dict):
            continue
        if task == "cola":
            v, s = _pick_metric(res, ["mcc,none"])
        elif task in {"mrpc", "qqp"}:
            acc, _ = _pick_metric(res, ["acc,none"])
            f1, _ = _pick_metric(res, ["f1,none"])
            if acc is not None and f1 is not None:
                v = (acc + f1) / 2
            else:
                v = acc if acc is not None else f1
            s = None
        else:
            v, s = _pick_metric(res, ["acc,none"])
        if v is not None:
            task_scores.append(v)
            if s is not None:
                stderrs.append(s)
    if not task_scores:
        return Score()
    return Score(value=sum(task_scores) / len(task_scores), stderr=(sum(stderrs) / len(stderrs)) if stderrs else None)


def _parse_lm_eval(bench_dir: Path, col: str) -> Score:
    files = list(bench_dir.rglob("results_*.json"))
    path = _latest(files)
    if not path:
        return Score()
    data = _load_json(path)
    results = data.get("results", {})
    if col == "GLUE":
        return _glue_score(results)

    task_key = {
        "MMLU": "mmlu",
        "MMLU-pro": "mmlu_pro",
        "BBH": "bbh",
        "GSM8K": "gsm8k",
    }[col]
    task_res = results.get(task_key)
    if not task_res:
        return Score()

    preferred = {
        "MMLU": ["acc,none", "acc_norm,none"],
        "MMLU-pro": ["exact_match,custom-extract", "exact_match,strict-match"],
        "BBH": ["exact_match,get-answer", "exact_match,strict-match"],
        "GSM8K": ["exact_match,flexible-extract", "exact_match,strict-match"],
    }[col]
    v, s = _pick_metric(task_res, preferred)
    return Score(value=v, stderr=s)


def _evalplus_pass1(bench_dir: Path, plus: bool = True) -> Score:
    files = list(bench_dir.rglob("*_eval_results.json"))
    path = _latest(files)
    if not path:
        return Score()
    data = _load_json(path)
    total = correct = 0
    for runs in data.get("eval", {}).values():
        for run in runs:
            total += 1
            base_ok = run.get("base_status") == "pass"
            plus_ok = run.get("plus_status") == "pass"
            if plus and base_ok and plus_ok:
                correct += 1
            elif not plus and base_ok:
                correct += 1
    if total == 0:
        return Score()
    return Score(value=correct / total)


def _parse_evalscope(bench_dir: Path, col: str) -> Score:
    aliases = EVALSCOPE_ALIASES.get(BENCH_DIR[col], [BENCH_DIR[col]])
    report_files: list[Path] = []
    for ts_dir in sorted([p for p in bench_dir.iterdir() if p.is_dir()], key=lambda p: p.name, reverse=True):
        reports = ts_dir / "reports"
        if reports.is_dir():
            report_files.extend(reports.rglob("*.json"))
    if not report_files:
        report_files = list(bench_dir.rglob("reports/**/*.json"))
    for path in sorted(report_files, key=lambda p: p.stat().st_mtime, reverse=True):
        data = _load_json(path)
        ds = str(data.get("dataset_name", "")).lower()
        pretty = str(data.get("dataset_pretty_name", "")).lower()
        name = str(data.get("name", "")).lower()
        if not any(a in ds or a in pretty or a in name for a in aliases):
            continue
        score = data.get("score")
        if score is None and data.get("metrics"):
            score = data["metrics"][0].get("score")
        if score is not None:
            return Score(value=float(score))
    return Score()


def _parse_math500(bench_dir: Path) -> Score:
    """Read MATH-500 score: prefer math500_dp_merged.json (DP mode), fall back to evalscope report."""
    if _has_diagnostics_failure(bench_dir):
        return Score()
    merged = bench_dir / "math500_dp_merged.json"
    if merged.is_file():
        try:
            data = _load_json(merged)
            acc = (data.get("overall") or {}).get("acc")
            if acc is not None:
                return Score(value=float(acc))
        except Exception:
            pass
    return _parse_evalscope(bench_dir, "MATH500")


def _parse_numina(bench_dir: Path) -> Score:
    preferred = [bench_dir / "numina_results.json"]
    files = preferred + list(bench_dir.rglob("*results*.json"))
    path = _latest([p for p in files if p.is_file()])
    if not path:
        return Score()
    data = _load_json(path)
    acc = data.get("accuracy")
    if acc is None:
        return Score()
    return Score(value=float(acc))


def _parse_livebench(bench_dir: Path) -> Score:
    files = list(bench_dir.rglob("**/model_judgment/ground_truth_judgment.jsonl"))
    if not files:
        files = list(bench_dir.rglob("**/model_judgment/*.jsonl"))
    if not files:
        return Score()

    task_scores: dict[str, list[float]] = {}
    task_categories: dict[str, str] = {}
    for path in files:
        with path.open(encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                row = json.loads(line)
                sc = row.get("score")
                if sc is None or sc == -1:
                    continue
                task = str(row.get("task") or path.parent.parent.name)
                category = str(row.get("category") or path.parent.parent.parent.name)
                task_scores.setdefault(task, []).append(float(sc))
                task_categories.setdefault(task, category)
    if not task_scores:
        return Score()

    category_to_task_means: dict[str, list[float]] = {}
    for task, scores in task_scores.items():
        if not scores:
            continue
        category = task_categories.get(task, "unknown")
        category_to_task_means.setdefault(category, []).append(sum(scores) / len(scores))
    category_means = [sum(vals) / len(vals) for vals in category_to_task_means.values() if vals]
    if not category_means:
        return Score()
    return Score(value=sum(category_means) / len(category_means))


ALGO_TAG_TO_METHOD = {
    "sft": "SFT",
    "asamwr": "ASAMWR",
    "asamr": "ASAMR",
    "awr": "AWR",
    "afbm": "AFBM",
    "auxloss": "AuxLoss",
    "gshard": "GShard",
    "stmoe": "STMoE",
    "lossfree": "LossFree",
}


def _split_result_root_path(result_root: Path) -> tuple[str, str]:
    parts = result_root.parts
    try:
        idx = parts.index("results")
        tail = parts[idx + 1:]
    except ValueError:
        tail = [result_root.name]

    if len(tail) >= 4 and tail[0] in ARCH_TO_MODEL:
        arch, algo_tag, ref, run_name = tail[0], tail[1], tail[2], tail[3]
        method = ALGO_TAG_TO_METHOD.get(algo_tag, algo_tag)
        return f"{method}/{ref}/{run_name}", ARCH_TO_MODEL[arch]

    name = result_root.name
    for prefix in ("dist_", "min_", "debug_"):
        if name.startswith(prefix):
            rest = name[len(prefix):]
            for arch in sorted(ARCH_TO_MODEL, key=len, reverse=True):
                token = f"{arch}_"
                if rest.startswith(token):
                    return rest[len(token):], ARCH_TO_MODEL[arch]
            parts2 = rest.rsplit("_", 1)
            if len(parts2) == 2:
                return parts2[1], ARCH_TO_MODEL.get(parts2[0], parts2[0])
    return name, "unknown"


def _infer_labels(result_root: Path, method: str | None, model: str | None) -> tuple[str, str]:
    if method and model:
        return method, model
    inferred_method, inferred_model = _split_result_root_path(result_root)
    model_name = model or inferred_model
    method_name = method or inferred_method
    return method_name, model_name


def collect_run(result_root: Path, method: str | None = None, model: str | None = None) -> RunResult:
    result_root = result_root.resolve()
    method_name, model_name = _infer_labels(result_root, method, model)
    run = RunResult(method=method_name, model=model_name, result_root=result_root)

    bench_cols = MULTIDOMAIN + CODE + MATH
    for col in bench_cols:
        bench_dir = result_root / BENCH_DIR[col]
        if not bench_dir.is_dir():
            run.scores[col] = Score()
            continue
        if col in {"HumanEval", "MBPP"}:
            run.scores[col] = _evalplus_pass1(bench_dir, plus=True)
        elif col == "Livebench":
            sc = _parse_evalscope(bench_dir, col)
            run.scores[col] = sc if sc.value is not None else _parse_livebench(bench_dir)
        elif col == "NuminaTest":
            run.scores[col] = _parse_numina(bench_dir)
        elif col == "MATH500":
            run.scores[col] = _parse_math500(bench_dir)
        elif col == "GPQA":
            run.scores[col] = _parse_evalscope(bench_dir, col)
        else:
            run.scores[col] = _parse_lm_eval(bench_dir, col)

    run.scores["Multi-Domain (Avg.)"] = run.avg(MULTIDOMAIN)
    return run


def runs_to_rows(runs: list[RunResult], fmt: str) -> list[dict[str, str]]:
    rows = []
    for run in runs:
        row = {"Method": run.method, "Model": run.model, "_result_root": str(run.result_root)}
        for col in TABLE1_COLUMNS[2:]:
            sc = run.scores.get(col, Score())
            if fmt == "display":
                row[col] = sc.display()
            elif fmt == "stderr":
                row[col] = f"{sc.pct():.4f}" if sc.pct() is not None else ""
                row[f"{col}_stderr"] = (
                    f"{sc.stderr * 100:.4f}" if sc.stderr is not None and sc.stderr <= 1 else (f"{sc.stderr:.4f}" if sc.stderr is not None else "")
                )
            else:
                row[col] = f"{sc.pct():.2f}" if sc.pct() is not None else ""
        rows.append(row)
    return rows


def write_csv(rows: list[dict[str, str]], out: Path, fmt: str) -> None:
    if fmt == "stderr":
        fields = ["Method", "Model"]
        for col in TABLE1_COLUMNS[2:]:
            fields.extend([col, f"{col}_stderr"])
        fields.append("_result_root")
    else:
        fields = TABLE1_COLUMNS + ["_result_root"]
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser(description="Collect AFBM benchmark scores into Table-1 style CSV.")
    p.add_argument("result_roots", nargs="+", type=Path, help="Eval result root dirs")
    p.add_argument("-o", "--output", type=Path, default=Path("table1_results.csv"))
    p.add_argument("--method", action="append", default=[], help="Method label per result_root (repeatable)")
    p.add_argument("--model", action="append", default=[], help="Model label per result_root (repeatable)")
    p.add_argument("--format", choices=["score", "display", "stderr"], default="display",
                   help="score=raw %% ; display=paper style with ± ; stderr=score+stderr columns")
    args = p.parse_args()

    runs = []
    for i, root in enumerate(args.result_roots):
        m = args.method[i] if i < len(args.method) else None
        md = args.model[i] if i < len(args.model) else None
        runs.append(collect_run(root, method=m, model=md))

    rows = runs_to_rows(runs, args.format)
    write_csv(rows, args.output, args.format)
    print(f"Wrote {len(rows)} row(s) -> {args.output}")


if __name__ == "__main__":
    main()
