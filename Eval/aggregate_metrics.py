#!/usr/bin/env python3
"""Aggregate heterogeneous benchmark outputs into one model-by-benchmark table."""

from __future__ import annotations

import argparse
import csv
import json
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


PRIMARY_METRICS = {
    "gsm8k": ("exact_match,flexible-extract", "exact_match,strict-match"),
    "mmlu": ("acc,none", "acc_norm,none"),
    "mmlu_pro": ("exact_match,custom-extract", "exact_match,strict-match"),
    "bbh": ("exact_match,get-answer", "exact_match,strict-match", "exact_match,none"),
    "glue": ("acc,none", "mcc,none", "f1,none"),
    "sst2": ("acc,none",),
    "gpqa": ("acc,none", "acc_norm,none", "acc"),
    "gpqa_gen": ("acc",),
    "math500": ("acc",),
    "live_code_bench": ("acc", "pass@1"),
    "livebench_instruction_following": ("score", "accuracy"),
    "humaneval": ("pass@1",),
    "mbpp": ("pass@1",),
    "numina": ("accuracy",),
    "vllm_direct_smoke": ("http_ok",),
}

BENCH_ALIASES = {
    "mmlu-pro": "mmlu_pro",
    "mmlupro": "mmlu_pro",
    "math_500": "math500",
    "math-500": "math500",
    "gpqa_diamond": "gpqa",
    "humaneval+": "humaneval",
    "mbpp+": "mbpp",
    "livecodebench": "live_code_bench",
    "live-code-bench": "live_code_bench",
    "livebench_if": "livebench_instruction_following",
    "livebench-instruction-following": "livebench_instruction_following",
}

FAIL_PATTERNS = (
    "Traceback",
    "RuntimeError",
    "AssertionError",
    "ConnectTimeout",
    "MaxRetryError",
    "Missing problems in samples",
    "NPU out of memory",
    "ModuleNotFoundError",
    "docker: command not found",
    "FAILED",
)


@dataclass
class MetricRecord:
    model: str
    benchmark: str
    status: str
    primary_metric: str | None = None
    primary_score: float | None = None
    primary_score_pct: float | None = None
    n_samples: int | None = None
    runtime_sec: int | None = None
    backend: str | None = None
    raw_result_path: str | None = None
    error_summary: str | None = None


def canonical_bench(name: str) -> str:
    key = name.strip().lower().replace(" ", "_")
    return BENCH_ALIASES.get(key, key)


def load_json(path: Path) -> Any:
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def latest(paths: list[Path]) -> Path | None:
    files = [p for p in paths if p.is_file()]
    return max(files, key=lambda p: p.stat().st_mtime) if files else None


def pct(score: float | None) -> float | None:
    if score is None:
        return None
    return score * 100.0 if abs(score) <= 1.0 else score


def metric_stderr_key(metric: str) -> tuple[str, ...]:
    if "," in metric:
        base, suffix = metric.split(",", 1)
        return (f"{base}_stderr,{suffix}", f"{base},stderr,{suffix}")
    return (f"{metric}_stderr",)


def pick_metric(res: dict[str, Any], bench: str) -> tuple[str | None, float | None]:
    for key in PRIMARY_METRICS.get(bench, ()):
        if key in res and isinstance(res[key], (int, float)):
            return key, float(res[key])
    for key, val in res.items():
        if "stderr" in key or not isinstance(val, (int, float)):
            continue
        if any(token in key for token in ("acc", "exact_match", "pass@1", "score", "mcc", "f1")):
            return key, float(val)
    return None, None


def infer_sample_len(res: dict[str, Any]) -> int | None:
    val = res.get("sample_len")
    return int(val) if isinstance(val, (int, float)) else None


def parse_lm_eval(bench_dir: Path, bench: str, model: str) -> MetricRecord | None:
    path = latest(list(bench_dir.rglob("results_*.json")))
    if not path:
        return None
    data = load_json(path)
    results = data.get("results") or {}
    task_items = [(k, v) for k, v in results.items() if isinstance(v, dict)]
    candidates = []
    for task, res in task_items:
        ck = canonical_bench(task)
        if ck == bench or task == bench:
            candidates.insert(0, (task, res))
        elif bench in ck or ck in bench:
            candidates.append((task, res))
    if not candidates and task_items:
        candidates = task_items

    best_task, best_res = candidates[0]
    metric, score = pick_metric(best_res, bench)
    sample_len = infer_sample_len(best_res)
    # For GLUE-like representative runs, keep the concrete task metric.
    if score is None and bench == "glue":
        vals = []
        for _, res in task_items:
            _, v = pick_metric(res, bench)
            if v is not None:
                vals.append(v)
        if vals:
            metric, score = "mean_task_score", sum(vals) / len(vals)
            sample_len = sum(infer_sample_len(res) or 0 for _, res in task_items) or None

    return MetricRecord(
        model=model,
        benchmark=bench,
        status="pass" if score is not None else "no_metric",
        primary_metric=metric,
        primary_score=score,
        primary_score_pct=pct(score),
        n_samples=sample_len,
        backend="lm_eval",
        raw_result_path=str(path),
        error_summary=None if score is not None else f"no supported metric in {path}",
    )


def parse_evalscope_report(bench_dir: Path, bench: str, model: str) -> MetricRecord | None:
    reports = sorted(bench_dir.rglob("reports/**/*.json"), key=lambda p: p.stat().st_mtime, reverse=True)
    for path in reports:
        try:
            data = load_json(path)
        except Exception:
            continue
        score = data.get("score")
        metric = data.get("metric") or data.get("metric_name")
        if score is None and isinstance(data.get("metrics"), list) and data["metrics"]:
            first = data["metrics"][0]
            score = first.get("score")
            metric = first.get("name") or first.get("metric") or metric
        if isinstance(score, (int, float)):
            return MetricRecord(
                model=model,
                benchmark=bench,
                status="pass",
                primary_metric=str(metric or PRIMARY_METRICS.get(bench, ("score",))[0]),
                primary_score=float(score),
                primary_score_pct=pct(float(score)),
                n_samples=_safe_int(data.get("num_samples") or data.get("n_samples")),
                backend="evalscope",
                raw_result_path=str(path),
            )
    return None


def parse_math500_dp(bench_dir: Path, bench: str, model: str) -> MetricRecord | None:
    path = bench_dir / "math500_dp_merged.json"
    if not path.is_file():
        return None
    data = load_json(path)
    overall = data.get("overall") or {}
    score = overall.get("acc")
    if not isinstance(score, (int, float)):
        return None
    return MetricRecord(
        model=model,
        benchmark=bench,
        status="pass",
        primary_metric="acc",
        primary_score=float(score),
        primary_score_pct=pct(float(score)),
        n_samples=_safe_int(overall.get("n")),
        backend="evalscope_dp",
        raw_result_path=str(path),
    )


def parse_gpqa_dp(bench_dir: Path, bench: str, model: str) -> MetricRecord | None:
    path = bench_dir / "gpqa_dp_merged.json"
    if not path.is_file():
        return None
    data = load_json(path)
    overall = data.get("overall") or {}
    score = overall.get("acc")
    if not isinstance(score, (int, float)):
        return None
    return MetricRecord(
        model=model,
        benchmark=bench,
        status="pass",
        primary_metric="acc",
        primary_score=float(score),
        primary_score_pct=pct(float(score)),
        n_samples=_safe_int(overall.get("n")),
        backend="evalscope_dp",
        raw_result_path=str(path),
    )


def parse_evalplus(bench_dir: Path, bench: str, model: str) -> MetricRecord | None:
    eval_path = latest(list(bench_dir.rglob("*_eval_results.json")))
    if eval_path:
        data = load_json(eval_path)
        total = passed = 0
        for runs in (data.get("eval") or {}).values():
            for item in runs:
                total += 1
                if item.get("base_status") == "pass" and item.get("plus_status") == "pass":
                    passed += 1
        if total:
            score = passed / total
            return MetricRecord(
                model=model,
                benchmark=bench,
                status="pass",
                primary_metric="pass@1",
                primary_score=score,
                primary_score_pct=pct(score),
                n_samples=total,
                backend="evalplus",
                raw_result_path=str(eval_path),
            )

    sample_files = [p for p in bench_dir.rglob("*.jsonl") if not p.name.endswith(".raw.jsonl")]
    sample_path = latest(sample_files)
    if sample_path:
        n = count_lines(sample_path)
        return MetricRecord(
            model=model,
            benchmark=bench,
            status="partial",
            primary_metric=None,
            primary_score=None,
            primary_score_pct=None,
            n_samples=n,
            backend="evalplus",
            raw_result_path=str(sample_path),
            error_summary="generated samples exist, but official EvalPlus metric requires full task set",
        )
    return None


def parse_numina(bench_dir: Path, bench: str, model: str) -> MetricRecord | None:
    path = bench_dir / "numina_results.json"
    if not path.is_file():
        return None
    data = load_json(path)
    acc = data.get("accuracy")
    if acc is None:
        return None
    total = data.get("total")
    return MetricRecord(
        model=model,
        benchmark=bench,
        status="pass",
        primary_metric="accuracy",
        primary_score=float(acc),
        primary_score_pct=pct(float(acc)),
        n_samples=_safe_int(total),
        backend="numina",
        raw_result_path=str(path),
    )


def parse_vllm_smoke(bench_dir: Path, bench: str, model: str) -> MetricRecord | None:
    response = bench_dir / "response.json"
    models = bench_dir / "models.json"
    if not response.is_file() and not models.is_file():
        return None
    ok = response.is_file() and models.is_file()
    n_tokens = None
    if response.is_file():
        try:
            usage = (load_json(response).get("usage") or {})
            n_tokens = _safe_int(usage.get("completion_tokens"))
        except Exception:
            pass
    return MetricRecord(
        model=model,
        benchmark=bench,
        status="pass" if ok else "partial",
        primary_metric="http_ok",
        primary_score=1.0 if ok else 0.0,
        primary_score_pct=100.0 if ok else 0.0,
        n_samples=1,
        backend="vllm",
        raw_result_path=str(response if response.is_file() else models),
        error_summary=None if ok else "missing vLLM response.json or models.json",
        runtime_sec=read_timing(bench_dir),
    )


def parse_failure(bench_dir: Path, bench: str, model: str) -> MetricRecord:
    return MetricRecord(
        model=model,
        benchmark=bench,
        status="fail" if has_files(bench_dir) else "empty",
        backend=None,
        runtime_sec=read_timing(bench_dir),
        error_summary=find_error_summary(bench_dir),
    )


def _safe_int(value: Any) -> int | None:
    try:
        if value is None:
            return None
        return int(value)
    except Exception:
        return None


def count_lines(path: Path) -> int:
    with path.open(encoding="utf-8", errors="ignore") as f:
        return sum(1 for _ in f)


def read_timing(bench_dir: Path) -> int | None:
    for path in [bench_dir / "timing.json", bench_dir.parent / "timing.json"]:
        if path.is_file():
            try:
                data = load_json(path)
                return _safe_int(data.get("elapsed_sec"))
            except Exception:
                pass
    return None


def has_files(path: Path) -> bool:
    return path.is_dir() and any(p.is_file() for p in path.rglob("*"))


def find_error_summary(bench_dir: Path) -> str | None:
    search_roots = [bench_dir]
    sibling_logs = bench_dir.parent / "_eval_logs"
    if sibling_logs.is_dir():
        search_roots.append(sibling_logs)

    candidates: list[Path] = []
    for root in search_roots:
        candidates.extend(root.rglob("*.log"))
        candidates.extend(root.rglob("*.err"))

    def log_priority(path: Path) -> tuple[int, float]:
        bench = bench_dir.name.lower()
        name = path.name.lower()
        score = 0 if bench in name else 1
        if "vllm_server" in name:
            score += 2
        return score, -path.stat().st_mtime

    interesting: list[str] = []
    for path in sorted(candidates, key=log_priority):
        try:
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()
        except Exception:
            continue
        for line in lines:
            if any(token in line for token in FAIL_PATTERNS):
                clean = re.sub(r"\s+", " ", line).strip()
                if clean and clean not in interesting:
                    interesting.append(clean[:500])
        if interesting:
            return f"{path}: " + " | ".join(interesting[-3:])
    return None


def infer_model_dirs(run_root: Path) -> list[Path]:
    children = [p for p in run_root.iterdir() if p.is_dir()]
    if any((p / "metrics.json").is_file() for p in children):
        return [run_root]
    if children:
        return children
    return [run_root]


def is_benchmark_dir(path: Path) -> bool:
    if not path.is_dir() or path.name.startswith("_"):
        return False
    if path.name in {"raw", "reports", "configs", "logs"}:
        return False
    return has_files(path)


def parse_benchmark(bench_dir: Path, model: str) -> MetricRecord:
    bench = canonical_bench(bench_dir.name)
    parsers = [
        parse_vllm_smoke,
        parse_numina,
        parse_lm_eval,
        parse_math500_dp,
        parse_gpqa_dp,
        parse_evalscope_report,
        parse_evalplus,
    ]
    for parser in parsers:
        rec = parser(bench_dir, bench, model)
        if rec:
            if rec.runtime_sec is None:
                rec.runtime_sec = read_timing(bench_dir)
            if rec.error_summary is None and rec.status != "pass":
                rec.error_summary = find_error_summary(bench_dir)
            return rec
    return parse_failure(bench_dir, bench, model)


def write_model_metrics(model_dir: Path, include_failures: bool = True) -> list[MetricRecord]:
    records: list[MetricRecord] = []
    model = model_dir.name
    for bench_dir in sorted([p for p in model_dir.iterdir() if is_benchmark_dir(p)]):
        rec = parse_benchmark(bench_dir, model)
        if not include_failures and rec.status != "pass":
            continue
        records.append(rec)
        (bench_dir / "metrics.json").write_text(
            json.dumps(asdict(rec), ensure_ascii=False, indent=2), encoding="utf-8"
        )
    (model_dir / "model_metrics.json").write_text(
        json.dumps([asdict(r) for r in records], ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return records


def write_tables(run_root: Path, records: list[MetricRecord]) -> None:
    benches = sorted({r.benchmark for r in records})
    models = sorted({r.model for r in records})

    csv_path = run_root / "final_metrics.csv"
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["model", *benches])
        by_key = {(r.model, r.benchmark): r for r in records}
        for model in models:
            row = [model]
            for bench in benches:
                rec = by_key.get((model, bench))
                if rec is None:
                    row.append("")
                elif rec.primary_score_pct is None:
                    row.append(rec.status)
                else:
                    row.append(f"{rec.primary_score_pct:.4f}")
            writer.writerow(row)

    detailed_path = run_root / "final_metrics_detailed.csv"
    with detailed_path.open("w", encoding="utf-8", newline="") as f:
        fieldnames = (
            list(asdict(records[0]).keys())
            if records
            else list(MetricRecord("", "", "").__dict__.keys())
        )
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            writer.writerow(asdict(rec))

    md = ["# Evaluation Final Metrics", "", f"- Generated at: {time.strftime('%Y-%m-%dT%H:%M:%S')}", f"- Run root: `{run_root}`", ""]
    md.append("| Model | " + " | ".join(benches) + " |")
    md.append("|---|" + "|".join(["---:" for _ in benches]) + "|")
    by_key = {(r.model, r.benchmark): r for r in records}
    for model in models:
        cells = []
        for bench in benches:
            rec = by_key.get((model, bench))
            if rec is None:
                cells.append("")
            elif rec.primary_score_pct is None:
                cells.append(rec.status)
            else:
                cells.append(f"{rec.primary_score_pct:.2f}")
        md.append(f"| {model} | " + " | ".join(cells) + " |")
    md.append("")
    md.append("## Details")
    md.append("")
    md.append("| Model | Benchmark | Status | Metric | Score | N | Runtime(s) | Error |")
    md.append("|---|---|---|---|---:|---:|---:|---|")
    for rec in sorted(records, key=lambda r: (r.model, r.benchmark)):
        score = "" if rec.primary_score_pct is None else f"{rec.primary_score_pct:.4f}"
        err = (rec.error_summary or "").replace("|", "\\|")
        md.append(
            f"| {rec.model} | {rec.benchmark} | {rec.status} | {rec.primary_metric or ''} | "
            f"{score} | {rec.n_samples or ''} | {rec.runtime_sec or ''} | {err} |"
        )
    (run_root / "final_metrics.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def aggregate(run_root: Path, include_failures: bool = True) -> list[MetricRecord]:
    records: list[MetricRecord] = []
    for model_dir in infer_model_dirs(run_root):
        if model_dir == run_root and any(is_benchmark_dir(p) for p in run_root.iterdir()):
            records.extend(write_model_metrics(model_dir, include_failures=include_failures))
        elif any(is_benchmark_dir(p) for p in model_dir.iterdir()):
            records.extend(write_model_metrics(model_dir, include_failures=include_failures))
    if records:
        write_tables(run_root, records)
    return records


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-root", required=True, help="Root containing model/benchmark result directories")
    parser.add_argument(
        "--include-failures",
        action="store_true",
        default=True,
        help="Include failed, partial, and empty benchmark records in final tables. Enabled by default.",
    )
    parser.add_argument(
        "--no-include-failures",
        dest="include_failures",
        action="store_false",
        help="Only include benchmarks with a parsed passing metric.",
    )
    args = parser.parse_args()

    run_root = Path(args.run_root).resolve()
    records = aggregate(run_root, include_failures=args.include_failures)
    print(json.dumps({"run_root": str(run_root), "records": len(records)}, ensure_ascii=False, indent=2))
    if not records:
        print(">>> [aggregate_metrics] no records")
        return
    print(">>> [aggregate_metrics] ===== SCORE SUMMARY =====")
    print(f"{'model':<28} {'bench':<28} {'status':<10} {'metric':<32} {'score%':>8} {'n':>6}")
    for rec in sorted(records, key=lambda r: (r.model, r.benchmark)):
        score = "" if rec.primary_score_pct is None else f"{rec.primary_score_pct:.2f}"
        print(
            f"{rec.model:<28} {rec.benchmark:<28} {rec.status:<10} "
            f"{(rec.primary_metric or ''):<32} {score:>8} {rec.n_samples or '':>6}"
        )
    md_path = run_root / "final_metrics.md"
    csv_path = run_root / "final_metrics.csv"
    if md_path.is_file():
        print(f">>> [aggregate_metrics] wrote {md_path}")
    if csv_path.is_file():
        print(f">>> [aggregate_metrics] wrote {csv_path}")


if __name__ == "__main__":
    main()
