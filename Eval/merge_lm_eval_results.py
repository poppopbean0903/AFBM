#!/usr/bin/env python3
"""Merge isolated lm_eval shard outputs into one results_*.json (+ sample jsonl)."""
from __future__ import annotations

import argparse
import json
import math
import shutil
import time
from pathlib import Path
from typing import Any


def _latest_results(shard_dir: Path) -> Path | None:
    files = sorted(shard_dir.rglob("results_*.json"), key=lambda p: p.stat().st_mtime)
    return files[-1] if files else None


def _metric_keys(res: dict[str, Any]) -> list[str]:
    skip = {"sample_len"}
    return [
        k
        for k, v in res.items()
        if k not in skip and isinstance(v, (int, float)) and "stderr" not in k
    ]


def _weighted_mean(values: list[tuple[float, int]]) -> float | None:
    num = sum(v * n for v, n in values if n > 0)
    den = sum(n for _, n in values if n > 0)
    return num / den if den else None


def _pooled_stderr(values: list[tuple[float, int]]) -> float | None:
    num = sum((s ** 2) * n for s, n in values if n > 0 and not math.isnan(s))
    den = sum(n for _, n in values if n > 0)
    if not den:
        return None
    return math.sqrt(num / den) / math.sqrt(den)


def merge_shard_results(shard_dirs: list[Path]) -> dict[str, Any]:
    result_files = []
    for d in shard_dirs:
        p = _latest_results(d)
        if p is None:
            raise FileNotFoundError(f"no results_*.json under {d}")
        result_files.append(json.loads(p.read_text(encoding="utf-8")))
    base = result_files[0]
    merged_results: dict[str, Any] = {}
    all_tasks: set[str] = set()
    for data in result_files:
        all_tasks.update((data.get("results") or {}).keys())
    for task in sorted(all_tasks):
        parts = []
        for data in result_files:
            res = (data.get("results") or {}).get(task)
            if isinstance(res, dict):
                parts.append(res)
        if not parts:
            continue
        out: dict[str, Any] = {"name": parts[0].get("name", task)}
        if parts[0].get("alias") is not None:
            out["alias"] = parts[0]["alias"]
        sample_lens = [int(p.get("sample_len", 0) or 0) for p in parts]
        out["sample_len"] = sum(sample_lens)
        for mk in _metric_keys(parts[0]):
            sk = mk.replace(",", "_stderr,") if "," in mk else f"{mk}_stderr"
            stderr_key = None
            for p in parts:
                for k in p:
                    if k.endswith("stderr") and k.startswith(mk.split(",")[0]):
                        stderr_key = k
                        break
            vals = []
            stderrs = []
            for p, n in zip(parts, sample_lens):
                if mk in p and n > 0:
                    vals.append((float(p[mk]), n))
                    if stderr_key and stderr_key in p:
                        stderrs.append((float(p[stderr_key]), n))
            wm = _weighted_mean(vals)
            if wm is not None:
                out[mk] = wm
            if stderrs:
                ps = _pooled_stderr(stderrs)
                if ps is not None and stderr_key:
                    out[stderr_key] = ps
        merged_results[task] = out
    merged = dict(base)
    merged["results"] = merged_results
    merged["date"] = time.time()
    n_samples = merged.get("n-samples") or {}
    for task, res in merged_results.items():
        n = int(res.get("sample_len") or 0)
        prev = n_samples.get(task) or {}
        n_samples[task] = {"original": prev.get("original", n), "effective": n}
    merged["n-samples"] = n_samples
    return merged


def _merge_samples(shard_dirs: list[Path], dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    by_name: dict[str, list[Path]] = {}
    for d in shard_dirs:
        for p in d.rglob("samples_*.jsonl"):
            by_name.setdefault(p.name, []).append(p)
    for name, paths in by_name.items():
        out = dest / name
        with out.open("w", encoding="utf-8") as wf:
            for p in sorted(paths):
                wf.write(p.read_text(encoding="utf-8"))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--shard-dirs", nargs="+", required=True)
    ap.add_argument("--output-dir", required=True)
    ap.add_argument("--model-sanitized", default="")
    args = ap.parse_args()
    shard_dirs = [Path(p) for p in args.shard_dirs]
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    merged = merge_shard_results(shard_dirs)
    model_dir = args.model_sanitized or merged.get("model_name_sanitized") or "model"
    model_sub = out_dir / model_dir
    model_sub.mkdir(parents=True, exist_ok=True)
    ts = time.strftime("%Y-%m-%dT%H-%M-%S")
    out_path = model_sub / f"results_{ts}.json"
    out_path.write_text(json.dumps(merged, ensure_ascii=False, indent=2), encoding="utf-8")
    _merge_samples(shard_dirs, model_sub)
    print(json.dumps({"merged_results": str(out_path), "tasks": len(merged.get("results") or {})}))


if __name__ == "__main__":
    main()
