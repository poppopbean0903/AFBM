#!/usr/bin/env python3
"""Write a normalized summary.json into a RESULT_ROOT after evaluation.

Reuses collect_table1_results parsers so the canonical per-bench status/score
always lands under RESULT_ROOT (and thus on OBS), regardless of backend layout.
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from collect_table1_results import BENCH_DIR, MULTIDOMAIN, _has_diagnostics_failure, collect_run  # noqa: E402


def summarize(result_root: Path) -> dict:
    run = collect_run(result_root)
    benches = {}
    for col, sub in BENCH_DIR.items():
        bd = result_root / sub
        sc = run.scores.get(col)
        score = sc.pct() if sc else None
        has_file = bd.is_dir() and any(p.is_file() for p in bd.rglob("*"))
        if bd.is_dir() and _has_diagnostics_failure(bd):
            status = "failed"
            score = None
        elif score is not None:
            status = "ok"
        elif not bd.is_dir() or not has_file:
            status = "empty"
        else:
            status = "no_metric"
        benches[col] = {"dir": sub, "status": status, "score": score}
    md = run.scores.get("Multi-Domain (Avg.)")
    return {
        "result_root": str(result_root),
        "method": run.method,
        "model": run.model,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "multidomain_avg": md.pct() if md else None,
        "ok": [c for c, b in benches.items() if b["status"] == "ok"],
        "missing": [c for c, b in benches.items() if b["status"] != "ok"],
        "benches": benches,
    }


def main() -> None:
    if len(sys.argv) != 2:
        print("usage: summarize_run.py RESULT_ROOT", file=sys.stderr)
        sys.exit(2)
    root = Path(sys.argv[1]).resolve()
    out = summarize(root)
    (root / "summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
