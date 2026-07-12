# coding=utf-8
"""Persist experiment results to jsonl/csv and print summary."""
from __future__ import annotations

import csv
import json
import os
from typing import Any, Dict, List


RESULT_FIELDS = [
    "dataset", "candidate_scope", "routing_mode", "signal", "subspace_def", "score_type",
    "intervene_layer", "top_m", "top_k", "alpha", "num_devices",
    "sample_count", "nll", "ppl", "accuracy", "acc_norm",
    "route_topk_overlap", "expert_load_entropy", "active_expert_count",
    "signal_mean", "signal_var", "runtime_sec",
]


def _scope_for_key(cfg_dict: dict) -> str:
    scope = cfg_dict.get("candidate_scope", "na")
    if cfg_dict.get("routing_mode") == "baseline":
        return "na"
    return scope


def _subspace_keys(cfg_dict: dict) -> tuple[str, str]:
    """subspace_def / score_type only matter for the subspace_align signal."""
    if cfg_dict.get("routing_mode") == "baseline" or cfg_dict.get("signal") != "subspace_align":
        return "na", "na"
    return cfg_dict.get("subspace_def", "na"), cfg_dict.get("score_type", "na")


def config_task_key(cfg_dict: dict, dataset: str) -> str:
    """Stable id for (routing config, eval task); used for resume dedup."""
    sdef, stype = _subspace_keys(cfg_dict)
    sig = cfg_dict.get("signal", "na") if cfg_dict.get("routing_mode") != "baseline" else "na"
    parts = [
        cfg_dict.get("routing_mode"),
        _scope_for_key(cfg_dict),
        sig,
        sdef,
        stype,
        str(cfg_dict.get("intervene_layer")),
        str(cfg_dict.get("top_m")),
        str(cfg_dict.get("top_k")),
        str(cfg_dict.get("alpha")),
        dataset,
    ]
    return "|".join(parts)


def load_completed_keys(output_dir: str) -> set[str]:
    jsonl_path = os.path.join(output_dir, "results.jsonl")
    if not os.path.exists(jsonl_path):
        return set()
    keys: set[str] = set()
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            keys.add(config_task_key(rec, rec["dataset"]))
    return keys


def load_results_rows(output_dir: str) -> List[dict]:
    jsonl_path = os.path.join(output_dir, "results.jsonl")
    if not os.path.exists(jsonl_path):
        return []
    rows = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _extract_accuracy(lm_results: dict, task: str) -> Dict[str, float]:
    out = {"accuracy": None, "acc_norm": None}
    if not lm_results:
        return out
    res = lm_results.get("results", {})
    for key, val in res.items():
        if task in key.lower() or key == task:
            if isinstance(val, dict):
                out["accuracy"] = val.get("acc,none", val.get("exact_match,strict-match", val.get("acc")))
                out["acc_norm"] = val.get("acc_norm,none")
    return out


def build_record(
    cfg_dict: dict,
    dataset: str,
    metrics: dict,
    num_devices: int = 1,
) -> dict:
    scope = cfg_dict.get("candidate_scope", "na")
    if cfg_dict.get("routing_mode") == "baseline":
        scope = "na"
    sdef, stype = _subspace_keys(cfg_dict)
    rec = {
        "dataset": dataset,
        "candidate_scope": scope,
        "routing_mode": cfg_dict.get("routing_mode"),
        "signal": cfg_dict.get("signal", "na") if cfg_dict.get("routing_mode") != "baseline" else "na",
        "subspace_def": sdef,
        "score_type": stype,
        "intervene_layer": cfg_dict.get("intervene_layer"),
        "top_m": cfg_dict.get("top_m"),
        "top_k": cfg_dict.get("top_k"),
        "alpha": cfg_dict.get("alpha"),
        "num_devices": num_devices,
        "sample_count": metrics.get("sample_count"),
        "nll": metrics.get("nll"),
        "ppl": metrics.get("ppl"),
        "accuracy": metrics.get("accuracy"),
        "acc_norm": metrics.get("acc_norm"),
        "route_topk_overlap": metrics.get("route_topk_overlap"),
        "expert_load_entropy": metrics.get("expert_load_entropy"),
        "active_expert_count": metrics.get("active_expert_count"),
        "signal_mean": metrics.get("signal_mean"),
        "signal_var": metrics.get("signal_var"),
        "runtime_sec": metrics.get("runtime_sec"),
    }
    return rec


def append_results(output_dir: str, records: List[dict], skip_keys: set[str] | None = None):
    os.makedirs(output_dir, exist_ok=True)
    jsonl_path = os.path.join(output_dir, "results.jsonl")
    csv_path = os.path.join(output_dir, "results.csv")
    skip_keys = skip_keys or set()
    new_rows = []
    for r in records:
        key = config_task_key(r, r["dataset"])
        if key in skip_keys:
            continue
        new_rows.append(r)
        skip_keys.add(key)
    if not new_rows:
        return 0
    with open(jsonl_path, "a", encoding="utf-8") as f:
        for r in new_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    all_rows = load_results_rows(output_dir)
    if all_rows:
        with open(csv_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=RESULT_FIELDS, extrasaction="ignore")
            w.writeheader()
            w.writerows(all_rows)
    return len(new_rows)


def print_summary(output_dir: str):
    jsonl_path = os.path.join(output_dir, "results.jsonl")
    if not os.path.exists(jsonl_path):
        return
    rows = []
    with open(jsonl_path, encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    if not rows:
        return

    print("\n" + "=" * 100)
    print("Summary (grouped by candidate_scope)")
    print("=" * 100)
    scopes = sorted(set(r.get("candidate_scope", "na") for r in rows))
    cols = ["dataset", "routing_mode", "signal", "intervene_layer", "ppl", "accuracy", "overlap", "num_devices"]
    for scope in scopes:
        print(f"\n--- candidate_scope={scope} ---")
        sub = [r for r in rows if r.get("candidate_scope") == scope]
        hdr = f"{'dataset':10} {'mode':28} {'signal':22} {'layer':5} {'ppl':8} {'acc':8} {'overlap':8} {'dev':3}"
        print(hdr)
        for r in sub:
            ppl = r.get("ppl")
            acc = r.get("accuracy")
            ov = r.get("route_topk_overlap")
            ppl_s = f"{ppl:.2f}" if isinstance(ppl, (int, float)) else str(ppl)
            acc_s = f"{acc:.4f}" if isinstance(acc, (int, float)) else str(acc)
            ov_s = f"{ov:.4f}" if isinstance(ov, (int, float)) else str(ov)
            print(
                f"{str(r.get('dataset', '')):10} "
                f"{str(r.get('routing_mode', '')):28} "
                f"{str(r.get('signal', '')):22} "
                f"{str(r.get('intervene_layer', '')):5} "
                f"{ppl_s:>8} "
                f"{acc_s:>8} "
                f"{ov_s:>8} "
                f"{str(r.get('num_devices', 1)):>3}"
            )
