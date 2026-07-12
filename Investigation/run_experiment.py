#!/usr/bin/env python3
# coding=utf-8
"""Main CLI for routing intervention experiments (auto multi-device DP)."""
from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import os
import subprocess
import sys
import time

AFBM_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if AFBM_ROOT not in sys.path:
    sys.path.insert(0, AFBM_ROOT)

from Investigation.npu_compat import enable_npu_compat

enable_npu_compat()

from Investigation.intervention import (
    ROUTING_MODES,
    CANDIDATE_SCOPES,
    RoutingInterventionConfig,
)
from Investigation.signals import list_signals
from Investigation.subspace import SUBSPACE_DEFS, SCORE_TYPES
from Investigation.eval.dataset_cache import prefetch_eval_datasets
from Investigation.eval.dist_utils import detect_num_devices, launch_independent_workers
from Investigation.eval.ppl_eval import run_ppl_eval
from Investigation.eval.lm_eval_wrapper import run_lm_eval
from Investigation.eval.merge_stats import merge_routing_stats
from Investigation.results_io import (
    append_results,
    build_record,
    config_task_key,
    load_completed_keys,
    print_summary,
    _extract_accuracy,
)


def parse_args():
    p = argparse.ArgumentParser(description="MoE routing intervention experiments")
    p.add_argument("--model_path", required=True)
    p.add_argument("--output_dir", default="Investigation/results/sweep")
    p.add_argument("--routing_mode", default="baseline", choices=ROUTING_MODES)
    p.add_argument("--candidate_scope", default="top_m", choices=CANDIDATE_SCOPES)
    p.add_argument("--signal", default="subspace_align")
    p.add_argument("--subspace_def", default="router_visible", choices=SUBSPACE_DEFS)
    p.add_argument("--score_type", default="subspace", choices=SCORE_TYPES)
    p.add_argument("--intervene_layer", type=int, default=8)
    p.add_argument("--top_m", type=int, default=16)
    p.add_argument("--top_k", type=int, default=6)
    p.add_argument("--alpha", type=float, default=0.3)
    p.add_argument("--eval_tasks", default="mmlu,gsm8k")
    p.add_argument("--max_samples", type=int, default=500)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--calib_samples", type=int, default=500)
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--num_fewshot", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--num_devices", type=int, default=0, help="0=auto-detect visible devices")
    p.add_argument("--sweep", action="store_true")
    p.add_argument("--sweep_layers", default="4,8,12,16,20")
    p.add_argument("--sweep_alphas", default="0.1,0.3,0.5")
    p.add_argument("--sweep_signals", default="")
    p.add_argument("--sweep_defs", default=",".join(SUBSPACE_DEFS))
    p.add_argument("--sweep_score_types", default="subspace")
    p.add_argument("--main_port", type=int, default=29700)
    p.add_argument("--resume", action=argparse.BooleanOptionalAction, default=True,
                   help="skip (config,task) already in results.jsonl; recover from _tmp_* if present")
    return p.parse_args()


def _num_devices(args) -> int:
    return detect_num_devices(args.num_devices if args.num_devices > 0 else None)


def _cfg_slug(cfg: RoutingInterventionConfig) -> str:
    """Short stable id for per-config temp dirs (avoids cross-sweep overwrite)."""
    payload = json.dumps(dataclasses.asdict(cfg), sort_keys=True, ensure_ascii=False)
    return hashlib.md5(payload.encode()).hexdigest()[:10]


def _cfg_label(cfg: RoutingInterventionConfig) -> str:
    parts = [cfg.routing_mode, f"L{cfg.intervene_layer}"]
    if cfg.routing_mode != "baseline":
        parts.append(cfg.candidate_scope)
        parts.append(cfg.signal)
        if cfg.signal == "subspace_align":
            parts.append(f"{cfg.subspace_def}/{cfg.score_type}")
    if cfg.routing_mode == "base_plus_signal":
        parts.append(f"a{cfg.alpha}")
    return "/".join(parts)


def _launch_accelerate_worker(worker_script: str, num_devices: int, worker_args: list, port: int) -> int:
    cmd = [
        sys.executable, "-m", "accelerate.commands.launch",
        "--num_processes", str(num_devices),
        "--main_process_port", str(port),
        worker_script,
        *worker_args,
    ]
    print(f"[dist] {' '.join(cmd)}")
    return subprocess.call(cmd)


def eval_ppl(args, cfg: RoutingInterventionConfig) -> dict:
    nd = _num_devices(args)
    cfg_json = json.dumps(dataclasses.asdict(cfg))
    os.environ["INVESTIGATION_CONFIG"] = cfg_json
    out_sub = os.path.join(args.output_dir, "_tmp_ppl", _cfg_slug(cfg))
    os.makedirs(out_sub, exist_ok=True)

    if nd > 1:
        worker = os.path.join(os.path.dirname(__file__), "eval/ppl_worker.py")
        rc = _launch_accelerate_worker(
            worker, nd,
            ["--model_path", args.model_path, "--max_samples", str(args.max_samples),
             "--max_length", str(args.max_length), "--batch_size", str(args.batch_size),
             "--output_path", out_sub],
            args.main_port,
        )
        if rc != 0:
            raise RuntimeError(f"ppl_worker failed rc={rc}")
        with open(os.path.join(out_sub, "ppl_result.json"), encoding="utf-8") as f:
            return json.load(f)
    return run_ppl_eval(
        args.model_path, cfg,
        max_samples=args.max_samples,
        max_length=args.max_length,
        batch_size=args.batch_size,
    )


def _merge_worker_accuracy(rank_dirs: list[str], task: str) -> dict:
    acc_sum = 0.0
    acc_norm_sum = 0.0
    n_acc = 0
    n_norm = 0
    for d in rank_dirs:
        path = os.path.join(d, "local_acc.json")
        if not os.path.exists(path):
            continue
        with open(path, encoding="utf-8") as f:
            item = json.load(f)
        acc = item.get("accuracy")
        acc_norm = item.get("acc_norm")
        cnt = item.get("sample_count", 0)
        if isinstance(acc, (int, float)) and cnt:
            acc_sum += acc * cnt
            n_acc += cnt
        if isinstance(acc_norm, (int, float)) and cnt:
            acc_norm_sum += acc_norm * cnt
            n_norm += cnt
    return {
        "accuracy": (acc_sum / n_acc) if n_acc else None,
        "acc_norm": (acc_norm_sum / n_norm) if n_norm else None,
        "sample_count": n_acc,
    }


def eval_lm(args, cfg: RoutingInterventionConfig, task: str) -> dict:
    nd = _num_devices(args)
    os.environ["INVESTIGATION_CONFIG"] = json.dumps(dataclasses.asdict(cfg))
    slug = _cfg_slug(cfg)
    out_sub = os.path.join(args.output_dir, f"_tmp_{task}", slug)
    os.makedirs(out_sub, exist_ok=True)
    print(f"[eval_lm] task={task} cfg={_cfg_label(cfg)} tmp={out_sub}")

    if nd > 1:
        worker = os.path.join(os.path.dirname(__file__), "eval/lm_eval_worker.py")
        worker_args = [
            "--model_path", args.model_path, "--tasks", task,
            "--num_fewshot", str(args.num_fewshot), "--batch_size", str(args.batch_size),
        ]
        if args.limit:
            worker_args.extend(["--limit", str(args.limit)])
        rc = launch_independent_workers(worker, nd, worker_args, out_sub)
        if rc != 0:
            raise RuntimeError(
                f"lm_eval_worker failed rc={rc} task={task} cfg={_cfg_label(cfg)} "
                f"(see {out_sub}/_rank*/worker.log)"
            )
        rank_dirs = [os.path.join(out_sub, f"_rank{r}") for r in range(nd)]
        stats_list = []
        for d in rank_dirs:
            sp = os.path.join(d, "routing_stats.json")
            if os.path.exists(sp):
                with open(sp, encoding="utf-8") as f:
                    stats_list.append(json.load(f))
        routing_stats = merge_routing_stats(stats_list)
        merged_acc = _merge_worker_accuracy(rank_dirs, task)
        return {**routing_stats, **merged_acc, "num_devices": nd}

    from Investigation.stats import RoutingStatsCollector
    stats = RoutingStatsCollector()
    t0 = time.perf_counter()
    lm_results = run_lm_eval(
        args.model_path, task, cfg,
        num_fewshot=args.num_fewshot,
        batch_size=args.batch_size,
        limit=args.limit,
        device="npu:0" if _device_type() == "npu" else "cuda:0",
        stats=stats,
    )
    acc = _extract_accuracy(lm_results, task)
    merged = {**stats.summarize(), **acc, "runtime_sec": time.perf_counter() - t0, "num_devices": 1}
    return merged


def _device_type():
    from Investigation.eval.dist_utils import device_type
    return device_type()


def _load_ppl_from_tmp(args, cfg: RoutingInterventionConfig) -> dict | None:
    path = os.path.join(args.output_dir, "_tmp_ppl", _cfg_slug(cfg), "ppl_result.json")
    if not os.path.exists(path):
        return None
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _load_lm_from_tmp(args, cfg: RoutingInterventionConfig, task: str) -> dict | None:
    nd = _num_devices(args)
    slug = _cfg_slug(cfg)
    out_sub = os.path.join(args.output_dir, f"_tmp_{task}", slug)
    rank_dirs = [os.path.join(out_sub, f"_rank{r}") for r in range(nd)]
    if nd > 1:
        for d in rank_dirs:
            if not os.path.exists(os.path.join(d, "local_acc.json")):
                return None
    else:
        if not os.path.exists(os.path.join(out_sub, "local_acc.json")):
            return None
        rank_dirs = [out_sub]
    stats_list = []
    for d in rank_dirs:
        sp = os.path.join(d, "routing_stats.json")
        if os.path.exists(sp):
            with open(sp, encoding="utf-8") as f:
                stats_list.append(json.load(f))
    routing_stats = merge_routing_stats(stats_list)
    merged_acc = _merge_worker_accuracy(rank_dirs, task)
    return {**routing_stats, **merged_acc, "num_devices": nd}


def run_one_setting(args, cfg: RoutingInterventionConfig, completed: set[str] | None = None) -> list:
    tasks = [t.strip() for t in args.eval_tasks.split(",") if t.strip()]
    cfg_dict = dataclasses.asdict(cfg)
    nd = _num_devices(args)
    records = []
    completed = completed if completed is not None else set()
    print(f"\n[run_one_setting] {_cfg_label(cfg)} slug={_cfg_slug(cfg)} devices={nd}")

    pending = [t for t in tasks if config_task_key(cfg_dict, t) not in completed]
    if args.resume and not pending:
        print(f"[resume] skip (all {len(tasks)} tasks done)")
        return records
    if args.resume and len(pending) < len(tasks):
        done = sorted(set(tasks) - set(pending))
        print(f"[resume] skip done={done}, pending={pending}")

    if "wikitext" in pending:
        m = None
        if args.resume:
            m = _load_ppl_from_tmp(args, cfg)
            if m:
                print("[resume] recovered wikitext from _tmp_ppl")
        if m is None:
            m = eval_ppl(args, cfg)
        records.append(build_record(cfg_dict, "wikitext", m, num_devices=nd))

    for task in ("mmlu", "gsm8k"):
        if task not in pending:
            continue
        m = None
        if args.resume:
            m = _load_lm_from_tmp(args, cfg, task)
            if m:
                print(f"[resume] recovered {task} from _tmp_{task}/{_cfg_slug(cfg)}")
        if m is None:
            m = eval_lm(args, cfg, task)
        records.append(build_record(cfg_dict, task, m, num_devices=nd))

    n = append_results(args.output_dir, records, skip_keys=completed)
    for r in records:
        completed.add(config_task_key(cfg_dict, r["dataset"]))
    if n:
        print(f"[results] appended {n} row(s) -> {args.output_dir}/results.jsonl")
    return records


def _signal_variants(args, sig):
    """Yield (subspace_def, score_type) combos for a signal."""
    if sig == "subspace_align":
        defs = [d.strip() for d in args.sweep_defs.split(",") if d.strip()]
        stypes = [s.strip() for s in args.sweep_score_types.split(",") if s.strip()]
        for d in defs:
            for st in stypes:
                yield d, st
    else:
        yield "router_visible", "subspace"


def iter_sweep_configs(args):
    layers = [int(x) for x in args.sweep_layers.split(",") if x.strip()]
    alphas = [float(x) for x in args.sweep_alphas.split(",") if x.strip()]
    signals = args.sweep_signals.split(",") if args.sweep_signals else list_signals()
    signals = [s.strip() for s in signals if s.strip()]

    yield RoutingInterventionConfig(routing_mode="baseline", intervene_layer=layers[0])

    for scope in CANDIDATE_SCOPES:
        for layer in layers:
            for sig in signals:
                for sdef, stype in _signal_variants(args, sig):
                    yield RoutingInterventionConfig(
                        routing_mode="base_topm_signal_rerank",
                        candidate_scope=scope,
                        signal=sig,
                        subspace_def=sdef,
                        score_type=stype,
                        intervene_layer=layer,
                        top_m=args.top_m,
                        top_k=args.top_k,
                    )
                    for alpha in alphas:
                        yield RoutingInterventionConfig(
                            routing_mode="base_plus_signal",
                            candidate_scope=scope,
                            signal=sig,
                            subspace_def=sdef,
                            score_type=stype,
                            intervene_layer=layer,
                            top_m=args.top_m,
                            top_k=args.top_k,
                            alpha=alpha,
                        )


def main():
    args = parse_args()
    nd = _num_devices(args)
    print(f"[run_experiment] num_devices={nd} (auto-detected) model={args.model_path}")

    # propagate calibration settings to eval workers / wrappers
    os.environ["INVESTIGATION_MODEL_PATH"] = args.model_path
    os.environ["INVESTIGATION_CALIB_DIR"] = args.output_dir
    os.environ["INVESTIGATION_CALIB_SAMPLES"] = str(args.calib_samples)
    os.environ["INVESTIGATION_MAX_LENGTH"] = str(args.max_length)

    os.makedirs(args.output_dir, exist_ok=True)
    tasks = [t.strip() for t in args.eval_tasks.split(",") if t.strip()]
    prefetch_eval_datasets(tasks)

    if args.sweep:
        sweep_cfgs = list(iter_sweep_configs(args))
        completed = load_completed_keys(args.output_dir) if args.resume else set()
        if args.resume and completed:
            print(f"[resume] {len(completed)} (config,task) pairs already in results.jsonl")
        print(f"[sweep] total configs={len(sweep_cfgs)} tasks={tasks} -> {len(sweep_cfgs) * len(tasks)} eval runs")
        skipped = 0
        for i, cfg in enumerate(sweep_cfgs):
            cfg_dict = dataclasses.asdict(cfg)
            all_done = all(config_task_key(cfg_dict, t) in completed for t in tasks)
            if args.resume and all_done:
                skipped += 1
                continue
            print(f"\n>>> sweep [{i+1}/{len(sweep_cfgs)}] {_cfg_label(cfg)}")
            run_one_setting(args, cfg, completed=completed)
        if skipped:
            print(f"[resume] skipped {skipped}/{len(sweep_cfgs)} fully-completed configs")
    else:
        completed = load_completed_keys(args.output_dir) if args.resume else set()
        cfg = RoutingInterventionConfig(
            routing_mode=args.routing_mode,
            candidate_scope=args.candidate_scope,
            signal=args.signal,
            subspace_def=args.subspace_def,
            score_type=args.score_type,
            intervene_layer=args.intervene_layer,
            top_m=args.top_m,
            top_k=args.top_k,
            alpha=args.alpha,
        )
        run_one_setting(args, cfg, completed=completed)

    print_summary(args.output_dir)


if __name__ == "__main__":
    main()
