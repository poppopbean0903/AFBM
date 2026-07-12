#!/usr/bin/env python3
"""GPQA Diamond 样本级数据并行 (DP): base 模型禁用 chat wrap 后的多卡评测。

每张卡跑完整模型处理不相交子集 (index % world == rank), 复用 evalscope gpqa_diamond
打分 (letter acc), 合并后 overall acc 与单卡一致。

用法:
  python eval_gpqa_dp.py --model M --npus 0,1,2,3 --work-dir OUT --max-tokens 512 \
      --eval-model-args '{"precision":"torch.bfloat16","chat_template":"{{ messages[-1][\\'content\\'] }}"}' \
      --stop-json '["\\n\\nQuestion:","User:","Assistant:"]' [--limit N]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys
import time

ADAPTER_NAME = "gpqa_diamond_shard"
_EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
if _EVAL_DIR not in sys.path:
    sys.path.insert(0, _EVAL_DIR)
from benchmark_specs import GPQA_PROMPT_TEMPLATE  # noqa: E402


def register_shard_adapter():
    from evalscope.api.benchmark import BenchmarkMeta
    from evalscope.api.registry import register_benchmark
    from evalscope.benchmarks.gpqa.gpqa_adapter import GPQAAdapter
    from evalscope.constants import Tags

    rank = int(os.environ["GPQA_SHARD_RANK"])
    world = int(os.environ["GPQA_SHARD_WORLD"])
    limit = int(os.environ.get("GPQA_SHARD_LIMIT", "0"))
    dataset_id = os.environ.get("GPQA_DATASET_ID", "AI-ModelScope/gpqa_diamond")

    @register_benchmark(
        BenchmarkMeta(
            name=ADAPTER_NAME,
            pretty_name="GPQA-Diamond-shard",
            tags=[Tags.KNOWLEDGE, Tags.MULTIPLE_CHOICE],
            description="Sample-sharded GPQA Diamond for data-parallel eval.",
            dataset_id=dataset_id,
            metric_list=["acc"],
            few_shot_num=0,
            train_split=None,
            eval_split="train",
            prompt_template=GPQA_PROMPT_TEMPLATE,
        )
    )
    class GPQAShardAdapter(GPQAAdapter):
        def load_dataset(self):
            ds = super().load_dataset()
            indexed = []
            for sub_name, sub in ds.items():
                for i, s in enumerate(sub):
                    indexed.append((sub_name, i, s))
            indexed.sort(key=lambda t: (t[0], t[1]))
            if limit > 0:
                indexed = indexed[:limit]
            keep_ids = {id(s) for j, (_, _, s) in enumerate(indexed) if j % world == rank}
            for sub_name in list(ds.keys()):
                f = ds[sub_name].filter(lambda s, _k=keep_ids: id(s) in _k, name=sub_name)
                if len(f) == 0:
                    del ds[sub_name]
                else:
                    ds[sub_name] = f
            return ds

    return GPQAShardAdapter


def _patch_model_for_eval(model_dir: str) -> None:
    script = os.path.join(os.path.dirname(__file__), "patch_eval_modeling.py")
    if not os.path.isfile(script):
        return
    subprocess.run(
        [sys.executable, script, model_dir],
        check=False,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )


def run_worker(args):
    _patch_model_for_eval(args.model)
    register_shard_adapter()
    from evalscope import TaskConfig, run_task

    try:
        from eval_policy import build_generation_config, model_eos
    except ImportError:
        from Eval.eval_policy import build_generation_config, model_eos

    rank = int(os.environ.get("GPQA_SHARD_RANK", "0"))
    world = int(os.environ.get("GPQA_SHARD_WORLD", "1"))
    limit = int(os.environ.get("GPQA_SHARD_LIMIT", "0"))
    if limit > 0 and rank >= limit:
        print(f">>> [gpqa_dp] shard {rank}: no samples (limit={limit} < world={world}), skip")
        return

    stops = []
    if getattr(args, "stop_json", None):
        try:
            stops = json.loads(args.stop_json)
        except json.JSONDecodeError:
            stops = []
    if not stops and args.stop:
        stops = [s for s in args.stop.split("\n") if s.strip()]
    eos_id, _ = model_eos(args.model)
    gen = build_generation_config(
        model_dir=args.model,
        max_tokens=args.max_tokens,
        eos_token_id=eos_id,
        stop_strings=stops,
        vllm=False,
        base_model=os.environ.get("EVAL_BASE_MODEL", "1") in ("1", "true", "True"),
    )
    try:
        model_args = json.loads(args.eval_model_args) if args.eval_model_args else {}
    except json.JSONDecodeError:
        model_args = {}
    hf_cache = os.environ.get("HF_DATASETS_CACHE", "")
    cfg = TaskConfig(
        model=args.model,
        model_args=model_args,
        datasets=[ADAPTER_NAME],
        dataset_hub=os.environ.get("GPQA_DATASET_HUB") or None,
        dataset_dir=hf_cache if hf_cache else None,
        generation_config=gen,
        eval_batch_size=args.batch,
        work_dir=args.work_dir,
        limit=None,
        ignore_errors=True,
    )
    try:
        run_task(cfg)
    except KeyError as exc:
        rev_glob = os.path.join(args.work_dir, "**", "reviews", "**", "*.jsonl")
        if "metric_name" in str(exc) and glob.glob(rev_glob, recursive=True):
            print(f">>> [gpqa_dp] warn: report skipped ({exc}), predictions kept")
        else:
            raise


def merge(work_dir):
    scores = []
    revs = glob.glob(
        os.path.join(work_dir, "_shard*", "**", "reviews", "**", "*.jsonl"), recursive=True
    )
    for rev in revs:
        with open(rev, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    d = json.loads(line)
                except json.JSONDecodeError:
                    continue
                ss = d.get("sample_score", {}) or {}
                acc = (((ss.get("score", {}) or {}).get("value", {}) or {}).get("acc"))
                if acc is None:
                    continue
                scores.append(float(acc))
    overall = {
        "n": len(scores),
        "acc": round(sum(scores) / len(scores), 4) if scores else None,
    }
    report = {"benchmark": "gpqa_diamond", "mode": "sample_dp", "overall": overall}
    out = os.path.join(work_dir, "gpqa_dp_merged.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, ensure_ascii=False, indent=2, fp=fh)
    print(">>> [gpqa_dp] merged:", json.dumps(report, ensure_ascii=False))
    print(">>> [gpqa_dp] ->", out)
    return overall["n"]


def launch(args):
    npus = [x for x in args.npus.split(",") if x.strip() != ""]
    world = len(npus)
    if world == 0:
        print("!!! [gpqa_dp] no NPU specified", file=sys.stderr)
        return 1
    procs = []
    for rank, dev in enumerate(npus):
        sd = os.path.join(args.work_dir, f"_shard{rank}")
        os.makedirs(sd, exist_ok=True)
        if os.path.exists(os.path.join(sd, ".done")):
            print(f">>> [gpqa_dp] shard {rank} already done, skip (resume)")
            continue
        env = dict(os.environ)
        env["ASCEND_RT_VISIBLE_DEVICES"] = dev
        env["GPQA_SHARD_RANK"] = str(rank)
        env["GPQA_SHARD_WORLD"] = str(world)
        if args.limit:
            env["GPQA_SHARD_LIMIT"] = str(args.limit)
        cmd = [
            sys.executable,
            os.path.abspath(__file__),
            "--worker",
            "--model",
            args.model,
            "--work-dir",
            sd,
            "--max-tokens",
            str(args.max_tokens),
            "--eval-model-args",
            args.eval_model_args or "{}",
            "--stop",
            args.stop or "",
            "--stop-json",
            args.stop_json or "[]",
            "--batch",
            str(args.batch),
        ]
        logf = open(os.path.join(sd, "worker.log"), "w")
        print(f">>> [gpqa_dp] launch shard {rank} on NPU {dev} -> {sd}")
        procs.append((rank, sd, subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT)))
        time.sleep(3)
    rc = 0
    for rank, sd, p in procs:
        if p.wait() == 0:
            open(os.path.join(sd, ".done"), "w").close()
        else:
            print(f"!!! [gpqa_dp] shard {rank} FAILED (see {sd}/worker.log)")
            rc = 1
    n = merge(args.work_dir)
    if n == 0:
        print("!!! [gpqa_dp] no merged samples; treat as failure")
        rc = 1
    return rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--model", required=True)
    ap.add_argument("--npus", default="")
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--eval-model-args", default="{}")
    ap.add_argument("--stop", default="")
    ap.add_argument("--stop-json", default="")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    if args.worker:
        run_worker(args)
        return 0
    return launch(args)


if __name__ == "__main__":
    sys.exit(main())
