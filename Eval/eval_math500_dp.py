#!/usr/bin/env python3
"""MATH-500 样本级数据并行 (DP): 规避 vLLM TP 在 Ascend + DeepSeek-V2 MoE 上的不稳定。

每张卡跑完整模型 (transformers/CHECKPOINT) 处理一个不相交子集 (按 question_id 稳定排序后
index % world == rank), 复用 evalscope 的 math_500 prompt 模板与打分 (acc numeric), 最后合并
逐样本分数重算 overall 与 per-Level acc -> 与单卡严格一致 (acc=逐样本均值, 分片不相交且全覆盖)。

用法 (launcher):
  python eval_math500_dp.py --model M --npus 0,1,2,3 --work-dir OUT --max-tokens 2048 \
      --eval-model-args '{"precision":"torch.bfloat16"}' --stop '' [--limit N] [--batch 8]
断点续跑: 已完成 shard 目录会写 .done, 重跑自动跳过。
"""
import argparse
import glob
import json
import os
import re
import subprocess
import sys
import time

ADAPTER_NAME = "math_500_shard"
_EVAL_DIR = os.path.dirname(os.path.abspath(__file__))
if _EVAL_DIR not in sys.path:
    sys.path.insert(0, _EVAL_DIR)
from benchmark_specs import (  # noqa: E402
    MATH500_FEWSHOT_QUERY_TEMPLATE,
    MATH500_PROMPT_TEMPLATE,
)


def format_math500_fewshot(sample):
    """Format a MATH-500 demonstration for evalscope few-shot prompting."""
    return f"Problem:\n{sample.input}\nSolution:\n\\boxed{{{sample.target}}}"


def format_math500_query(question: str) -> str:
    return MATH500_FEWSHOT_QUERY_TEMPLATE.format(question=question)


def model_args_with_chat_template(raw_args: str, chat_template: str = "") -> str:
    """Return JSON model_args with an optional evalscope chat_template override."""
    try:
        args = json.loads(raw_args) if raw_args else {}
    except json.JSONDecodeError:
        args = {}
    if not isinstance(args, dict):
        args = {}
    if chat_template:
        args["chat_template"] = chat_template
    return json.dumps(args, ensure_ascii=False, separators=(",", ":"))


def register_shard_adapter():
    from evalscope.api.benchmark import BenchmarkMeta
    from evalscope.api.registry import register_benchmark
    from evalscope.benchmarks.math_500.math_500_adapter import Math500Adapter
    from evalscope.constants import Tags

    rank = int(os.environ["MATH500_SHARD_RANK"])
    world = int(os.environ["MATH500_SHARD_WORLD"])
    limit = int(os.environ.get("MATH500_SHARD_LIMIT", "0"))
    few_shot_num = int(os.environ.get("MATH500_FEW_SHOT_NUM", "0"))

    @register_benchmark(
        BenchmarkMeta(
            name=ADAPTER_NAME,
            pretty_name="MATH-500-shard",
            tags=[Tags.MATH, Tags.REASONING],
            description="Sample-sharded MATH-500 for data-parallel eval.",
            dataset_id=os.environ.get("MATH500_DATASET_ID", "AI-ModelScope/MATH-500"),
            subset_list=["Level 1", "Level 2", "Level 3", "Level 4", "Level 5"],
            metric_list=[{"acc": {"numeric": True}}],
            few_shot_num=few_shot_num,
            train_split="test" if few_shot_num > 0 else None,
            eval_split="test",
            prompt_template=MATH500_PROMPT_TEMPLATE,
        )
    )
    class Math500ShardAdapter(Math500Adapter):
        def load_dataset(self):
            ds = super().load_dataset()
            # 跨所有 Level 的稳定全局排序 -> 一致的不相交分片
            all_ids = sorted({s.metadata["question_id"] for sub in ds.values() for s in sub})
            if limit > 0:
                all_ids = all_ids[:limit]
            keep = {q for i, q in enumerate(all_ids) if i % world == rank}
            for k in list(ds.keys()):
                f = ds[k].filter(lambda s, _k=k: s.metadata["question_id"] in keep, name=k)
                if len(f) == 0:
                    del ds[k]
                else:
                    ds[k] = f
            return ds

        def sample_to_fewshot(self, sample):
            return format_math500_fewshot(sample)

        def format_fewshot_template(self, fewshot: str, sample) -> str:
            return f"{fewshot}\n\n{format_math500_query(sample.input)}"

    return Math500ShardAdapter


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

    rank = int(os.environ.get("MATH500_SHARD_RANK", "0"))
    world = int(os.environ.get("MATH500_SHARD_WORLD", "1"))
    limit = int(os.environ.get("MATH500_SHARD_LIMIT", "0"))
    if limit > 0 and rank >= limit:
        print(f">>> [math500_dp] shard {rank}: no samples (limit={limit} < world={world}), skip")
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
    model_args = json.loads(
        model_args_with_chat_template(
            args.eval_model_args,
            os.environ.get("MATH500_CHAT_TEMPLATE", ""),
        )
    )
    hf_cache = os.environ.get("HF_DATASETS_CACHE", "")
    cfg = TaskConfig(
        model=args.model,
        model_args=model_args,
        datasets=[ADAPTER_NAME],
        dataset_hub=os.environ.get("MATH500_DATASET_HUB") or None,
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
        # evalscope report fails when all samples error (empty metric_name column)
        rev_glob = os.path.join(args.work_dir, "**", "reviews", "**", "*.jsonl")
        if "metric_name" in str(exc) and glob.glob(rev_glob, recursive=True):
            print(f">>> [math500_dp] warn: report skipped ({exc}), predictions kept")
        else:
            raise


def merge(work_dir):
    by_level = {}  # level -> {qid: acc}
    revs = glob.glob(
        os.path.join(work_dir, "_shard*", "**", "reviews", "**", "*.jsonl"), recursive=True
    )
    for rev in revs:
        base = os.path.basename(rev)
        if "Level" not in base:
            continue
        m = re.search(r"Level\s*(\d+)", base)
        level = f"Level {m.group(1)}" if m else "Unknown"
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
                qid = (ss.get("sample_metadata", {}) or {}).get("question_id", d.get("index"))
                acc = (((ss.get("score", {}) or {}).get("value", {}) or {}).get("acc"))
                if acc is None:
                    continue
                by_level.setdefault(level, {})[qid] = float(acc)
    rows = {}
    all_acc = []
    for level, d in sorted(by_level.items()):
        vals = list(d.values())
        all_acc += vals
        rows[level] = {"n": len(vals), "acc": round(sum(vals) / len(vals), 4) if vals else None}
    overall = {
        "n": len(all_acc),
        "acc": round(sum(all_acc) / len(all_acc), 4) if all_acc else None,
    }
    report = {"benchmark": "math_500", "mode": "sample_dp", "overall": overall, "per_level": rows}
    out = os.path.join(work_dir, "math500_dp_merged.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
    print(">>> [math500_dp] merged:", json.dumps(report, ensure_ascii=False))
    print(">>> [math500_dp] ->", out)
    return overall["n"]


def launch(args):
    npus = [x for x in args.npus.split(",") if x.strip() != ""]
    world = len(npus)
    if world == 0:
        print("!!! [math500_dp] no NPU specified", file=sys.stderr)
        return 1
    procs = []
    for rank, dev in enumerate(npus):
        sd = os.path.join(args.work_dir, f"_shard{rank}")
        os.makedirs(sd, exist_ok=True)
        if os.path.exists(os.path.join(sd, ".done")):
            print(f">>> [math500_dp] shard {rank} already done, skip (resume)")
            continue
        env = dict(os.environ)
        env["ASCEND_RT_VISIBLE_DEVICES"] = dev
        env["MATH500_SHARD_RANK"] = str(rank)
        env["MATH500_SHARD_WORLD"] = str(world)
        if args.limit:
            env["MATH500_SHARD_LIMIT"] = str(args.limit)
        if args.few_shot:
            env["MATH500_FEW_SHOT_NUM"] = str(args.few_shot)
        cmd = [
            sys.executable, os.path.abspath(__file__), "--worker",
            "--model", args.model, "--work-dir", sd,
            "--max-tokens", str(args.max_tokens),
            "--eval-model-args", args.eval_model_args or "{}",
            "--stop", args.stop or "",
            "--stop-json", args.stop_json or "[]",
            "--batch", str(args.batch),
            "--few-shot", str(args.few_shot),
        ]
        logf = open(os.path.join(sd, "worker.log"), "w")
        print(f">>> [math500_dp] launch shard {rank} on NPU {dev} -> {sd}")
        procs.append((rank, sd, subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT)))
        time.sleep(3)  # 错峰启动, 降低数据集缓存并发竞争
    rc = 0
    for rank, sd, p in procs:
        if p.wait() == 0:
            open(os.path.join(sd, ".done"), "w").close()
        else:
            print(f"!!! [math500_dp] shard {rank} FAILED (see {sd}/worker.log)")
            rc = 1
    n = merge(args.work_dir)
    if n == 0:
        print("!!! [math500_dp] no merged samples; treat as failure")
        rc = 1
    return rc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worker", action="store_true")
    ap.add_argument("--model", required=True)
    ap.add_argument("--npus", default="")
    ap.add_argument("--work-dir", required=True)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--eval-model-args", default="{}")
    ap.add_argument("--stop", default="")
    ap.add_argument("--stop-json", default="")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--few-shot", type=int, default=0, dest="few_shot",
                    help="few-shot count for base model stopping context (sets MATH500_FEW_SHOT_NUM)")
    args = ap.parse_args()
    if args.worker:
        run_worker(args)
        return 0
    return launch(args)


if __name__ == "__main__":
    sys.exit(main())
