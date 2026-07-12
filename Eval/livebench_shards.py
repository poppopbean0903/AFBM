#!/usr/bin/env python3
"""Utilities and CLI for LiveBench API data parallel inference.

The upstream LiveBench runner writes answers per task under
data/live_bench/.../model_answer/<model>.jsonl. Multiple workers must not write
the same file concurrently, so each shard uses a temporary display name and the
answers are merged back into the final model file after inference.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Sequence


@dataclass(frozen=True)
class VLLMServerPlan:
    rank: int
    npus: tuple[str, ...]
    port: int

    @property
    def npu_csv(self) -> str:
        return ",".join(self.npus)


def plan_vllm_servers(
    npus: Sequence[str],
    *,
    server_tp: int,
    data_parallel: int = 0,
    base_port: int = 8200,
) -> list[VLLMServerPlan]:
    devices = [str(n).strip() for n in npus if str(n).strip()]
    if server_tp <= 0:
        raise ValueError("server_tp must be positive")
    if len(devices) < server_tp:
        raise ValueError(f"need at least {server_tp} NPU(s), got {len(devices)}")
    max_servers = len(devices) // server_tp
    n_servers = max_servers if data_parallel <= 0 else min(data_parallel, max_servers)
    if n_servers <= 0:
        raise ValueError("no LiveBench vLLM servers can be planned")
    plans = []
    for rank in range(n_servers):
        start = rank * server_tp
        plans.append(
            VLLMServerPlan(
                rank=rank,
                npus=tuple(devices[start : start + server_tp]),
                port=base_port + rank,
            )
        )
    return plans


def split_question_ids(question_ids: Sequence[str], n_shards: int) -> list[list[str]]:
    if n_shards <= 0:
        raise ValueError("n_shards must be positive")
    shards = [[] for _ in range(n_shards)]
    for i, qid in enumerate(question_ids):
        shards[i % n_shards].append(str(qid))
    return shards


def _livebench_root() -> Path:
    return Path(__file__).resolve().parent / "LiveBench" / "livebench"


def _load_common():
    root = _livebench_root()
    root_s = str(root)
    if root_s not in sys.path:
        sys.path.insert(0, root_s)
    from common import (  # type: ignore
        LIVE_BENCH_DATA_SUPER_PATH,
        LIVE_BENCH_RELEASES,
        get_categories_tasks,
        load_questions,
        load_questions_jsonl,
    )

    return {
        "LIVE_BENCH_DATA_SUPER_PATH": LIVE_BENCH_DATA_SUPER_PATH,
        "LIVE_BENCH_RELEASES": LIVE_BENCH_RELEASES,
        "get_categories_tasks": get_categories_tasks,
        "load_questions": load_questions,
        "load_questions_jsonl": load_questions_jsonl,
    }


def collect_question_ids(
    bench_names: Sequence[str],
    *,
    question_source: str,
    livebench_release: str,
) -> list[str]:
    common = _load_common()
    releases = common["LIVE_BENCH_RELEASES"]
    if livebench_release not in releases:
        raise ValueError(f"Bad LiveBench release: {livebench_release}")
    release_set = {r for r in releases if r <= livebench_release}
    seen: set[str] = set()
    ordered: list[str] = []

    def add_questions(questions: Iterable[dict]) -> None:
        for q in questions:
            qid = str(q["question_id"])
            if qid not in seen:
                seen.add(qid)
                ordered.append(qid)

    if question_source == "huggingface":
        for bench_name in bench_names:
            categories, tasks = common["get_categories_tasks"](bench_name)
            for category_name, task_names in tasks.items():
                for task_name in task_names:
                    add_questions(
                        common["load_questions"](
                            categories[category_name],
                            release_set,
                            livebench_release,
                            task_name,
                            None,
                        )
                    )
    elif question_source == "jsonl":
        root = _livebench_root()
        for bench_name in bench_names:
            original = root / "data" / bench_name / "question.jsonl"
            if original.exists():
                question_files = [original]
            else:
                question_files = sorted(
                    (root / "data" / bench_name).glob("**/question.jsonl")
                )
            for question_file in question_files:
                add_questions(
                    common["load_questions_jsonl"](
                        str(question_file),
                        release_set,
                        livebench_release,
                        None,
                    )
                )
    else:
        raise ValueError(f"Bad question source: {question_source}")

    return ordered


def merge_answer_shards_in_directory(
    answer_dir: Path,
    *,
    final_model_id: str,
    shard_model_ids: Sequence[str],
) -> Path:
    answer_dir = Path(answer_dir)
    final_name = final_model_id.lower()
    answers: dict[str, dict] = {}
    for shard_model_id in shard_model_ids:
        shard_file = answer_dir / f"{shard_model_id.lower()}.jsonl"
        if not shard_file.exists():
            continue
        with shard_file.open(encoding="utf-8") as fin:
            for line in fin:
                if not line.strip():
                    continue
                row = json.loads(line)
                row["model_id"] = final_name
                answers[str(row["question_id"])] = row

    out = answer_dir / f"{final_name}.jsonl"
    if not answers:
        return out
    with out.open("w", encoding="utf-8") as fout:
        for qid in sorted(answers):
            fout.write(json.dumps(answers[qid], ensure_ascii=False) + "\n")
    return out


def merge_all_answer_shards(
    bench_names: Sequence[str],
    *,
    final_model_id: str,
    shard_model_ids: Sequence[str],
) -> list[Path]:
    root = _livebench_root()
    answer_dirs: set[Path] = set()
    for bench_name in bench_names:
        bench_root = root / "data" / bench_name
        for shard_model_id in shard_model_ids:
            pattern = f"**/model_answer/{shard_model_id.lower()}.jsonl"
            for shard_file in bench_root.glob(pattern):
                answer_dirs.add(shard_file.parent)

    merged: list[Path] = []
    for answer_dir in sorted(answer_dirs):
        out = merge_answer_shards_in_directory(
            answer_dir,
            final_model_id=final_model_id,
            shard_model_ids=shard_model_ids,
        )
        if out.exists():
            merged.append(out)
    return merged


def _build_gen_command(
    *,
    model: str,
    final_model_id: str,
    shard_model_id: str,
    bench_names: Sequence[str],
    question_source: str,
    livebench_release: str,
    api_base: str,
    parallel: int,
    question_ids: Sequence[str],
    max_tokens: int | None,
    force_temperature: float | None,
    num_choices: int | None,
    resume: bool,
    retry_failures: bool,
    stream: bool,
) -> list[str]:
    cmd = [
        sys.executable,
        "-u",
        "gen_api_answer.py",
        "--model",
        model,
        "--model-display-name",
        shard_model_id,
        "--question-source",
        question_source,
        "--livebench-release-option",
        livebench_release,
        "--api-base",
        api_base,
        "--parallel",
        str(parallel),
        "--bench-name",
        *bench_names,
        "--question-id",
        *[str(qid) for qid in question_ids],
    ]
    if max_tokens is not None:
        cmd += ["--max-tokens", str(max_tokens)]
    if force_temperature is not None:
        cmd += ["--force-temperature", str(force_temperature)]
    if num_choices is not None:
        cmd += ["--num-choices", str(num_choices)]
    if resume:
        cmd.append("--resume")
    if retry_failures:
        cmd.append("--retry-failures")
    if stream:
        cmd.append("--stream")
    return cmd


def run_sharded_inference(args: argparse.Namespace) -> int:
    api_bases = [x.strip() for x in args.api_bases.split(",") if x.strip()]
    if not api_bases:
        raise ValueError("--api-bases must contain at least one endpoint")

    final_model_id = (args.model_display_name or args.model).lower()
    shard_model_ids = [f"{final_model_id}_shard{i}" for i in range(len(api_bases))]
    question_ids = collect_question_ids(
        args.bench_name,
        question_source=args.question_source,
        livebench_release=args.livebench_release_option,
    )
    if not question_ids:
        raise RuntimeError(
            f"no LiveBench questions found for {args.bench_name} "
            f"(source={args.question_source}, release={args.livebench_release_option})"
        )
    shards = split_question_ids(question_ids, len(api_bases))
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)

    procs: list[tuple[int, subprocess.Popen, object]] = []
    livebench_root = _livebench_root()
    env_base = os.environ.copy()
    env_base.setdefault("LIVEBENCH_API_KEY", "EMPTY")
    env_base["PYTHONPATH"] = (
        str(livebench_root.parent) + os.pathsep + env_base.get("PYTHONPATH", "")
    )
    for rank, (api_base, shard_ids) in enumerate(zip(api_bases, shards)):
        if not shard_ids:
            continue
        cmd = _build_gen_command(
            model=args.model,
            final_model_id=final_model_id,
            shard_model_id=shard_model_ids[rank],
            bench_names=args.bench_name,
            question_source=args.question_source,
            livebench_release=args.livebench_release_option,
            api_base=api_base,
            parallel=args.parallel,
            question_ids=shard_ids,
            max_tokens=args.max_tokens,
            force_temperature=args.force_temperature,
            num_choices=args.num_choices,
            resume=args.resume,
            retry_failures=args.retry_failures,
            stream=args.stream,
        )
        print(
            f">>> [livebench_shards] shard {rank}: questions={len(shard_ids)} "
            f"api={api_base} display={shard_model_ids[rank]}"
        )
        if args.dry_run:
            print(">>>", " ".join(cmd[:24]), f"... --question-id x{len(shard_ids)}")
            continue
        logf = (log_dir / f"shard{rank}.log").open("w", encoding="utf-8")
        proc = subprocess.Popen(
            cmd,
            cwd=livebench_root,
            env=env_base,
            stdout=logf,
            stderr=subprocess.STDOUT,
        )
        procs.append((rank, proc, logf))

    rc = 0
    for rank, proc, logf in procs:
        ret = proc.wait()
        logf.close()
        if ret != 0:
            print(f"!!! [livebench_shards] shard {rank} failed rc={ret}")
            rc = ret if rc == 0 else rc
    if rc != 0:
        return rc

    if not args.dry_run:
        merged = merge_all_answer_shards(
            args.bench_name,
            final_model_id=final_model_id,
            shard_model_ids=shard_model_ids,
        )
        print(f">>> [livebench_shards] merged answer files: {len(merged)}")
        for path in merged[:20]:
            print(f">>> [livebench_shards] merged {path}")
        if len(merged) > 20:
            print(f">>> [livebench_shards] ... {len(merged) - 20} more")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Run LiveBench inference across API shards")
    parser.add_argument("--model", required=True, help="Model/API name served by vLLM")
    parser.add_argument("--model-display-name", default=None, help="Final LiveBench model id")
    parser.add_argument("--bench-name", nargs="+", default=["live_bench"])
    parser.add_argument("--question-source", choices=["huggingface", "jsonl"], default="jsonl")
    parser.add_argument("--livebench-release-option", default="2024-11-25")
    parser.add_argument("--api-bases", required=True, help="Comma-separated OpenAI API base URLs")
    parser.add_argument("--parallel", type=int, default=16)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--force-temperature", type=float, default=None)
    parser.add_argument("--num-choices", type=int, default=None)
    parser.add_argument("--log-dir", default="livebench_shards")
    parser.add_argument("--resume", action="store_true", default=False)
    parser.add_argument("--no-resume", action="store_false", dest="resume")
    parser.add_argument("--retry-failures", action="store_true")
    parser.add_argument("--stream", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return run_sharded_inference(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
