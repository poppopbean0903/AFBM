#!/usr/bin/env python3
"""Canonical benchmark metadata for AFBM evaluation.

This module is the single source of truth for official task names, dataset
arguments, default few-shot counts, generation lengths, and expected sample
counts. Shell launchers and result collectors should consume this file instead
of re-encoding benchmark-specific policy in multiple places.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class BenchmarkSpec:
    name: str
    display_name: str
    backend: str
    task: str
    expected_n: int | None = None
    default_num_fewshot: int | None = None
    default_max_gen_toks: int | None = None
    metric_preferences: tuple[str, ...] = ()
    evalscope_dataset_args: dict[str, dict[str, Any]] = field(default_factory=dict)
    status: str = "implemented"
    notes: str = ""
    requirements: tuple[str, ...] = ()

    def to_jsonable(self) -> dict[str, Any]:
        data = asdict(self)
        data["metric_preferences"] = list(self.metric_preferences)
        data["requirements"] = list(self.requirements)
        return data


MATH500_SUBSETS = ("Level 1", "Level 2", "Level 3", "Level 4", "Level 5")
# Single source of truth for MATH-500 prompts (evalscope + sample DP).
MATH500_PROMPT_TEMPLATE = (
    "{question}\nPlease reason step by step, and put your final answer within \\boxed{{}}."
)
MATH500_FEWSHOT_QUERY_TEMPLATE = (
    "Problem:\n{question}\nSolution:\nPlease reason step by step, "
    "and put your final answer within \\boxed{{}}."
)
# evalscope MultiChoiceAdapter SINGLE_ANSWER_COT (0-shot letter extraction).
GPQA_PROMPT_TEMPLATE = (
    "Answer the following multiple choice question. "
    "The last line of your response should be of the following format: "
    "'ANSWER: [LETTER]' (without quotes) where [LETTER] is one of {letters}. "
    "Think step by step before answering.\n\n"
    "{question}\n\n{choices}"
)
# HF/evalscope always wraps ChatMessageUser via tokenizer.chat_template.
# Base DeepSeek/Moonlight templates inject "User:"/"Assistant:" and cause letter loops.
# Identity template keeps the rendered GPQA prompt as raw continuation text.
BASE_IDENTITY_CHAT_TEMPLATE = "{{ messages[-1]['content'] }}"

BENCHMARK_SPECS: dict[str, BenchmarkSpec] = {
    "gsm8k": BenchmarkSpec(
        name="gsm8k",
        display_name="GSM8K",
        backend="lm_eval",
        task="gsm8k",
        expected_n=1319,
        # DeepSeek / Moonlight papers report 8-shot EM; override with GSM8K_NUM_FEWSHOT if needed.
        default_num_fewshot=8,
        default_max_gen_toks=512,
        metric_preferences=("exact_match,flexible-extract", "exact_match,strict-match"),
        notes="lm-eval gsm8k; default 8-shot to match DeepSeek/Moonlight paper EM; report flexible+strict.",
    ),
    "mmlu": BenchmarkSpec(
        name="mmlu",
        display_name="MMLU",
        backend="lm_eval",
        task="mmlu",
        expected_n=14042,
        metric_preferences=("acc,none", "acc_norm,none"),
        notes="lm-eval-harness MMLU multiple-choice validation/test aggregation.",
    ),
    "mmlu_pro": BenchmarkSpec(
        name="mmlu_pro",
        display_name="MMLU-Pro",
        backend="lm_eval",
        task="mmlu_pro",
        expected_n=12032,
        default_num_fewshot=5,
        default_max_gen_toks=2048,
        metric_preferences=("exact_match,custom-extract", "exact_match,strict-match"),
        notes="lm-eval-harness mmlu_pro CoT generation task; preserve YAML prompt, extraction regex, and until list.",
    ),
    "bbh": BenchmarkSpec(
        name="bbh",
        display_name="BBH",
        backend="lm_eval",
        task="bbh",
        expected_n=6511,
        default_num_fewshot=3,
        default_max_gen_toks=1024,
        metric_preferences=("exact_match,get-answer", "exact_match,strict-match"),
        notes="lm-eval-harness bbh_cot_fewshot group uses 3-shot CoT and max_gen_toks=1024.",
    ),
    "glue": BenchmarkSpec(
        name="glue",
        display_name="GLUE",
        backend="lm_eval",
        task="glue",
        expected_n=None,
        default_max_gen_toks=64,
        metric_preferences=("acc,none", "mcc,none", "f1,none"),
        notes="lm-eval-harness GLUE group; collector preserves task-specific metrics.",
    ),
    "math500": BenchmarkSpec(
        name="math500",
        display_name="MATH500",
        backend="evalscope",
        task="math_500",
        expected_n=500,
        default_num_fewshot=0,
        default_max_gen_toks=2048,
        metric_preferences=("acc",),
        evalscope_dataset_args={
            "math_500": {
                "dataset_id": "AI-ModelScope/MATH-500",
                "subset_list": list(MATH500_SUBSETS),
                "prompt_template": MATH500_PROMPT_TEMPLATE,
            }
        },
        notes=(
            "evalscope math_500 (500-item subset, not full MATH): 0-shot CoT with "
            "\\boxed{}; math_parser numeric acc. Do not compare directly to full MATH."
        ),
    ),
    "gpqa": BenchmarkSpec(
        name="gpqa",
        display_name="GPQA Diamond",
        backend="lm_eval",
        task="gpqa_diamond_zeroshot",
        expected_n=198,
        default_num_fewshot=0,
        default_max_gen_toks=None,
        metric_preferences=("acc,none", "acc_norm,none"),
        notes=(
            "lm-eval gpqa_diamond_zeroshot (loglikelihood MCQ). "
            "Preferred for base pretrained: avoids generative ANSWER: extraction / chat-wrap failures. "
            "Generative evalscope path kept as alias gpqa_gen if needed."
        ),
    ),
    "gpqa_gen": BenchmarkSpec(
        name="gpqa_gen",
        display_name="GPQA Diamond (generative)",
        backend="evalscope",
        task="gpqa_diamond",
        expected_n=198,
        default_num_fewshot=0,
        default_max_gen_toks=512,
        metric_preferences=("acc",),
        evalscope_dataset_args={
            "gpqa_diamond": {
                "dataset_id": "AI-ModelScope/gpqa_diamond",
                "eval_split": "train",
                "few_shot_num": 0,
                "prompt_template": GPQA_PROMPT_TEMPLATE,
            }
        },
        notes=(
            "evalscope generative gpqa_diamond (0-shot ANSWER: letter). "
            "Base: HF sample-DP + identity chat_template. Prefer `gpqa` (ll) for pretrained."
        ),
    ),
    "humaneval": BenchmarkSpec(
        name="humaneval",
        display_name="HumanEval+",
        backend="evalplus",
        task="humaneval",
        expected_n=164,
        default_max_gen_toks=512,
        metric_preferences=("pass@1",),
        notes="EvalPlus HumanEval+; task ids are dense HumanEval/0..163.",
    ),
    "mbpp": BenchmarkSpec(
        name="mbpp",
        display_name="MBPP+",
        backend="evalplus",
        task="mbpp",
        expected_n=378,
        default_max_gen_toks=512,
        metric_preferences=("pass@1",),
        notes="EvalPlus MBPP+; task ids are sparse Mbpp/2..809, so shard by actual ids.",
    ),
    "numina": BenchmarkSpec(
        name="numina",
        display_name="NuminaTest",
        backend="numina",
        task="numina",
        expected_n=83,
        default_max_gen_toks=2048,
        metric_preferences=("accuracy",),
        notes="SC-TIR on AI-MO/aimo-validation-amc (83 AMC problems); output numina_results.json accuracy.",
    ),
    "livebench": BenchmarkSpec(
        name="livebench",
        display_name="LiveBench",
        backend="livebench",
        task="livebench",
        expected_n=None,
        default_max_gen_toks=4096,
        metric_preferences=("official_category_average",),
        notes="Full LiveBench (all 6 categories: coding/data_analysis/instruction_following/language/math/reasoning) via local jsonl + vLLM OpenAI API. Official aggregation: task mean, category mean, then overall category average from ground_truth_judgment.jsonl.",
    ),
    "live_code_bench": BenchmarkSpec(
        name="live_code_bench",
        display_name="LiveCodeBench",
        backend="evalscope",
        task="live_code_bench",
        expected_n=None,
        default_num_fewshot=0,
        default_max_gen_toks=4096,
        metric_preferences=("pass@1", "acc"),
        evalscope_dataset_args={
            "live_code_bench": {
                "dataset_id": "AI-ModelScope/code_generation_lite",
                "subset_list": ["release_latest"],
                "eval_split": "test",
            }
        },
        status="planned",
        requirements=("code execution sandbox",),
        notes=(
            "evalscope live_code_bench adapter; code-generation metric uses mean/pass@k aggregation. "
            "Disable DeepSeek base repetition_penalty/no_repeat_ngram on this bench; "
            "base stop_seqs are EOS-only (no User:/Assistant:)."
        ),
    ),
    "swe_bench_verified": BenchmarkSpec(
        name="swe_bench_verified",
        display_name="SWE-bench Verified",
        backend="evalscope",
        task="swe_bench_verified",
        expected_n=500,
        default_num_fewshot=0,
        default_max_gen_toks=8192,
        metric_preferences=("resolved",),
        evalscope_dataset_args={
            "swe_bench_verified": {
                "dataset_id": "princeton-nlp/SWE-bench_Verified",
                "eval_split": "test",
            }
        },
        status="planned_manual",
        requirements=("swebench==4.1.0", "docker", "repo cache", "agent harness"),
        notes="Agentic benchmark; generation and docker validation should be staged separately from simple model eval.",
    ),
}

ALIASES = {
    "mmlu-pro": "mmlu_pro",
    "mmlupro": "mmlu_pro",
    "mmlu_pro": "mmlu_pro",
    "gpqa_diamond": "gpqa",
    "math_500": "math500",
    "math-500": "math500",
    "humanevalplus": "humaneval",
    "humaneval+": "humaneval",
    "mbppplus": "mbpp",
    "mbpp+": "mbpp",
    "livecodebench": "live_code_bench",
    "live-code-bench": "live_code_bench",
    "lcb": "live_code_bench",
    "swebench_verified": "swe_bench_verified",
    "swe-bench-verified": "swe_bench_verified",
    "livebench_if": "livebench",
    "livebench_instruction_following": "livebench",
}


def canonical_name(name: str) -> str:
    key = name.strip().lower().replace(" ", "_")
    return ALIASES.get(key, key)


def get_spec(name: str) -> BenchmarkSpec:
    key = canonical_name(name)
    try:
        return BENCHMARK_SPECS[key]
    except KeyError as exc:
        known = ", ".join(sorted(BENCHMARK_SPECS))
        raise KeyError(f"unknown benchmark {name!r}; known: {known}") from exc


def evalscope_dataset_args_json(name: str) -> str:
    return json.dumps(get_spec(name).evalscope_dataset_args, ensure_ascii=False, separators=(",", ":"))


def main() -> None:
    ap = argparse.ArgumentParser(description="Print canonical benchmark metadata.")
    ap.add_argument("bench", nargs="?", help="benchmark name or alias")
    ap.add_argument("--field", choices=["name", "display_name", "backend", "task", "expected_n", "status"])
    ap.add_argument("--evalscope-dataset-args", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()

    if args.list:
        print("\n".join(sorted(BENCHMARK_SPECS)))
        return
    if not args.bench:
        ap.error("bench is required unless --list is used")
    spec = get_spec(args.bench)
    if args.evalscope_dataset_args:
        print(evalscope_dataset_args_json(args.bench))
        return
    if args.field:
        val = getattr(spec, args.field)
        print("" if val is None else val)
        return
    print(json.dumps(spec.to_jsonable(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    try:
        main()
    except KeyError as exc:
        print(str(exc), file=sys.stderr)
        sys.exit(2)
