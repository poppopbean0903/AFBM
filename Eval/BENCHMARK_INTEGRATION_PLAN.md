# Evaluation Refactor And Benchmark Integration Plan

## Current Alignment Rules

- `Eval/benchmark_specs.py` is the canonical registry for task name, backend, official dataset args, few-shot default, generation length, expected sample count, and metric preference.
- `Eval/eval_policy.py` consumes the registry and model type only. It validates SFT chat templates but does not mutate model files during evaluation.
- `Eval/eval_parallel.sh` should dispatch through the registry and avoid per-benchmark dataset-id overrides unless explicitly requested by environment variables.
- `collect_table1_results.py` is the canonical score collector. If diagnostics mark a run as failed, the score must be treated as missing.

## Implemented / Cleaned Now

- GSM8K: lm-eval `gsm8k`, official 5-shot direct prompt, report `exact_match,flexible-extract` first.
- MMLU: lm-eval `mmlu`, report accuracy.
- MMLU-Pro: lm-eval `mmlu_pro`, preserve official CoT prompt, generation kwargs, and custom extraction.
- BBH: lm-eval `bbh`, preserve official 3-shot CoT and `max_gen_toks=1024`.
- MATH500: evalscope `math_500`, official dataset id `AI-ModelScope/MATH-500`, 0-shot CoT prompt with final answer in `\boxed{}`.
- GPQA Diamond: evalscope `gpqa_diamond`, official dataset id `AI-ModelScope/gpqa_diamond`, train split, CoT single-answer prompt.
- HumanEval+/MBPP+: EvalPlus generation and evaluation; MBPP shards are based on actual sparse task ids, not a dense `0..378` range.
- LiveBench: local official runner output is aggregated from `ground_truth_judgment.jsonl` as task mean, category mean, then overall category average.

## Next Benchmarks

### General / Knowledge

1. MMLU-Pro
   - Already wired through lm-eval as `mmlu_pro`.
   - Full-run check: confirm `n=12032` and metric key `exact_match,custom-extract` appears.

2. GPQA Diamond
   - Already wired through evalscope as `gpqa_diamond`.
   - Full-run check: confirm `n=198`; if mirror data is needed, add an explicit mirror flag rather than changing default dataset id.

### Math

1. GSM8K
   - Already wired through lm-eval as `gsm8k`.
   - Use official direct-answer 5-shot by default. Add `gsm8k_cot` as a separate spec only if the paper/table explicitly requires CoT.

2. MATH500
   - Already wired through evalscope as `math_500`.
   - Keep data-parallel sharding for Ascend, but do not change the official prompt, few-shot, dataset id, or extraction.

3. TIME math
   - Blocked until the exact benchmark is pinned. Add a new spec only after deciding the dataset source, split, prompt, extraction, and expected sample count.

### Code

1. EvalPlus
   - HumanEval+ and MBPP+ are wired.
   - Required validation: generated sample count equals official task count; `evalplus.evaluate` failure must fail the benchmark.

2. LiveCodeBench
   - Add `live_code_bench` via evalscope with dataset id `AI-ModelScope/code_generation_lite`, subset `release_latest`, split `test`.
   - Needs a code execution sandbox policy and pass@k reporting in `collect_table1_results.py` before adding to paper tables.

### Instruction Following

1. LiveBench Instruction Following
   - Reuse the local LiveBench runner, restricted to category `instruction_following`.
   - Collector should keep the same official category/task aggregation. Add a separate table column only if the paper reports it separately from full LiveBench.

### Agent

1. SWE-bench Verified
   - Use evalscope `swe_bench_verified` with dataset id `princeton-nlp/SWE-bench_Verified`.
   - Requires `swebench==4.1.0`, Docker, repo/image caches, and an agent harness. Treat it as a staged agent evaluation, not a simple text-generation benchmark.
   - Store model patch predictions separately from docker validation reports; final metric is resolved percentage over 500 verified tasks.

## Smoke-To-Full Gates

- Every benchmark must have a smoke run that writes valid raw outputs and a collector-readable metric.
- Full runs must check expected sample count where the official count is known.
- Any first-N diagnostics failure, zero merged samples, missing EvalPlus evaluation JSON, or LiveBench missing `ground_truth_judgment.jsonl` should make the score missing rather than silently reporting zero or stale values.
