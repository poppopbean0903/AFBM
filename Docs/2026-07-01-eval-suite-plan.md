# Three-Model Evaluation Suite Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build a repeatable evaluation suite for DeepSeek-MoE-16B, DeepSeek-V2-Lite, and Moonlight-16B-A3B, with normalized per-benchmark metrics and a single final table.

**Architecture:** Keep `Eval/eval_parallel.sh` as the benchmark launcher. Add a thin model-suite wrapper for one model, a three-model submitter for ModelArts jobs, and a backend-agnostic metrics aggregator that reads raw lm-eval/evalscope/EvalPlus/vLLM outputs into `final_metrics.csv` and `final_metrics.md`.

**Tech Stack:** Bash, Python standard library, lm-eval-harness, evalscope, EvalPlus, LiveBench, vLLM Ascend, ModelArts submit tooling.

---

## 2026-07-07 NuminaTest 接入与 smoke 验证

运行根目录: `logs/eval_runs/numina_smoke_20260707/`，聚合表 `logs/eval_runs/numina_smoke_20260707/final_metrics.md`。

### NuminaTest 定义
| 项 | 值 |
|---|---|
| 别名 | `numina` / NuminaTest |
| 后端 | `Eval/run_numina_eval.py` (SC-TIR, vLLM 单卡) |
| 数据集 | `AI-MO/aimo-validation-amc` (83 题, 离线缓存在 `Dataset/hf_dataset/datasets/AI-MO___aimo-validation-amc/`) |
| 指标 | `accuracy` = correct/total (答案 mod 1000 + 多数投票) |
| 官方 full 配置 | `NUMINA_NUM_SAMPLES=48`, `NUMINA_NUM_GENERATIONS=4`, `temperature=0.8` |
| 官方参考 (NuminaMath-7B-TIR, SC-TIR) | 内部 83 题 AMC validation ~60–65% ([AIMO blog](https://github.com/huggingface/blog/blob/main/winning-aimo-progress-prize.md)); AMC 2023 maj@64 = 31/40 |

### 本地 smoke (3 base 模型, 1 题 × M=2 × N=1)
| Model | 状态 | Smoke accuracy | 说明 |
|---|---|---:|---|
| DeepSeek-V2-Lite | ✅ | 0.00% | 端到端产出 `numina_results.json`; base 模型无 TIR 格式, 0% 属预期 |
| Moonlight-16B-A3B | ✅ | 0.00% | 同上 |
| DeepSeek-MoE-16B | ❌ | — | vLLM 0.7.3 Ascend: `fused_moe` TypeError (DeepseekForCausalLM MoE); 待 ModelArts 全量作业验证 |

### 本轮修复
1. `numina_eval.py`: 不再覆盖 caller 设置的 `ASCEND_RT_VISIBLE_DEVICES`; 按 config 自动 cap `max_model_len`; 加 `trust_remote_code` + `enforce_eager`。
2. `aggregate_metrics.py`: 新增 `parse_numina` 读取 `numina_results.json` → `accuracy`。
3. `eval_submit_three_models.sh`: 透传 `NUMINA_*` 环境变量。

### 2026-07-07 追加: ModelArts numina 失败修复
- **根因**: vLLM Ascend KV-cache `profile_run` 需 `libatb.so`，ModelArts 默认 `LD_LIBRARY_PATH` 未含 NNAL/ATB。
- **修复**: `Scripts/eval_offline_env.sh` 新增 `setup_vllm_npu_env()`（source `/usr/local/Ascend/nnal/atb/set_env.sh`），`eval_parallel.sh` 在 numina / vLLM server 启动前调用。
- **重提交**: `RUN_ID=three_model_numina_20260707_v2`

### 提交三模型 NuminaTest 全量作业
```bash
DRY_RUN=0 RUN_ID=three_model_numina_20260707 \
  BENCHES=numina EVAL_NPUS=0 FETCH_EVAL_DATASETS=0 VLLM_EVAL=0 \
  bash Scripts/eval_submit_three_models.sh
```
- 每模型 1 job, 单卡 SC-TIR (83 题 × M=48 × N=4); 数据集随 `AFBM/Dataset/hf_dataset` 代码包上传。
- DeepSeek-MoE-16B 若仍遇 `fused_moe` 错误需 vLLM Ascend 侧修复。

---

## 2026-07-03 执行状态更新 (DeepSeek-V2-Lite, 空闲物理卡 6/7 = 逻辑 2/3)

运行根目录: `logs/eval_debug_20260702/`，聚合表 `logs/eval_debug_20260702/final_metrics.md`。

### 现在可跑通 (已产出官方 metric)
| Benchmark | 状态 | 说明 |
|---|---|---|
| GSM8K / MMLU / MMLU-Pro / BBH / GLUE | ✅ | lm-eval 路径，此前已通 |
| GPQA Diamond | ✅ 新通过 | 数据集下载到本地缓存后解除阻塞；vLLM TP=2 出 `acc` |
| MATH500 | ✅ 新通过 | 同上 |
| LiveCodeBench | ✅ 新通过 | 数据集补全 + 修复上下文溢出；本地执行代码，**不需 docker** |
| HumanEval+ / MBPP+ | ⏸ 已暂停 (可断点续跑) | 生成链路正常，非 bug；base 模型逐题生成慢 (humaneval ~9h)。为给 LiveBench 腾双卡已 kill，样本保留在 shard 目录，续跑即接续 |
| LiveBench (全 6 类别) | ✅ 新接入 | 数据下载到 `data/live_bench/`；`eval_livebench.sh` 加 `--question-source jsonl`，`eval_parallel.sh` livebench 路径自动起 vLLM OpenAI server 用本地 jsonl 评测全部类别 (coding/data_analysis/instruction_following/language/math/reasoning)，规则判分不需 LLM judge/docker |

分数普遍为 0 属预期 (base 模型 + 小样本 smoke)，重点是端到端产出官方指标。

### 2026-07-03 追加变更
- **删除 TIME Math**: 从 `benchmark_specs.py` / `configs/three_model_eval_suite.json` / 集成计划中移除 (基准变体未定，无法实现)。
- **LiveBench Instruction Following → 全量 LiveBench**: 别名 `livebench_if` / `livebench_instruction_following` 现指向 `livebench`；配置与提交作业统一用全 6 类别。
- **提交三模型评测作业**: `Scripts/eval_submit_three_models.sh` 以 `BENCHES="gpqa math500 live_code_bench humaneval mbpp livebench"` (排除 lm-eval 五项与 docker 阻塞的 swe_bench) + `VLLM_EVAL=1` 提交 DeepSeek-V2-Lite / DeepSeek-MoE-16B / Moonlight-16B-A3B。

### 本轮修复的 3 个真实 bug
1. `Eval/eval_parallel.sh` `run_diagnostics`: base 模型 hit_max_tokens 触发 fail-fast 警告且 `EVAL_FAILFAST=0` 时，函数末句返回 1，在 `set -e` 下**误终止整个 suite** (导致后续 bench 不跑)。→ 末尾加 `return 0`。
2. `Eval/evalplus_shards.py`: HumanEval 任务 id 连续 (0..163) 形成单一 contiguous run，原逻辑只在段间切分 → 永远只分 1 片、浪费其余 NPU。→ 打包前按 `target` 预拆长段 (稀疏 MBPP 回归测试仍通过)。
3. `Eval/eval_parallel.sh` `VLLM_MAX_MODEL_LEN` 默认 4096 对 LiveCodeBench (`max_gen_toks=4096` + prompt) 必然触发 vLLM 400 "maximum context length"。→ 默认改为 16384。

### 环境硬阻塞 (本机/本容器无法跑通，需外部支持)
- **SWE-bench Verified**: 本环境是**无特权 K8s 容器** (`/.dockerenv`、cgroup=`kubepods`、`CapEff=0`)。可 passwordless `sudo` + `yum/dnf` 装 docker **客户端**，但 `dockerd` 需 privileged/CAP_SYS_ADMIN，本容器零 capabilities，**Docker daemon 无法运行** → 官方 Verified 不可执行。需换 Docker-capable 主机或特权容器。
- ~~**LiveBench**~~ → 已解除: 数据已下载至 `AFBM/Eval/LiveBench/livebench/data/live_bench/` (全 6 类别 1436 题)，离线 jsonl + vLLM 链路已接入并 smoke 通过。
- ~~**TIME Math**~~ → 已删除 (见上)。

## Current Failures And Root Causes

- GPQA Diamond, MATH500, LiveCodeBench: failed before inference because ModelScope dataset downloads timed out for `AI-ModelScope/gpqa_diamond`, `AI-ModelScope/MATH-500`, and `AI-ModelScope/code_generation_lite`.
- HumanEval+ and MBPP+: 10-sample generation succeeded, but official `evalplus.evaluate` rejects partial sample files with `Missing problems in samples`; official pass@1 requires full datasets.
- LiveBench Instruction Following: current runner was invoked without `PYTHONPATH` and treated a local HF checkpoint path as an API model. LiveBench should use vLLM/OpenAI API with `--api-base`.
- SWE-bench Verified: current environment has no `swebench` package and no `docker` command. This benchmark is agentic and cannot be run as a simple model forward pass.
- TIME Math: exact dataset/repo/metric is not pinned.
- Distributed lm-eval: accelerate DP path exists, but test failed with rank-level OOM under current NPU occupancy/mapping.

## Files

- Create: `Eval/aggregate_metrics.py`  
  Reads a run root containing per-model benchmark result directories and writes normalized `metrics.json`, `final_metrics.csv`, and `final_metrics.md`.
- Create: `Eval/check_eval_readiness.py`  
  Checks installed packages, Docker, local ModelScope dataset cache, model paths, and NPU availability. Writes `readiness_report.md/json`.
- Create: `Eval/configs/three_model_eval_suite.json`  
  Default three-model suite configuration.
- Create: `Scripts/eval_model_suite.sh`  
  Runs one local checkpoint through selected benchmarks and invokes the aggregator for that model.
- Create: `Scripts/eval_submit_three_models.sh`  
  Submits or dry-runs three ModelArts evaluation jobs. Defaults to `DRY_RUN=1`.
- Create: `Scripts/eval_prepare_dependencies.sh`  
  Downloads/checks ModelScope datasets and optionally installs SWE-bench package.
- Modify: `Eval/eval_livebench.sh`  
  Add `PYTHONPATH`, `LIVEBENCH_API_BASE`, `LIVEBENCH_BENCH_NAME`, `LIVEBENCH_QUESTION_BEGIN`, and `LIVEBENCH_QUESTION_END` support.

## Tasks

### Task 1: Implement Normalized Metrics Aggregation

- [x] Add `Eval/aggregate_metrics.py`.
- [x] Support lm-eval `results_*.json`, evalscope report JSON, EvalPlus full/partial sample detection, vLLM direct smoke, and failure logs.
- [x] Emit one `metrics.json` per benchmark directory and one cross-model `final_metrics.csv/md`.
- [x] Validate on `logs/eval_smoke_deepseek_v2_lite_20260630`.

### Task 2: Implement Readiness Checks

- [x] Add `Eval/check_eval_readiness.py`.
- [x] Check package imports: `lm_eval`, `evalscope`, `evalplus`, `vllm`, `vllm_ascend`, `swebench`.
- [x] Check `docker --version`.
- [x] Check dataset cache paths for ModelScope datasets.
- [x] Check three model paths and tokenizer/config files.
- [x] Emit `readiness_report.md/json` listing automatic fixes and required external help.

### Task 3: Implement One-Model Suite Runner

- [x] Add `Scripts/eval_model_suite.sh`.
- [x] Inputs: `EVAL_MODEL`, `MODEL_NAME`, `RUN_ROOT`, `BENCHES`, `EVAL_NPUS`, `LM_EVAL_LIMIT`, `EVALSCOPE_LIMIT`, `VLLM_EVAL`.
- [x] Call `Eval/eval_parallel.sh` and write results under `RUN_ROOT/<MODEL_NAME>/`.
- [x] Run `Eval/aggregate_metrics.py --run-root "$RUN_ROOT"` after each model.

### Task 4: Implement Three-Model Submitter

- [x] Add `Eval/configs/three_model_eval_suite.json`.
- [x] Add `Scripts/eval_submit_three_models.sh`.
- [x] Default to `DRY_RUN=1`; `DRY_RUN=0` submits jobs through `submit_training/modelarts_assign_tasks.py`.
- [x] Use local checkpoint paths directly after optional `ma_fetch_model_ckpt.sh`; pass `ARCH=ds/ds_v2_lite/kimi` per model for ModelArts fresh jobs.
- [x] Produce one job per model to avoid cross-model NPU contention.

### Task 5: LiveBench Script Fix

- [x] Modify `Eval/eval_livebench.sh` to set `PYTHONPATH`.
- [x] If `LIVEBENCH_API_BASE` is set, pass `--api-base` and model id to LiveBench.
- [x] Support `LIVEBENCH_BENCH_NAME`, `LIVEBENCH_QUESTION_BEGIN`, `LIVEBENCH_QUESTION_END`, and `LIVEBENCH_RELEASE`.

### Task 6: Verification

- [x] Run `bash -n` on new/modified shell scripts.
- [x] Run `python3 -m py_compile` on new Python scripts.
- [x] Run aggregator on existing smoke logs and verify it writes `final_metrics.csv/md`.
- [x] Run readiness check and verify it reports the expected external blockers.
- [x] Dry-run three ModelArts submission commands and verify model-specific `ARCH` values.

## Verification Artifacts

- Readiness report: `logs/eval_readiness_20260701/readiness_report.md`
- Historical smoke aggregation: `logs/eval_smoke_deepseek_v2_lite_20260630/final_metrics.md`
- Three-model submission dry-run command:
  `DRY_RUN=1 RUN_ID=three_model_eval_dryrun_20260701 BENCHES='gsm8k mmlu mmlu_pro bbh glue' LM_EVAL_LIMIT=10 EVAL_NPUS=0 bash Scripts/eval_submit_three_models.sh`

## External Help Needed

- ~~Manual dataset download for MATH-500 / gpqa_diamond / code_generation_lite~~ → 已于 2026-07-01/03 下载到 `~/.cache/modelscope/hub/datasets/AI-ModelScope/`，GPQA/MATH500/LiveCodeBench 已跑通 (见顶部 2026-07-03 更新)。
- SWE-bench Verified needs a Docker-capable environment and `swebench==4.1.0`. → 本容器 `CapEff=0` 无特权，dockerd 无法运行；需换 Docker-capable 主机或特权容器。
- TIME Math needs the exact benchmark repo/dataset and metric definition. (仍未定)
- Full EvalPlus pass@1 needs enough NPU time for complete HumanEval+/MBPP+ generation, not only 10 samples. → 双卡分片已在跑 (evalplus_shards 稠密切分 bug 已修)，完成后 `final_metrics.md` 出真实 pass@1。
- LiveBench 问题数据 (`livebench/*`) 只在 HuggingFace，需在有 HF 访问的机器 `python download_questions.py` 后把 `data/live_bench/` 拷回本机。
