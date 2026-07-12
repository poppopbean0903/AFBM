# AFBM — MoE 路由算法的训练与评测框架

面向 MoE 研究：对预训练 MoE 模型做 **LoRA 微调**（8 种路由算法），并在一组 **下游 benchmark** 上评测。配置驱动（YAML + `--set` 覆盖），架构与算法解耦，便于切换架构、扫超参、快速调试。支持华为 Ascend NPU + ModelArts 分布式训练/评测。

## 算法 × 架构

| 算法 (`model_type`) | 说明 | ds_v2_lite (V2-Lite) | ds (V1) | kimi (Moonlight) |
|---|---|:--:|:--:|:--:|
| `DeepSeekV2_AFBM`   | variance + ortho 辅助损失（论文方法） | ✅ | base | base |
| `DeepSeekV2_ASAMR`  | 专家 SAM 式扰动（朝 weak center） | ✅ | TODO | TODO |
| `DeepSeekV2_AWR`    | 由专家 `gate_proj` 权重派生路由（无独立 router） | ✅ | TODO | TODO |
| `DeepSeekV2_ASAMWR` | AWR 路由 + ASAMR 扰动 | ✅ | TODO | TODO |
| `DeepSeekV2_AuxLoss`  | Switch 负载均衡辅助损失 `α·N·Σ f_i·P_i` | ✅ | TODO | TODO |
| `DeepSeekV2_GShard`   | top-2 门控 + 专家容量(溢出丢弃) + GShard aux | ✅ | TODO | TODO |
| `DeepSeekV2_STMoE`    | router z-loss + aux loss + router dropout（稳定化） | ✅ | TODO | TODO |
| `DeepSeekV2_LossFree` | 偏置选择负载均衡，无辅助损失（aux-loss-free） | ✅ | TODO | TODO |

- **✅ = 已实现**；`ds_v2_lite` 是完整参考实现。
- `ds` / `kimi` 当前仅有 base 架构（`modeling_deepseek.py` + `config.json`），算法适配器为扩展点（见末节）。

## 算法原理（摘要）

- **AFBM**：在标准 gating 上叠加 variance + 正交性辅助损失，促进专家特化（即论文方法）。逻辑内嵌于 `Model/ds_v2_lite/modeling_deepseek.py`。
- **ASAMR**：训练时对被激活的专家参数施加朝 "weak center"（弱专家加权中心）方向的 SAM 扰动，提升泛化；`backward` 后需 `restore` 还原参数。weak center 模式：`tokenwise_top2k` / `batch_accum_top2k` / `activation_count_*`。关键超参 `asamr_rho`（扰动幅度 ρ）、`asamr_tau`（正则常数 τ）。
- **AWR**：路由向量直接取各专家 `gate_proj.weight` 的行均值，路由全程 `no_grad`（不训练独立 router、不反传）；可选 cosine 相似度、L2 归一化、温度 `router_temperature`、以及 LossFree 负载均衡。
- **ASAMWR**：AWR 的权重派生路由 + ASAMR 的专家扰动组合。
- **AuxLoss**：标准学习型 router + Switch Transformer 负载均衡辅助损失（支持 `seq_aux`）。
- **GShard**：忠于官方的 top-2 门控，`second_expert_policy`(all/sampling/random) + 专家容量 `capacity_factor`（溢出 token 丢弃），GShard 负载均衡损失 `α·E·Σ me_i·ce_i`。
- **STMoE**：训练稳定化，router z-loss `z_coef·mean(logsumexp(logits)²)` + 负载均衡 aux loss + `router_dropout`。
- **LossFree**：每专家偏置仅用于 top-k 选择（门控权重仍用原始 score），按 `bias_i += u·sign(avg−count_i)` 更新，无辅助损失。

## 目录结构

```
AFBM/
├── config/                       # 各算法 YAML 配置 (DeepSeekV2Lite_*.yaml)
├── Model/
│   ├── _algorithms/              # 架构无关算法核 (AWR 路由 / ASAMR 扰动), 供新架构 adapter 复用
│   ├── ds_v2_lite/               # DeepSeek-V2-Lite: 完整实现 (参考范式)
│   │   ├── base.py               #   纯架构共享件 (BaseDeepseekMoE / gate 基类)
│   │   ├── configuration_deepseek.py  #   base + 各算法 config
│   │   ├── modeling_deepseek.py  #   base 架构 + AFBM
│   │   ├── AWR.py / ASAMR.py / ASAMWR.py  #   算法适配器
│   │   └── __init__.py           #   MODEL_REGISTRY / get_model_class
│   ├── ds/                       # DeepSeek-V1 (base-only)
│   ├── kimi/                     # Moonlight-16B-A3B (base-only)
│   └── README.md                 # 架构/算法约定 + 新架构接入指引
├── Scripts/
│   ├── Train/{batch_train.py, train_ddp.sh, sweep.sh, zero_stage3_config.json}
│   ├── debug.sh                  # 单卡 微调→(可选 LoRA 合并)→轻量评测
│   ├── Inference/{lora_merge.py, batch_lora_merge.py, batch_vllm_infer.py, merge.sh}
│   └── Eval/evaluate.py          # c4 PPL 评测 (走 registry)
├── Eval/                         # benchmark 评测框架 (算法无关, 吃模型路径)
│   ├── eval_benchmark.sh         #   lm_eval + EvalPlus + EvalScope
│   ├── eval_livebench.sh         #   LiveBench (coding/math/reasoning)
│   ├── eval_numina.sh + run_numina_eval.py   # AMC/AIME 数学
│   ├── install_eval_fram.sh      #   评测框架安装
│   └── LiveBench/ NUMINA/ aimo-progress-prize/
├── Dataset/                      # 训练/评测数据 (用户自备, 见下)
├── Investigation/                # MoE 子空间/路由机制分析实验
├── Process_Results/              # 评测结果汇总表
├── submit_training/              # ModelArts 训练/评测任务提交
├── Docs/                         # 实验管理、评测、监控文档
└── Scripts/                      # 训练、推理、评测、OBS 同步脚本
```

## 准备

环境：NPU + `torch_npu`，DeepSpeed，transformers，peft；评测框架见 `Eval/install_eval_fram.sh`（lm-eval / evalplus / evalscope）。

模型权重（自行从 HF 下载，放到 `Models/<name>/`）：
[DeepSeek-V2-Lite](https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite)、
[deepseek-moe-16b](https://huggingface.co/deepseek-ai/deepseek-moe-16b-chat)、
[Moonlight-16B-A3B](https://huggingface.co/moonshotai/Moonlight-16B-A3B)。

> **drop-in 替换**：下载后，用本仓库 `Model/<arch>/{config.json, modeling_deepseek.py}` 覆盖所下载模型目录中的同名文件，以绕过远程代码的 NPU 兼容问题、并启用本地算法逻辑。

数据：`batch_train.py` 默认 `--data_source json --datasets flan,numina,glue`，从 `Dataset/json_dataset` / `Dataset/hf_dataset` 读取；也支持 `mixed_dataset` 混合数据（`balanced_20k/50k/150k/300k` 等，见 `Docs/experiment_management.md`）。评测脚本用 `Dataset/hf_dataset` 作为 HF 缓存根。**大文件（>50MB）已在 `.gitignore` 中排除，需自行准备。**

## 训练

配置驱动：选 `config/DeepSeekV2Lite_<ALGO>.yaml`，用 `--set k=v` 覆盖任意字段（点号路径，如 `model_config.asamr_rho`、`training_config.lr`）。

```bash
# 多卡 DDP + DeepSpeed ZeRO-3 (默认 8 卡)
NPROC_PER_NODE=8 bash Scripts/Train/train_ddp.sh    # 注: 在脚本里补上 --config 指定算法

# 直接调用 (单条命令, 覆盖超参)
torchrun --nnodes=1 --nproc-per-node=8 Scripts/Train/batch_train.py \
  --config config/DeepSeekV2Lite_ASAMWR.yaml \
  --data_source json --datasets flan,numina,glue \
  --deepspeed Scripts/Train/zero_stage3_config.json \
  --set model_config.asamr_rho=0.01 --set training_config.lr=5e-5
```

输出：`SavedModels/<model_name>-<model_type>/<ref>/saved_model_<timestamp>/`（目录名含算法，便于追溯）。

### 扫超参

```bash
CONFIG=../../config/DeepSeekV2Lite_ASAMWR.yaml \
SWEEP_KEY=model_config.asamr_rho SWEEP_VALUES="0.005 0.01 0.02" \
NPROC_PER_NODE=8 bash Scripts/Train/sweep.sh
# 每个取值写入 ref=sweep_<key><value>, 输出目录区分
```

### 调试（微调 + 评测一条龙）

```bash
ARCH=ds_v2_lite ALGO=DeepSeekV2_ASAMWR MODEL_PATH=Models/DeepSeek-V2-Lite \
ASAMR_RHO=0.01 LR=1e-4 EPOCHS=1 BATCH=1 DATASETS=glue \
EVAL_TASKS=gsm8k EVAL_LIMIT=20 TRAIN_NPU=0 EVAL_NPU=0 \
bash Scripts/debug.sh
# 单卡小规模训练 → 若为 LoRA 自动合并 → lm_eval 限样本快速评测
```

可配置项（环境变量）：`ARCH / ALGO / MODEL_PATH / ASAMR_RHO / ASAMR_TAU / LR / EPOCHS / BATCH / GRAD_ACC / MAX_LEN / DATASETS / REF / TRAIN_NPU / EVAL_NPU / DO_MERGE / EVAL_TASKS / EVAL_LIMIT`。

### 切换 算法 × 架构 × 超参

- **算法**：换 `--config`（或 `--set model_type=...`）。
- **架构**：`--set architecture=ds_v2_lite|ds|kimi`（默认 `ds_v2_lite`）。`batch_train.py` 据此从 `Model/<arch>` 动态加载 base 与算法模块——切换架构=改 config，不改代码（`ds`/`kimi` 的算法适配器尚未实现，选用会给出明确报错）。
- **超参**：`--set` 任意 `model_config.* / training_config.*`。

## 推理

```bash
# 1) 若用 LoRA 微调, 先合并到 base
BASE_MODEL_DIR=Models/DeepSeek-V2-Lite \
LORA_MODEL_DIR=SavedModels/.../saved_model_xxx \
MERGED_MODEL_DIR=Models/merged_xxx \
python Scripts/Inference/lora_merge.py           # 或 bash Scripts/Inference/merge.sh

# 2) vLLM 批量推理
python Scripts/Inference/batch_vllm_infer.py
```

## 评测（算法无关，按模型路径加载）

| 工具 | benchmark | 入口 |
|---|---|---|
| lm-eval | GSM8K, MMLU, MMLU-Pro, BBH, GLUE | `Eval/eval_benchmark.sh` |
| EvalPlus | HumanEval+, MBPP+（strict pass@k） | `Eval/eval_benchmark.sh` |
| EvalScope | GPQA, Math500（可选 mmlu_pro/livebench/numina） | `Eval/eval_benchmark.sh` |
| LiveBench | coding / math / reasoning | `Eval/eval_livebench.sh` |
| Numina | AMC / AIME（aimo-validation） | `Eval/eval_numina.sh` + `run_numina_eval.py` |
| c4 PPL | perplexity（走 `get_model_class`） | `Scripts/Eval/evaluate.py` |

```bash
# 一站式表格 benchmark: 参数 = <npu_id> <model_path>
bash Eval/eval_benchmark.sh 0 Models/merged_xxx

# LiveBench
bash Eval/eval_livebench.sh 0 Models/merged_xxx

# Numina (AMC/AIME); 在脚本内或命令行设置 MODEL_PATH
bash Eval/eval_numina.sh 0

# c4 困惑度 (用算法 registry 直接实例化对应模型类)
python Scripts/Eval/evaluate.py --checkpoint_path SavedModels/.../saved_model_xxx \
  --config config/DeepSeekV2Lite_ASAMWR.yaml
```

> **注意（AWR / ASAMWR 的 checkpoint 评测）**：`lm_eval` / `evalplus` / `evalscope` 用 `AutoModel` 按模型路径加载，非标准路由逻辑需序列化进 checkpoint 的 `modeling_deepseek.py`（按"drop-in 替换"将本仓库的 modeling 放入模型目录）。`Scripts/Eval/evaluate.py` 则直接走 registry 实例化算法模型类，无此前提。

## 给新架构加算法（扩展点）

`Model/ds_v2_lite` 为参考范式，`Model/_algorithms/` 提供架构无关核：

1. 在 `Model/<arch>/` 准备 `base.py` + `configuration_deepseek.py`（base config + 各算法 config 子类），`modeling_deepseek.py` 保持算法无关。
2. 新增 `Model/<arch>/<ALGO>.py`：继承该架构 MoE，复用共享核——
   - AWR 路由：`self.gate = AdaptiveWeightRouter(config, layer_idx)`；
   - ASAMR 扰动：混入 `ASAMRPerturbationMixin` 并设置 `asamr_*` 属性。
   仅写该架构特有的接线（MoE/MLP 结构、forward）。
3. 在 `Model/<arch>/__init__.py` 注册：`MODEL_REGISTRY["<Arch>_<ALGO>"] = (ConfigCls, ForCausalLMCls)`，并提供 `get_model_class`。

随后即可 `--set architecture=<arch> --set model_type=<Arch>_<ALGO>` 使用，无需改训练脚本。

## ModelArts 分布式训练/评测

```bash
# 提交分布式训练
bash submit_training/run_training_train_dist.sh config/DeepSeekV2Lite_AFBM.yaml

# 批量提交评测
bash submit_training/submit_eval_groups.sh

# 从 OBS 拉取 checkpoint 本地评测
bash submit_training/run_eval_from_obs.sh
```

命名规范、OBS 路径、TensorBoard 监控见 `Docs/experiment_management.md` 与 `Docs/tensorboard_and_modelarts_monitoring.md`。

## Investigation（路由机制分析）

`Investigation/` 包含 MoE 专家子空间几何分析、路由-激活对齐、反事实路由等实验。入口索引：`Investigation/results/INDEX.md`；论文候选图：`Investigation/results/curated/paper_figures/`。

```bash
python Investigation/scripts/curate_results.py --results-root Investigation/results
python Investigation/scripts/make_paper_figures.py --results-root Investigation/results
```

## 结果汇总

`Process_Results/tables/` 存放跨模型评测汇总（`eval_results.csv`、`table1_results.csv`）。
