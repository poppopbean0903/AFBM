---
name: MoE Routing Investigation
overview: 在 AFBM/Investigation 下新建模块化 inference-time routing intervention 框架，对冻结的 DeepSeek-V2-Lite 在指定 MoE 层用层间信号 rerank/bias router 候选专家；候选范围支持 top_m / all_experts 两种 scope；评估保留 WikiText PPL + MMLU + GSM8K。
todos:
  - id: scaffold
    content: 创建 AFBM/Investigation/ 目录骨架与 subspace.py（QR 投影 precompute）
    status: completed
  - id: signals
    content: 实现 5 类 inter-layer signal + norm 节点 signal，注册表可扩展
    status: completed
  - id: intervention
    content: 实现 intervention.py + routing_modes.py（4 种 mode）+ candidate_scope（top_m / all_experts）双路径
    status: completed
  - id: stats
    content: 实现 stats.py 路由统计收集与 jsonl/csv 输出 + summary table
    status: completed
  - id: ppl-eval
    content: 实现 ppl_eval.py（WikiText PPL，复用 evaluate.py 加载模式）
    status: completed
  - id: lm-eval
    content: 实现 lm_eval_wrapper.py 注册自定义 model，MMLU + GSM8K accuracy eval
    status: completed
  - id: cli
    content: 实现 run_experiment.py CLI + run_experiment.sh 示例 sweep 脚本
    status: completed
isProject: false
---

# DeepSeek-V2-Lite 层间信号 Routing Intervention 实验

## 背景与约束

- 模型：**原始 DeepSeek-V2-Lite**（`deepseek-ai/DeepSeek-V2-Lite` 或 [`../Models/DeepSeek-V2-Lite`](AFBM/Models/DeepSeek-V2-Lite)）
- 参数冻结，runtime monkey-patch，**不修改** [`modeling_deepseek.py`](AFBM/Model/ds_v2_lite/modeling_deepseek.py)
- MoE 配置：27 层，layer 1–26 为 MoE（`first_k_dense_replace=1`），64 routed experts，top-6
- 参考现有 patch 模式：[`batch_train.apply_custom_routing`](AFBM/Scripts/Train/batch_train.py) 替换 `moe.forward`

## 架构总览

```mermaid
flowchart TD
    loadModel[Load DeepseekV2ForCausalLM frozen]
    buildProj[Precompute RouterSubspace per layer]
    patchMoE[Patch MoE.forward at intervene_layer]
    forward[Forward pass]
    scopeSwitch{candidate_scope}
    baseRouter[Base router scores]
    topM[Forward top_m candidates]
    allExp[Forward all 64 experts]
    signals[Compute inter-layer signals]
    rerank[Apply routing mode]
    moeInfer[moe_infer with final top_k]
    metrics[Collect stats + eval metrics]

    loadModel --> buildProj --> patchMoE --> forward
    forward --> baseRouter --> scopeSwitch
    scopeSwitch -->|top_m| topM --> signals
    scopeSwitch -->|all_experts| allExp --> signals
    signals --> rerank --> moeInfer --> metrics
```

## 目录结构（新建 `AFBM/Investigation/`）

```
Investigation/
├── __init__.py
├── subspace.py              # router-visible / blind 投影
├── intervention.py          # MoE forward patch + RoutingContext
├── routing_modes.py         # baseline / rerank / base+signal / norm routing
├── stats.py                 # overlap, entropy, signal mean/var, runtime
├── signals/
│   ├── __init__.py          # SIGNAL_REGISTRY
│   ├── base.py              # SignalFn protocol
│   ├── control.py           # next_control_energy, control_writing_delta
│   ├── content.py           # blind_content_preservation
│   ├── router.py            # next_router_confidence, next_router_cosine
│   ├── composite.py         # balanced_handoff
│   └── norm.py              # expert_output_norm (+ 内部节点变体)
├── eval/
│   ├── ppl_eval.py          # WikiText/C4 NLL/PPL（复用 evaluate.py 模式）
│   └── lm_eval_wrapper.py   # 注册 lm_eval 自定义 model
├── run_experiment.py        # 主 CLI
├── run_experiment.sh        # NPU 环境 + 示例 sweep
└── results/                 # csv/jsonl 输出
```

## 核心实现

### 1. Router subspace 投影 [`subspace.py`]

对每层 gate weight `R_l ∈ R^{64×2048}`（即 [`MoEGate.weight`](AFBM/Model/ds_v2_lite/modeling_deepseek.py)）：

- 用 **QR/SVD** 对 `R_{l+1}` 行向量正交化，得 `Q_vis`（rank ≤ 64）
- `P_vis = Q_vis @ Q_vis^T`，`P_blind = I - P_vis`
- 同理为 `R_l` 构造 `P_blind_l`
- 模型加载后一次性 precompute 并缓存到 CPU/GPU；intervention 层 `l=26` 时跳过依赖 `R_{l+1}` 的信号

### 2. 候选 expert 范围 [`candidate_scope`] — 与 routing mode 正交

全局 CLI 参数 **`--candidate_scope {top_m, all_experts}`**，所有非 baseline mode 共用同一套切换逻辑；结果记录中必须有 **`candidate_scope`** 字段，summary table 按此分组对比。

| `candidate_scope` | 行为 | 额外 expert forward 次数/token |
|-------------------|------|-------------------------------|
| `top_m`（默认） | router 取 base top_m → 仅对这 m 个 expert 前向得 `u_e` → 算 signal → rerank/bias 取 top_k | m（默认 16） |
| `all_experts` | 对全部 64 个 expert 前向得 `u_e` → 算 signal → 取 top_k（router score 仍可用于 base_plus_signal 的 base 项） | 64 |

实现要点：
- 两种路径封装为 `forward_candidates(h, experts, candidate_idx)`，`candidate_idx` 为 `[T,m]` 或 `[T,64]`
- **`baseline`** 不受 scope 影响（始终走原始 router，不额外前向）
- sweep 时 **每个 routing mode 在两种 scope 下各跑一遍**，保证对比公平：同一 mode 下比较的是"只从 top_m 选" vs "跑了全部专家"

```python
# 伪代码 — h 为 post_attention_layernorm 后的 MoE 输入
h_flat = hidden_states.view(-1, D)
logits = h_flat @ R_l.T
scores = softmax(logits)

if candidate_scope == "top_m":
    cand_idx = topk(scores, m).indices          # [T, m]
else:  # all_experts
    cand_idx = arange(64).expand(T, -1)         # [T, 64]

U = batched_expert_forward(h_flat, experts, cand_idx)  # [T, |cand|, D]
Z = h_flat.unsqueeze(1) + U
signal_scores = signal_fn(h_flat, U, Z, cand_idx, ctx)
final_idx, final_weight = apply_routing_mode(scores, cand_idx, signal_scores, ...)
y = moe_infer(h_flat, final_idx, final_weight) + shared_experts(identity)
```

### 3. Routing modes [`routing_modes.py`]

与 `candidate_scope` **解耦**的 4 种 mode：

- **baseline**：原始 router，无 intervention
- **base_topm_signal_rerank**：在候选集内按 normalized signal 取 top_k
- **base_plus_signal**：`final = base_router_score + alpha * zscore(signal)`，alpha ∈ {0.1, 0.3, 0.5}
- **expert_output_norm**：在候选集内按 expert 激活范数取 top_k（支持 norm 节点：`xW_g`, `xW_p`, `SiLU(xW_g)`, `SiLU⊙`, `final_output`，参考论文 Table 1）

> 原先 mode 4 的 `norm_topm` / `norm_all` 合并为单一 `expert_output_norm` mode + `candidate_scope` 控制候选范围。

Norm 节点实现：对 SwiGLU expert 分步 hook 或 inline 计算各中间态 L2 norm。

### 4. Signal 注册表 [`signals/`]

| Signal | 公式（per candidate e） |
|--------|------------------------|
| `next_control_energy` | `\|P_vis^{l+1} z_e\|^2 / \|z_e\|^2` |
| `control_writing_delta` | `\|P_vis^{l+1} u_e\|^2 / \|u_e\|^2` |
| `blind_content_preservation` | `cos(P_blind^l h, P_blind^{l+1} z_e)` |
| `next_router_confidence` | `max softmax(R_{l+1} z_e)` 或 `-entropy` |
| `next_router_cosine` | `max_e cos(z_e, R_{l+1}[e])` |
| `balanced_handoff` | `w1*control_writing + w2*blind_preservation - w3*next_router_entropy` |

新增 signal 只需：实现 `(h, U, Z, ctx) -> [T, m]` 并 `@register_signal("name")`。

### 5. 统计收集 [`stats.py`]

每次 forward 在 intervention 层累积（eval 结束聚合）：

- `route_topk_overlap`：final top-k 与 baseline top-k 的 Jaccard / overlap ratio
- `expert_load_entropy`：`-Σ p_i log p_i`（p_i = expert 被选频率）
- `active_expert_count`：unique experts used
- `signal_mean`, `signal_var`
- `runtime_sec`

### 6. 评估方案 — 三轨 benchmark

| 轨道 | Benchmark | 指标 | 集成方式 |
|------|-----------|------|----------|
| PPL | WikiText-2 raw（或 C4 val subset） | NLL / PPL | HF Trainer，[`evaluate.py`](AFBM/Scripts/Eval/evaluate.py) 模式 |
| Accuracy | **MMLU (5-shot)** | `acc` / `acc_norm` | lm_eval `--tasks mmlu --num_fewshot 5` |
| Accuracy | **GSM8K** | `exact_match` | lm_eval `--tasks gsm8k` |

三者共用同一 `lm_eval_wrapper`（MMLU + GSM8K）和同一 intervention patch；PPL 走独立 `ppl_eval.py`。

- 注册 `lm_eval` wrapper（参考 [`STAR/evaluation/lm_harness_eval.py`](AFBM/STAR/evaluation/lm_harness_eval.py)），load 后 `apply_routing_intervention(model, cfg)`
- 统一参数：`batch_size=1`，`attn_implementation=eager`
- exploration sweep 建议 `--limit 100`（MMLU/GSM8K）；PPL 用 `--max_samples 500`
- 正式对比再跑全量

```bash
# lm_eval 示例（MMLU / GSM8K 仅改 --tasks）
lm_eval --model ds_v2_intervention \
  --tasks mmlu,gsm8k \
  --num_fewshot 5 \
  --batch_size 1 \
  --limit 100 \
  --device npu:0
```

### 7. 主 CLI [`run_experiment.py`]

```bash
python Investigation/run_experiment.py \
  --model_path ../Models/DeepSeek-V2-Lite \
  --intervene_layer 8 \
  --routing_mode base_topm_signal_rerank \
  --candidate_scope top_m \
  --signal next_control_energy \
  --top_m 16 --top_k 6 \
  --alpha 0.3 \
  --eval_tasks wikitext,mmlu,gsm8k \
  --max_samples 500 \
  --limit 100 \
  --output_dir Investigation/results/exp1
```

**Sweep 策略**（`--sweep` 或 `run_experiment.sh`）：

```
for candidate_scope in [top_m, all_experts]:
  for routing_mode in [baseline, base_topm_signal_rerank, base_plus_signal, expert_output_norm]:
    for signal in [...]:
      for alpha in [0.1, 0.3, 0.5]:   # 仅 base_plus_signal
        for intervene_layer in [4, 8, 12, 16, 20]:
          run → eval_tasks wikitext,mmlu,gsm8k
```

- `baseline` 只跑一遍（忽略 candidate_scope）
- summary table **按 `candidate_scope` 分组**，同组内横向对比各 mode/signal

### 8. 输出格式

每条 setting 写 **jsonl** + 汇总 **csv** + terminal **summary table**（按 `candidate_scope` 分组）：

```
dataset | candidate_scope | routing_mode | signal | norm_node | intervene_layer | top_m | top_k | alpha | nll | ppl | accuracy | overlap | load_entropy | active_experts | signal_mean | signal_var | runtime
```

- `candidate_scope`：`top_m` / `all_experts` / `na`（baseline）
- `norm_node`：仅 `expert_output_norm` mode 时有值（`final_output` 等），其余为 `na`
- 同一 `(routing_mode, signal, layer, alpha)` 在两种 scope 下各一行，便于直接对比

## 性能与边界处理

- **开销**：`top_m` scope 每 token 额外 m 次 expert forward；`all_experts` scope 64 次 — sweep 时两种都跑，但应预期 all_experts 慢 ~4×
- **Layer 26**：跳过 `next_*` 信号；CLI 校验并 warn
- **NPU**：复用 `eval_benchmark.sh` 环境变量（`ASCEND_RT_VISIBLE_DEVICES`, `attn_implementation=eager`, flash-attn disabled）
- **Shared experts**：intervention 仅改 routed experts 选择，shared expert 路径不变

## 默认实验参数建议

| 参数 | 默认值 |
|------|--------|
| `candidate_scope` | `top_m`（sweep 时两种都跑） |
| `top_m` | 16 |
| `top_k` | 6（模型原生） |
| `intervene_layer` | 8（sweep: [4,8,12,16,20]） |
| `alpha` | 0.1, 0.3, 0.5 |
| `eval_tasks` | `wikitext,mmlu,gsm8k` |
| `max_samples` | 500（PPL） |
| `limit` | 100（MMLU / GSM8K） |
| `num_fewshot` | 5（MMLU） |

## 关键依赖文件

- MoE forward / gate：[`AFBM/Model/ds_v2_lite/modeling_deepseek.py`](AFBM/Model/ds_v2_lite/modeling_deepseek.py) L643–728
- Expert SwiGLU：同文件 L402–418
- 评估参考：[`AFBM/Scripts/Eval/evaluate.py`](AFBM/Scripts/Eval/evaluate.py)，[`AFBM/Eval/eval_benchmark.sh`](AFBM/Eval/eval_benchmark.sh)
- Patch 参考：[`AFBM/Scripts/Train/batch_train.py`](AFBM/Scripts/Train/batch_train.py) L362–376
