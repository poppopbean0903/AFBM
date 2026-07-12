# Parameter Flow 专家原型：定义、计算与训练实践

本文档整理 `AFBM/Investigation` 中 `parameter_flow`（PF）的定义、与 `activation_centroid` 的数学区别、实验结果解读，以及在实际训练中维护 PF 原型的建议。实现见 `Investigation/calibration.py`、`Investigation/subspace.py`、`Investigation/task5_alignment.py`。

---

## 1. PF 是什么

PF 不是「平均中间激活本身」，而是：**每个 expert 在 calibration 语料上的典型中间激活模式，经 `gate_proj.weight` 映射回 hidden 空间并归一化后的方向**。

MoE expert 前向（简化）：

```text
h  --gate_proj-->  a = silu(W_gate @ h)  --up_proj-->  ...
     [D]              [I]
```

对每个 expert `e`：

```text
mean_act_e = mean_{t ∈ T_e} silu(gate_proj(h_t))     # [I]
row_e      = normalize(mean_act_e @ W_gate_e)      # [D]
```

含义：**路由到该 expert 的典型 token，在输入侧 hidden 空间里，大致对应哪个方向会驱动其 gate 通道激活**。不是 router 直接可见的 `gate.weight` 行，而是参数实际响应方向。

---

## 2. 离线校准流程

在 WikiText-2（默认 500 samples）上跑 baseline forward，对每个 MoE 层 gate 输入注册 pre-hook（`calibration.py`）。

### 2.1 统计量

| 定义 | 公式 | 聚合方式 |
|------|------|----------|
| `activation_centroid` | `Σ w_te·h_t / Σ w_te` | router softmax **软权重** |
| `parameter_flow` 的 `mean_act` | `mean(silu(gate_proj(h)))` | top-k **硬命中、等权**计数 |

同一批 routed token，统计对象不同：centroid 统计 **输入 h**；PF 统计 **中间激活 a**，再 `@ W_gate` 映回 D 维。

### 2.2 子空间与打分

所有 expert 的 `row_e` 组成矩阵 `A ∈ R^{E×D}`，SVD 得正交基 `Q ∈ R^{D×r}`。

**Token 级 global 分数**（`subspace.py`）：

```text
pf_global = ||Q^T h||² / (||h||² + ε)
```

**Selected**（router 实际 top-k 的 PF row span 上投影，同量纲）。

**派生指标**：

```text
coverage       = selected / (global + ε)
missing_energy = global - selected
```

**单 expert 对齐**（Task 5，`task5_alignment.py`）：

```text
align_e(h) = (h·row_e)² / (||h||² · ||row_e||²)
```

缓存路径：`results/subspaces/calib_<hash>.pt`。

---

## 3. 与 router_visible、activation_centroid 的对比

| | **router_visible** | **activation_centroid** | **parameter_flow** |
|---|---|---|---|
| 来源 | `gate.weight` 行 | 路由 token 的 h 加权平均 | `mean(silu(Wh)) @ W` 归一化 |
| 是否用参数 | 是（router 权重） | 否 | 是（`gate_proj`） |
| 语义 | router **打分**时看的几何 | expert **实际收到**的 hidden 分布中心 | expert 参数 **典型响应**的 input 方向 |

**哪个更能代表「专家处理的输入」？**

- 字面「MoE 边界上的真实输入向量」→ **activation_centroid**
- 「对该 expert 有意义、会驱动内部计算的方向」→ **parameter_flow**

---

## 4. 实验结果：为什么困难 token 的 PF 更高（而非更低）

常见直觉：困难 token → 与 expert 不匹配 → PF 应更低。

实验（DeepSeek-V2-Lite，`exp_geom`）结论相反：深层 **PF global ↑、missing_energy ↑** 与 loss 正相关；L23 `missing_energy` 与 loss 的 Spearman 达 **0.3049**。

### 4.1 直觉错在哪里

PF global 量的不是「router 选对了没有」，而是 **h 落在全体 expert PF 子空间里的能量比例**——即「专家可处理方向上的需求强度」，不是匹配质量。

### 4.2 困难 token 为何 PF 更高

1. **困难 ≠ 脱离 expert 几何**：随机同秩子空间 baseline ~3%（64/2048），真实 PF global 平均 14–27%。困难 token 更强烈地落在专家参数流形内。
2. **困难 ≈ 需求大**：简单 token 只需少数 expert 方向；困难 token（歧义、边界）同时激活更多 PF 方向 → global 高。
3. **loss 高主要来自 missing，不是 global 低**：router 只选 top-6，未覆盖的 PF 需求 → `missing_energy` 高。

### 4.3 L23 四指标联合读法

| 指标 | 与 loss | 含义 |
|------|---------|------|
| PF global | **+** | 全体 expert 方向上的需求强 |
| PF selected | **≈0 或 −** | 选中的 6 个未充分覆盖 |
| PF coverage | **−** | 覆盖率高 → loss 低 |
| PF missing | **+** | 未覆盖需求多 → loss 高 |

**一句话**：困难 token 不是 PF 弱，而是 **PF 需求强 + router top-6 没盖住**。

### 4.4 Task 5 补充

- L23 router 与 PF alignment top-k 平均重合仅 **0.81/6**；高 loss token 中 **57% overlap=0**。
- 直接替换成 PF top-k → loss **升高**（诊断信号 ≠ 可替换路由策略）。

---

## 5. PF 与 mean(h) 是否等价？

**一般不等价。** 即便 batch 内先对 `Wh` 求平均再 `@ W` 映回，也通常不等于 `mean(h)`。

设 `a_i = h_i W^T ∈ R^I`（`W = gate_proj.weight`，shape `[I,D]`）：

```text
row_pf = mean(a_i) @ W = mean(h_i W^T) @ W
```

### 5.1 线性情形（无 silu）

一维：`mean(wh)·w = w²·mean(h) ≠ mean(h)`（除非 `w=±1`）。

高维：`mean(h_i W^T) @ W = mean(h_i) · (W^T W)`，仅当 `W^T W = I` 时退化为 `mean(h)`；训练权重不满足。

PF 做的是 **用 mean_act 作系数对 W 的行加权求和** `Σ_j mean_act[j]·W[j,:]`，不是伪逆 `W⁺ mean(a)`，也不是 `mean(h)`。

### 5.2 非线性 silu

```text
mean(silu(Wh)) ≠ silu(W·mean(h))
```

先 silu 再平均 vs 先平均 h 再过 gate，是不同路径。

### 5.3 与 centroid 的三重差异

1. **非线性**：silu 使 PF ≠ 任意 h 的线性函数。
2. **线性反投影**：`mean(Wh)@W = mean(h)·(W^T W)`，不是恒等。
3. **聚合**：centroid 软加权；PF top-k 硬命中、等权。

### 5.4 何时二者接近

仅当：`silu` 近似线性、`W^T W ≈ I`（某子空间）、路由到该 expert 的 h 方差很小时。MoE 实际训练中通常 **不成立**。

**结论**：可以直接用 `mean(h)` 作专家原型，但那是 **activation_centroid**，不是 PF。若目标与 Investigation 几何实验一致，应维护 PF 而非 centroid。

---

## 6. 训练中维护 PF 原型的建议

不建议每 step 全量 calibration；推荐 **EMA + 周期性用当前 W 重算 row**。

### 6.1 方案 A：EMA mean_act（与现定义一致，推荐）

```python
# forward：对路由到 expert e 的 token
a = silu(gate_proj(h))                    # [B_e, I]
act_ema[e] = β * act_ema[e] + (1-β) * a.mean(0)

# 每 N step：用当前 W_gate 重算 prototype
row_e = normalize(act_ema[e] @ W_gate[e].detach())
```

- `W` 在训练时会变，prototype 需随 **当前** `W_gate` 重算。
- `act_ema` 在线更新；`row_e` 周期性刷新。

### 6.2 方案 B：EMA centroid（更简单）

```python
proto_e = EMA(mean(h | routed to e))
```

即 activation_centroid；语义是「实际输入均值」，实现简单，**不是 PF**。

### 6.3 方案 C：可微在线对齐（matching loss）

```python
a = silu(h @ W.T)
score_e = cosine(h, normalize(a @ W))
```

per-token 在线分数，适合 auxiliary routing loss，不是静态 prototype。

### 6.4 匹配用法

| 场景 | 做法 |
|------|------|
| 静态分析 | offline calib → SVD 得 `Q` → `score = \|\|Q^T h\|\|²/\|\|h\|\|²` |
| 训练内匹配 | `align_e(h)` 用 EMA 重算的 `row_e` |
| 路由干预 | 勿整层硬替换 PF top-k；Task 5 表明会伤 loss；宜条件触发、保留 router 高置信候选 |

---

## 7. 代码索引

| 文件 | 内容 |
|------|------|
| `Investigation/calibration.py` | 离线校准、`mean_act` 与 `row_e` 构造 |
| `Investigation/subspace.py` | SVD 正交化、`subspace_score` |
| `Investigation/run_geometry_capture.py` | global/selected/random 采集 |
| `Investigation/task5_alignment.py` | per-expert squared-cosine、overlap |
| `Investigation/run_task5_alignment_overlap.py` | coverage、missing、反事实 |
| `Investigation/results/DeepSeek-v2-Lite/exp_geom/plots/experiment_analysis_report_zh.md` | 完整实验解读 |

---

## 8. 要点摘要

1. **PF = normalize(mean(silu(Wh)) @ W)**，不是 mean(h)，也不是中间激活本身。
2. **PF vs centroid**：centroid 是「router 常喂什么」；PF 是「参数典型对什么方向起反应」。
3. **困难 token PF 高**：表示 expert 方向上的 **需求强**，loss 高主因是 **selected 覆盖不足**（missing ↑）。
4. **PF ≠ mean(h)**：线性部分已是 `mean(h)·(W^T W)`；再加 silu 与不同加权，二者不可互换。
5. **训练实践**：EMA(`mean_act`) + 周期性 `row = normalize(act_ema @ W_gate)`；勿把 PF alignment 当作可直接替换 router 的规则。
