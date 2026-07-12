# Routing Intervention Sweep 实验结论

## 设置

- 模型：DeepSeek-V2-Lite MoE，干预层 L8，`top_m=16`，`top_k=6`，`alpha=0.3`
- 数据集：MMLU（50 样本）、GSM8K（500 样本）
- 候选集：`top_m`（路由器 top-16 候选）vs `all_experts`（全专家）
- 路由模式：`Rerank`（纯 signal 重排）vs `Base+αS`（router prob + α·zscore(signal)）
- 信号：`RouterConf`（下一层路由置信度）或 `Subspace`（子空间对齐，含 RV/AC/PF 三种定义）

## Baseline

- MMLU: **0.5874**
- GSM8K: **0.3540**

## 图表

- `plots/sweep_accuracy_by_mechanism.png`：2×2 子图（MMLU/GSM8K × Top-M/All Experts），baseline 虚线，超 baseline 柱顶标 *

## MMLU 结果

- Baseline: 0.5874
- 干预配置数: 16，优于 baseline: 6，劣于 baseline: 10
- 最佳: **All | Rerank | RouterConf** → 0.6056 (+0.0182)
- 最差: **Top-M | Rerank | Subspace | PF** → 0.5705 (-0.0168)

### 按候选集

- **Top-M**: 平均 Δacc = -0.0043，范围 [0.5705, 0.5986]
- **All**: 平均 Δacc = +0.0031，范围 [0.5740, 0.6056]

### 按信号类型

- **RouterConf**: 平均 Δacc = +0.0040（n=4）
- **Subspace**: 平均 Δacc = -0.0022（n=12）

## GSM8K 结果

- Baseline: 0.3540
- 干预配置数: 16，优于 baseline: 0，劣于 baseline: 16
- 最佳: **Top-M | Base+αS | Subspace | PF** → 0.3140 (-0.0400)
- 最差: **All | Rerank | Subspace | RV** → 0.2520 (-0.1020)

### 按候选集

- **Top-M**: 平均 Δacc = -0.0495，范围 [0.2960, 0.3140]
- **All**: 平均 Δacc = -0.0782，范围 [0.2520, 0.2960]

### 按信号类型

- **RouterConf**: 平均 Δacc = -0.0555（n=4）
- **Subspace**: 平均 Δacc = -0.0667（n=12）

### 路由重叠（route_topk_overlap）

- Top-M 候选平均 overlap ≈ 0.172
- All-experts 候选平均 overlap ≈ 0.040
- All-experts 改动路由更激进（overlap 更低），但 GSM8K acc 下降更大。


## 核心结论

1. **整体未超越 baseline**：16 组干预在 MMLU 上仅个别配置微幅高于 baseline（最大约 +0.0014，`Top-M | Rerank | Subspace | AC`），GSM8K 上**全部低于 baseline**，最大降幅约 −0.138（`All | Rerank | Subspace | RV`）。

2. **数据集敏感性差异大**：MMLU 对路由干预相对鲁棒（acc 波动约 ±0.01）；GSM8K 对干预高度敏感，Top-M 配置平均降约 −0.05，All-experts 平均降约 −0.10。

3. **候选集 scope 是关键因素**：`all_experts` 在所有信号组合下均不优于 `top_m`；扩大候选集降低 route_topk_overlap，但未带来精度收益。

4. **子空间信号未转化为精度增益**：尽管几何实验显示 parameter_flow 与 token 难度相关，将其用于在线 rerank（RV/AC/PF）未能稳定提升 acc；MMLU 上略优的 All | Rerank | RouterConf 与 baseline 几乎持平，GSM8K 上最好的 Top-M | Base+αS | Subspace | PF 仍低 baseline -0.0400。

5. **路由模式**：`Base+αS` 与 `Rerank` 差异不大；GSM8K 上 RouterConf + Base+αS（−0.042）略好于同类 Subspace 配置。

6. **后续方向**：当前单层、固定 α=0.3 的轻量干预不足以改善推理任务；可考虑层选择 sweep、α 调参、或仅对高 missing_energy token 触发干预，避免全局 rerank 伤害 GSM8K。

## 完整结果表

```
dataset                       mechanism  accuracy  route_topk_overlap  runtime_sec  delta_vs_baseline
  gsm8k Top-M | Base+αS | Subspace | PF    0.3140              0.1845    1998.0528            -0.0400
  gsm8k    Top-M | Base+αS | RouterConf    0.3120              0.2046    3827.3136            -0.0420
  gsm8k  Top-M | Rerank | Subspace | AC    0.3080              0.1414    1941.5584            -0.0460
  gsm8k Top-M | Base+αS | Subspace | AC    0.3040              0.1557    2038.9872            -0.0500
  gsm8k     Top-M | Rerank | RouterConf    0.3020              0.1869    3853.8826            -0.0520
  gsm8k  Top-M | Rerank | Subspace | PF    0.3020              0.1680    2017.3979            -0.0520
  gsm8k  Top-M | Rerank | Subspace | RV    0.2980              0.1604    3913.5681            -0.0560
  gsm8k Top-M | Base+αS | Subspace | RV    0.2960              0.1755    3848.4903            -0.0580
  gsm8k   All | Base+αS | Subspace | PF    0.2960              0.0404    3584.5552            -0.0580
  gsm8k      All | Base+αS | RouterConf    0.2940              0.0544    3680.4422            -0.0600
  gsm8k       All | Rerank | RouterConf    0.2860              0.0440    3417.2575            -0.0680
  gsm8k    All | Rerank | Subspace | PF    0.2800              0.0330    3524.0549            -0.0740
  gsm8k   All | Base+αS | Subspace | RV    0.2660              0.0442    3294.7214            -0.0880
  gsm8k    All | Rerank | Subspace | AC    0.2660              0.0293    3553.0928            -0.0880
  gsm8k   All | Base+αS | Subspace | AC    0.2660              0.0350    3372.6009            -0.0880
  gsm8k    All | Rerank | Subspace | RV    0.2520              0.0374    3529.2589            -0.1020
   mmlu       All | Rerank | RouterConf    0.6056              0.0505     810.8269             0.0182
   mmlu      All | Base+αS | RouterConf    0.5993              0.0630     870.8249             0.0119
   mmlu  Top-M | Rerank | Subspace | AC    0.5986              0.1323     880.8485             0.0112
   mmlu    All | Rerank | Subspace | AC    0.5958              0.0294     851.8545             0.0084
   mmlu   All | Base+αS | Subspace | AC    0.5930              0.0360     792.8965             0.0056
   mmlu Top-M | Base+αS | Subspace | PF    0.5916              0.1830     884.8109             0.0042
   mmlu   All | Base+αS | Subspace | RV    0.5874              0.0426     764.6394             0.0000
   mmlu   All | Base+αS | Subspace | PF    0.5853              0.0397     860.1623            -0.0021
   mmlu Top-M | Base+αS | Subspace | AC    0.5846              0.1476     894.1370            -0.0028
   mmlu    All | Rerank | Subspace | RV    0.5832              0.0342     833.9952            -0.0042
   mmlu Top-M | Base+αS | Subspace | RV    0.5811              0.1734    1777.3562            -0.0063
   mmlu     Top-M | Rerank | RouterConf    0.5804              0.1983    1667.9471            -0.0070
   mmlu    Top-M | Base+αS | RouterConf    0.5804              0.2216    1768.6025            -0.0070
   mmlu  Top-M | Rerank | Subspace | RV    0.5775              0.1556    1812.9490            -0.0098
   mmlu    All | Rerank | Subspace | PF    0.5740              0.0315     865.1671            -0.0133
   mmlu  Top-M | Rerank | Subspace | PF    0.5705              0.1653     889.5026            -0.0168
```