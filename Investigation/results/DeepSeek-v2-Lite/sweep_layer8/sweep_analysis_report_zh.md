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
- 干预配置数: 16，优于 baseline: 1，劣于 baseline: 15
- 最佳: **Top-M | Rerank | Subspace | AC** → 0.5888 (+0.0014)
- 最差: **All | Rerank | Subspace | PF** → 0.5712 (-0.0161)

### 按候选集

- **Top-M**: 平均 Δacc = -0.0054，范围 [0.5775, 0.5888]
- **All**: 平均 Δacc = -0.0069，范围 [0.5712, 0.5867]

### 按信号类型

- **RouterConf**: 平均 Δacc = -0.0049（n=4）
- **Subspace**: 平均 Δacc = -0.0066（n=12）

## GSM8K 结果

- Baseline: 0.3540
- 干预配置数: 16，优于 baseline: 0，劣于 baseline: 16
- 最佳: **Top-M | Base+αS | RouterConf** → 0.3120 (-0.0420)
- 最差: **All | Rerank | Subspace | RV** → 0.2160 (-0.1380)

### 按候选集

- **Top-M**: 平均 Δacc = -0.0662，范围 [0.2660, 0.3120]
- **All**: 平均 Δacc = -0.1097，范围 [0.2160, 0.2660]

### 按信号类型

- **RouterConf**: 平均 Δacc = -0.0690（n=4）
- **Subspace**: 平均 Δacc = -0.0943（n=12）

### 路由重叠（route_topk_overlap）

- Top-M 候选平均 overlap ≈ 0.172
- All-experts 候选平均 overlap ≈ 0.039
- All-experts 改动路由更激进（overlap 更低），但 GSM8K acc 下降更大。


## 核心结论

1. **整体未超越 baseline**：16 组干预在 MMLU 上仅个别配置微幅高于 baseline（最大约 +0.0014，`Top-M | Rerank | Subspace | AC`），GSM8K 上**全部低于 baseline**，最大降幅约 −0.138（`All | Rerank | Subspace | RV`）。

2. **数据集敏感性差异大**：MMLU 对路由干预相对鲁棒（acc 波动约 ±0.01）；GSM8K 对干预高度敏感，Top-M 配置平均降约 −0.05，All-experts 平均降约 −0.10。

3. **候选集 scope 是关键因素**：`all_experts` 在所有信号组合下均不优于 `top_m`；扩大候选集降低 route_topk_overlap，但未带来精度收益。

4. **子空间信号未转化为精度增益**：尽管几何实验显示 parameter_flow 与 token 难度相关，将其用于在线 rerank（RV/AC/PF）未能稳定提升 acc；MMLU 上略优的 Top-M | Rerank | Subspace | AC 与 baseline 几乎持平，GSM8K 上最好的 Top-M | Base+αS | RouterConf 仍低 baseline -0.0420。

5. **路由模式**：`Base+αS` 与 `Rerank` 差异不大；GSM8K 上 RouterConf + Base+αS（−0.042）略好于同类 Subspace 配置。

6. **后续方向**：当前 L8 单层、固定 α=0.3 的轻量干预不足以改善推理任务；可考虑层选择 sweep、α 调参、或仅对高 missing_energy token 触发干预，避免全局 rerank 伤害 GSM8K。

## 完整结果表

```
dataset                       mechanism  accuracy  route_topk_overlap  runtime_sec  delta_vs_baseline
  gsm8k    Top-M | Base+αS | RouterConf    0.3120              0.2046    3827.3136            -0.0420
  gsm8k     Top-M | Rerank | RouterConf    0.3020              0.1869    3853.8826            -0.0520
  gsm8k  Top-M | Rerank | Subspace | RV    0.2980              0.1604    3913.5681            -0.0560
  gsm8k Top-M | Base+αS | Subspace | RV    0.2960              0.1755    3848.4903            -0.0580
  gsm8k Top-M | Base+αS | Subspace | PF    0.2820              0.1844    3945.1500            -0.0720
  gsm8k  Top-M | Rerank | Subspace | AC    0.2740              0.1411    4026.9231            -0.0800
  gsm8k Top-M | Base+αS | Subspace | AC    0.2720              0.1555    4113.1611            -0.0820
  gsm8k  Top-M | Rerank | Subspace | PF    0.2660              0.1677    4144.9362            -0.0880
  gsm8k      All | Base+αS | RouterConf    0.2660              0.0544    6753.9150            -0.0880
  gsm8k       All | Rerank | RouterConf    0.2600              0.0440    6602.3729            -0.0940
  gsm8k   All | Base+αS | Subspace | PF    0.2500              0.0401    6843.7525            -0.1040
  gsm8k   All | Base+αS | Subspace | AC    0.2480              0.0346    7274.9379            -0.1060
  gsm8k    All | Rerank | Subspace | PF    0.2420              0.0327    7000.7126            -0.1120
  gsm8k    All | Rerank | Subspace | AC    0.2380              0.0289    6785.7813            -0.1160
  gsm8k   All | Base+αS | Subspace | RV    0.2340              0.0438    6661.3950            -0.1200
  gsm8k    All | Rerank | Subspace | RV    0.2160              0.0371    6631.6354            -0.1380
   mmlu  Top-M | Rerank | Subspace | AC    0.5888              0.1323    2354.1601             0.0014
   mmlu Top-M | Base+αS | Subspace | PF    0.5867              0.1830    1878.7956            -0.0007
   mmlu      All | Base+αS | RouterConf    0.5867              0.0629    1718.3450            -0.0007
   mmlu    All | Rerank | Subspace | AC    0.5853              0.0294    1686.7299            -0.0021
   mmlu       All | Rerank | RouterConf    0.5825              0.0504    1687.4522            -0.0049
   mmlu   All | Base+αS | Subspace | PF    0.5825              0.0397    1748.7204            -0.0049
   mmlu Top-M | Base+αS | Subspace | RV    0.5811              0.1734    1777.3562            -0.0063
   mmlu     Top-M | Rerank | RouterConf    0.5804              0.1983    1667.9471            -0.0070
   mmlu    Top-M | Base+αS | RouterConf    0.5804              0.2216    1768.6025            -0.0070
   mmlu Top-M | Base+αS | Subspace | AC    0.5804              0.1476    1852.1120            -0.0070
   mmlu  Top-M | Rerank | Subspace | PF    0.5804              0.1653    1894.7960            -0.0070
   mmlu   All | Base+αS | Subspace | RV    0.5804              0.0425    1611.5964            -0.0070
   mmlu   All | Base+αS | Subspace | AC    0.5782              0.0360    1693.7539            -0.0091
   mmlu  Top-M | Rerank | Subspace | RV    0.5775              0.1556    1812.9490            -0.0098
   mmlu    All | Rerank | Subspace | RV    0.5768              0.0341    1640.1520            -0.0105
   mmlu    All | Rerank | Subspace | PF    0.5712              0.0315    1776.3535            -0.0161
```