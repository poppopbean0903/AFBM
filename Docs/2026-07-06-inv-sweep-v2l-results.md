# inv-sweep-v2l 路由干预 Sweep 结果分析

> 运行命令：`RUN_TAG=inv-sweep-v2l SWEEP_LAYERS=8 SWEEP_ALPHAS=0.3 LIMIT=500 EVAL_NPUS=0-7 … bash Scripts/ma_investigation_run.sh`  
> 原始数据：`Investigation/results/sweep/results.csv`（已从 OBS 同步）

## 实验设置

| 项 | 值 |
|---|---|
| 模型 | DeepSeek-V2-Lite MoE |
| 干预层 | L8 |
| top_m / top_k | 16 / 6 |
| alpha | 0.3 |
| MMLU 样本 | **50**（resume 保留旧结果，未按 LIMIT=500 重跑） |
| GSM8K 样本 | 500 |
| Baseline NPU | 4 |
| Top-M RouterConf/RV | 4 NPU（resume 未重跑） |
| Top-M AC/PF + All-experts 全部 | **8 NPU**（本次新跑） |

---

## Baseline

| dataset | accuracy | overlap | num_devices | n |
|---|---:|---:|---:|---:|
| mmlu | 0.5874 | 0.0000 | 4 | 50 |
| gsm8k | 0.3540 | 0.0000 | 4 | 500 |

---

## 完整结果表

### candidate_scope = top_m

| dataset | mode | signal | subspace | dev | acc | overlap | Δ vs BL |
|---|---|---|---|---:|---:|---:|---:|
| mmlu | base_topm_signal_rerank | next_router_confidence | — | 4 | 0.5804 | 0.1983 | −0.0070 |
| gsm8k | base_topm_signal_rerank | next_router_confidence | — | 4 | 0.3020 | 0.1869 | −0.0520 |
| mmlu | base_plus_signal | next_router_confidence | — | 4 | 0.5804 | 0.2216 | −0.0070 |
| gsm8k | base_plus_signal | next_router_confidence | — | 4 | 0.3120 | 0.2046 | −0.0420 |
| mmlu | base_topm_signal_rerank | subspace_align | RV | 4 | 0.5775 | 0.1556 | −0.0098 |
| gsm8k | base_topm_signal_rerank | subspace_align | RV | 4 | 0.2980 | 0.1604 | −0.0560 |
| mmlu | base_plus_signal | subspace_align | RV | 4 | 0.5811 | 0.1734 | −0.0063 |
| gsm8k | base_plus_signal | subspace_align | RV | 4 | 0.2960 | 0.1755 | −0.0580 |
| mmlu | base_topm_signal_rerank | subspace_align | AC | 8 | 0.5986 | 0.1323 | **+0.0112** |
| gsm8k | base_topm_signal_rerank | subspace_align | AC | 8 | 0.3080 | 0.1414 | −0.0460 |
| mmlu | base_plus_signal | subspace_align | AC | 8 | 0.5846 | 0.1476 | −0.0028 |
| gsm8k | base_plus_signal | subspace_align | AC | 8 | 0.3040 | 0.1557 | −0.0500 |
| mmlu | base_topm_signal_rerank | subspace_align | PF | 8 | 0.5705 | 0.1653 | −0.0169 |
| gsm8k | base_topm_signal_rerank | subspace_align | PF | 8 | 0.3020 | 0.1680 | −0.0520 |
| mmlu | base_plus_signal | subspace_align | PF | 8 | 0.5916 | 0.1830 | +0.0042 |
| gsm8k | base_plus_signal | subspace_align | PF | 8 | 0.3140 | 0.1845 | −0.0400 |

### candidate_scope = all_experts

| dataset | mode | signal | subspace | dev | acc | overlap | Δ vs BL |
|---|---|---|---|---:|---:|---:|---:|
| mmlu | base_topm_signal_rerank | next_router_confidence | — | 8 | **0.6056** | 0.0505 | **+0.0182** |
| gsm8k | base_topm_signal_rerank | next_router_confidence | — | 8 | 0.2860 | 0.0440 | −0.0680 |
| mmlu | base_plus_signal | next_router_confidence | — | 8 | 0.5993 | 0.0630 | +0.0119 |
| gsm8k | base_plus_signal | next_router_confidence | — | 8 | 0.2940 | 0.0544 | −0.0600 |
| mmlu | base_topm_signal_rerank | subspace_align | RV | 8 | 0.5832 | 0.0342 | −0.0042 |
| gsm8k | base_topm_signal_rerank | subspace_align | RV | 8 | 0.2520 | 0.0374 | −0.1020 |
| mmlu | base_plus_signal | subspace_align | RV | 8 | 0.5874 | 0.0426 | 0.0000 |
| gsm8k | base_plus_signal | subspace_align | RV | 8 | 0.2660 | 0.0442 | −0.0880 |
| mmlu | base_topm_signal_rerank | subspace_align | AC | 8 | 0.5958 | 0.0294 | +0.0084 |
| gsm8k | base_topm_signal_rerank | subspace_align | AC | 8 | 0.2660 | 0.0293 | −0.0880 |
| mmlu | base_plus_signal | subspace_align | AC | 8 | 0.5930 | 0.0360 | +0.0056 |
| gsm8k | base_plus_signal | subspace_align | AC | 8 | 0.2660 | 0.0350 | −0.0880 |
| mmlu | base_topm_signal_rerank | subspace_align | PF | 8 | 0.5740 | 0.0315 | −0.0134 |
| gsm8k | base_topm_signal_rerank | subspace_align | PF | 8 | 0.2800 | 0.0330 | −0.0740 |
| mmlu | base_plus_signal | subspace_align | PF | 8 | 0.5853 | 0.0397 | −0.0021 |
| gsm8k | base_plus_signal | subspace_align | PF | 8 | 0.2960 | 0.0404 | −0.0580 |

RV = router_visible，AC = activation_centroid，PF = parameter_flow

---

## 准确率图表

### 本次 sweep 四象限对比

![sweep accuracy by mechanism](inv-sweep-v2l/plots/sweep_accuracy_by_mechanism.png)

### 与本地 sweep_layer8 逐配置对比

![compare new vs layer8](inv-sweep-v2l/plots/compare_new_vs_layer8.png)

### 历次 sweep 最佳配置对比

![compare best across sweeps](inv-sweep-v2l/plots/compare_best_across_sweeps.png)

---

## 本次 run 核心结论

### MMLU

- 16 组干预中 **6 组高于 baseline**（旧 sweep_layer8 仅 1 组）。
- **全局最佳**：`All-experts | Rerank | RouterConf` → **0.6056**（+0.0182）。
- 次佳：`Top-M | Rerank | Subspace | AC` → 0.5986（+0.0112）。
- **All-experts + RouterConf 逆转了旧结论**（旧 sweep 认为 all_experts 全面劣于 top_m）。

### GSM8K

- **16/16 全部低于 baseline 0.354**；最佳仍为 `Top-M | Base+αS | Subspace | PF` → 0.314（−0.040）。
- All-experts 最差 0.252（RV），降幅 −0.102。

### 路由重叠

| scope | MMLU avg overlap | GSM8K avg overlap |
|---|---:|---:|
| top_m | 0.172 | 0.172 |
| all_experts | 0.039 | 0.038 |

All-experts overlap ≈ 0.03–0.06，约为 top_m 的 1/5。

---

## 与 Investigation 历史 sweep 对比

Investigation 目录下相关历史结果：

| 目录 | 层 | NPU | 配置覆盖 | 报告 |
|---|---:|---:|---|---|
| `results/DeepSeek-v2-Lite/sweep_layer4/` | L4 | 2 | 仅 top_m，6 组（无 all_experts） | 无 |
| `results/DeepSeek-v2-Lite/sweep_layer8/` | L8 | 4 | 完整 16 组 + baseline | `sweep_analysis_report_zh.md` |
| `results/sweep/`（本次 inv-sweep-v2l） | L8 | 4+8 混合 | 完整 16 组 + baseline | 本文档 |

### 与 sweep_layer8（同 L8）的差异

| 维度 | sweep_layer8 结论 | inv-sweep-v2l 变化 |
|---|---|---|
| MMLU 能否超 baseline | 仅 1 组微幅 +0.0014（Top-M AC） | **6 组超 baseline**，最高 +0.0182 |
| MMLU 最佳机制 | Top-M \| Rerank \| Subspace \| AC | **All \| Rerank \| RouterConf** |
| All-experts vs top_m | all_experts 全面劣于 top_m | all_experts 在 MMLU 上 **3 组 RouterConf/AC 明显优于 top_m 同类** |
| GSM8K | 全部低于 baseline | **不变**，仍全部低于 baseline |
| 核心叙事 | "整体未超越 baseline" | MMLU 出现 **可观测正增益**，但 GSM8K 仍全面受损 |

**重要 caveat（resume + NPU 混跑）**：

- 4 NPU 配置（baseline、top_m RouterConf/RV）与 sweep_layer8 **数值完全一致** → resume 未重跑。
- 8 NPU 重跑的配置 MMLU acc **系统性高于** 同配置 4 NPU 旧值（如 All RouterConf：0.6056 vs 0.5825，Δ=+0.023）。
- MMLU 仅 n=50，±0.02 约等于 ±1 题；**8 NPU 分片可能引入评测方差**，在重跑 baseline（同 8 NPU、同 n）前不宜将 +0.018 定性为稳定干预收益。

### 与 sweep_layer4（L4）的差异

| dataset | sweep_layer4 最佳 | acc | inv-sweep-v2l 最佳 | acc |
|---|---|---:|---|---:|
| mmlu | Top-M \| Base+αS \| RouterConf | 0.5832 | All \| Rerank \| RouterConf | **0.6056** |
| gsm8k | Top-M \| Rerank \| Subspace \| RV | 0.3480 | Top-M \| Base+αS \| Subspace \| PF | 0.3140 |

- **L8 vs L4**：L4 GSM8K 最佳 0.348 接近 baseline 0.354（−0.006）；L8 最佳仅 0.314（−0.040）→ **L8 干预对 GSM8K 伤害更大**。
- **L4 MMLU** 全部低于其 baseline 0.5846；L8 在 MMLU 上出现正增益配置。
- sweep_layer4 未完成 all_experts / AC / PF，无法对比 scope 效应。

---

## 结论差异汇总

| # | sweep_layer8 结论 | 本次是否改变 | 说明 |
|---|---|---|---|
| 1 | 干预整体不超 baseline | **部分改变** | MMLU 6/16 超 baseline，GSM8K 仍 0/16 |
| 2 | all_experts 不如 top_m | **MMLU 上反转** | All RouterConf +0.018 > 任意 top_m；GSM8K 仍 all 更差 |
| 3 | 子空间信号无稳定增益 | **部分改变** | Top-M AC +0.011、All AC +0.008 有正增益；PF/RV 仍弱 |
| 4 | RouterConf 仅略优于 Subspace（GSM8K） | **MMLU 上强化** | RouterConf 是 MMLU 最佳信号类型 |
| 5 | 需层选择 / α 调参 / 选择性触发 | **仍然成立** | GSM8K 全面负增益未解；MMLU 增益需控制实验验证 |

---

## 建议下一步

1. **统一条件重跑**：MMLU 扩到 500 样本 + 全部配置固定 8 NPU + 重跑 baseline，消除 resume/NPU 混比。
2. **聚焦 MMLU 正增益配置**：`All-experts + RouterConf rerank` 与 `Top-M + AC rerank` 做 seed / α 敏感性。
3. **GSM8K 保护**：维持 top_m scope；避免 all_experts 全局 rerank；探索 selective gate（参见 Task6 计划）。
4. **层对比**：L4 GSM8K 损伤更小，可做 L4/L8 同条件对照。

---

## 附录：数据来源路径

```
Investigation/results/sweep/results.csv              # 本次 inv-sweep-v2l
Investigation/results/DeepSeek-v2-Lite/sweep_layer8/ # 本地 L8 完整 sweep
Investigation/results/DeepSeek-v2-Lite/sweep_layer4/ # 本地 L4 部分 sweep
```
