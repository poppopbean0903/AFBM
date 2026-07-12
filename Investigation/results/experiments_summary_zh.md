# Investigation 实验总览

MoE 路由与专家子空间几何分析。核心问题：**token hidden state 与专家原型子空间的几何关系是否携带 token 难度信息，能否用于诊断或干预路由？**

入口脚本：`run_all.sh`（Exp1 + Sweep）、`run_experiment.sh`（Sweep + exp_geom Task 1–4）、`run_task5_alignment_overlap.py`（Task 5）。

---

## 公共设置

| 项 | 典型值 |
|---|---|
| 模型 | DeepSeek-V2-Lite（另有 DeepSeek-MoE-16B、Moonlight-16B-A3B） |
| 相关分析数据 | WikiText-2 test，`max_samples=500` → 321 seq / 40437 token |
| Sweep 评测 | MMLU、GSM8K |
| MoE 层 | L1–L26，`top_k=6`，hidden dim 2048 |
| 专家原型 | RV=`router_visible`；AC=`activation_centroid`；PF=`parameter_flow`（`mean(silu(Wh))@W`，含非线性）；PC=`expert_pca`（每专家 `W_gate` 第一右奇异向量） |
| 子空间得分 | `subspace_score = \|\|Q^T h\|\|^2 / \|\|h\|\|^2` |
| 计划 / 重建数学 | `Docs/2026-07-09-moe-subspace-experiment-cleanup-plan.md`；`Investigation/reconstruction_math.md`；索引 `results/INDEX.md` |

派生指标：`coverage = selected/global`，`missing_energy = global - selected`，`d = real - random`，`z_l = zscore_tokens(d_l)`。

---

## 0. Calibration（前置）

**目的**：为 `activation_centroid` / `parameter_flow` 构建专家 row 矩阵并缓存。

**内容**：WikiText-2 上 baseline forward，按专家累积 token centroid 与中间激活，生成 `subspaces/<hash>.pt`。

**脚本**：`calibration.py`  
**输出**：`results/<model>/sweep/subspaces/`

---

## Exp1：子空间对齐 vs loss/correctness

**目的**：在 baseline 路由下，检验每层 token 与专家子空间的对齐分数是否与 NLL loss、next-token correctness 相关。

**内容**：
- 对每个 MoE 层捕获 router input `h_L`
- 三种子空间定义（RV / AC / PF）× 两种得分（raw / subspace）计算对齐
- 记录 per-token NLL 与 top-1 正确性

**脚本**：`run_correlation.py` → `analyze_correlation.py`

**输出目录**：`results/<model>/exp1/plots/`

### 图表

| 文件 | 说明 |
|---|---|
| `heatmap_spearman_loss.png` | 层 × (def/score_type) 与 loss 的 Spearman 热力图 |
| `heatmap_spearman_correct.png` | 同上，目标为 correctness |
| `bar_spearman_loss_subspace.png` | 各层 subspace 得分与 loss 的柱状对比（三种 def） |
| `binned_score_vs_loss.png` | \|Spearman(loss)\| 最大特征的 decile bin vs mean NLL |
| `dist_correct_vs_incorrect.png` | 同上特征在 correct/incorrect 上的分布 |
| `correlation_summary.csv` | 全层全特征 Pearson/Spearman 汇总 |

---

## Exp2（Sweep）：路由干预精度评测

**目的**：将子空间对齐等信号用于在线路由 rerank，检验能否提升下游任务精度。

**内容**：
- 候选集：`top_m`（router top-16）vs `all_experts`
- 路由模式：`Rerank`（纯 signal 重排）vs `Base+αS`（router prob + α·zscore(signal)）
- 信号：`RouterConf`（下一层路由置信度）或 `Subspace`（RV/AC/PF）
- 默认干预层 L8，`alpha=0.3`

**脚本**：`run_experiment.py` → `analyze_sweep.py`

**输出目录**：`results/<model>/sweep/`

### 图表

| 文件 | 说明 |
|---|---|
| `plots/sweep_accuracy_by_mechanism.png` | 2×2（MMLU/GSM8K × Top-M/All Experts），baseline 虚线，超 baseline 标 * |
| `results.csv` / `results.jsonl` | 全配置 accuracy、route_topk_overlap、runtime |
| `sweep_analysis_report_zh.md` | 分数据集/机制汇总（DeepSeek-V2-Lite 已有） |

**主要结论（V2-Lite）**：MMLU 仅 1/16 配置微幅超 baseline（+0.0014）；GSM8K 全部低于 baseline；`all_experts` 劣于 `top_m`。

---

## exp_geom Task 1：global vs selected coverage

**目的**：实际 top-6 路由专家张成的 selected subspace 是否覆盖 global expert subspace 中与 loss 相关的几何能量？

**内容**：对每个 token、每层、RV/PF 计算 `global / selected / coverage / missing_energy / random(Haar)`，与 loss/correctness 做 Spearman 及相关性分析；L19/L23 为重点层。

**脚本**：`run_geometry_capture.py` → `analyze_geometry.py`（task1）

**输出目录**：`results/<model>/exp_geom/plots/`（task1 子目录或根目录）

### 图表

| 文件 | 说明 |
|---|---|
| `task1_spearman_loss_{rv,pf}.png` | 各 metric 逐层 Spearman(metric, loss) 曲线（含 Haar random） |
| `task1_metric_loss_correlation_{rv,pf}.png` | 同上，报告用样式（L19–L23 高亮） |
| `task1_binned_L{19,23}_{rv,pf}.png` | L19/L23 四 metric decile vs mean NLL |
| `task1_dist_L{19,23}_{rv,pf}.png` | L19/L23 四 metric 在 correct/incorrect 上的分布 |
| `task1_intuitive_*_{rv,pf}_L*.png` | median-split 二维分组（global×coverage 等），部分 run 生成 |
| `task1_correlation_summary.csv` | Spearman + bootstrap CI + correct/incorrect 均值 |
| `task1_sanity_ranks.csv` | selected≤global 校验、rank 分布 |
| `task1_intuitive_quadrants.csv` / `task1_intuitive_contrasts.csv` | 条件分组数值 |

**主要结论**：PF `missing_energy` 在 L23 与 loss Spearman 达 0.30；深层高 loss token 的 PF global 高、selected coverage 低；RV 在早/深层符号反转。

---

## exp_geom Task 2：RV × PF 联合几何

**目的**：`router_visible` 与 `parameter_flow` 是否提供互补的 token 难度信息？

**内容**：L7/14/19/23 上 RV global vs PF global 散点/hexbin；median-split 四象限统计；5-fold group-CV（`seq_id` 分组）预测 loss R² 与 correctness AUROC。

**脚本**：`analyze_geometry.py`（task2）

### 图表

| 文件 | 说明 |
|---|---|
| `task2_scatter_L{7,14,19,23}.png` | RV vs PF 散点，颜色=loss（1–99% clip） |
| `task2_hexbin_L{7,14,19,23}.png` | hexbin，颜色=median loss |
| `task2_quadrants.csv` | 四象限 count/loss/accuracy/coverage/missing |
| `task2_cv.csv` | `{rv}, {pf}, {rv+pf}, {rv+pf+interaction}` 的 CV R²/AUROC |

**主要结论**：L19 `rv+pf+interaction` CV R²=0.061、AUROC=0.623；最困难象限为 `loRV_hiPF`（PF 需求高但 RV 可见几何不足）。

---

## exp_geom Task 3：真实 PF vs Haar 随机基线

**目的**：排除“同秩随机子空间也会出现类似投影”的简单解释。

**内容**：每层比较 real PF global 与 rank-64 Haar random 的均值投影及 Spearman(loss)。

**脚本**：`analyze_geometry.py`（task3）

### 图表

| 文件 | 说明 |
|---|---|
| `task3_real_vs_random.png` | 左：mean score；右：Spearman vs loss（real vs random） |
| `task3_random_baseline.csv` | 逐层 mean/std/Spearman/real_minus_random |

**主要结论**：real PF mean 0.14–0.27 vs random ~0.03（理论 64/2048）；真实几何显著偏离随机且具层结构。

---

## exp_geom Task 4：深度对齐轨迹

**目的**：excess alignment `z_l` 沿层深的演化能否区分 correct/incorrect 或 loss quartile？

**内容**：`d = real - random` 逐层 z-score；按 Q1–Q4 / correct-incorrect 分组；early(L1–8)/mid(L9–17)/late(L18–26) 聚合及 `late_minus_early` 预测力。

**脚本**：`analyze_geometry.py`（task4）

### 图表

| 文件 | 说明 |
|---|---|
| `task4_trajectory_{rv,pf}.png` | loss quartile 均值 z vs layer（seq-bootstrap 95% CI） |
| `task4_trajectory_correctness_{rv,pf}.png` | correct vs incorrect 均值 z vs layer |
| `task4_delta_z_heatmap_{rv,pf}.png` | 分组 × 相邻层 delta_z 热力图 |
| `task4_group_separation_{rv,pf}.png` | Q4−Q1 / incorrect−correct 组间分离（部分 run 生成） |
| `task4_summary.csv` | early/mid/late/late_minus_early 的 Spearman/AUROC |
| `task4_group_trajectory_values.csv` 等 | 组轨迹/转移/对比数值 |

**主要结论**：RV Q4−Q1 从 early +0.51 反转为 late −0.22；PF 分离在 L19 最大（+0.80）；支持“早层 RV 感知困难 → 中层 PF 放大需求 → 深层 coverage 决定后果”的阶段性图景。

---

## Task 5：router top-k vs PF alignment top-k

**目的**：实际 router top-6 与 PF alignment top-6 的 expert-id 重合度如何？与 loss 的关系？能否用 alignment 替代/扩展路由？

**内容**：
- **离线诊断**：`overlap_count`、`jaccard`、`coverage_gain`；selector=`row`（全层）/ `greedy`（L19/L23）
- **反事实路由**（L19/L23）：`replace_row_topk`、`add_row_top3` × `native_mass`/`renormalized`

**脚本**：`run_task5_alignment_overlap.py`

**输出目录**：`results/<model>/exp_geom/plots/task5/`

### 图表

| 文件 | 说明 |
|---|---|
| `task5_layer_correlations_row.png` | 逐层 overlap/rank_corr/coverage_gain vs loss |
| `task5_overlap_loss_L{19,23}_{row,greedy}.png` | overlap_count vs mean loss / accuracy |
| `task5_loss_quartile_overlap_L{19,23}_row.png` | loss quartile 内 overlap 分布堆叠柱 |
| `task5_counterfactual_delta_by_overlap_L{19,23}.png` | 反事实 delta_loss 按 overlap/missing 分组 |
| `task5_overlap_summary_by_layer.csv` | 逐层/selector 汇总 Spearman |
| `task5_overlap_loss_groups.csv` | 按 overlap_count 分组 loss/acc |
| `task5_loss_quartile_overlap_distribution.csv` | quartile × overlap 分布 |
| `task5_conditioned_pf_global_overlap_loss.csv` | 固定 PF global quartile 内 overlap vs loss |
| `task5_counterfactual_summary.csv` | 反事实整体 delta_loss |
| `task5_counterfactual_by_overlap_missing.csv` | 条件子集反事实 |
| `task5_analysis_report_zh.md` | Task 5 专项报告 |

**主要结论**：L23 row overlap 均值 0.81/6，与 loss Spearman −0.17；Q4 高 loss token 56.9% overlap=0。PF alignment 是强错配诊断，但 `replace_row_topk` 升高 loss；`add_row_top3/native_mass` 几乎持平。

---

## Handoff 因果实验（独立管线）

**目的**：检验 MoE 层 l 的专家选择是否因果性地产生高质量下一层 router control。

**内容**：token-local 干预（remove/add/replace experts 等），测 next-layer control vector 与 token loss 变化。

**脚本**：`run_handoff_intervention.py` → `analyze_handoff.py`  
**输出**：`results/causal_validation_of_control_signal/<run_id>/analysis/figures/*.png`  
（当前 `results/` 下尚无该实验产出）

---

## 结果目录结构

```text
results/
├── experiments_summary_zh.md          # 本文件
├── <model>/
│   ├── sweep/                         # Exp2 + calibration
│   │   ├── results.csv
│   │   ├── plots/sweep_accuracy_by_mechanism.png
│   │   └── sweep_analysis_report_zh.md
│   ├── exp1/plots/                    # Exp1
│   └── exp_geom/
│       ├── geom_meta.json
│       ├── shard_*.parquet
│       └── plots/
│           ├── analysis_summary.md
│           ├── experiment_analysis_report_zh.md   # Task 1–5 深度分析报告（V2-Lite）
│           ├── task1/ … task4/
│           └── task5/
```

已跑模型：`DeepSeek-v2-Lite`（最全，含 Task 5）、`DeepSeek-MoE-16B`、`Moonlight-16B-A3B`（exp_geom CSV 为主，PNG 可能未保留）。

---

## 跨任务核心结论

1. **PF missing_energy** 是深层最强 difficulty 信号（L23 ρ≈0.30）：困难 token 有强 PF global demand，但 selected top-6 覆盖不足。
2. **RV 与 PF 互补**：RV 早层像 difficulty/routing-pressure；PF 中后层像 expert-demand；`loRV_hiPF` 最困难。
3. **几何有阶段性**：Task 4 轨迹支持 L11–12（PF axis 形成）、L18–19（demand 峰值）、L19–23（coverage 后果）。
4. **Task 5 区分诊断 vs 干预**：expert-id overlap 低支持错配诊断，但 oracle 替换路由不能降 loss。
5. **在线 Sweep 未转化几何信号**：子空间 rerank 未能稳定提升 MMLU/GSM8K。

---

## 详细报告索引

| 报告 | 路径 |
|---|---|
| Task 1–5 完整分析 | `DeepSeek-v2-Lite/exp_geom/plots/experiment_analysis_report_zh.md` |
| Task 1–4 图表说明 | `DeepSeek-v2-Lite/exp_geom/plots/analysis_summary.md` |
| Task 5 专项 | `DeepSeek-v2-Lite/exp_geom/plots/task5/task5_analysis_report_zh.md` |
| Sweep 结论 | `DeepSeek-v2-Lite/sweep/sweep_analysis_report_zh.md` |
