# Task6 三段规则到可学习 Gate 计划

## 研究目标
在每个 token 上不再“全量干预”，而是学习一个触发条件 `g(x)=1`：仅当样本满足某些几何/不确定性指标阈值时才执行干预。核心问题：
- 在给定风险预算下（如平均 `delta_loss` 不超过某值），能否显著提高 `delta_loss<0` 占比与改善幅度。
- 能否得到稳定、可解释、可迁移的阈值规律（而非仅对当前数据有效）。

## 可直接使用的数据
- `AFBM/Investigation/results/DeepSeek-v2-Lite/exp_geom/plots/task6/task6_counterfactual_samplewise.csv`
  - 提供 `delta_loss`, `correct_base/cf`, `loss_base`, `selector/intervention/weight_policy` 等。
- `AFBM/Investigation/results/DeepSeek-v2-Lite/exp_geom/task6/offline/shard_*.parquet`
  - 提供 `coverage`, `missing`, `coverage_gain_vs_router`, `recon_score`, `overlap_*` 等几何指标。
- `AFBM/Investigation/results/DeepSeek-v2-Lite/exp_geom/plots/task6/task6_improved_by_config.csv`
  - 先固定候选干预配置（建议每层选 top-1 或 top-3）。

## 方法设计（按你指定的三段规则）
1. 固定干预配置集
- 每层固定 1 个主配置（先用当前 best config）：
  - L19: `rv_greedy_router16/keep_router_top3_plus_recon_tail/ridge_alpha_pos_norm`
  - L23: `pf_row_alignment/keep_router_top3_plus_recon_tail/ridge_alpha_pos_norm`

2. 三段规则（每层独立阈值）
- 规则定义：
  - `overlap_with_router_topk >= t_overlap`（安全门）
  - `loss_base >= t_loss`（收益门）
  - `t_cov_low <= coverage <= t_cov_high`（去掉几何极端）
- 触发函数：
  - `gate=1` 当且仅当三个条件同时满足，否则 `gate=0`

3. 网格搜索与目标
- 搜索空间（按分位数）：
  - `t_overlap`: `{0,1,2,3,4}`
  - `t_loss`: `loss_base` 的 `{Q50,Q60,Q70,Q80,Q90}`
  - `t_cov_low/t_cov_high`: `coverage` 的上下分位组合（如 `[Q10,Q90]`, `[Q20,Q95]`, `[Q30,Q95]`）
- 主目标：
  - 最大化 `improved_frac = P(delta_loss<0 | gate=1)`
- 副作用监控（必须同时报）：
  - `mean_delta_loss|gate=1`
  - `flip_to_wrong_rate = P(correct_base=1, correct_cf=0 | gate=1)`
  - `trigger_rate = P(gate=1)`
- 若存在并列最优，优先 `mean_delta_loss` 更小（更安全）者。

## 实现顺序（先规则后学习）
1. 规则版（第一阶段）
- 读入并合并：
  - `task6_counterfactual_samplewise.csv`
  - `task6/offline/shard_*.parquet`（按 `seq_id,pos,layer,selector,prototype,candidate_range` 合并）
- 按 `seq_id` 做 train/val/test 切分（60/20/20）。
- 在 train+val 上网格搜索三段阈值；在 test 上一次性报告。
- 输出：
  - `task6_gate_rule_grid_results.csv`
  - `task6_gate_rule_best_thresholds.csv`
  - `task6_gate_rule_test_eval.csv`
  - 图：`rule_risk_coverage_L19.png`, `rule_risk_coverage_L23.png`

2. 可学习 Gate（第二阶段）
- 特征：`loss_base, coverage, overlap_with_router_topk, missing, coverage_gain_vs_router, gate_entropy`
- 模型：
  - 轻量 `logistic`（线性可解释）
  - `isotonic` 校准（输出概率单调校准）
- 标签：
  - `y = 1(delta_loss<0)`（优化 improved）
- 选择阈值：
  - 在 val 上扫 `p_hat` 阈值，目标同上（improved 最大，副作用受控）。
- 输出：
  - `task6_gate_learned_metrics.csv`
  - `task6_gate_learned_calibration.csv`
  - 图：`learned_gate_pr_curve.png`, `learned_gate_risk_coverage.png`

3. Conformal 风险控制（第三阶段）
- 在 calibration split 上做 split-conformal 阈值选择，使
  - `P(delta_loss>0 | gate=1)` 受控（经验上界 + 置信边界）
- 输出：
  - `task6_gate_conformal_thresholds.csv`
  - `task6_gate_conformal_test_eval.csv`

## 输出物
- 三段规则网格搜索结果与最佳阈值（层内独立）
- 规则版 test 集效果（improved、副作用、触发率）
- 可学习 gate 与 conformal 受控结果
- 方法与结论段落（可直接写入报告）
