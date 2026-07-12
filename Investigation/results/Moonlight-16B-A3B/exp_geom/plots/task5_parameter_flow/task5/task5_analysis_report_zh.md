# Task 5: Router Top-k vs PF Alignment Top-k

## 目的

本任务检验实际 router top-k experts 与 parameter-flow alignment top-k experts 是否一致，以及这种一致性和 token loss/correctness 的关系。默认 row selector 覆盖所有 MoE 层；greedy-span selector 只在重点层计算。

## 主要结果

- L19 `row`: mean overlap `1.770/6`, mean jaccard `0.185`, Spearman(overlap, loss) `0.0781`, Spearman(coverage_gain, loss) `-0.1511`, mean coverage gain `0.1880`.
- L19 `greedy`: mean overlap `2.112/6`, mean jaccard `0.222`, Spearman(overlap, loss) `0.0895`, Spearman(coverage_gain, loss) `-0.1476`, mean coverage gain `0.2636`.
- L23 `row`: mean overlap `1.286/6`, mean jaccard `0.130`, Spearman(overlap, loss) `0.0701`, Spearman(coverage_gain, loss) `-0.1337`, mean coverage gain `0.2280`.
- L23 `greedy`: mean overlap `1.966/6`, mean jaccard `0.205`, Spearman(overlap, loss) `0.0717`, Spearman(coverage_gain, loss) `-0.1219`, mean coverage gain `0.3092`.

## Overlap 分组

- L19 row: overlap=0 mean loss `2.4582`, accuracy `0.5338`; overlap=6 mean loss `2.3438`, accuracy `0.3750`.
- L23 row: overlap=0 mean loss `2.2634`, accuracy `0.5463`; overlap=5 mean loss `1.2749`, accuracy `0.6071`.

## Loss Quartile 中的 overlap 分布

- L19 row Q4-high-loss top overlap bins: overlap=2 frac=0.389, overlap=1 frac=0.283, overlap=3 frac=0.177.
- L23 row Q4-high-loss top overlap bins: overlap=1 frac=0.400, overlap=2 frac=0.338, overlap=0 frac=0.190.

## 输出文件

- `task5_overlap_summary_by_layer.csv`
- `task5_overlap_loss_groups.csv`
- `task5_loss_quartile_overlap_distribution.csv`
- `task5_conditioned_pf_global_overlap_loss.csv`
- `task5_counterfactual_summary.csv` / `task5_counterfactual_by_overlap_missing.csv`（若运行 counterfactual）
- `task5b_counterfactual_by_trigger.csv`（若运行 constrained Task 5b counterfactual）

解释时需注意：offline alignment top-k 是 oracle diagnostic，不等同于模型训练时可直接采用的路由策略；旧 counterfactual 是整层替换/扩展，会同时改变序列中所有 token 的后续上下文；Task 5b constrained counterfactual 只对触发 token 修改，其余 token 保持原 router。
