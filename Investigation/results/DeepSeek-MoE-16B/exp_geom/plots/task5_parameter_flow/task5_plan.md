# Task 5 Plan: router top-k vs parameter-flow alignment top-k

## Objective

检验“越对齐越擅长”是否需要改写为：`parameter_flow` 全专家对齐高更像 token 的专家需求/困难强度；真正决定低 loss 的，是实际 router top-k 是否覆盖这些 PF 对齐方向。

## Offline Diagnostics

1. 对每个 token、每个 MoE layer 计算：
   - `RouterTopK`: 模型 gate 实际选中的 top-6 experts。
   - `AlignTopK(row)`: 按 PF row squared-cosine alignment 选出的 top-6 experts。
   - `AlignTopK(greedy)`: 贪心最大化 PF selected span coverage 的 top-6 experts，默认只在 L19/L23 计算。
2. 对每个 token-layer 记录：
   - `overlap_count = |RouterTopK ∩ AlignTopK|`。
   - `jaccard`。
   - `rank_corr = Spearman(router_scores, align_scores)`。
   - router-selected 与 alignment-selected 的 PF coverage/missing。
   - `coverage_gain = coverage(AlignTopK) - coverage(RouterTopK)`。
   - `missing_reduction = missing(RouterTopK) - missing(AlignTopK)`。
3. 分析：
   - 按 layer 看 overlap/rank_corr/coverage_gain 与 loss 的 Spearman。
   - 按 overlap_count 看 token mean loss 和 accuracy。
   - 按 loss quartile 看 overlap_count 分布。
   - 在固定 PF global quartile 内看 overlap_count 与 loss 的关系。

## Counterfactuals / Task 5b

在深层 L19/L23 做整层 routing counterfactual：

1. `replace_row_topk`: 将该层所有 token 的 routed experts 替换为 PF row alignment top-6。
2. `add_row_top3`: 保留原 router top-6，再加入 PF alignment 最高的 3 个未选专家。
3. `keep_top3_plus_pf_tail`: 只对 low-overlap/high-missing/uncertain token 触发，固定 router top3，在 router top-m 候选内用 PF alignment 填充 tail。
4. `swap1` / `swap2`: 只对触发 token 替换 router tail 1/2 个专家，候选限制在 router top-m。
5. `alpha_blend_X`: 只对触发 token 在 router top-m 候选内按 router logit 与 PF score 的 row-zscore blend 选 top-k。
6. 对每个 intervention 运行 `native_mass` 与 `renormalized` 两种权重策略。
7. 记录每个 token 的 `delta_loss = L_cf - L_base`、true-token logit、margin、entropy、KL，并按 offline overlap/missing/loss quartile 分组。

## Interpretation

若 high-loss/high-missing token 系统性低 overlap，并且 constrained PF rerank/swap/blend 只在这些 token 上降低 loss 或相对更少伤害，支持“coverage 不足/专家错配”解释。若 coverage gain 离线明显但受约束干预仍不改善，则 PF missing 更可能是困难 marker，而不是可修复的 routing 缺陷。
