# 跨层 Control Hand-Off 因果验证实验计划

## Summary
实现冻结 MoE CausalLM 的 token 级跨层干预实验：在第 `l` 个 MoE 层只替换目标 token 的 routed expert 聚合输出，然后从该层之后继续完整前向，记录该 token 对应 next-token loss 的变化，并检验下一层 router control 指标是否预测损失变化。默认输出目录为 `Investigation/results/causal_validation_of_control_signal`。

## Key Changes
- 新增独立实验 CLI：`run_handoff_intervention.py`。
  - 默认 WikiText-2，支持 `--model_path --output_dir --layers --max_samples --max_length --max_tokens --top_k --seed --interventions --weight_policies --smoke`。
  - 模型 `eval()`，全部参数 `requires_grad=False`。
  - 自动识别 MoE 层、router、expert aggregation、shared expert、residual 路径和逐 token CausalLM loss；DeepSeek-V2-Lite 作为首个 verified adapter。
- 干预语义：
  - 只在目标层 `l`、目标 token `t` 替换 routed expert 聚合输出。
  - 第 `l` 层之后的所有层都基于干预后的 residual stream 正常继续前向。
  - 最终 `L_i` 是位置 `t` 对 next token `input_ids[t+1]` 的 cross-entropy loss。
- 干预集合：
  - `baseline_topk`
  - `remove_top1`
  - `remove_topk`
  - `expand_top3k`
  - `expand_top5k`
  - `add_bottom1`
  - `add_bottomk`
  - `replace_top1_bottom1`
  - `replace_topk_bottomk`
  - `replace_random`
  - 额外 `skip_current_moe` 作为 `c_zero` 基线。
- 权重策略：
  - 默认 `native_mass`：不缩放到 baseline 总量。原来贡献是 `sum_i alpha_i e_i`，删除就是少一项，增加就是多一项，替换就是直接换成对应专家的 router 权重贡献。
  - 可选 `renormalized`：对干预后专家集合按原 router logits 重新 softmax，用于对比“只看专家集合相对分配”的版本。
  - 文档明确：`native_mass` 同时改变专家身份和 routed contribution 强度；这是主实验的因果贡献设定。
- Control 指标：
  - 不做额外 L2 normalization。
  - 若模型 router 前确实有 RMSNorm/LayerNorm，则使用真正送入 router 的那个表示；DeepSeek 中即 `post_attention_layernorm` 后的 MLP/gate 输入。
  - 构造 `Q = orth(W.T)`，只保留 `D x rank` 正交基，不显式构造 `D x D` 投影矩阵。
  - `c = Q @ (Q.T @ x_router)`，同时保存功能性指标 `z = W x_router`。
  - README 明确：control 范数是强度指标，不等同于 control 质量。
- 输出组织：
  - 根目录：`Investigation/results/causal_validation_of_control_signal/<run_id>/`。
  - 各干预方式分别写入子目录：`interventions/<intervention>/<weight_policy>/shard_*.parquet`，csv fallback。
  - 同时生成合并索引：`all_results.parquet` 或 `all_results.csv`。
  - 每行包含：`model, sample_id, pos, token_id, layer, next_moe_layer, intervention, weight_policy, original_experts, new_experts, original_weights, new_weights, control_norm_ratio, control_relative_distance, state_alignment, handoff_alignment, router_logit_distance, router_probability_KL, next_layer_topk_overlap, next_layer_router_entropy, next_layer_logit_margin, L_star, L_i, delta_token_loss`。
- 自动分析：
  - 实验结束后自动运行 `analyze_handoff.py`。
  - 输出 `analysis/summary.md`、`analysis/tables/*.csv`、`analysis/figures/*.png`。
  - 图表包括：干预效果曲线、按层 heatmap、delta loss 分布、control distance/alignment/norm 与 delta loss 的分箱曲线、不同干预族的配对比较图。
  - 控制台最后打印最直观结论：哪些层/干预损失影响最大，哪些 control 指标与 `delta_token_loss` 相关最高，以及 full run 时间估计。

## Analysis Details
- 每层和跨层计算均值、标准误、cluster bootstrap 95% CI。
- Spearman：
  - `control_relative_distance` vs `delta_token_loss`
  - `1 - handoff_alignment` vs `delta_token_loss`
  - `abs(control_norm_ratio - 1)` vs `delta_token_loss`
- 配对比较：
  - `baseline_topk` vs bottom 系列
  - `baseline_topk` vs random
  - top removal vs replacement
  - `native_mass` vs `renormalized`
- 回归：
  - `delta_token_loss ~ control_relative_distance + (1 - handoff_alignment) + abs(control_norm_ratio - 1) + router_logit_distance + layer fixed effects`

## Test Plan
- 10 样本 smoke test：
  - `python Investigation/run_handoff_intervention.py --model_path ... --output_dir Investigation/results/causal_validation_of_control_signal --max_samples 10 --max_length 128 --max_tokens 64 --layers auto --top_k 6 --seed 0 --smoke`
  - 自动运行分析并打印总耗时、每 token-layer-intervention 平均耗时、完整实验预计耗时。
- Baseline 复现：
  - `baseline_topk/native_mass` 的第 `l` 层输出、下一层 router logits、目标 token final loss 与原始前向在容差内一致。
- 目标定位：
  - hook 比较确认只有目标层目标 token 的 routed expert 聚合输出被替换。
  - 目标层其他 token 不变；目标层之前所有层不变；目标层之后允许自然传播变化。
- 指标验证：
  - `Q` 列正交。
  - 未构造 `D x D` 投影。
  - KL、entropy、margin、top-k overlap 边界值正确。
- 输出验证：
  - 每个 intervention 子目录有结果 shard。
  - 合并结果可完整读回。
  - 自动分析脚本可从分目录直接汇总。
  - 计划文件已保存到 `/home/ma-user/work/cxw/AFBM/Investigation/exp_implementation_plan/`。

## Assumptions
- 默认主实验权重策略为 `native_mass`，不使用 matched-mass/fixed-mass 缩放。
- `renormalized` 只作为补充对照。
- 实验采用 prefill `use_cache=False`，不覆盖 decode/cache 路径。
- 第一版不修改模型源码，只用 hooks/临时 forward patch。
