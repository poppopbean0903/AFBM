# Task 5: Router Top-k vs PF Alignment Top-k

## 目的

本任务检验实际 router top-k experts 与 parameter-flow alignment top-k experts 是否一致，以及这种一致性和 token loss/correctness 的关系。默认 row selector 覆盖所有 MoE 层；greedy-span selector 只在重点层计算。

## 主要结果

- L19 `row`: mean overlap `3.606/6`, mean jaccard `0.455`, Spearman(overlap, loss) `0.0486`, Spearman(coverage_gain, loss) `0.0024`, mean coverage gain `-0.0023`.
- L19 `greedy`: mean overlap `2.153/6`, mean jaccard `0.227`, Spearman(overlap, loss) `0.0208`, Spearman(coverage_gain, loss) `-0.1087`, mean coverage gain `0.1339`.
- L23 `row`: mean overlap `3.507/6`, mean jaccard `0.435`, Spearman(overlap, loss) `0.1289`, Spearman(coverage_gain, loss) `-0.0805`, mean coverage gain `0.0025`.
- L23 `greedy`: mean overlap `2.065/6`, mean jaccard `0.216`, Spearman(overlap, loss) `0.1018`, Spearman(coverage_gain, loss) `-0.0872`, mean coverage gain `0.1219`.

## Overlap 分组

- L19 row: overlap=0 mean loss `2.5910`, accuracy `0.5515`; overlap=6 mean loss `2.4671`, accuracy `0.4698`.
- L23 row: overlap=0 mean loss `1.1895`, accuracy `0.7259`; overlap=6 mean loss `3.3087`, accuracy `0.3227`.

## Loss Quartile 中的 overlap 分布

- L19 row Q4-high-loss top overlap bins: overlap=4 frac=0.368, overlap=3 frac=0.260, overlap=5 frac=0.193.
- L23 row Q4-high-loss top overlap bins: overlap=4 frac=0.389, overlap=3 frac=0.273, overlap=5 frac=0.175.

## Counterfactual

- L19 `add_row_top3/native_mass`: triggered `1.000`, mean delta loss `-0.0007`, median `-0.0000`, frac(delta<0) `0.5039`, delta true-logit `0.0020`, delta margin `0.0016`, KL `0.0012`, accuracy `0.4839 -> 0.4840`.
- L19 `add_row_top3/renormalized`: triggered `1.000`, mean delta loss `0.0219`, median `0.0017`, frac(delta<0) `0.4563`, delta true-logit `-0.0185`, delta margin `-0.0372`, KL `0.0247`, accuracy `0.4839 -> 0.4812`.
- L19 `alpha_blend_0.1/native_mass`: triggered `0.007`, mean delta loss `-0.0002`, median `-0.0000`, frac(delta<0) `0.5031`, delta true-logit `0.0010`, delta margin `0.0005`, KL `0.0008`, accuracy `0.4839 -> 0.4841`.
- L19 `alpha_blend_0.1/renormalized`: triggered `0.007`, mean delta loss `0.0331`, median `0.0033`, frac(delta<0) `0.4423`, delta true-logit `-0.0560`, delta margin `-0.0583`, KL `0.0350`, accuracy `0.4839 -> 0.4798`.
- L19 `alpha_blend_0.2/native_mass`: triggered `0.007`, mean delta loss `-0.0003`, median `-0.0000`, frac(delta<0) `0.5047`, delta true-logit `0.0008`, delta margin `0.0006`, KL `0.0008`, accuracy `0.4839 -> 0.4840`.
- L19 `alpha_blend_0.2/renormalized`: triggered `0.007`, mean delta loss `0.0332`, median `0.0033`, frac(delta<0) `0.4425`, delta true-logit `-0.0560`, delta margin `-0.0582`, KL `0.0351`, accuracy `0.4839 -> 0.4797`.
- L19 `keep_top3_plus_pf_tail/native_mass`: triggered `0.007`, mean delta loss `-0.0003`, median `-0.0000`, frac(delta<0) `0.5023`, delta true-logit `0.0009`, delta margin `0.0003`, KL `0.0008`, accuracy `0.4839 -> 0.4845`.
- L19 `keep_top3_plus_pf_tail/renormalized`: triggered `0.007`, mean delta loss `0.0332`, median `0.0034`, frac(delta<0) `0.4417`, delta true-logit `-0.0560`, delta margin `-0.0585`, KL `0.0351`, accuracy `0.4839 -> 0.4795`.
- L19 `replace_row_topk/native_mass`: triggered `1.000`, mean delta loss `0.0021`, median `0.0000`, frac(delta<0) `0.4971`, delta true-logit `-0.0091`, delta margin `-0.0031`, KL `0.0050`, accuracy `0.4839 -> 0.4835`.
- L19 `replace_row_topk/renormalized`: triggered `1.000`, mean delta loss `0.0529`, median `0.0069`, frac(delta<0) `0.4257`, delta true-logit `-0.1241`, delta margin `-0.0926`, KL `0.0581`, accuracy `0.4839 -> 0.4771`.
- L19 `swap1/native_mass`: triggered `0.007`, mean delta loss `-0.0003`, median `-0.0000`, frac(delta<0) `0.5023`, delta true-logit `0.0009`, delta margin `0.0002`, KL `0.0008`, accuracy `0.4839 -> 0.4837`.
- L19 `swap1/renormalized`: triggered `0.007`, mean delta loss `0.0332`, median `0.0035`, frac(delta<0) `0.4410`, delta true-logit `-0.0562`, delta margin `-0.0583`, KL `0.0351`, accuracy `0.4839 -> 0.4797`.
- L19 `swap2/native_mass`: triggered `0.007`, mean delta loss `-0.0002`, median `-0.0000`, frac(delta<0) `0.5045`, delta true-logit `0.0006`, delta margin `0.0005`, KL `0.0008`, accuracy `0.4839 -> 0.4841`.
- L19 `swap2/renormalized`: triggered `0.007`, mean delta loss `0.0330`, median `0.0034`, frac(delta<0) `0.4416`, delta true-logit `-0.0559`, delta margin `-0.0582`, KL `0.0351`, accuracy `0.4839 -> 0.4798`.
- L23 `add_row_top3/native_mass`: triggered `1.000`, mean delta loss `-0.0007`, median `-0.0000`, frac(delta<0) `0.5046`, delta true-logit `0.0013`, delta margin `0.0014`, KL `0.0010`, accuracy `0.4839 -> 0.4838`.
- L23 `add_row_top3/renormalized`: triggered `1.000`, mean delta loss `0.0533`, median `0.0031`, frac(delta<0) `0.4547`, delta true-logit `-0.1964`, delta margin `-0.0685`, KL `0.0467`, accuracy `0.4839 -> 0.4760`.
- L23 `alpha_blend_0.1/native_mass`: triggered `0.006`, mean delta loss `-0.0002`, median `-0.0000`, frac(delta<0) `0.5016`, delta true-logit `-0.0000`, delta margin `0.0006`, KL `0.0005`, accuracy `0.4839 -> 0.4843`.
- L23 `alpha_blend_0.1/renormalized`: triggered `0.006`, mean delta loss `0.0780`, median `0.0082`, frac(delta<0) `0.4302`, delta true-logit `-0.2907`, delta margin `-0.1059`, KL `0.0688`, accuracy `0.4839 -> 0.4719`.
- L23 `alpha_blend_0.2/native_mass`: triggered `0.006`, mean delta loss `-0.0002`, median `-0.0000`, frac(delta<0) `0.5004`, delta true-logit `0.0002`, delta margin `0.0007`, KL `0.0005`, accuracy `0.4839 -> 0.4842`.
- L23 `alpha_blend_0.2/renormalized`: triggered `0.006`, mean delta loss `0.0780`, median `0.0082`, frac(delta<0) `0.4302`, delta true-logit `-0.2905`, delta margin `-0.1059`, KL `0.0688`, accuracy `0.4839 -> 0.4717`.
- L23 `keep_top3_plus_pf_tail/native_mass`: triggered `0.006`, mean delta loss `-0.0003`, median `-0.0000`, frac(delta<0) `0.5020`, delta true-logit `0.0001`, delta margin `0.0007`, KL `0.0006`, accuracy `0.4839 -> 0.4843`.
- L23 `keep_top3_plus_pf_tail/renormalized`: triggered `0.006`, mean delta loss `0.0779`, median `0.0082`, frac(delta<0) `0.4297`, delta true-logit `-0.2906`, delta margin `-0.1060`, KL `0.0688`, accuracy `0.4839 -> 0.4720`.
- L23 `replace_row_topk/native_mass`: triggered `1.000`, mean delta loss `0.0062`, median `0.0002`, frac(delta<0) `0.4780`, delta true-logit `0.0135`, delta margin `-0.0126`, KL `0.0080`, accuracy `0.4839 -> 0.4840`.
- L23 `replace_row_topk/renormalized`: triggered `1.000`, mean delta loss `0.1204`, median `0.0141`, frac(delta<0) `0.4120`, delta true-logit `-0.3433`, delta margin `-0.1704`, KL `0.1138`, accuracy `0.4839 -> 0.4672`.
- L23 `swap1/native_mass`: triggered `0.006`, mean delta loss `-0.0002`, median `-0.0000`, frac(delta<0) `0.5005`, delta true-logit `-0.0000`, delta margin `0.0007`, KL `0.0005`, accuracy `0.4839 -> 0.4841`.
- L23 `swap1/renormalized`: triggered `0.006`, mean delta loss `0.0781`, median `0.0080`, frac(delta<0) `0.4307`, delta true-logit `-0.2907`, delta margin `-0.1061`, KL `0.0688`, accuracy `0.4839 -> 0.4716`.
- L23 `swap2/native_mass`: triggered `0.006`, mean delta loss `-0.0003`, median `-0.0000`, frac(delta<0) `0.5018`, delta true-logit `0.0001`, delta margin `0.0008`, KL `0.0005`, accuracy `0.4839 -> 0.4844`.
- L23 `swap2/renormalized`: triggered `0.006`, mean delta loss `0.0779`, median `0.0082`, frac(delta<0) `0.4298`, delta true-logit `-0.2907`, delta margin `-0.1060`, KL `0.0688`, accuracy `0.4839 -> 0.4721`.

## Low-overlap / High-missing 条件

- L19 `add_row_top3/native_mass` on low-overlap high-missing: triggered `1.000`, mean delta loss `-0.0009`, frac(delta<0) `0.5026`, delta true-logit `0.0023`, delta margin `0.0015`.
- L19 `add_row_top3/renormalized` on low-overlap high-missing: triggered `1.000`, mean delta loss `0.0193`, frac(delta<0) `0.4675`, delta true-logit `-0.0172`, delta margin `-0.0333`.
- L19 `alpha_blend_0.1/native_mass` on low-overlap high-missing: triggered `0.018`, mean delta loss `-0.0004`, frac(delta<0) `0.4998`, delta true-logit `0.0010`, delta margin `0.0003`.
- L19 `alpha_blend_0.1/renormalized` on low-overlap high-missing: triggered `0.018`, mean delta loss `0.0314`, frac(delta<0) `0.4519`, delta true-logit `-0.0578`, delta margin `-0.0550`.
- L19 `alpha_blend_0.2/native_mass` on low-overlap high-missing: triggered `0.018`, mean delta loss `-0.0005`, frac(delta<0) `0.5011`, delta true-logit `0.0009`, delta margin `0.0005`.
- L19 `alpha_blend_0.2/renormalized` on low-overlap high-missing: triggered `0.018`, mean delta loss `0.0316`, frac(delta<0) `0.4512`, delta true-logit `-0.0578`, delta margin `-0.0549`.
- L19 `keep_top3_plus_pf_tail/native_mass` on low-overlap high-missing: triggered `0.018`, mean delta loss `-0.0003`, frac(delta<0) `0.4969`, delta true-logit `0.0006`, delta margin `0.0002`.
- L19 `keep_top3_plus_pf_tail/renormalized` on low-overlap high-missing: triggered `0.018`, mean delta loss `0.0315`, frac(delta<0) `0.4513`, delta true-logit `-0.0574`, delta margin `-0.0552`.
- L19 `replace_row_topk/native_mass` on low-overlap high-missing: triggered `1.000`, mean delta loss `0.0026`, frac(delta<0) `0.5001`, delta true-logit `-0.0065`, delta margin `-0.0037`.
- L19 `replace_row_topk/renormalized` on low-overlap high-missing: triggered `1.000`, mean delta loss `0.0554`, frac(delta<0) `0.4351`, delta true-logit `-0.1347`, delta margin `-0.0951`.
- L19 `swap1/native_mass` on low-overlap high-missing: triggered `0.018`, mean delta loss `-0.0006`, frac(delta<0) `0.5006`, delta true-logit `0.0012`, delta margin `0.0008`.
- L19 `swap1/renormalized` on low-overlap high-missing: triggered `0.018`, mean delta loss `0.0317`, frac(delta<0) `0.4502`, delta true-logit `-0.0582`, delta margin `-0.0550`.
- L19 `swap2/native_mass` on low-overlap high-missing: triggered `0.018`, mean delta loss `-0.0004`, frac(delta<0) `0.5005`, delta true-logit `0.0004`, delta margin `0.0007`.
- L19 `swap2/renormalized` on low-overlap high-missing: triggered `0.018`, mean delta loss `0.0312`, frac(delta<0) `0.4520`, delta true-logit `-0.0575`, delta margin `-0.0545`.
- L23 `add_row_top3/native_mass` on low-overlap high-missing: triggered `1.000`, mean delta loss `-0.0003`, frac(delta<0) `0.4972`, delta true-logit `-0.0010`, delta margin `0.0018`.
- L23 `add_row_top3/renormalized` on low-overlap high-missing: triggered `1.000`, mean delta loss `0.0590`, frac(delta<0) `0.4513`, delta true-logit `-0.1782`, delta margin `-0.0707`.
- L23 `alpha_blend_0.1/native_mass` on low-overlap high-missing: triggered `0.015`, mean delta loss `-0.0003`, frac(delta<0) `0.5069`, delta true-logit `-0.0002`, delta margin `0.0009`.
- L23 `alpha_blend_0.1/renormalized` on low-overlap high-missing: triggered `0.015`, mean delta loss `0.0836`, frac(delta<0) `0.4283`, delta true-logit `-0.2661`, delta margin `-0.1093`.
- L23 `alpha_blend_0.2/native_mass` on low-overlap high-missing: triggered `0.015`, mean delta loss `-0.0004`, frac(delta<0) `0.5081`, delta true-logit `0.0000`, delta margin `0.0011`.
- L23 `alpha_blend_0.2/renormalized` on low-overlap high-missing: triggered `0.015`, mean delta loss `0.0835`, frac(delta<0) `0.4286`, delta true-logit `-0.2657`, delta margin `-0.1093`.
- L23 `keep_top3_plus_pf_tail/native_mass` on low-overlap high-missing: triggered `0.015`, mean delta loss `-0.0005`, frac(delta<0) `0.5117`, delta true-logit `0.0000`, delta margin `0.0010`.
- L23 `keep_top3_plus_pf_tail/renormalized` on low-overlap high-missing: triggered `0.015`, mean delta loss `0.0834`, frac(delta<0) `0.4272`, delta true-logit `-0.2661`, delta margin `-0.1095`.
- L23 `replace_row_topk/native_mass` on low-overlap high-missing: triggered `1.000`, mean delta loss `0.0032`, frac(delta<0) `0.4829`, delta true-logit `0.0294`, delta margin `-0.0048`.
- L23 `replace_row_topk/renormalized` on low-overlap high-missing: triggered `1.000`, mean delta loss `0.1289`, frac(delta<0) `0.4126`, delta true-logit `-0.2913`, delta margin `-0.1695`.
- L23 `swap1/native_mass` on low-overlap high-missing: triggered `0.015`, mean delta loss `-0.0004`, frac(delta<0) `0.5082`, delta true-logit `-0.0001`, delta margin `0.0010`.
- L23 `swap1/renormalized` on low-overlap high-missing: triggered `0.015`, mean delta loss `0.0838`, frac(delta<0) `0.4297`, delta true-logit `-0.2659`, delta margin `-0.1095`.
- L23 `swap2/native_mass` on low-overlap high-missing: triggered `0.015`, mean delta loss `-0.0004`, frac(delta<0) `0.5081`, delta true-logit `-0.0001`, delta margin `0.0009`.
- L23 `swap2/renormalized` on low-overlap high-missing: triggered `0.015`, mean delta loss `0.0835`, frac(delta<0) `0.4272`, delta true-logit `-0.2661`, delta margin `-0.1096`.

## 输出文件

- `task5_overlap_summary_by_layer.csv`
- `task5_overlap_loss_groups.csv`
- `task5_loss_quartile_overlap_distribution.csv`
- `task5_conditioned_pf_global_overlap_loss.csv`
- `task5_counterfactual_summary.csv` / `task5_counterfactual_by_overlap_missing.csv`（若运行 counterfactual）
- `task5b_counterfactual_by_trigger.csv`（若运行 constrained Task 5b counterfactual）

解释时需注意：offline alignment top-k 是 oracle diagnostic，不等同于模型训练时可直接采用的路由策略；旧 counterfactual 是整层替换/扩展，会同时改变序列中所有 token 的后续上下文；Task 5b constrained counterfactual 只对触发 token 修改，其余 token 保持原 router。
