# Task 5: Router Top-k vs PF Alignment Top-k

## 目的

本任务检验实际 router top-k experts 与 parameter-flow alignment top-k experts 是否一致，以及这种一致性和 token loss/correctness 的关系。默认 row selector 覆盖所有 MoE 层；greedy-span selector 只在重点层计算。

## 主要结果

- L19 `row`: mean overlap `1.133/6`, mean jaccard `0.115`, Spearman(overlap, loss) `-0.0742`, Spearman(coverage_gain, loss) `0.0681`, mean coverage gain `0.1688`.
- L19 `greedy`: mean overlap `2.005/6`, mean jaccard `0.213`, Spearman(overlap, loss) `0.0368`, Spearman(coverage_gain, loss) `0.0716`, mean coverage gain `0.2942`.
- L23 `row`: mean overlap `0.811/6`, mean jaccard `0.081`, Spearman(overlap, loss) `-0.1737`, Spearman(coverage_gain, loss) `0.1478`, mean coverage gain `0.1488`.
- L23 `greedy`: mean overlap `1.854/6`, mean jaccard `0.195`, Spearman(overlap, loss) `-0.0083`, Spearman(coverage_gain, loss) `0.1760`, mean coverage gain `0.3169`.

## Overlap 分组

- L19 row: overlap=0 mean loss `2.6421`, accuracy `0.4562`; overlap=5 mean loss `3.6038`, accuracy `0.5714`.
- L23 row: overlap=0 mean loss `2.8396`, accuracy `0.4339`; overlap=5 mean loss `1.3465`, accuracy `0.7368`.

## Loss Quartile 中的 overlap 分布

- L19 row Q4-high-loss top overlap bins: overlap=1 frac=0.378, overlap=0 frac=0.335, overlap=2 frac=0.198.
- L23 row Q4-high-loss top overlap bins: overlap=0 frac=0.569, overlap=1 frac=0.287, overlap=2 frac=0.087.

## Counterfactual

- L19 `add_row_top3/native_mass`: triggered `1.000`, mean delta loss `-0.0008`, median `-0.0000`, frac(delta<0) `0.5129`, delta true-logit `-0.0032`, delta margin `0.0015`, KL `0.0009`, accuracy `0.4839 -> 0.4842`.
- L19 `add_row_top3/renormalized`: triggered `1.000`, mean delta loss `0.0241`, median `0.0018`, frac(delta<0) `0.4548`, delta true-logit `-0.0194`, delta margin `-0.0412`, KL `0.0262`, accuracy `0.4839 -> 0.4813`.
- L19 `alpha_blend_0.1/native_mass`: triggered `0.122`, mean delta loss `-0.0006`, median `-0.0000`, frac(delta<0) `0.5045`, delta true-logit `0.0010`, delta margin `0.0007`, KL `0.0008`, accuracy `0.4839 -> 0.4844`.
- L19 `alpha_blend_0.1/renormalized`: triggered `0.122`, mean delta loss `0.0331`, median `0.0035`, frac(delta<0) `0.4424`, delta true-logit `-0.0557`, delta margin `-0.0585`, KL `0.0351`, accuracy `0.4839 -> 0.4800`.
- L19 `alpha_blend_0.2/native_mass`: triggered `0.122`, mean delta loss `-0.0004`, median `-0.0000`, frac(delta<0) `0.5055`, delta true-logit `0.0007`, delta margin `0.0007`, KL `0.0008`, accuracy `0.4839 -> 0.4843`.
- L19 `alpha_blend_0.2/renormalized`: triggered `0.122`, mean delta loss `0.0331`, median `0.0035`, frac(delta<0) `0.4409`, delta true-logit `-0.0565`, delta margin `-0.0584`, KL `0.0352`, accuracy `0.4839 -> 0.4801`.
- L19 `keep_top3_plus_pf_tail/native_mass`: triggered `0.122`, mean delta loss `-0.0005`, median `-0.0000`, frac(delta<0) `0.5038`, delta true-logit `0.0005`, delta margin `0.0007`, KL `0.0010`, accuracy `0.4839 -> 0.4836`.
- L19 `keep_top3_plus_pf_tail/renormalized`: triggered `0.122`, mean delta loss `0.0339`, median `0.0036`, frac(delta<0) `0.4405`, delta true-logit `-0.0612`, delta margin `-0.0594`, KL `0.0367`, accuracy `0.4839 -> 0.4795`.
- L19 `replace_row_topk/native_mass`: triggered `1.000`, mean delta loss `0.0356`, median `0.0022`, frac(delta<0) `0.4491`, delta true-logit `-0.1369`, delta margin `-0.0684`, KL `0.0405`, accuracy `0.4839 -> 0.4792`.
- L19 `replace_row_topk/renormalized`: triggered `1.000`, mean delta loss `0.1297`, median `0.0182`, frac(delta<0) `0.3963`, delta true-logit `-0.3188`, delta margin `-0.2200`, KL `0.1369`, accuracy `0.4839 -> 0.4630`.
- L19 `swap1/native_mass`: triggered `0.122`, mean delta loss `-0.0004`, median `-0.0000`, frac(delta<0) `0.5047`, delta true-logit `0.0005`, delta margin `0.0005`, KL `0.0008`, accuracy `0.4839 -> 0.4840`.
- L19 `swap1/renormalized`: triggered `0.122`, mean delta loss `0.0330`, median `0.0035`, frac(delta<0) `0.4420`, delta true-logit `-0.0567`, delta margin `-0.0580`, KL `0.0354`, accuracy `0.4839 -> 0.4799`.
- L19 `swap2/native_mass`: triggered `0.122`, mean delta loss `-0.0003`, median `-0.0000`, frac(delta<0) `0.5044`, delta true-logit `-0.0001`, delta margin `0.0003`, KL `0.0009`, accuracy `0.4839 -> 0.4843`.
- L19 `swap2/renormalized`: triggered `0.122`, mean delta loss `0.0337`, median `0.0035`, frac(delta<0) `0.4411`, delta true-logit `-0.0593`, delta margin `-0.0591`, KL `0.0360`, accuracy `0.4839 -> 0.4802`.
- L23 `add_row_top3/native_mass`: triggered `1.000`, mean delta loss `-0.0002`, median `0.0001`, frac(delta<0) `0.4613`, delta true-logit `0.0048`, delta margin `0.0005`, KL `0.0008`, accuracy `0.4839 -> 0.4843`.
- L23 `add_row_top3/renormalized`: triggered `1.000`, mean delta loss `0.0564`, median `0.0047`, frac(delta<0) `0.4455`, delta true-logit `-0.1959`, delta margin `-0.0721`, KL `0.0494`, accuracy `0.4839 -> 0.4748`.
- L23 `alpha_blend_0.1/native_mass`: triggered `0.134`, mean delta loss `-0.0002`, median `0.0000`, frac(delta<0) `0.4985`, delta true-logit `0.0002`, delta margin `0.0006`, KL `0.0006`, accuracy `0.4839 -> 0.4845`.
- L23 `alpha_blend_0.1/renormalized`: triggered `0.134`, mean delta loss `0.0780`, median `0.0080`, frac(delta<0) `0.4302`, delta true-logit `-0.2904`, delta margin `-0.1061`, KL `0.0688`, accuracy `0.4839 -> 0.4714`.
- L23 `alpha_blend_0.2/native_mass`: triggered `0.134`, mean delta loss `-0.0001`, median `0.0000`, frac(delta<0) `0.4979`, delta true-logit `0.0005`, delta margin `0.0002`, KL `0.0006`, accuracy `0.4839 -> 0.4839`.
- L23 `alpha_blend_0.2/renormalized`: triggered `0.134`, mean delta loss `0.0783`, median `0.0080`, frac(delta<0) `0.4309`, delta true-logit `-0.2900`, delta margin `-0.1063`, KL `0.0691`, accuracy `0.4839 -> 0.4715`.
- L23 `keep_top3_plus_pf_tail/native_mass`: triggered `0.134`, mean delta loss `0.0005`, median `0.0000`, frac(delta<0) `0.4929`, delta true-logit `0.0026`, delta margin `-0.0002`, KL `0.0010`, accuracy `0.4839 -> 0.4845`.
- L23 `keep_top3_plus_pf_tail/renormalized`: triggered `0.134`, mean delta loss `0.0836`, median `0.0088`, frac(delta<0) `0.4276`, delta true-logit `-0.2998`, delta margin `-0.1120`, KL `0.0742`, accuracy `0.4839 -> 0.4708`.
- L23 `replace_row_topk/native_mass`: triggered `1.000`, mean delta loss `0.0413`, median `0.0020`, frac(delta<0) `0.4464`, delta true-logit `-0.1519`, delta margin `-0.0671`, KL `0.0461`, accuracy `0.4839 -> 0.4801`.
- L23 `replace_row_topk/renormalized`: triggered `1.000`, mean delta loss `0.0973`, median `0.0049`, frac(delta<0) `0.4318`, delta true-logit `-0.2133`, delta margin `-0.1446`, KL `0.0991`, accuracy `0.4839 -> 0.4724`.
- L23 `swap1/native_mass`: triggered `0.134`, mean delta loss `0.0002`, median `0.0000`, frac(delta<0) `0.4957`, delta true-logit `0.0007`, delta margin `-0.0001`, KL `0.0007`, accuracy `0.4839 -> 0.4841`.
- L23 `swap1/renormalized`: triggered `0.134`, mean delta loss `0.0791`, median `0.0079`, frac(delta<0) `0.4319`, delta true-logit `-0.2913`, delta margin `-0.1072`, KL `0.0698`, accuracy `0.4839 -> 0.4713`.
- L23 `swap2/native_mass`: triggered `0.134`, mean delta loss `0.0002`, median `0.0000`, frac(delta<0) `0.4927`, delta true-logit `0.0018`, delta margin `-0.0001`, KL `0.0008`, accuracy `0.4839 -> 0.4845`.
- L23 `swap2/renormalized`: triggered `0.134`, mean delta loss `0.0815`, median `0.0086`, frac(delta<0) `0.4297`, delta true-logit `-0.2943`, delta margin `-0.1100`, KL `0.0716`, accuracy `0.4839 -> 0.4716`.

## Low-overlap / High-missing 条件

- L19 `add_row_top3/native_mass` on low-overlap high-missing: triggered `1.000`, mean delta loss `-0.0003`, frac(delta<0) `0.5075`, delta true-logit `-0.0031`, delta margin `0.0006`.
- L19 `add_row_top3/renormalized` on low-overlap high-missing: triggered `1.000`, mean delta loss `0.0285`, frac(delta<0) `0.4662`, delta true-logit `-0.0076`, delta margin `-0.0356`.
- L19 `alpha_blend_0.1/native_mass` on low-overlap high-missing: triggered `0.275`, mean delta loss `-0.0006`, frac(delta<0) `0.5052`, delta true-logit `0.0004`, delta margin `0.0011`.
- L19 `alpha_blend_0.1/renormalized` on low-overlap high-missing: triggered `0.275`, mean delta loss `0.0391`, frac(delta<0) `0.4532`, delta true-logit `-0.0459`, delta margin `-0.0498`.
- L19 `alpha_blend_0.2/native_mass` on low-overlap high-missing: triggered `0.275`, mean delta loss `-0.0004`, frac(delta<0) `0.5074`, delta true-logit `0.0005`, delta margin `0.0007`.
- L19 `alpha_blend_0.2/renormalized` on low-overlap high-missing: triggered `0.275`, mean delta loss `0.0389`, frac(delta<0) `0.4521`, delta true-logit `-0.0463`, delta margin `-0.0493`.
- L19 `keep_top3_plus_pf_tail/native_mass` on low-overlap high-missing: triggered `0.275`, mean delta loss `-0.0005`, frac(delta<0) `0.5028`, delta true-logit `0.0003`, delta margin `0.0006`.
- L19 `keep_top3_plus_pf_tail/renormalized` on low-overlap high-missing: triggered `0.275`, mean delta loss `0.0412`, frac(delta<0) `0.4532`, delta true-logit `-0.0548`, delta margin `-0.0520`.
- L19 `replace_row_topk/native_mass` on low-overlap high-missing: triggered `1.000`, mean delta loss `0.0252`, frac(delta<0) `0.4630`, delta true-logit `-0.1135`, delta margin `-0.0304`.
- L19 `replace_row_topk/renormalized` on low-overlap high-missing: triggered `1.000`, mean delta loss `0.0995`, frac(delta<0) `0.4256`, delta true-logit `-0.2108`, delta margin `-0.1192`.
- L19 `swap1/native_mass` on low-overlap high-missing: triggered `0.275`, mean delta loss `-0.0004`, frac(delta<0) `0.5067`, delta true-logit `0.0005`, delta margin `0.0004`.
- L19 `swap1/renormalized` on low-overlap high-missing: triggered `0.275`, mean delta loss `0.0394`, frac(delta<0) `0.4527`, delta true-logit `-0.0477`, delta margin `-0.0498`.
- L19 `swap2/native_mass` on low-overlap high-missing: triggered `0.275`, mean delta loss `-0.0003`, frac(delta<0) `0.5070`, delta true-logit `-0.0002`, delta margin `0.0006`.
- L19 `swap2/renormalized` on low-overlap high-missing: triggered `0.275`, mean delta loss `0.0411`, frac(delta<0) `0.4501`, delta true-logit `-0.0528`, delta margin `-0.0519`.
- L23 `add_row_top3/native_mass` on low-overlap high-missing: triggered `1.000`, mean delta loss `-0.0003`, frac(delta<0) `0.4475`, delta true-logit `0.0052`, delta margin `0.0001`.
- L23 `add_row_top3/renormalized` on low-overlap high-missing: triggered `1.000`, mean delta loss `0.0634`, frac(delta<0) `0.4326`, delta true-logit `-0.2779`, delta margin `-0.0778`.
- L23 `alpha_blend_0.1/native_mass` on low-overlap high-missing: triggered `0.274`, mean delta loss `-0.0002`, frac(delta<0) `0.4960`, delta true-logit `0.0006`, delta margin `0.0007`.
- L23 `alpha_blend_0.1/renormalized` on low-overlap high-missing: triggered `0.274`, mean delta loss `0.0893`, frac(delta<0) `0.4177`, delta true-logit `-0.3907`, delta margin `-0.1111`.
- L23 `alpha_blend_0.2/native_mass` on low-overlap high-missing: triggered `0.274`, mean delta loss `-0.0003`, frac(delta<0) `0.4958`, delta true-logit `0.0016`, delta margin `0.0005`.
- L23 `alpha_blend_0.2/renormalized` on low-overlap high-missing: triggered `0.274`, mean delta loss `0.0899`, frac(delta<0) `0.4184`, delta true-logit `-0.3900`, delta margin `-0.1117`.
- L23 `keep_top3_plus_pf_tail/native_mass` on low-overlap high-missing: triggered `0.274`, mean delta loss `0.0011`, frac(delta<0) `0.4909`, delta true-logit `0.0048`, delta margin `-0.0009`.
- L23 `keep_top3_plus_pf_tail/renormalized` on low-overlap high-missing: triggered `0.274`, mean delta loss `0.1006`, frac(delta<0) `0.4124`, delta true-logit `-0.4129`, delta margin `-0.1237`.
- L23 `replace_row_topk/native_mass` on low-overlap high-missing: triggered `1.000`, mean delta loss `0.0559`, frac(delta<0) `0.4555`, delta true-logit `-0.1555`, delta margin `-0.0658`.
- L23 `replace_row_topk/renormalized` on low-overlap high-missing: triggered `1.000`, mean delta loss `0.1153`, frac(delta<0) `0.4403`, delta true-logit `-0.2149`, delta margin `-0.1414`.
- L23 `swap1/native_mass` on low-overlap high-missing: triggered `0.274`, mean delta loss `0.0003`, frac(delta<0) `0.4944`, delta true-logit `0.0018`, delta margin `-0.0003`.
- L23 `swap1/renormalized` on low-overlap high-missing: triggered `0.274`, mean delta loss `0.0916`, frac(delta<0) `0.4186`, delta true-logit `-0.3937`, delta margin `-0.1136`.
- L23 `swap2/native_mass` on low-overlap high-missing: triggered `0.274`, mean delta loss `0.0008`, frac(delta<0) `0.4856`, delta true-logit `0.0031`, delta margin `-0.0007`.
- L23 `swap2/renormalized` on low-overlap high-missing: triggered `0.274`, mean delta loss `0.0962`, frac(delta<0) `0.4141`, delta true-logit `-0.4012`, delta margin `-0.1193`.

## 输出文件

- `task5_overlap_summary_by_layer.csv`
- `task5_overlap_loss_groups.csv`
- `task5_loss_quartile_overlap_distribution.csv`
- `task5_conditioned_pf_global_overlap_loss.csv`
- `task5_counterfactual_summary.csv` / `task5_counterfactual_by_overlap_missing.csv`（若运行 counterfactual）
- `task5b_counterfactual_by_trigger.csv`（若运行 constrained Task 5b counterfactual）

解释时需注意：offline alignment top-k 是 oracle diagnostic，不等同于模型训练时可直接采用的路由策略；旧 counterfactual 是整层替换/扩展，会同时改变序列中所有 token 的后续上下文；Task 5b constrained counterfactual 只对触发 token 修改，其余 token 保持原 router。
