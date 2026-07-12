# Task 5: Router Top-k vs PF Alignment Top-k

## 目的

本任务检验实际 router top-k experts 与 parameter-flow alignment top-k experts 是否一致，以及这种一致性和 token loss/correctness 的关系。默认 row selector 覆盖所有 MoE 层；greedy-span selector 只在重点层计算。

## 主要结果

- L19 `row`: mean overlap `0.681/6`, mean jaccard `0.068`, Spearman(overlap, loss) `-0.1979`, Spearman(coverage_gain, loss) `0.1816`, mean coverage gain `0.1643`.
- L19 `greedy`: mean overlap `1.376/6`, mean jaccard `0.137`, Spearman(overlap, loss) `-0.0333`, Spearman(coverage_gain, loss) `0.1614`, mean coverage gain `0.2937`.
- L23 `row`: mean overlap `0.496/6`, mean jaccard `0.048`, Spearman(overlap, loss) `-0.1625`, Spearman(coverage_gain, loss) `0.1678`, mean coverage gain `0.2408`.
- L23 `greedy`: mean overlap `1.283/6`, mean jaccard `0.127`, Spearman(overlap, loss) `0.0031`, Spearman(coverage_gain, loss) `0.1894`, mean coverage gain `0.3479`.

## Overlap 分组

- L19 row: overlap=0 mean loss `2.8004`, accuracy `0.4316`; overlap=6 mean loss `0.0030`, accuracy `1.0000`.
- L23 row: overlap=0 mean loss `2.6802`, accuracy `0.4503`; overlap=5 mean loss `0.0126`, accuracy `1.0000`.

## Loss Quartile 中的 overlap 分布

- L19 row Q4-high-loss top overlap bins: overlap=0 frac=0.658, overlap=1 frac=0.266, overlap=2 frac=0.060.
- L23 row Q4-high-loss top overlap bins: overlap=0 frac=0.724, overlap=1 frac=0.231, overlap=2 frac=0.036.

## Counterfactual

- L19 `add_row_top3/native_mass`: triggered `1.000`, mean delta loss `-0.0006`, median `-0.0000`, frac(delta<0) `0.5161`, delta true-logit `-0.0053`, delta margin `0.0009`, KL `0.0009`, accuracy `0.4839 -> 0.4841`.
- L19 `add_row_top3/renormalized`: triggered `1.000`, mean delta loss `0.0246`, median `0.0022`, frac(delta<0) `0.4501`, delta true-logit `-0.0144`, delta margin `-0.0431`, KL `0.0266`, accuracy `0.4839 -> 0.4816`.
- L19 `alpha_blend_0.1/native_mass`: triggered `0.127`, mean delta loss `-0.0006`, median `-0.0000`, frac(delta<0) `0.5055`, delta true-logit `0.0011`, delta margin `0.0010`, KL `0.0008`, accuracy `0.4839 -> 0.4842`.
- L19 `alpha_blend_0.1/renormalized`: triggered `0.127`, mean delta loss `0.0329`, median `0.0034`, frac(delta<0) `0.4425`, delta true-logit `-0.0556`, delta margin `-0.0577`, KL `0.0351`, accuracy `0.4839 -> 0.4800`.
- L19 `alpha_blend_0.2/native_mass`: triggered `0.127`, mean delta loss `-0.0004`, median `-0.0000`, frac(delta<0) `0.5013`, delta true-logit `0.0002`, delta margin `0.0001`, KL `0.0008`, accuracy `0.4839 -> 0.4843`.
- L19 `alpha_blend_0.2/renormalized`: triggered `0.127`, mean delta loss `0.0333`, median `0.0035`, frac(delta<0) `0.4411`, delta true-logit `-0.0569`, delta margin `-0.0587`, KL `0.0352`, accuracy `0.4839 -> 0.4803`.
- L19 `keep_top3_plus_pf_tail/native_mass`: triggered `0.127`, mean delta loss `-0.0003`, median `-0.0000`, frac(delta<0) `0.5059`, delta true-logit `-0.0005`, delta margin `0.0005`, KL `0.0010`, accuracy `0.4839 -> 0.4841`.
- L19 `keep_top3_plus_pf_tail/renormalized`: triggered `0.127`, mean delta loss `0.0346`, median `0.0036`, frac(delta<0) `0.4413`, delta true-logit `-0.0601`, delta margin `-0.0602`, KL `0.0368`, accuracy `0.4839 -> 0.4803`.
- L19 `replace_row_topk/native_mass`: triggered `1.000`, mean delta loss `0.0418`, median `0.0040`, frac(delta<0) `0.4321`, delta true-logit `-0.3075`, delta margin `-0.0723`, KL `0.0406`, accuracy `0.4839 -> 0.4777`.
- L19 `replace_row_topk/renormalized`: triggered `1.000`, mean delta loss `0.0827`, median `0.0117`, frac(delta<0) `0.4005`, delta true-logit `-0.5567`, delta margin `-0.1433`, KL `0.0837`, accuracy `0.4839 -> 0.4700`.
- L19 `swap1/native_mass`: triggered `0.127`, mean delta loss `-0.0007`, median `-0.0000`, frac(delta<0) `0.5075`, delta true-logit `0.0007`, delta margin `0.0012`, KL `0.0008`, accuracy `0.4839 -> 0.4842`.
- L19 `swap1/renormalized`: triggered `0.127`, mean delta loss `0.0334`, median `0.0036`, frac(delta<0) `0.4408`, delta true-logit `-0.0567`, delta margin `-0.0587`, KL `0.0354`, accuracy `0.4839 -> 0.4803`.
- L19 `swap2/native_mass`: triggered `0.127`, mean delta loss `-0.0006`, median `-0.0000`, frac(delta<0) `0.5056`, delta true-logit `0.0005`, delta margin `0.0012`, KL `0.0009`, accuracy `0.4839 -> 0.4843`.
- L19 `swap2/renormalized`: triggered `0.127`, mean delta loss `0.0335`, median `0.0037`, frac(delta<0) `0.4396`, delta true-logit `-0.0584`, delta margin `-0.0589`, KL `0.0359`, accuracy `0.4839 -> 0.4803`.
- L23 `add_row_top3/native_mass`: triggered `1.000`, mean delta loss `-0.0004`, median `0.0001`, frac(delta<0) `0.4584`, delta true-logit `0.0016`, delta margin `0.0002`, KL `0.0007`, accuracy `0.4839 -> 0.4840`.
- L23 `add_row_top3/renormalized`: triggered `1.000`, mean delta loss `0.0575`, median `0.0041`, frac(delta<0) `0.4465`, delta true-logit `-0.1999`, delta margin `-0.0738`, KL `0.0497`, accuracy `0.4839 -> 0.4747`.
- L23 `alpha_blend_0.1/native_mass`: triggered `0.135`, mean delta loss `-0.0001`, median `0.0000`, frac(delta<0) `0.4975`, delta true-logit `0.0003`, delta margin `0.0004`, KL `0.0006`, accuracy `0.4839 -> 0.4840`.
- L23 `alpha_blend_0.1/renormalized`: triggered `0.135`, mean delta loss `0.0781`, median `0.0080`, frac(delta<0) `0.4316`, delta true-logit `-0.2904`, delta margin `-0.1062`, KL `0.0689`, accuracy `0.4839 -> 0.4717`.
- L23 `alpha_blend_0.2/native_mass`: triggered `0.135`, mean delta loss `-0.0000`, median `0.0000`, frac(delta<0) `0.4975`, delta true-logit `0.0001`, delta margin `0.0002`, KL `0.0006`, accuracy `0.4839 -> 0.4843`.
- L23 `alpha_blend_0.2/renormalized`: triggered `0.135`, mean delta loss `0.0784`, median `0.0081`, frac(delta<0) `0.4305`, delta true-logit `-0.2903`, delta margin `-0.1065`, KL `0.0691`, accuracy `0.4839 -> 0.4717`.
- L23 `keep_top3_plus_pf_tail/native_mass`: triggered `0.135`, mean delta loss `0.0002`, median `0.0000`, frac(delta<0) `0.4976`, delta true-logit `0.0014`, delta margin `-0.0001`, KL `0.0010`, accuracy `0.4839 -> 0.4843`.
- L23 `keep_top3_plus_pf_tail/renormalized`: triggered `0.135`, mean delta loss `0.0838`, median `0.0088`, frac(delta<0) `0.4282`, delta true-logit `-0.3028`, delta margin `-0.1131`, KL `0.0744`, accuracy `0.4839 -> 0.4709`.
- L23 `replace_row_topk/native_mass`: triggered `1.000`, mean delta loss `0.0444`, median `0.0023`, frac(delta<0) `0.4447`, delta true-logit `-0.1945`, delta margin `-0.0744`, KL `0.0515`, accuracy `0.4839 -> 0.4802`.
- L23 `replace_row_topk/renormalized`: triggered `1.000`, mean delta loss `0.0629`, median `0.0022`, frac(delta<0) `0.4528`, delta true-logit `-0.2563`, delta margin `-0.1033`, KL `0.0751`, accuracy `0.4839 -> 0.4788`.
- L23 `swap1/native_mass`: triggered `0.135`, mean delta loss `-0.0002`, median `-0.0000`, frac(delta<0) `0.5014`, delta true-logit `0.0005`, delta margin `0.0004`, KL `0.0007`, accuracy `0.4839 -> 0.4843`.
- L23 `swap1/renormalized`: triggered `0.135`, mean delta loss `0.0793`, median `0.0081`, frac(delta<0) `0.4317`, delta true-logit `-0.2924`, delta margin `-0.1075`, KL `0.0698`, accuracy `0.4839 -> 0.4712`.
- L23 `swap2/native_mass`: triggered `0.135`, mean delta loss `0.0001`, median `0.0000`, frac(delta<0) `0.4973`, delta true-logit `0.0012`, delta margin `0.0004`, KL `0.0008`, accuracy `0.4839 -> 0.4845`.
- L23 `swap2/renormalized`: triggered `0.135`, mean delta loss `0.0813`, median `0.0084`, frac(delta<0) `0.4294`, delta true-logit `-0.2951`, delta margin `-0.1097`, KL `0.0715`, accuracy `0.4839 -> 0.4714`.

## Low-overlap / High-missing 条件

- L19 `add_row_top3/native_mass` on low-overlap high-missing: triggered `1.000`, mean delta loss `-0.0003`, frac(delta<0) `0.5146`, delta true-logit `-0.0056`, delta margin `0.0011`.
- L19 `add_row_top3/renormalized` on low-overlap high-missing: triggered `1.000`, mean delta loss `0.0293`, frac(delta<0) `0.4534`, delta true-logit `0.0070`, delta margin `-0.0399`.
- L19 `alpha_blend_0.1/native_mass` on low-overlap high-missing: triggered `0.301`, mean delta loss `-0.0010`, frac(delta<0) `0.5107`, delta true-logit `0.0010`, delta margin `0.0022`.
- L19 `alpha_blend_0.1/renormalized` on low-overlap high-missing: triggered `0.301`, mean delta loss `0.0387`, frac(delta<0) `0.4472`, delta true-logit `-0.0337`, delta margin `-0.0523`.
- L19 `alpha_blend_0.2/native_mass` on low-overlap high-missing: triggered `0.301`, mean delta loss `-0.0008`, frac(delta<0) `0.5040`, delta true-logit `0.0003`, delta margin `0.0007`.
- L19 `alpha_blend_0.2/renormalized` on low-overlap high-missing: triggered `0.301`, mean delta loss `0.0390`, frac(delta<0) `0.4471`, delta true-logit `-0.0346`, delta margin `-0.0532`.
- L19 `keep_top3_plus_pf_tail/native_mass` on low-overlap high-missing: triggered `0.301`, mean delta loss `-0.0007`, frac(delta<0) `0.5136`, delta true-logit `0.0001`, delta margin `0.0022`.
- L19 `keep_top3_plus_pf_tail/renormalized` on low-overlap high-missing: triggered `0.301`, mean delta loss `0.0417`, frac(delta<0) `0.4454`, delta true-logit `-0.0407`, delta margin `-0.0565`.
- L19 `replace_row_topk/native_mass` on low-overlap high-missing: triggered `1.000`, mean delta loss `0.0278`, frac(delta<0) `0.4557`, delta true-logit `-0.2753`, delta margin `-0.0305`.
- L19 `replace_row_topk/renormalized` on low-overlap high-missing: triggered `1.000`, mean delta loss `0.0383`, frac(delta<0) `0.4370`, delta true-logit `-0.3637`, delta margin `-0.0443`.
- L19 `swap1/native_mass` on low-overlap high-missing: triggered `0.301`, mean delta loss `-0.0013`, frac(delta<0) `0.5111`, delta true-logit `0.0004`, delta margin `0.0026`.
- L19 `swap1/renormalized` on low-overlap high-missing: triggered `0.301`, mean delta loss `0.0397`, frac(delta<0) `0.4452`, delta true-logit `-0.0362`, delta margin `-0.0542`.
- L19 `swap2/native_mass` on low-overlap high-missing: triggered `0.301`, mean delta loss `-0.0008`, frac(delta<0) `0.5076`, delta true-logit `0.0001`, delta margin `0.0018`.
- L19 `swap2/renormalized` on low-overlap high-missing: triggered `0.301`, mean delta loss `0.0398`, frac(delta<0) `0.4475`, delta true-logit `-0.0370`, delta margin `-0.0543`.
- L23 `add_row_top3/native_mass` on low-overlap high-missing: triggered `1.000`, mean delta loss `-0.0007`, frac(delta<0) `0.4479`, delta true-logit `0.0024`, delta margin `0.0007`.
- L23 `add_row_top3/renormalized` on low-overlap high-missing: triggered `1.000`, mean delta loss `0.0643`, frac(delta<0) `0.4345`, delta true-logit `-0.2804`, delta margin `-0.0807`.
- L23 `alpha_blend_0.1/native_mass` on low-overlap high-missing: triggered `0.304`, mean delta loss `-0.0001`, frac(delta<0) `0.4936`, delta true-logit `0.0004`, delta margin `0.0002`.
- L23 `alpha_blend_0.1/renormalized` on low-overlap high-missing: triggered `0.304`, mean delta loss `0.0904`, frac(delta<0) `0.4150`, delta true-logit `-0.3885`, delta margin `-0.1150`.
- L23 `alpha_blend_0.2/native_mass` on low-overlap high-missing: triggered `0.304`, mean delta loss `0.0001`, frac(delta<0) `0.4940`, delta true-logit `0.0002`, delta margin `0.0001`.
- L23 `alpha_blend_0.2/renormalized` on low-overlap high-missing: triggered `0.304`, mean delta loss `0.0908`, frac(delta<0) `0.4158`, delta true-logit `-0.3888`, delta margin `-0.1153`.
- L23 `keep_top3_plus_pf_tail/native_mass` on low-overlap high-missing: triggered `0.304`, mean delta loss `0.0008`, frac(delta<0) `0.4979`, delta true-logit `0.0030`, delta margin `-0.0010`.
- L23 `keep_top3_plus_pf_tail/renormalized` on low-overlap high-missing: triggered `0.304`, mean delta loss `0.1030`, frac(delta<0) `0.4101`, delta true-logit `-0.4196`, delta margin `-0.1300`.
- L23 `replace_row_topk/native_mass` on low-overlap high-missing: triggered `1.000`, mean delta loss `0.0537`, frac(delta<0) `0.4580`, delta true-logit `-0.1697`, delta margin `-0.0628`.
- L23 `replace_row_topk/renormalized` on low-overlap high-missing: triggered `1.000`, mean delta loss `0.0610`, frac(delta<0) `0.4696`, delta true-logit `-0.1811`, delta margin `-0.0748`.
- L23 `swap1/native_mass` on low-overlap high-missing: triggered `0.304`, mean delta loss `-0.0001`, frac(delta<0) `0.4975`, delta true-logit `0.0008`, delta margin `0.0001`.
- L23 `swap1/renormalized` on low-overlap high-missing: triggered `0.304`, mean delta loss `0.0926`, frac(delta<0) `0.4170`, delta true-logit `-0.3940`, delta margin `-0.1171`.
- L23 `swap2/native_mass` on low-overlap high-missing: triggered `0.304`, mean delta loss `0.0004`, frac(delta<0) `0.4966`, delta true-logit `0.0023`, delta margin `0.0002`.
- L23 `swap2/renormalized` on low-overlap high-missing: triggered `0.304`, mean delta loss `0.0974`, frac(delta<0) `0.4135`, delta true-logit `-0.4020`, delta margin `-0.1232`.

## 输出文件

- `task5_overlap_summary_by_layer.csv`
- `task5_overlap_loss_groups.csv`
- `task5_loss_quartile_overlap_distribution.csv`
- `task5_conditioned_pf_global_overlap_loss.csv`
- `task5_counterfactual_summary.csv` / `task5_counterfactual_by_overlap_missing.csv`（若运行 counterfactual）
- `task5b_counterfactual_by_trigger.csv`（若运行 constrained Task 5b counterfactual）

解释时需注意：offline alignment top-k 是 oracle diagnostic，不等同于模型训练时可直接采用的路由策略；旧 counterfactual 是整层替换/扩展，会同时改变序列中所有 token 的后续上下文；Task 5b constrained counterfactual 只对触发 token 修改，其余 token 保持原 router。
