# Task 5: Router Top-k vs PF Alignment Top-k

## 目的

本任务检验实际 router top-k experts 与 parameter-flow alignment top-k experts 是否一致，以及这种一致性和 token loss/correctness 的关系。默认 row selector 覆盖所有 MoE 层；greedy-span selector 只在重点层计算。

## 主要结果

- L19 `row`: mean overlap `1.566/6`, mean jaccard `0.164`, Spearman(overlap, loss) `0.0847`, Spearman(coverage_gain, loss) `-0.0530`, mean coverage gain `0.2176`.
- L19 `greedy`: mean overlap `1.680/6`, mean jaccard `0.171`, Spearman(overlap, loss) `0.1117`, Spearman(coverage_gain, loss) `-0.0486`, mean coverage gain `0.2976`.
- L23 `row`: mean overlap `1.839/6`, mean jaccard `0.201`, Spearman(overlap, loss) `0.2211`, Spearman(coverage_gain, loss) `-0.0678`, mean coverage gain `0.1969`.
- L23 `greedy`: mean overlap `1.644/6`, mean jaccard `0.168`, Spearman(overlap, loss) `0.2115`, Spearman(coverage_gain, loss) `-0.0525`, mean coverage gain `0.2716`.

## Overlap 分组

- L19 row: overlap=0 mean loss `2.0373`, accuracy `0.5523`; overlap=6 mean loss `3.1202`, accuracy `0.0000`.
- L23 row: overlap=0 mean loss `1.5634`, accuracy `0.6210`; overlap=6 mean loss `3.0626`, accuracy `0.4167`.

## Loss Quartile 中的 overlap 分布

- L19 row Q4-high-loss top overlap bins: overlap=2 frac=0.320, overlap=1 frac=0.299, overlap=3 frac=0.188.
- L23 row Q4-high-loss top overlap bins: overlap=2 frac=0.317, overlap=3 frac=0.227, overlap=1 frac=0.214.

## Counterfactual

- L19 `add_row_top3/native_mass`: triggered `1.000`, mean delta loss `-0.0004`, median `-0.0000`, frac(delta<0) `0.5006`, delta true-logit `0.0005`, delta margin `0.0007`, KL `0.0008`, accuracy `0.4839 -> 0.4842`.
- L19 `add_row_top3/renormalized`: triggered `1.000`, mean delta loss `0.0320`, median `0.0033`, frac(delta<0) `0.4420`, delta true-logit `-0.0547`, delta margin `-0.0572`, KL `0.0339`, accuracy `0.4839 -> 0.4804`.
- L19 `alpha_blend_0.1/native_mass`: triggered `0.067`, mean delta loss `-0.0002`, median `-0.0000`, frac(delta<0) `0.5038`, delta true-logit `0.0010`, delta margin `0.0004`, KL `0.0007`, accuracy `0.4839 -> 0.4842`.
- L19 `alpha_blend_0.1/renormalized`: triggered `0.067`, mean delta loss `0.0331`, median `0.0034`, frac(delta<0) `0.4417`, delta true-logit `-0.0559`, delta margin `-0.0582`, KL `0.0350`, accuracy `0.4839 -> 0.4794`.
- L19 `alpha_blend_0.2/native_mass`: triggered `0.067`, mean delta loss `-0.0003`, median `-0.0000`, frac(delta<0) `0.5040`, delta true-logit `0.0010`, delta margin `0.0003`, KL `0.0008`, accuracy `0.4839 -> 0.4842`.
- L19 `alpha_blend_0.2/renormalized`: triggered `0.067`, mean delta loss `0.0331`, median `0.0033`, frac(delta<0) `0.4422`, delta true-logit `-0.0559`, delta margin `-0.0583`, KL `0.0350`, accuracy `0.4839 -> 0.4796`.
- L19 `keep_top3_plus_pf_tail/native_mass`: triggered `0.067`, mean delta loss `-0.0006`, median `-0.0000`, frac(delta<0) `0.5056`, delta true-logit `0.0011`, delta margin `0.0007`, KL `0.0008`, accuracy `0.4839 -> 0.4846`.
- L19 `keep_top3_plus_pf_tail/renormalized`: triggered `0.067`, mean delta loss `0.0333`, median `0.0035`, frac(delta<0) `0.4414`, delta true-logit `-0.0558`, delta margin `-0.0587`, KL `0.0351`, accuracy `0.4839 -> 0.4798`.
- L19 `replace_row_topk/native_mass`: triggered `1.000`, mean delta loss `0.0073`, median `0.0005`, frac(delta<0) `0.4693`, delta true-logit `-0.1047`, delta margin `-0.0155`, KL `0.0072`, accuracy `0.4839 -> 0.4832`.
- L19 `replace_row_topk/renormalized`: triggered `1.000`, mean delta loss `0.1489`, median `0.0276`, frac(delta<0) `0.3791`, delta true-logit `-0.5646`, delta margin `-0.2494`, KL `0.1516`, accuracy `0.4839 -> 0.4647`.
- L19 `swap1/native_mass`: triggered `0.067`, mean delta loss `-0.0004`, median `-0.0000`, frac(delta<0) `0.5045`, delta true-logit `0.0007`, delta margin `0.0008`, KL `0.0008`, accuracy `0.4839 -> 0.4843`.
- L19 `swap1/renormalized`: triggered `0.067`, mean delta loss `0.0331`, median `0.0035`, frac(delta<0) `0.4413`, delta true-logit `-0.0558`, delta margin `-0.0582`, KL `0.0351`, accuracy `0.4839 -> 0.4797`.
- L19 `swap2/native_mass`: triggered `0.067`, mean delta loss `-0.0004`, median `-0.0000`, frac(delta<0) `0.5035`, delta true-logit `0.0008`, delta margin `0.0005`, KL `0.0008`, accuracy `0.4839 -> 0.4847`.
- L19 `swap2/renormalized`: triggered `0.067`, mean delta loss `0.0332`, median `0.0035`, frac(delta<0) `0.4413`, delta true-logit `-0.0561`, delta margin `-0.0588`, KL `0.0351`, accuracy `0.4839 -> 0.4797`.
- L23 `add_row_top3/native_mass`: triggered `1.000`, mean delta loss `-0.0004`, median `0.0000`, frac(delta<0) `0.4835`, delta true-logit `0.0025`, delta margin `0.0004`, KL `0.0006`, accuracy `0.4839 -> 0.4841`.
- L23 `add_row_top3/renormalized`: triggered `1.000`, mean delta loss `0.0747`, median `0.0072`, frac(delta<0) `0.4354`, delta true-logit `-0.2771`, delta margin `-0.1012`, KL `0.0658`, accuracy `0.4839 -> 0.4722`.
- L23 `alpha_blend_0.1/native_mass`: triggered `0.077`, mean delta loss `-0.0004`, median `-0.0000`, frac(delta<0) `0.5006`, delta true-logit `0.0000`, delta margin `0.0007`, KL `0.0005`, accuracy `0.4839 -> 0.4843`.
- L23 `alpha_blend_0.1/renormalized`: triggered `0.077`, mean delta loss `0.0780`, median `0.0081`, frac(delta<0) `0.4307`, delta true-logit `-0.2907`, delta margin `-0.1062`, KL `0.0688`, accuracy `0.4839 -> 0.4721`.
- L23 `alpha_blend_0.2/native_mass`: triggered `0.077`, mean delta loss `-0.0004`, median `-0.0000`, frac(delta<0) `0.5007`, delta true-logit `0.0003`, delta margin `0.0009`, KL `0.0006`, accuracy `0.4839 -> 0.4843`.
- L23 `alpha_blend_0.2/renormalized`: triggered `0.077`, mean delta loss `0.0780`, median `0.0081`, frac(delta<0) `0.4312`, delta true-logit `-0.2907`, delta margin `-0.1058`, KL `0.0688`, accuracy `0.4839 -> 0.4719`.
- L23 `keep_top3_plus_pf_tail/native_mass`: triggered `0.077`, mean delta loss `-0.0001`, median `0.0000`, frac(delta<0) `0.4966`, delta true-logit `-0.0002`, delta margin `0.0005`, KL `0.0006`, accuracy `0.4839 -> 0.4845`.
- L23 `keep_top3_plus_pf_tail/renormalized`: triggered `0.077`, mean delta loss `0.0780`, median `0.0080`, frac(delta<0) `0.4314`, delta true-logit `-0.2909`, delta margin `-0.1057`, KL `0.0688`, accuracy `0.4839 -> 0.4719`.
- L23 `replace_row_topk/native_mass`: triggered `1.000`, mean delta loss `0.0050`, median `0.0002`, frac(delta<0) `0.4798`, delta true-logit `-0.0136`, delta margin `-0.0088`, KL `0.0059`, accuracy `0.4839 -> 0.4838`.
- L23 `replace_row_topk/renormalized`: triggered `1.000`, mean delta loss `0.3470`, median `0.0601`, frac(delta<0) `0.3549`, delta true-logit `-1.1035`, delta margin `-0.4979`, KL `0.3220`, accuracy `0.4839 -> 0.4380`.
- L23 `swap1/native_mass`: triggered `0.077`, mean delta loss `-0.0003`, median `-0.0000`, frac(delta<0) `0.5022`, delta true-logit `0.0000`, delta margin `0.0007`, KL `0.0006`, accuracy `0.4839 -> 0.4847`.
- L23 `swap1/renormalized`: triggered `0.077`, mean delta loss `0.0780`, median `0.0081`, frac(delta<0) `0.4310`, delta true-logit `-0.2910`, delta margin `-0.1058`, KL `0.0688`, accuracy `0.4839 -> 0.4716`.
- L23 `swap2/native_mass`: triggered `0.077`, mean delta loss `-0.0001`, median `0.0000`, frac(delta<0) `0.4992`, delta true-logit `-0.0001`, delta margin `0.0005`, KL `0.0006`, accuracy `0.4839 -> 0.4845`.
- L23 `swap2/renormalized`: triggered `0.077`, mean delta loss `0.0780`, median `0.0082`, frac(delta<0) `0.4312`, delta true-logit `-0.2910`, delta margin `-0.1060`, KL `0.0688`, accuracy `0.4839 -> 0.4714`.

## Low-overlap / High-missing 条件

- L19 `add_row_top3/native_mass` on low-overlap high-missing: triggered `1.000`, mean delta loss `-0.0004`, frac(delta<0) `0.5043`, delta true-logit `0.0009`, delta margin `0.0007`.
- L19 `add_row_top3/renormalized` on low-overlap high-missing: triggered `1.000`, mean delta loss `0.0247`, frac(delta<0) `0.4402`, delta true-logit `-0.0510`, delta margin `-0.0572`.
- L19 `alpha_blend_0.1/native_mass` on low-overlap high-missing: triggered `0.154`, mean delta loss `-0.0005`, frac(delta<0) `0.5067`, delta true-logit `0.0013`, delta margin `0.0008`.
- L19 `alpha_blend_0.1/renormalized` on low-overlap high-missing: triggered `0.154`, mean delta loss `0.0257`, frac(delta<0) `0.4384`, delta true-logit `-0.0513`, delta margin `-0.0592`.
- L19 `alpha_blend_0.2/native_mass` on low-overlap high-missing: triggered `0.154`, mean delta loss `-0.0004`, frac(delta<0) `0.5062`, delta true-logit `0.0013`, delta margin `0.0004`.
- L19 `alpha_blend_0.2/renormalized` on low-overlap high-missing: triggered `0.154`, mean delta loss `0.0256`, frac(delta<0) `0.4394`, delta true-logit `-0.0513`, delta margin `-0.0588`.
- L19 `keep_top3_plus_pf_tail/native_mass` on low-overlap high-missing: triggered `0.154`, mean delta loss `-0.0010`, frac(delta<0) `0.5103`, delta true-logit `0.0017`, delta margin `0.0014`.
- L19 `keep_top3_plus_pf_tail/renormalized` on low-overlap high-missing: triggered `0.154`, mean delta loss `0.0258`, frac(delta<0) `0.4411`, delta true-logit `-0.0515`, delta margin `-0.0591`.
- L19 `replace_row_topk/native_mass` on low-overlap high-missing: triggered `1.000`, mean delta loss `0.0103`, frac(delta<0) `0.4601`, delta true-logit `-0.1298`, delta margin `-0.0277`.
- L19 `replace_row_topk/renormalized` on low-overlap high-missing: triggered `1.000`, mean delta loss `0.1312`, frac(delta<0) `0.3653`, delta true-logit `-0.5854`, delta margin `-0.2894`.
- L19 `swap1/native_mass` on low-overlap high-missing: triggered `0.154`, mean delta loss `-0.0009`, frac(delta<0) `0.5108`, delta true-logit `0.0010`, delta margin `0.0013`.
- L19 `swap1/renormalized` on low-overlap high-missing: triggered `0.154`, mean delta loss `0.0257`, frac(delta<0) `0.4398`, delta true-logit `-0.0513`, delta margin `-0.0586`.
- L19 `swap2/native_mass` on low-overlap high-missing: triggered `0.154`, mean delta loss `-0.0009`, frac(delta<0) `0.5075`, delta true-logit `0.0015`, delta margin `0.0010`.
- L19 `swap2/renormalized` on low-overlap high-missing: triggered `0.154`, mean delta loss `0.0258`, frac(delta<0) `0.4397`, delta true-logit `-0.0518`, delta margin `-0.0592`.
- L23 `add_row_top3/native_mass` on low-overlap high-missing: triggered `1.000`, mean delta loss `-0.0002`, frac(delta<0) `0.4783`, delta true-logit `0.0032`, delta margin `0.0004`.
- L23 `add_row_top3/renormalized` on low-overlap high-missing: triggered `1.000`, mean delta loss `0.0516`, frac(delta<0) `0.4403`, delta true-logit `-0.1815`, delta margin `-0.0742`.
- L23 `alpha_blend_0.1/native_mass` on low-overlap high-missing: triggered `0.178`, mean delta loss `-0.0006`, frac(delta<0) `0.5029`, delta true-logit `-0.0004`, delta margin `0.0010`.
- L23 `alpha_blend_0.1/renormalized` on low-overlap high-missing: triggered `0.178`, mean delta loss `0.0540`, frac(delta<0) `0.4382`, delta true-logit `-0.1925`, delta margin `-0.0778`.
- L23 `alpha_blend_0.2/native_mass` on low-overlap high-missing: triggered `0.178`, mean delta loss `-0.0005`, frac(delta<0) `0.5035`, delta true-logit `0.0001`, delta margin `0.0013`.
- L23 `alpha_blend_0.2/renormalized` on low-overlap high-missing: triggered `0.178`, mean delta loss `0.0542`, frac(delta<0) `0.4397`, delta true-logit `-0.1926`, delta margin `-0.0776`.
- L23 `keep_top3_plus_pf_tail/native_mass` on low-overlap high-missing: triggered `0.178`, mean delta loss `0.0001`, frac(delta<0) `0.4955`, delta true-logit `-0.0009`, delta margin `0.0002`.
- L23 `keep_top3_plus_pf_tail/renormalized` on low-overlap high-missing: triggered `0.178`, mean delta loss `0.0538`, frac(delta<0) `0.4383`, delta true-logit `-0.1933`, delta margin `-0.0771`.
- L23 `replace_row_topk/native_mass` on low-overlap high-missing: triggered `1.000`, mean delta loss `0.0050`, frac(delta<0) `0.4769`, delta true-logit `-0.0195`, delta margin `-0.0130`.
- L23 `replace_row_topk/renormalized` on low-overlap high-missing: triggered `1.000`, mean delta loss `0.3037`, frac(delta<0) `0.3551`, delta true-logit `-0.9557`, delta margin `-0.4946`.
- L23 `swap1/native_mass` on low-overlap high-missing: triggered `0.178`, mean delta loss `-0.0003`, frac(delta<0) `0.5033`, delta true-logit `-0.0007`, delta margin `0.0008`.
- L23 `swap1/renormalized` on low-overlap high-missing: triggered `0.178`, mean delta loss `0.0539`, frac(delta<0) `0.4390`, delta true-logit `-0.1929`, delta margin `-0.0775`.
- L23 `swap2/native_mass` on low-overlap high-missing: triggered `0.178`, mean delta loss `-0.0002`, frac(delta<0) `0.5003`, delta true-logit `-0.0007`, delta margin `0.0006`.
- L23 `swap2/renormalized` on low-overlap high-missing: triggered `0.178`, mean delta loss `0.0540`, frac(delta<0) `0.4382`, delta true-logit `-0.1934`, delta margin `-0.0774`.

## 输出文件

- `task5_overlap_summary_by_layer.csv`
- `task5_overlap_loss_groups.csv`
- `task5_loss_quartile_overlap_distribution.csv`
- `task5_conditioned_pf_global_overlap_loss.csv`
- `task5_counterfactual_summary.csv` / `task5_counterfactual_by_overlap_missing.csv`（若运行 counterfactual）
- `task5b_counterfactual_by_trigger.csv`（若运行 constrained Task 5b counterfactual）

解释时需注意：offline alignment top-k 是 oracle diagnostic，不等同于模型训练时可直接采用的路由策略；旧 counterfactual 是整层替换/扩展，会同时改变序列中所有 token 的后续上下文；Task 5b constrained counterfactual 只对触发 token 修改，其余 token 保持原 router。
