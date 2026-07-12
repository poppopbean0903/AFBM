# Task 5: Router Top-k vs PF Alignment Top-k

## 目的

本任务检验实际 router top-k experts 与 parameter-flow alignment top-k experts 是否一致，以及这种一致性和 token loss/correctness 的关系。默认 row selector 覆盖所有 MoE 层；greedy-span selector 只在重点层计算。

## 主要结果

- L19 `row`: mean overlap `1.133/6`, mean jaccard `0.115`, Spearman(overlap, loss) `-0.0741`, Spearman(coverage_gain, loss) `0.0701`, mean coverage gain `0.1688`.
- L19 `greedy`: mean overlap `2.004/6`, mean jaccard `0.213`, Spearman(overlap, loss) `0.0364`, Spearman(coverage_gain, loss) `0.0722`, mean coverage gain `0.2942`.
- L23 `row`: mean overlap `0.811/6`, mean jaccard `0.081`, Spearman(overlap, loss) `-0.1734`, Spearman(coverage_gain, loss) `0.1477`, mean coverage gain `0.1492`.
- L23 `greedy`: mean overlap `1.853/6`, mean jaccard `0.195`, Spearman(overlap, loss) `-0.0077`, Spearman(coverage_gain, loss) `0.1759`, mean coverage gain `0.3172`.

## Overlap 分组

- L19 row: overlap=0 mean loss `2.6409`, accuracy `0.4561`; overlap=5 mean loss `3.6038`, accuracy `0.5714`.
- L23 row: overlap=0 mean loss `2.8381`, accuracy `0.4340`; overlap=5 mean loss `1.3465`, accuracy `0.7368`.

## Loss Quartile 中的 overlap 分布

- L19 row Q4-high-loss top overlap bins: overlap=1 frac=0.378, overlap=0 frac=0.334, overlap=2 frac=0.199.
- L23 row Q4-high-loss top overlap bins: overlap=0 frac=0.569, overlap=1 frac=0.288, overlap=2 frac=0.087.

## Counterfactual

- L19 `add_row_top3/native_mass`: triggered `1.000`, mean delta loss `-0.0006`, median `-0.0000`, frac(delta<0) `0.5127`, delta true-logit `-0.0032`, delta margin `0.0013`, KL `0.0009`, accuracy `0.4839 -> 0.4840`.
- L19 `add_row_top3/renormalized`: triggered `1.000`, mean delta loss `0.0240`, median `0.0019`, frac(delta<0) `0.4543`, delta true-logit `-0.0195`, delta margin `-0.0412`, KL `0.0262`, accuracy `0.4839 -> 0.4812`.
- L19 `alpha_blend_0.1/native_mass`: triggered `0.121`, mean delta loss `-0.0006`, median `-0.0000`, frac(delta<0) `0.5041`, delta true-logit `0.0010`, delta margin `0.0006`, KL `0.0008`, accuracy `0.4839 -> 0.4844`.
- L19 `alpha_blend_0.1/renormalized`: triggered `0.121`, mean delta loss `0.0331`, median `0.0034`, frac(delta<0) `0.4425`, delta true-logit `-0.0557`, delta margin `-0.0584`, KL `0.0351`, accuracy `0.4839 -> 0.4800`.
- L19 `alpha_blend_0.2/native_mass`: triggered `0.121`, mean delta loss `-0.0004`, median `-0.0000`, frac(delta<0) `0.5058`, delta true-logit `0.0008`, delta margin `0.0007`, KL `0.0008`, accuracy `0.4839 -> 0.4843`.
- L19 `alpha_blend_0.2/renormalized`: triggered `0.121`, mean delta loss `0.0331`, median `0.0035`, frac(delta<0) `0.4408`, delta true-logit `-0.0564`, delta margin `-0.0584`, KL `0.0352`, accuracy `0.4839 -> 0.4801`.
- L19 `keep_top3_plus_pf_tail/native_mass`: triggered `0.121`, mean delta loss `-0.0005`, median `-0.0000`, frac(delta<0) `0.5022`, delta true-logit `0.0008`, delta margin `0.0007`, KL `0.0010`, accuracy `0.4839 -> 0.4836`.
- L19 `keep_top3_plus_pf_tail/renormalized`: triggered `0.121`, mean delta loss `0.0339`, median `0.0036`, frac(delta<0) `0.4405`, delta true-logit `-0.0611`, delta margin `-0.0592`, KL `0.0367`, accuracy `0.4839 -> 0.4796`.
- L19 `replace_row_topk/native_mass`: triggered `1.000`, mean delta loss `0.0354`, median `0.0021`, frac(delta<0) `0.4494`, delta true-logit `-0.1355`, delta margin `-0.0678`, KL `0.0405`, accuracy `0.4839 -> 0.4792`.
- L19 `replace_row_topk/renormalized`: triggered `1.000`, mean delta loss `0.1296`, median `0.0188`, frac(delta<0) `0.3950`, delta true-logit `-0.3170`, delta margin `-0.2202`, KL `0.1370`, accuracy `0.4839 -> 0.4630`.
- L19 `swap1/native_mass`: triggered `0.121`, mean delta loss `-0.0004`, median `-0.0000`, frac(delta<0) `0.5050`, delta true-logit `0.0005`, delta margin `0.0004`, KL `0.0008`, accuracy `0.4839 -> 0.4840`.
- L19 `swap1/renormalized`: triggered `0.121`, mean delta loss `0.0330`, median `0.0034`, frac(delta<0) `0.4422`, delta true-logit `-0.0568`, delta margin `-0.0580`, KL `0.0354`, accuracy `0.4839 -> 0.4799`.
- L19 `swap2/native_mass`: triggered `0.121`, mean delta loss `-0.0002`, median `-0.0000`, frac(delta<0) `0.5039`, delta true-logit `0.0000`, delta margin `0.0004`, KL `0.0009`, accuracy `0.4839 -> 0.4842`.
- L19 `swap2/renormalized`: triggered `0.121`, mean delta loss `0.0338`, median `0.0035`, frac(delta<0) `0.4411`, delta true-logit `-0.0592`, delta margin `-0.0593`, KL `0.0360`, accuracy `0.4839 -> 0.4801`.
- L23 `add_row_top3/native_mass`: triggered `1.000`, mean delta loss `-0.0004`, median `0.0001`, frac(delta<0) `0.4617`, delta true-logit `0.0052`, delta margin `0.0006`, KL `0.0008`, accuracy `0.4839 -> 0.4839`.
- L23 `add_row_top3/renormalized`: triggered `1.000`, mean delta loss `0.0564`, median `0.0047`, frac(delta<0) `0.4464`, delta true-logit `-0.1955`, delta margin `-0.0720`, KL `0.0493`, accuracy `0.4839 -> 0.4749`.
- L23 `alpha_blend_0.1/native_mass`: triggered `0.134`, mean delta loss `-0.0003`, median `0.0000`, frac(delta<0) `0.4985`, delta true-logit `0.0002`, delta margin `0.0005`, KL `0.0006`, accuracy `0.4839 -> 0.4845`.
- L23 `alpha_blend_0.1/renormalized`: triggered `0.134`, mean delta loss `0.0780`, median `0.0081`, frac(delta<0) `0.4302`, delta true-logit `-0.2906`, delta margin `-0.1062`, KL `0.0688`, accuracy `0.4839 -> 0.4714`.
- L23 `alpha_blend_0.2/native_mass`: triggered `0.134`, mean delta loss `-0.0001`, median `0.0000`, frac(delta<0) `0.4984`, delta true-logit `0.0006`, delta margin `0.0003`, KL `0.0006`, accuracy `0.4839 -> 0.4840`.
- L23 `alpha_blend_0.2/renormalized`: triggered `0.134`, mean delta loss `0.0784`, median `0.0081`, frac(delta<0) `0.4306`, delta true-logit `-0.2900`, delta margin `-0.1064`, KL `0.0691`, accuracy `0.4839 -> 0.4716`.
- L23 `keep_top3_plus_pf_tail/native_mass`: triggered `0.134`, mean delta loss `0.0003`, median `0.0000`, frac(delta<0) `0.4947`, delta true-logit `0.0029`, delta margin `0.0000`, KL `0.0010`, accuracy `0.4839 -> 0.4843`.
- L23 `keep_top3_plus_pf_tail/renormalized`: triggered `0.134`, mean delta loss `0.0837`, median `0.0088`, frac(delta<0) `0.4278`, delta true-logit `-0.2999`, delta margin `-0.1121`, KL `0.0743`, accuracy `0.4839 -> 0.4708`.
- L23 `replace_row_topk/native_mass`: triggered `1.000`, mean delta loss `0.0411`, median `0.0020`, frac(delta<0) `0.4465`, delta true-logit `-0.1520`, delta margin `-0.0671`, KL `0.0460`, accuracy `0.4839 -> 0.4802`.
- L23 `replace_row_topk/renormalized`: triggered `1.000`, mean delta loss `0.0977`, median `0.0051`, frac(delta<0) `0.4316`, delta true-logit `-0.2148`, delta margin `-0.1449`, KL `0.0993`, accuracy `0.4839 -> 0.4725`.
- L23 `swap1/native_mass`: triggered `0.134`, mean delta loss `0.0002`, median `0.0000`, frac(delta<0) `0.4944`, delta true-logit `0.0005`, delta margin `-0.0002`, KL `0.0007`, accuracy `0.4839 -> 0.4842`.
- L23 `swap1/renormalized`: triggered `0.134`, mean delta loss `0.0791`, median `0.0079`, frac(delta<0) `0.4318`, delta true-logit `-0.2913`, delta margin `-0.1072`, KL `0.0698`, accuracy `0.4839 -> 0.4714`.
- L23 `swap2/native_mass`: triggered `0.134`, mean delta loss `0.0002`, median `0.0000`, frac(delta<0) `0.4918`, delta true-logit `0.0016`, delta margin `-0.0002`, KL `0.0008`, accuracy `0.4839 -> 0.4845`.
- L23 `swap2/renormalized`: triggered `0.134`, mean delta loss `0.0816`, median `0.0087`, frac(delta<0) `0.4293`, delta true-logit `-0.2946`, delta margin `-0.1103`, KL `0.0716`, accuracy `0.4839 -> 0.4715`.

## Low-overlap / High-missing 条件

- L19 `add_row_top3/native_mass` on low-overlap high-missing: triggered `1.000`, mean delta loss `-0.0000`, frac(delta<0) `0.5068`, delta true-logit `-0.0033`, delta margin `0.0006`.
- L19 `add_row_top3/renormalized` on low-overlap high-missing: triggered `1.000`, mean delta loss `0.0282`, frac(delta<0) `0.4644`, delta true-logit `-0.0070`, delta margin `-0.0354`.
- L19 `alpha_blend_0.1/native_mass` on low-overlap high-missing: triggered `0.275`, mean delta loss `-0.0006`, frac(delta<0) `0.5054`, delta true-logit `0.0005`, delta margin `0.0011`.
- L19 `alpha_blend_0.1/renormalized` on low-overlap high-missing: triggered `0.275`, mean delta loss `0.0390`, frac(delta<0) `0.4531`, delta true-logit `-0.0454`, delta margin `-0.0496`.
- L19 `alpha_blend_0.2/native_mass` on low-overlap high-missing: triggered `0.275`, mean delta loss `-0.0004`, frac(delta<0) `0.5082`, delta true-logit `0.0006`, delta margin `0.0006`.
- L19 `alpha_blend_0.2/renormalized` on low-overlap high-missing: triggered `0.275`, mean delta loss `0.0389`, frac(delta<0) `0.4515`, delta true-logit `-0.0460`, delta margin `-0.0493`.
- L19 `keep_top3_plus_pf_tail/native_mass` on low-overlap high-missing: triggered `0.275`, mean delta loss `-0.0005`, frac(delta<0) `0.5025`, delta true-logit `0.0005`, delta margin `0.0008`.
- L19 `keep_top3_plus_pf_tail/renormalized` on low-overlap high-missing: triggered `0.275`, mean delta loss `0.0412`, frac(delta<0) `0.4521`, delta true-logit `-0.0546`, delta margin `-0.0520`.
- L19 `replace_row_topk/native_mass` on low-overlap high-missing: triggered `1.000`, mean delta loss `0.0249`, frac(delta<0) `0.4642`, delta true-logit `-0.1124`, delta margin `-0.0297`.
- L19 `replace_row_topk/renormalized` on low-overlap high-missing: triggered `1.000`, mean delta loss `0.0993`, frac(delta<0) `0.4243`, delta true-logit `-0.2088`, delta margin `-0.1184`.
- L19 `swap1/native_mass` on low-overlap high-missing: triggered `0.275`, mean delta loss `-0.0005`, frac(delta<0) `0.5072`, delta true-logit `0.0006`, delta margin `0.0005`.
- L19 `swap1/renormalized` on low-overlap high-missing: triggered `0.275`, mean delta loss `0.0392`, frac(delta<0) `0.4534`, delta true-logit `-0.0474`, delta margin `-0.0498`.
- L19 `swap2/native_mass` on low-overlap high-missing: triggered `0.275`, mean delta loss `-0.0004`, frac(delta<0) `0.5074`, delta true-logit `-0.0000`, delta margin `0.0008`.
- L19 `swap2/renormalized` on low-overlap high-missing: triggered `0.275`, mean delta loss `0.0410`, frac(delta<0) `0.4510`, delta true-logit `-0.0523`, delta margin `-0.0521`.
- L23 `add_row_top3/native_mass` on low-overlap high-missing: triggered `1.000`, mean delta loss `-0.0003`, frac(delta<0) `0.4440`, delta true-logit `0.0052`, delta margin `0.0003`.
- L23 `add_row_top3/renormalized` on low-overlap high-missing: triggered `1.000`, mean delta loss `0.0634`, frac(delta<0) `0.4344`, delta true-logit `-0.2782`, delta margin `-0.0775`.
- L23 `alpha_blend_0.1/native_mass` on low-overlap high-missing: triggered `0.274`, mean delta loss `-0.0002`, frac(delta<0) `0.4973`, delta true-logit `0.0006`, delta margin `0.0006`.
- L23 `alpha_blend_0.1/renormalized` on low-overlap high-missing: triggered `0.274`, mean delta loss `0.0893`, frac(delta<0) `0.4174`, delta true-logit `-0.3912`, delta margin `-0.1111`.
- L23 `alpha_blend_0.2/native_mass` on low-overlap high-missing: triggered `0.274`, mean delta loss `-0.0004`, frac(delta<0) `0.4956`, delta true-logit `0.0018`, delta margin `0.0005`.
- L23 `alpha_blend_0.2/renormalized` on low-overlap high-missing: triggered `0.274`, mean delta loss `0.0900`, frac(delta<0) `0.4178`, delta true-logit `-0.3907`, delta margin `-0.1118`.
- L23 `keep_top3_plus_pf_tail/native_mass` on low-overlap high-missing: triggered `0.274`, mean delta loss `0.0009`, frac(delta<0) `0.4924`, delta true-logit `0.0051`, delta margin `-0.0007`.
- L23 `keep_top3_plus_pf_tail/renormalized` on low-overlap high-missing: triggered `0.274`, mean delta loss `0.1007`, frac(delta<0) `0.4125`, delta true-logit `-0.4133`, delta margin `-0.1239`.
- L23 `replace_row_topk/native_mass` on low-overlap high-missing: triggered `1.000`, mean delta loss `0.0556`, frac(delta<0) `0.4564`, delta true-logit `-0.1553`, delta margin `-0.0655`.
- L23 `replace_row_topk/renormalized` on low-overlap high-missing: triggered `1.000`, mean delta loss `0.1155`, frac(delta<0) `0.4399`, delta true-logit `-0.2166`, delta margin `-0.1418`.
- L23 `swap1/native_mass` on low-overlap high-missing: triggered `0.274`, mean delta loss `0.0003`, frac(delta<0) `0.4944`, delta true-logit `0.0016`, delta margin `-0.0004`.
- L23 `swap1/renormalized` on low-overlap high-missing: triggered `0.274`, mean delta loss `0.0915`, frac(delta<0) `0.4179`, delta true-logit `-0.3941`, delta margin `-0.1134`.
- L23 `swap2/native_mass` on low-overlap high-missing: triggered `0.274`, mean delta loss `0.0008`, frac(delta<0) `0.4845`, delta true-logit `0.0028`, delta margin `-0.0008`.
- L23 `swap2/renormalized` on low-overlap high-missing: triggered `0.274`, mean delta loss `0.0964`, frac(delta<0) `0.4140`, delta true-logit `-0.4020`, delta margin `-0.1195`.

## 输出文件

- `task5_overlap_summary_by_layer.csv`
- `task5_overlap_loss_groups.csv`
- `task5_loss_quartile_overlap_distribution.csv`
- `task5_conditioned_pf_global_overlap_loss.csv`
- `task5_counterfactual_summary.csv` / `task5_counterfactual_by_overlap_missing.csv`（若运行 counterfactual）
- `task5b_counterfactual_by_trigger.csv`（若运行 constrained Task 5b counterfactual）

解释时需注意：offline alignment top-k 是 oracle diagnostic，不等同于模型训练时可直接采用的路由策略；旧 counterfactual 是整层替换/扩展，会同时改变序列中所有 token 的后续上下文；Task 5b constrained counterfactual 只对触发 token 修改，其余 token 保持原 router。
