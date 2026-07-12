# Task 6: PF/RV Span-Reconstruction Router Intervention

## 目的

验证用 PF/RV expert prototype 的 span reconstruction (greedy OMP / exact) 选择 top-k 专家，作为 counterfactual router 是否比 router top-k / row alignment top-k 更少破坏 loss、更高 coverage。

## 离线几何 (coverage / overlap)

- L19 `ac_greedy_all64`: coverage `0.868`, coverage_gain_vs_router `0.119`, missing_reduction `0.053`, overlap(router) `2.27/6`, overlap(align) `2.62/6`.
- L19 `ac_greedy_router16`: coverage `0.816`, coverage_gain_vs_router `0.067`, missing_reduction `0.030`, overlap(router) `2.98/6`, overlap(align) `2.98/6`.
- L19 `ac_row_alignment`: coverage `0.760`, coverage_gain_vs_router `0.012`, missing_reduction `0.005`, overlap(router) `3.64/6`, overlap(align) `6.00/6`.
- L19 `pf_greedy_all64`: coverage `0.721`, coverage_gain_vs_router `0.264`, missing_reduction `0.061`, overlap(router) `2.11/6`, overlap(align) `3.67/6`.
- L19 `pf_row_alignment`: coverage `0.646`, coverage_gain_vs_router `0.188`, missing_reduction `0.043`, overlap(router) `1.77/6`, overlap(align) `6.00/6`.
- L19 `pc_greedy_all64`: coverage `0.637`, coverage_gain_vs_router `0.524`, missing_reduction `0.077`, overlap(router) `0.69/6`, overlap(align) `3.12/6`.
- L19 `pf_greedy_router16`: coverage `0.608`, coverage_gain_vs_router `0.150`, missing_reduction `0.035`, overlap(router) `3.11/6`, overlap(align) `2.63/6`.
- L19 `rv_greedy_all64`: coverage `0.549`, coverage_gain_vs_router `0.446`, missing_reduction `0.044`, overlap(router) `1.26/6`, overlap(align) `3.70/6`.
- L19 `pc_row_alignment`: coverage `0.518`, coverage_gain_vs_router `0.406`, missing_reduction `0.059`, overlap(router) `0.02/6`, overlap(align) `6.00/6`.
- L19 `rv_row_alignment`: coverage `0.417`, coverage_gain_vs_router `0.314`, missing_reduction `0.031`, overlap(router) `0.07/6`, overlap(align) `6.00/6`.
- L19 `pc_greedy_router16`: coverage `0.307`, coverage_gain_vs_router `0.194`, missing_reduction `0.028`, overlap(router) `1.99/6`, overlap(align) `0.31/6`.
- L19 `rv_greedy_router16`: coverage `0.242`, coverage_gain_vs_router `0.139`, missing_reduction `0.014`, overlap(router) `1.62/6`, overlap(align) `0.09/6`.
- L23 `ac_greedy_all64`: coverage `0.874`, coverage_gain_vs_router `0.115`, missing_reduction `0.051`, overlap(router) `2.30/6`, overlap(align) `2.60/6`.
- L23 `ac_greedy_router16`: coverage `0.823`, coverage_gain_vs_router `0.064`, missing_reduction `0.028`, overlap(router) `3.09/6`, overlap(align) `2.92/6`.
- L23 `ac_row_alignment`: coverage `0.770`, coverage_gain_vs_router `0.011`, missing_reduction `0.005`, overlap(router) `3.45/6`, overlap(align) `6.00/6`.
- L23 `pf_greedy_all64`: coverage `0.703`, coverage_gain_vs_router `0.309`, missing_reduction `0.072`, overlap(router) `1.97/6`, overlap(align) `3.68/6`.
- L23 `pc_greedy_all64`: coverage `0.637`, coverage_gain_vs_router `0.526`, missing_reduction `0.076`, overlap(router) `1.30/6`, overlap(align) `2.73/6`.
- L23 `pf_row_alignment`: coverage `0.622`, coverage_gain_vs_router `0.228`, missing_reduction `0.054`, overlap(router) `1.29/6`, overlap(align) `6.00/6`.
- L23 `rv_greedy_all64`: coverage `0.567`, coverage_gain_vs_router `0.446`, missing_reduction `0.043`, overlap(router) `1.50/6`, overlap(align) `3.68/6`.
- L23 `pf_greedy_router16`: coverage `0.566`, coverage_gain_vs_router `0.173`, missing_reduction `0.041`, overlap(router) `2.94/6`, overlap(align) `2.24/6`.
- L23 `pc_row_alignment`: coverage `0.471`, coverage_gain_vs_router `0.360`, missing_reduction `0.052`, overlap(router) `0.08/6`, overlap(align) `6.00/6`.
- L23 `rv_row_alignment`: coverage `0.404`, coverage_gain_vs_router `0.283`, missing_reduction `0.027`, overlap(router) `0.13/6`, overlap(align) `6.00/6`.
- L23 `pc_greedy_router16`: coverage `0.315`, coverage_gain_vs_router `0.203`, missing_reduction `0.029`, overlap(router) `2.17/6`, overlap(align) `0.42/6`.
- L23 `rv_greedy_router16`: coverage `0.263`, coverage_gain_vs_router `0.142`, missing_reduction `0.014`, overlap(router) `1.73/6`, overlap(align) `0.12/6`.

## 判断逻辑

- reconstruction vs row alignment：更少增 loss / 更高 coverage 说明 row alignment 弱在忽略冗余。
- all64 vs router_topm：若 all64 差而 router_topm 好，说明需保留 router 可执行候选约束。
- coverage 提升但 loss 不改善：PF missing 更像 diagnostic marker，而非可通过 expert-id 替换修复的瓶颈。

## 输出文件

- `task6_offline_summary.csv`
- `task6_counterfactual_summary.csv` / `task6_counterfactual_by_subgroup.csv`（若运行 counterfactual）
- `task6_delta_nll_L*.png`
