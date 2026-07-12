# Task 6: PF/RV Span-Reconstruction Router Intervention

## 目的

验证用 PF/RV expert prototype 的 span reconstruction (greedy OMP / exact) 选择 top-k 专家，作为 counterfactual router 是否比 router top-k / row alignment top-k 更少破坏 loss、更高 coverage。

## 离线几何 (coverage / overlap)

- L19 `ac_greedy_all64`: coverage `0.771`, coverage_gain_vs_router `0.151`, missing_reduction `0.046`, overlap(router) `2.14/6`, overlap(align) `2.40/6`.
- L19 `ac_greedy_router16`: coverage `0.699`, coverage_gain_vs_router `0.079`, missing_reduction `0.025`, overlap(router) `2.97/6`, overlap(align) `2.91/6`.
- L19 `pf_greedy_all64`: coverage `0.696`, coverage_gain_vs_router `0.205`, missing_reduction `0.024`, overlap(router) `2.01/6`, overlap(align) `3.64/6`.
- L19 `pf_row_alignment`: coverage `0.625`, coverage_gain_vs_router `0.134`, missing_reduction `0.016`, overlap(router) `2.15/6`, overlap(align) `6.00/6`.
- L19 `ac_row_alignment`: coverage `0.620`, coverage_gain_vs_router `0.000`, missing_reduction `0.001`, overlap(router) `3.71/6`, overlap(align) `6.00/6`.
- L19 `pf_greedy_router16`: coverage `0.614`, coverage_gain_vs_router `0.122`, missing_reduction `0.014`, overlap(router) `3.01/6`, overlap(align) `2.95/6`.
- L19 `pc_greedy_all64`: coverage `0.598`, coverage_gain_vs_router `0.189`, missing_reduction `0.014`, overlap(router) `2.08/6`, overlap(align) `3.18/6`.
- L19 `rv_greedy_all64`: coverage `0.526`, coverage_gain_vs_router `0.233`, missing_reduction `0.017`, overlap(router) `1.89/6`, overlap(align) `3.70/6`.
- L19 `pc_greedy_router16`: coverage `0.506`, coverage_gain_vs_router `0.097`, missing_reduction `0.007`, overlap(router) `3.04/6`, overlap(align) `3.26/6`.
- L19 `pc_row_alignment`: coverage `0.478`, coverage_gain_vs_router `0.069`, missing_reduction `0.005`, overlap(router) `2.58/6`, overlap(align) `6.00/6`.
- L19 `rv_row_alignment`: coverage `0.446`, coverage_gain_vs_router `0.152`, missing_reduction `0.011`, overlap(router) `2.15/6`, overlap(align) `6.00/6`.
- L19 `rv_greedy_router16`: coverage `0.319`, coverage_gain_vs_router `0.026`, missing_reduction `0.002`, overlap(router) `4.20/6`, overlap(align) `1.92/6`.
- L23 `ac_greedy_all64`: coverage `0.783`, coverage_gain_vs_router `0.149`, missing_reduction `0.048`, overlap(router) `2.05/6`, overlap(align) `2.40/6`.
- L23 `ac_greedy_router16`: coverage `0.718`, coverage_gain_vs_router `0.083`, missing_reduction `0.027`, overlap(router) `2.93/6`, overlap(align) `2.90/6`.
- L23 `pf_greedy_all64`: coverage `0.686`, coverage_gain_vs_router `0.224`, missing_reduction `0.028`, overlap(router) `1.99/6`, overlap(align) `3.51/6`.
- L23 `ac_row_alignment`: coverage `0.641`, coverage_gain_vs_router `0.006`, missing_reduction `0.002`, overlap(router) `3.63/6`, overlap(align) `6.00/6`.
- L23 `pf_greedy_router16`: coverage `0.608`, coverage_gain_vs_router `0.146`, missing_reduction `0.019`, overlap(router) `2.89/6`, overlap(align) `3.07/6`.
- L23 `pc_greedy_all64`: coverage `0.598`, coverage_gain_vs_router `0.234`, missing_reduction `0.019`, overlap(router) `1.58/6`, overlap(align) `2.80/6`.
- L23 `pf_row_alignment`: coverage `0.594`, coverage_gain_vs_router `0.131`, missing_reduction `0.016`, overlap(router) `2.13/6`, overlap(align) `6.00/6`.
- L23 `rv_greedy_all64`: coverage `0.546`, coverage_gain_vs_router `0.221`, missing_reduction `0.015`, overlap(router) `2.10/6`, overlap(align) `3.80/6`.
- L23 `pc_greedy_router16`: coverage `0.487`, coverage_gain_vs_router `0.122`, missing_reduction `0.010`, overlap(router) `2.76/6`, overlap(align) `2.77/6`.
- L23 `rv_row_alignment`: coverage `0.467`, coverage_gain_vs_router `0.141`, missing_reduction `0.010`, overlap(router) `2.40/6`, overlap(align) `6.00/6`.
- L23 `pc_row_alignment`: coverage `0.449`, coverage_gain_vs_router `0.085`, missing_reduction `0.006`, overlap(router) `1.80/6`, overlap(align) `6.00/6`.
- L23 `rv_greedy_router16`: coverage `0.362`, coverage_gain_vs_router `0.036`, missing_reduction `0.003`, overlap(router) `4.12/6`, overlap(align) `2.15/6`.

## 判断逻辑

- reconstruction vs row alignment：更少增 loss / 更高 coverage 说明 row alignment 弱在忽略冗余。
- all64 vs router_topm：若 all64 差而 router_topm 好，说明需保留 router 可执行候选约束。
- coverage 提升但 loss 不改善：PF missing 更像 diagnostic marker，而非可通过 expert-id 替换修复的瓶颈。

## 输出文件

- `task6_offline_summary.csv`
- `task6_counterfactual_summary.csv` / `task6_counterfactual_by_subgroup.csv`（若运行 counterfactual）
- `task6_delta_nll_L*.png`
