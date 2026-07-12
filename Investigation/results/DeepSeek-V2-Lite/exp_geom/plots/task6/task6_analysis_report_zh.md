# Task 6: PF/RV Span-Reconstruction Router Intervention

## 目的

验证用 PF/RV expert prototype 的 span reconstruction (greedy OMP / exact) 选择 top-k 专家，作为 counterfactual router 是否比 router top-k / row alignment top-k 更少破坏 loss、更高 coverage。

## 离线几何 (coverage / overlap)

- L19 `ac_greedy_all64`: coverage `0.829`, coverage_gain_vs_router `0.134`, missing_reduction `0.055`, overlap(router) `2.15/6`, overlap(align) `2.45/6`.
- L19 `ac_greedy_router16`: coverage `0.774`, coverage_gain_vs_router `0.078`, missing_reduction `0.033`, overlap(router) `2.95/6`, overlap(align) `2.84/6`.
- L19 `pf_greedy_all64`: coverage `0.751`, coverage_gain_vs_router `0.294`, missing_reduction `0.059`, overlap(router) `2.00/6`, overlap(align) `3.24/6`.
- L19 `ac_row_alignment`: coverage `0.693`, coverage_gain_vs_router `-0.002`, missing_reduction `-0.001`, overlap(router) `3.61/6`, overlap(align) `6.00/6`.
- L19 `pf_greedy_router16`: coverage `0.665`, coverage_gain_vs_router `0.208`, missing_reduction `0.043`, overlap(router) `2.83/6`, overlap(align) `2.36/6`.
- L19 `pc_greedy_all64`: coverage `0.652`, coverage_gain_vs_router `0.294`, missing_reduction `0.040`, overlap(router) `1.38/6`, overlap(align) `2.64/6`.
- L19 `pf_row_alignment`: coverage `0.625`, coverage_gain_vs_router `0.169`, missing_reduction `0.033`, overlap(router) `1.13/6`, overlap(align) `6.00/6`.
- L19 `pc_greedy_router16`: coverage `0.544`, coverage_gain_vs_router `0.186`, missing_reduction `0.026`, overlap(router) `2.44/6`, overlap(align) `1.81/6`.
- L19 `rv_greedy_all64`: coverage `0.529`, coverage_gain_vs_router `0.298`, missing_reduction `0.021`, overlap(router) `1.68/6`, overlap(align) `3.69/6`.
- L19 `pc_row_alignment`: coverage `0.523`, coverage_gain_vs_router `0.164`, missing_reduction `0.023`, overlap(router) `0.68/6`, overlap(align) `6.00/6`.
- L19 `rv_row_alignment`: coverage `0.449`, coverage_gain_vs_router `0.218`, missing_reduction `0.016`, overlap(router) `1.57/6`, overlap(align) `6.00/6`.
- L19 `rv_greedy_router16`: coverage `0.250`, coverage_gain_vs_router `0.018`, missing_reduction `0.001`, overlap(router) `4.28/6`, overlap(align) `1.49/6`.
- L23 `ac_greedy_all64`: coverage `0.846`, coverage_gain_vs_router `0.122`, missing_reduction `0.056`, overlap(router) `2.07/6`, overlap(align) `2.37/6`.
- L23 `ac_greedy_router16`: coverage `0.793`, coverage_gain_vs_router `0.069`, missing_reduction `0.032`, overlap(router) `2.90/6`, overlap(align) `2.84/6`.
- L23 `ac_row_alignment`: coverage `0.726`, coverage_gain_vs_router `0.003`, missing_reduction `0.000`, overlap(router) `3.51/6`, overlap(align) `6.00/6`.
- L23 `pf_greedy_all64`: coverage `0.712`, coverage_gain_vs_router `0.317`, missing_reduction `0.064`, overlap(router) `1.85/6`, overlap(align) `2.86/6`.
- L23 `pc_greedy_all64`: coverage `0.683`, coverage_gain_vs_router `0.348`, missing_reduction `0.052`, overlap(router) `1.28/6`, overlap(align) `3.05/6`.
- L23 `pf_greedy_router16`: coverage `0.614`, coverage_gain_vs_router `0.219`, missing_reduction `0.045`, overlap(router) `2.69/6`, overlap(align) `2.04/6`.
- L23 `pc_row_alignment`: coverage `0.576`, coverage_gain_vs_router `0.241`, missing_reduction `0.035`, overlap(router) `0.50/6`, overlap(align) `6.00/6`.
- L23 `pc_greedy_router16`: coverage `0.560`, coverage_gain_vs_router `0.225`, missing_reduction `0.034`, overlap(router) `2.34/6`, overlap(align) `1.95/6`.
- L23 `pf_row_alignment`: coverage `0.544`, coverage_gain_vs_router `0.149`, missing_reduction `0.028`, overlap(router) `0.81/6`, overlap(align) `6.00/6`.
- L23 `rv_greedy_all64`: coverage `0.513`, coverage_gain_vs_router `0.272`, missing_reduction `0.022`, overlap(router) `1.64/6`, overlap(align) `3.89/6`.
- L23 `rv_row_alignment`: coverage `0.438`, coverage_gain_vs_router `0.197`, missing_reduction `0.016`, overlap(router) `1.84/6`, overlap(align) `6.00/6`.
- L23 `rv_greedy_router16`: coverage `0.261`, coverage_gain_vs_router `0.020`, missing_reduction `0.002`, overlap(router) `4.39/6`, overlap(align) `1.71/6`.

## 判断逻辑

- reconstruction vs row alignment：更少增 loss / 更高 coverage 说明 row alignment 弱在忽略冗余。
- all64 vs router_topm：若 all64 差而 router_topm 好，说明需保留 router 可执行候选约束。
- coverage 提升但 loss 不改善：PF missing 更像 diagnostic marker，而非可通过 expert-id 替换修复的瓶颈。

## 输出文件

- `task6_offline_summary.csv`
- `task6_counterfactual_summary.csv` / `task6_counterfactual_by_subgroup.csv`（若运行 counterfactual）
- `task6_delta_nll_L*.png`
