# Task 6: PF/RV Span-Reconstruction Router Intervention

## 目的

验证用 PF/RV expert prototype 的 span reconstruction (greedy OMP / exact) 选择 top-k 专家，作为 counterfactual router 是否比 router top-k / row alignment top-k 更少破坏 loss、更高 coverage。

## 离线几何 (coverage / overlap)

- L19 `pf_greedy_all64`: coverage `0.751`, coverage_gain_vs_router `0.294`, missing_reduction `0.059`, overlap(router) `2.00/6`, overlap(pf_row) `3.24/6`.
- L19 `pf_greedy_router16`: coverage `0.665`, coverage_gain_vs_router `0.208`, missing_reduction `0.043`, overlap(router) `2.83/6`, overlap(pf_row) `2.36/6`.
- L19 `pf_row_alignment`: coverage `0.625`, coverage_gain_vs_router `0.169`, missing_reduction `0.033`, overlap(router) `1.13/6`, overlap(pf_row) `6.00/6`.
- L19 `rv_greedy_all64`: coverage `0.529`, coverage_gain_vs_router `0.298`, missing_reduction `0.021`, overlap(router) `1.68/6`, overlap(pf_row) `0.43/6`.
- L19 `rv_row_alignment`: coverage `0.449`, coverage_gain_vs_router `0.218`, missing_reduction `0.016`, overlap(router) `1.57/6`, overlap(pf_row) `0.36/6`.
- L19 `rv_greedy_router16`: coverage `0.250`, coverage_gain_vs_router `0.018`, missing_reduction `0.001`, overlap(router) `4.28/6`, overlap(pf_row) `1.10/6`.
- L23 `pf_greedy_all64`: coverage `0.712`, coverage_gain_vs_router `0.317`, missing_reduction `0.064`, overlap(router) `1.85/6`, overlap(pf_row) `2.86/6`.
- L23 `pf_greedy_router16`: coverage `0.614`, coverage_gain_vs_router `0.219`, missing_reduction `0.045`, overlap(router) `2.69/6`, overlap(pf_row) `2.04/6`.
- L23 `pf_row_alignment`: coverage `0.544`, coverage_gain_vs_router `0.149`, missing_reduction `0.028`, overlap(router) `0.81/6`, overlap(pf_row) `6.00/6`.
- L23 `rv_greedy_all64`: coverage `0.513`, coverage_gain_vs_router `0.272`, missing_reduction `0.022`, overlap(router) `1.64/6`, overlap(pf_row) `0.22/6`.
- L23 `rv_row_alignment`: coverage `0.438`, coverage_gain_vs_router `0.197`, missing_reduction `0.016`, overlap(router) `1.84/6`, overlap(pf_row) `0.20/6`.
- L23 `rv_greedy_router16`: coverage `0.261`, coverage_gain_vs_router `0.020`, missing_reduction `0.002`, overlap(router) `4.39/6`, overlap(pf_row) `0.97/6`.

## Counterfactual forward (delta NLL)

- L19 `rv_greedy_router16/keep_router_top3_plus_recon_tail/ridge_alpha_pos_norm`: mean ΔNLL `0.0271`, median `0.0024`, frac(Δ<0) `0.450`, Δtrue-logit `-0.0528`, KL `0.0350`, acc `0.484->0.481`, neg-alpha `0.31`.
- L19 `rv_greedy_router16/replace_selected_experts/ridge_alpha_pos_norm`: mean ΔNLL `0.0273`, median `0.0028`, frac(Δ<0) `0.446`, Δtrue-logit `-0.0712`, KL `0.0355`, acc `0.484->0.480`, neg-alpha `0.31`.
- L19 `rv_greedy_router16/keep_router_top3_plus_recon_tail/router_logits_restricted_softmax`: mean ΔNLL `0.0371`, median `0.0038`, frac(Δ<0) `0.440`, Δtrue-logit `-0.0539`, KL `0.0401`, acc `0.484->0.479`, neg-alpha `0.31`.
- L19 `rv_greedy_router16/replace_selected_experts/router_logits_restricted_softmax`: mean ΔNLL `0.0400`, median `0.0047`, frac(Δ<0) `0.435`, Δtrue-logit `-0.1070`, KL `0.0438`, acc `0.484->0.479`, neg-alpha `0.31`.
- L19 `pf_greedy_router16/keep_router_top3_plus_recon_tail/router_logits_restricted_softmax`: mean ΔNLL `0.0427`, median `0.0048`, frac(Δ<0) `0.435`, Δtrue-logit `-0.0780`, KL `0.0459`, acc `0.484->0.478`, neg-alpha `0.67`.
- L19 `pf_greedy_all64/keep_router_top3_plus_recon_tail/router_logits_restricted_softmax`: mean ΔNLL `0.0511`, median `0.0064`, frac(Δ<0) `0.428`, Δtrue-logit `-0.1071`, KL `0.0534`, acc `0.484->0.477`, neg-alpha `0.59`.
- L19 `pf_row_alignment/keep_router_top3_plus_recon_tail/router_logits_restricted_softmax`: mean ΔNLL `0.0535`, median `0.0070`, frac(Δ<0) `0.427`, Δtrue-logit `-0.1173`, KL `0.0564`, acc `0.484->0.477`, neg-alpha `0.46`.
- L19 `pf_row_alignment/keep_router_top3_plus_recon_tail/ridge_alpha_pos_norm`: mean ΔNLL `0.0616`, median `0.0045`, frac(Δ<0) `0.437`, Δtrue-logit `-0.1200`, KL `0.0693`, acc `0.484->0.475`, neg-alpha `0.46`.
- L19 `pf_greedy_all64/keep_router_top3_plus_recon_tail/ridge_alpha_pos_norm`: mean ΔNLL `0.0647`, median `0.0061`, frac(Δ<0) `0.429`, Δtrue-logit `-0.1405`, KL `0.0730`, acc `0.484->0.475`, neg-alpha `0.59`.
- L19 `pf_greedy_all64/replace_selected_experts/ridge_alpha_pos_norm`: mean ΔNLL `0.0671`, median `0.0068`, frac(Δ<0) `0.426`, Δtrue-logit `-0.1353`, KL `0.0762`, acc `0.484->0.475`, neg-alpha `0.34`.
- L19 `pf_greedy_router16/replace_selected_experts/ridge_alpha_pos_norm`: mean ΔNLL `0.0698`, median `0.0060`, frac(Δ<0) `0.430`, Δtrue-logit `-0.1340`, KL `0.0789`, acc `0.484->0.474`, neg-alpha `0.51`.
- L19 `pf_greedy_router16/keep_router_top3_plus_recon_tail/ridge_alpha_pos_norm`: mean ΔNLL `0.0715`, median `0.0062`, frac(Δ<0) `0.427`, Δtrue-logit `-0.1313`, KL `0.0786`, acc `0.484->0.473`, neg-alpha `0.67`.
- L19 `rv_greedy_all64/keep_router_top3_plus_recon_tail/router_logits_restricted_softmax`: mean ΔNLL `0.0752`, median `0.0115`, frac(Δ<0) `0.413`, Δtrue-logit `-0.2083`, KL `0.0780`, acc `0.484->0.473`, neg-alpha `2.95`.
- L19 `rv_row_alignment/keep_router_top3_plus_recon_tail/router_logits_restricted_softmax`: mean ΔNLL `0.0777`, median `0.0122`, frac(Δ<0) `0.412`, Δtrue-logit `-0.2138`, KL `0.0807`, acc `0.484->0.472`, neg-alpha `3.01`.
- L19 `pf_row_alignment/replace_selected_experts/ridge_alpha_pos_norm`: mean ΔNLL `0.0835`, median `0.0117`, frac(Δ<0) `0.409`, Δtrue-logit `-0.2169`, KL `0.0931`, acc `0.484->0.471`, neg-alpha `0.19`.
- L19 `pf_greedy_router16/replace_selected_experts/router_logits_restricted_softmax`: mean ΔNLL `0.0839`, median `0.0111`, frac(Δ<0) `0.416`, Δtrue-logit `-0.1303`, KL `0.0933`, acc `0.484->0.473`, neg-alpha `0.51`.
- L19 `rv_row_alignment/keep_router_top3_plus_recon_tail/ridge_alpha_pos_norm`: mean ΔNLL `0.0883`, median `0.0124`, frac(Δ<0) `0.411`, Δtrue-logit `-0.2647`, KL `0.0936`, acc `0.484->0.471`, neg-alpha `3.01`.
- L19 `rv_greedy_all64/keep_router_top3_plus_recon_tail/ridge_alpha_pos_norm`: mean ΔNLL `0.0895`, median `0.0121`, frac(Δ<0) `0.413`, Δtrue-logit `-0.2995`, KL `0.0962`, acc `0.484->0.471`, neg-alpha `2.95`.
- L19 `pf_greedy_all64/replace_selected_experts/router_logits_restricted_softmax`: mean ΔNLL `0.1297`, median `0.0203`, frac(Δ<0) `0.396`, Δtrue-logit `-0.2528`, KL `0.1378`, acc `0.484->0.465`, neg-alpha `0.34`.
- L19 `pf_row_alignment/replace_selected_experts/router_logits_restricted_softmax`: mean ΔNLL `0.1298`, median `0.0179`, frac(Δ<0) `0.396`, Δtrue-logit `-0.3190`, KL `0.1371`, acc `0.484->0.463`, neg-alpha `0.19`.
- L19 `rv_row_alignment/replace_selected_experts/router_logits_restricted_softmax`: mean ΔNLL `0.1488`, median `0.0278`, frac(Δ<0) `0.379`, Δtrue-logit `-0.5691`, KL `0.1517`, acc `0.484->0.464`, neg-alpha `4.37`.
- L19 `rv_row_alignment/replace_selected_experts/ridge_alpha_pos_norm`: mean ΔNLL `0.1730`, median `0.0321`, frac(Δ<0) `0.371`, Δtrue-logit `-0.6607`, KL `0.1764`, acc `0.484->0.461`, neg-alpha `4.37`.
- L19 `rv_greedy_all64/replace_selected_experts/router_logits_restricted_softmax`: mean ΔNLL `0.1788`, median `0.0357`, frac(Δ<0) `0.368`, Δtrue-logit `-0.7629`, KL `0.1767`, acc `0.484->0.458`, neg-alpha `4.21`.
- L19 `rv_greedy_all64/replace_selected_experts/ridge_alpha_pos_norm`: mean ΔNLL `0.2009`, median `0.0406`, frac(Δ<0) `0.368`, Δtrue-logit `-0.8629`, KL `0.2006`, acc `0.484->0.455`, neg-alpha `4.21`.
- L23 `pf_row_alignment/keep_router_top3_plus_recon_tail/ridge_alpha_pos_norm`: mean ΔNLL `0.0595`, median `0.0028`, frac(Δ<0) `0.450`, Δtrue-logit `-0.1876`, KL `0.0771`, acc `0.484->0.477`, neg-alpha `0.40`.
- L23 `pf_greedy_router16/keep_router_top3_plus_recon_tail/ridge_alpha_pos_norm`: mean ΔNLL `0.0612`, median `0.0046`, frac(Δ<0) `0.436`, Δtrue-logit `-0.1979`, KL `0.0624`, acc `0.484->0.477`, neg-alpha `0.64`.
- L23 `rv_greedy_router16/keep_router_top3_plus_recon_tail/ridge_alpha_pos_norm`: mean ΔNLL `0.0633`, median `0.0054`, frac(Δ<0) `0.440`, Δtrue-logit `-0.2719`, KL `0.0605`, acc `0.484->0.474`, neg-alpha `0.13`.
- L23 `pf_greedy_router16/replace_selected_experts/ridge_alpha_pos_norm`: mean ΔNLL `0.0645`, median `0.0055`, frac(Δ<0) `0.431`, Δtrue-logit `-0.2411`, KL `0.0681`, acc `0.484->0.475`, neg-alpha `0.55`.
- L23 `rv_greedy_router16/replace_selected_experts/ridge_alpha_pos_norm`: mean ΔNLL `0.0650`, median `0.0053`, frac(Δ<0) `0.442`, Δtrue-logit `-0.2938`, KL `0.0614`, acc `0.484->0.474`, neg-alpha `0.13`.
- L23 `pf_greedy_all64/replace_selected_experts/ridge_alpha_pos_norm`: mean ΔNLL `0.0671`, median `0.0066`, frac(Δ<0) `0.426`, Δtrue-logit `-0.3031`, KL `0.0820`, acc `0.484->0.477`, neg-alpha `0.42`.
- L23 `pf_greedy_all64/keep_router_top3_plus_recon_tail/ridge_alpha_pos_norm`: mean ΔNLL `0.0691`, median `0.0045`, frac(Δ<0) `0.440`, Δtrue-logit `-0.2427`, KL `0.0849`, acc `0.484->0.476`, neg-alpha `0.55`.
- L23 `pf_row_alignment/replace_selected_experts/ridge_alpha_pos_norm`: mean ΔNLL `0.0757`, median `0.0033`, frac(Δ<0) `0.446`, Δtrue-logit `-0.1899`, KL `0.0954`, acc `0.484->0.476`, neg-alpha `0.10`.
- L23 `rv_greedy_router16/keep_router_top3_plus_recon_tail/router_logits_restricted_softmax`: mean ΔNLL `0.0895`, median `0.0093`, frac(Δ<0) `0.427`, Δtrue-logit `-0.3309`, KL `0.0799`, acc `0.484->0.470`, neg-alpha `0.13`.
- L23 `rv_greedy_router16/replace_selected_experts/router_logits_restricted_softmax`: mean ΔNLL `0.0960`, median `0.0108`, frac(Δ<0) `0.422`, Δtrue-logit `-0.3768`, KL `0.0857`, acc `0.484->0.470`, neg-alpha `0.13`.
- L23 `pf_row_alignment/replace_selected_experts/router_logits_restricted_softmax`: mean ΔNLL `0.0975`, median `0.0048`, frac(Δ<0) `0.435`, Δtrue-logit `-0.2137`, KL `0.0991`, acc `0.484->0.472`, neg-alpha `0.10`.
- L23 `pf_greedy_router16/keep_router_top3_plus_recon_tail/router_logits_restricted_softmax`: mean ΔNLL `0.1058`, median `0.0124`, frac(Δ<0) `0.416`, Δtrue-logit `-0.3420`, KL `0.0945`, acc `0.484->0.469`, neg-alpha `0.64`.
- L23 `pf_greedy_all64/keep_router_top3_plus_recon_tail/router_logits_restricted_softmax`: mean ΔNLL `0.1259`, median `0.0168`, frac(Δ<0) `0.413`, Δtrue-logit `-0.4095`, KL `0.1143`, acc `0.484->0.467`, neg-alpha `0.55`.
- L23 `pf_row_alignment/keep_router_top3_plus_recon_tail/router_logits_restricted_softmax`: mean ΔNLL `0.1306`, median `0.0173`, frac(Δ<0) `0.410`, Δtrue-logit `-0.4121`, KL `0.1184`, acc `0.484->0.466`, neg-alpha `0.40`.
- L23 `pf_greedy_router16/replace_selected_experts/router_logits_restricted_softmax`: mean ΔNLL `0.1537`, median `0.0219`, frac(Δ<0) `0.390`, Δtrue-logit `-0.5574`, KL `0.1496`, acc `0.484->0.461`, neg-alpha `0.55`.
- L23 `rv_greedy_all64/keep_router_top3_plus_recon_tail/router_logits_restricted_softmax`: mean ΔNLL `0.1799`, median `0.0311`, frac(Δ<0) `0.390`, Δtrue-logit `-0.6095`, KL `0.1645`, acc `0.484->0.458`, neg-alpha `2.89`.
- L23 `rv_row_alignment/keep_router_top3_plus_recon_tail/router_logits_restricted_softmax`: mean ΔNLL `0.1808`, median `0.0314`, frac(Δ<0) `0.387`, Δtrue-logit `-0.6174`, KL `0.1653`, acc `0.484->0.459`, neg-alpha `2.90`.
- L23 `rv_row_alignment/keep_router_top3_plus_recon_tail/ridge_alpha_pos_norm`: mean ΔNLL `0.2271`, median `0.0425`, frac(Δ<0) `0.375`, Δtrue-logit `-0.8085`, KL `0.2084`, acc `0.484->0.453`, neg-alpha `2.90`.
- L23 `rv_greedy_all64/keep_router_top3_plus_recon_tail/ridge_alpha_pos_norm`: mean ΔNLL `0.2303`, median `0.0413`, frac(Δ<0) `0.377`, Δtrue-logit `-0.8116`, KL `0.2160`, acc `0.484->0.452`, neg-alpha `2.89`.
- L23 `pf_greedy_all64/replace_selected_experts/router_logits_restricted_softmax`: mean ΔNLL `0.2359`, median `0.0354`, frac(Δ<0) `0.370`, Δtrue-logit `-0.8148`, KL `0.2302`, acc `0.484->0.452`, neg-alpha `0.42`.
- L23 `rv_row_alignment/replace_selected_experts/router_logits_restricted_softmax`: mean ΔNLL `0.3469`, median `0.0600`, frac(Δ<0) `0.355`, Δtrue-logit `-1.1036`, KL `0.3219`, acc `0.484->0.438`, neg-alpha `4.17`.
- L23 `rv_row_alignment/replace_selected_experts/ridge_alpha_pos_norm`: mean ΔNLL `0.4173`, median `0.0793`, frac(Δ<0) `0.342`, Δtrue-logit `-1.2940`, KL `0.3890`, acc `0.484->0.431`, neg-alpha `4.17`.
- L23 `rv_greedy_all64/replace_selected_experts/router_logits_restricted_softmax`: mean ΔNLL `0.4293`, median `0.0942`, frac(Δ<0) `0.339`, Δtrue-logit `-1.4169`, KL `0.4028`, acc `0.484->0.429`, neg-alpha `4.27`.
- L23 `rv_greedy_all64/replace_selected_experts/ridge_alpha_pos_norm`: mean ΔNLL `0.4987`, median `0.1120`, frac(Δ<0) `0.328`, Δtrue-logit `-1.6164`, KL `0.4719`, acc `0.484->0.421`, neg-alpha `4.27`.

## 判断逻辑

- reconstruction vs row alignment：更少增 loss / 更高 coverage 说明 row alignment 弱在忽略冗余。
- all64 vs router_topm：若 all64 差而 router_topm 好，说明需保留 router 可执行候选约束。
- coverage 提升但 loss 不改善：PF missing 更像 diagnostic marker，而非可通过 expert-id 替换修复的瓶颈。

## 输出文件

- `task6_offline_summary.csv`
- `task6_counterfactual_summary.csv` / `task6_counterfactual_by_subgroup.csv`（若运行 counterfactual）
- `task6_delta_nll_L*.png`
