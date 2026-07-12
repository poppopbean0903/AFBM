# Task 6 Plan: PF/RV span-reconstruction router intervention

见 Docs/pf_coverage_reconstruction_vs_alignment。核心增量：把只作为离线 selector 的
greedy coverage objective 推进到真实 counterfactual forward routing，并同时比较
PF reconstruction 与 RV reconstruction、all64 与 router top-m 候选范围。

- selector: baseline_router / {pf,rv}_row_alignment / {pf,rv}_greedy_recon(all64|router_topm) / {pf,rv}_exact_router12
- gate policy: router_logits_restricted_softmax, ridge_alpha_pos_norm (minimal);
  matched_native_mass, marginal_gain_softmax, nnls_norm, simplex_ls (optional)
- intervention: replace_selected_experts, keep_router_top3_plus_recon_tail, swap1, swap2, add_recon_top3_native_mass
- metrics: mean/median delta NLL, frac(<0), accuracy, delta true-logit/margin/entropy, KL,
  coverage/missing/coverage_gain/missing_reduction, overlap, gate/alpha stats
- subgroups: all / loss quartile / high pf missing / low overlap / high risk
