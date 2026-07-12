# MoE Subspace Geometry Analysis (Tasks 1-4)

- Model: `/home/ma-user/work/cxw/model_ckpt/Moonlight-16B-A3B`  Dataset: `wikitext-2-raw-v1/test`
- Tokens: 86  Sequences: 5  (sampling unit for all CIs/CV = seq_id)
- Haar base_seed: 1234  (parameter_flow: base_seed+L ; router_visible: base_seed+500+L)
- Hidden dim D=2048, top_k=6, score_type=subspace

## Definitions
- subspace score = ||Q^T h||^2 / ||h||^2 (orthogonal projection energy ratio).
- global: span of all 64 expert prototypes; selected: span of the token's actual top-6 expert prototypes.
- coverage = selected/(global+eps); missing_energy = global - selected.
  missing_energy is ONLY the global expert-subspace component not covered by the selected experts; NOT misrouting.
- random: one fixed same-rank Haar orthonormal subspace per layer (sanity-check baseline; no null p-value, not a null distribution).
- d = real - random; z_l = per-layer cross-token standardized d (relative excess alignment, NOT physical cross-layer energy transfer).

## Cross-check vs Experiment 1 (global pf, L19)
- matched rows: 86, max|diff|=0.000e+00, mean|diff|=0.000e+00

## Figures and the question each answers
### Task 1 - global vs selected coverage
- `task1_spearman_loss_{rv,pf}.png`, `task1_metric_loss_correlation_{rv,pf}.png`: per-layer Spearman of {global,selected,coverage,missing_energy,random Haar baseline} with loss.
- `task1_binned_L{19,23}_{rv,pf}.png`: monotonic relation of each metric with mean token NLL.
- `task1_dist_L{19,23}_{rv,pf}.png`: metric distributions split by next-token correctness.
- `task1_correlation_summary.csv`: Spearman(loss) with 95% CI, Spearman(correct), correct/incorrect mean & median.
- `task1_sanity_ranks.csv`: selected<=global fraction/violations, selected & global rank distributions.
  Q: does selected-vs-global coverage relate to token loss/correctness?
### Task 2 - router_visible x parameter_flow joint
- `task2_scatter_L{7,14,19,23}.png` (loss color, 1-99% clipped) and `task2_hexbin_L*.png` (median loss).
- `task2_quadrants.csv`: per median-split quadrant count/loss/accuracy/coverage/missing_energy.
- `task2_cv.csv`: 5-fold group CV (group=seq_id) R2/MAE for loss and AUROC for correct across
  {rv}, {pf}, {rv+pf}, {rv+pf+interaction}. Q: does the joint carry extra token-difficulty info beyond either alone?
### Task 3 - single Haar baseline
- `task3_real_vs_random.png`, `task3_random_baseline.csv`: real pf vs same-rank Haar (mean/std, Spearman, real_minus_random).
  Q: is real expert geometry more loss/correctness-correlated than a same-rank random subspace? (sanity-check only)
### Task 4 - depth-wise alignment trajectory
- `task4_trajectory_{rv,pf}.png`: loss quartile (Q1-Q4) mean z vs layer with seq-bootstrap 95% CI.
- `task4_trajectory_correctness_{rv,pf}.png`: correct vs incorrect mean z vs layer with seq-bootstrap 95% CI.
- `task4_delta_z_heatmap_{rv,pf}.png`: mean adjacent-layer change delta_z per group.
- `task4_summary.csv`: early/mid/late z and late_minus_early; Spearman(loss), AUROC & group-CV AUROC for correct;
  plus L19 mean z with CI and top-10% sequence contribution share (peak stability).

## Caveats (no causal claims)
- All relations are correlational; token rows are non-independent (clustered by seq_id).
- missing_energy != misrouting; it is uncovered global subspace energy only.
- The Haar baseline is a single subspace sanity check, not a null distribution; no p-values are computed.
- z is a within-layer cross-token relative quantity; it does not represent energy moving across layers.
