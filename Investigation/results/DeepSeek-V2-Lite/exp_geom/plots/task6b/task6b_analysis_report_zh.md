# Task6b: 重建 vs 路由 / Alignment

数学说明见 `Investigation/reconstruction_math.md`。

## Top-1 一致率（按层×selector 均值）

|   layer | selector           | prototype   |   frac_top1_align_vs_recon |   frac_top1_router_vs_recon |   frac_top1_align_vs_router |
|--------:|:-------------------|:------------|---------------------------:|----------------------------:|----------------------------:|
|      19 | ac_greedy_all64    | ac          |                   1        |                   0.401217  |                   0.401217  |
|      19 | ac_greedy_router16 | ac          |                   0.961421 |                   0.407869  |                   0.401217  |
|      19 | ac_row_alignment   | ac          |                   1        |                   0.401217  |                   0.401217  |
|      19 | pc_greedy_all64    | pc          |                   1        |                   0.0508445 |                   0.0508445 |
|      19 | pc_greedy_router16 | pc          |                   0.430719 |                   0.0657566 |                   0.0508445 |
|      19 | pc_row_alignment   | pc          |                   1        |                   0.0508445 |                   0.0508445 |
|      19 | pf_greedy_all64    | pf          |                   1        |                   0.0514133 |                   0.0514133 |
|      19 | pf_greedy_router16 | pf          |                   0.615575 |                   0.0737938 |                   0.0514133 |
|      19 | pf_row_alignment   | pf          |                   1        |                   0.0514133 |                   0.0514133 |
|      19 | rv_greedy_all64    | rv          |                   1        |                   0.274823  |                   0.274823  |
|      19 | rv_greedy_router16 | rv          |                   0.309345 |                   0.870094  |                   0.274823  |
|      19 | rv_row_alignment   | rv          |                   1        |                   0.274823  |                   0.274823  |
|      23 | ac_greedy_all64    | ac          |                   1        |                   0.37211   |                   0.37211   |
|      23 | ac_greedy_router16 | ac          |                   0.964537 |                   0.378935  |                   0.37211   |
|      23 | ac_row_alignment   | ac          |                   1        |                   0.37211   |                   0.37211   |
|      23 | pc_greedy_all64    | pc          |                   1        |                   0.0237159 |                   0.0237159 |
|      23 | pc_greedy_router16 | pc          |                   0.434775 |                   0.0313574 |                   0.0237159 |
|      23 | pc_row_alignment   | pc          |                   1        |                   0.0237159 |                   0.0237159 |
|      23 | pf_greedy_all64    | pf          |                   1        |                   0.0510918 |                   0.0510918 |
|      23 | pf_greedy_router16 | pf          |                   0.551277 |                   0.0796795 |                   0.0510918 |
|      23 | pf_row_alignment   | pf          |                   1        |                   0.0510918 |                   0.0510918 |
|      23 | rv_greedy_all64    | rv          |                   1        |                   0.3387    |                   0.3387    |
|      23 | rv_greedy_router16 | rv          |                   0.397112 |                   0.800702  |                   0.3387    |
|      23 | rv_row_alignment   | rv          |                   1        |                   0.3387    |                   0.3387    |

## α ↔ router logit（集合内 Spearman 均值）

|   layer | selector           |   mean_spearman_alpha_logit |   mean_spearman_abs_alpha_logit |
|--------:|:-------------------|----------------------------:|--------------------------------:|
|      19 | ac_greedy_all64    |                   0.650209  |                      0.472831   |
|      19 | ac_greedy_router16 |                   0.578048  |                      0.436758   |
|      19 | ac_row_alignment   |                   0.40612   |                      0.317396   |
|      19 | pc_greedy_all64    |                  -0.105692  |                      0.189727   |
|      19 | pc_greedy_router16 |                  -0.106555  |                      0.0437541  |
|      19 | pc_row_alignment   |                  -0.0730187 |                      0.194124   |
|      19 | pf_greedy_all64    |                   0.231673  |                      0.248332   |
|      19 | pf_greedy_router16 |                   0.129632  |                      0.142887   |
|      19 | pf_row_alignment   |                   0.378494  |                      0.385355   |
|      19 | rv_greedy_all64    |                   0.810765  |                     -0.130643   |
|      19 | rv_greedy_router16 |                   0.765601  |                      0.732507   |
|      19 | rv_row_alignment   |                   0.68135   |                      0.00584825 |
|      23 | ac_greedy_all64    |                   0.625986  |                      0.475478   |
|      23 | ac_greedy_router16 |                   0.53569   |                      0.350921   |
|      23 | ac_row_alignment   |                   0.363494  |                      0.295005   |
|      23 | pc_greedy_all64    |                  -0.1353    |                      0.121982   |
|      23 | pc_greedy_router16 |                   0.180222  |                     -0.0247531  |
|      23 | pc_row_alignment   |                  -0.180868  |                      0.0879131  |
|      23 | pf_greedy_all64    |                   0.249704  |                      0.250524   |
|      23 | pf_greedy_router16 |                   0.125381  |                      0.120305   |
|      23 | pf_row_alignment   |                   0.245418  |                      0.249183   |
|      23 | rv_greedy_all64    |                   0.797333  |                     -0.201131   |
|      23 | rv_greedy_router16 |                   0.753817  |                      0.743644   |
|      23 | rv_row_alignment   |                   0.744918  |                     -0.119447   |

## Set overlap vs loss

|   layer | selector           |   mean_overlap_router |   mean_jaccard_router |   spearman_overlap_router_loss |
|--------:|:-------------------|----------------------:|----------------------:|-------------------------------:|
|      19 | ac_greedy_all64    |              2.15278  |             0.227493  |                     0.0208147  |
|      19 | ac_greedy_router16 |              2.94517  |             0.33791   |                     0.0212223  |
|      19 | ac_row_alignment   |              3.60625  |             0.455382  |                     0.0485996  |
|      19 | pc_greedy_all64    |              1.37612  |             0.137352  |                    -0.0333292  |
|      19 | pc_greedy_router16 |              2.43735  |             0.267592  |                    -0.045189   |
|      19 | pc_row_alignment   |              0.680862 |             0.0679987 |                    -0.197938   |
|      19 | pf_greedy_all64    |              2.00396  |             0.212851  |                     0.0364417  |
|      19 | pf_greedy_router16 |              2.82687  |             0.321965  |                    -0.0117979  |
|      19 | pf_row_alignment   |              1.13305  |             0.11471   |                    -0.0741209  |
|      19 | rv_greedy_all64    |              1.68005  |             0.170659  |                     0.111694   |
|      19 | rv_greedy_router16 |              4.28459  |             0.57254   |                    -0.0301331  |
|      19 | rv_row_alignment   |              1.56579  |             0.163868  |                     0.0846744  |
|      23 | ac_greedy_all64    |              2.06509  |             0.216044  |                     0.101755   |
|      23 | ac_greedy_router16 |              2.90477  |             0.332532  |                     0.0753653  |
|      23 | ac_row_alignment   |              3.50689  |             0.43522   |                     0.128893   |
|      23 | pc_greedy_all64    |              1.28251  |             0.127331  |                     0.00307608 |
|      23 | pc_greedy_router16 |              2.341    |             0.254214  |                     0.0142961  |
|      23 | pc_row_alignment   |              0.496253 |             0.0482321 |                    -0.162549   |
|      23 | pf_greedy_all64    |              1.85325  |             0.194631  |                    -0.00769371 |
|      23 | pf_greedy_router16 |              2.69011  |             0.303733  |                    -0.0112483  |
|      23 | pf_row_alignment   |              0.810792 |             0.0808276 |                    -0.173406   |
|      23 | rv_greedy_all64    |              1.64439  |             0.168164  |                     0.211538   |
|      23 | rv_greedy_router16 |              4.38747  |             0.593604  |                    -0.0337971  |
|      23 | rv_row_alignment   |              1.83943  |             0.201462  |                     0.221134   |

## 解读提示

- greedy 第一步 = alignment top-1（同字典同候选）→ `frac_top1_align_vs_recon` 在 row/greedy 上应接近 1（all64）。
- `frac_top1_router_vs_recon` 低 → router 与原型字典 gap。
- `|α|`–logit Spearman 低 → 重建重要性排序 ≠ 路由 logit 排序。
- `cond_G` 很大时 α 数值不稳定，解释相关时需谨慎。
