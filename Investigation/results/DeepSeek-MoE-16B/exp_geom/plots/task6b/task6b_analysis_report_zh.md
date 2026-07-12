# Task6b: 重建 vs 路由 / Alignment

数学说明见 `Investigation/reconstruction_math.md`。

## Top-1 一致率（按层×selector 均值）

|   layer | selector           | prototype   |   frac_top1_align_vs_recon |   frac_top1_router_vs_recon |   frac_top1_align_vs_router |
|--------:|:-------------------|:------------|---------------------------:|----------------------------:|----------------------------:|
|      19 | ac_greedy_all64    | ac          |                   1        |                    0.509781 |                    0.509781 |
|      19 | ac_greedy_router16 | ac          |                   0.98447  |                    0.513465 |                    0.509781 |
|      19 | ac_row_alignment   | ac          |                   1        |                    0.509781 |                    0.509781 |
|      19 | pc_greedy_all64    | pc          |                   1        |                    0.267354 |                    0.267354 |
|      19 | pc_greedy_router16 | pc          |                   0.917971 |                    0.276801 |                    0.267354 |
|      19 | pc_row_alignment   | pc          |                   1        |                    0.267354 |                    0.267354 |
|      19 | pf_greedy_all64    | pf          |                   1        |                    0.267181 |                    0.267181 |
|      19 | pf_greedy_router16 | pf          |                   0.784158 |                    0.298291 |                    0.267181 |
|      19 | pf_row_alignment   | pf          |                   1        |                    0.267181 |                    0.267181 |
|      19 | rv_greedy_all64    | rv          |                   1        |                    0.438954 |                    0.438954 |
|      19 | rv_greedy_router16 | rv          |                   0.489626 |                    0.861933 |                    0.438954 |
|      19 | rv_row_alignment   | rv          |                   1        |                    0.438954 |                    0.438954 |
|      23 | ac_greedy_all64    | ac          |                   1        |                    0.451517 |                    0.451517 |
|      23 | ac_greedy_router16 | ac          |                   0.972525 |                    0.457625 |                    0.451517 |
|      23 | ac_row_alignment   | ac          |                   1        |                    0.451517 |                    0.451517 |
|      23 | pc_greedy_all64    | pc          |                   1        |                    0.149467 |                    0.149467 |
|      23 | pc_greedy_router16 | pc          |                   0.775676 |                    0.174964 |                    0.149467 |
|      23 | pc_row_alignment   | pc          |                   1        |                    0.149467 |                    0.149467 |
|      23 | pf_greedy_all64    | pf          |                   1        |                    0.254816 |                    0.254816 |
|      23 | pf_greedy_router16 | pf          |                   0.818829 |                    0.276702 |                    0.254816 |
|      23 | pf_row_alignment   | pf          |                   1        |                    0.254816 |                    0.254816 |
|      23 | rv_greedy_all64    | rv          |                   1        |                    0.434033 |                    0.434033 |
|      23 | rv_greedy_router16 | rv          |                   0.507184 |                    0.823132 |                    0.434033 |
|      23 | rv_row_alignment   | rv          |                   1        |                    0.434033 |                    0.434033 |

## α ↔ router logit（集合内 Spearman 均值）

|   layer | selector           |   mean_spearman_alpha_logit |   mean_spearman_abs_alpha_logit |
|--------:|:-------------------|----------------------------:|--------------------------------:|
|      19 | ac_greedy_all64    |                  0.634869   |                       0.475842  |
|      19 | ac_greedy_router16 |                  0.579565   |                       0.456958  |
|      19 | ac_row_alignment   |                  0.44585    |                       0.368352  |
|      19 | pc_greedy_all64    |                 -0.0879329  |                       0.399748  |
|      19 | pc_greedy_router16 |                 -0.0624555  |                       0.361537  |
|      19 | pc_row_alignment   |                 -0.108658   |                       0.349791  |
|      19 | pf_greedy_all64    |                  0.362459   |                       0.367412  |
|      19 | pf_greedy_router16 |                  0.314297   |                       0.32472   |
|      19 | pf_row_alignment   |                  0.303266   |                       0.310441  |
|      19 | rv_greedy_all64    |                  0.794669   |                      -0.0166347 |
|      19 | rv_greedy_router16 |                  0.756154   |                       0.740677  |
|      19 | rv_row_alignment   |                  0.716129   |                       0.121646  |
|      23 | ac_greedy_all64    |                  0.609615   |                       0.491689  |
|      23 | ac_greedy_router16 |                  0.559173   |                       0.404555  |
|      23 | ac_row_alignment   |                  0.424493   |                       0.288404  |
|      23 | pc_greedy_all64    |                 -0.0269152  |                       0.26736   |
|      23 | pc_greedy_router16 |                  0.00166679 |                       0.190646  |
|      23 | pc_row_alignment   |                 -0.0525834  |                       0.2071    |
|      23 | pf_greedy_all64    |                  0.410995   |                       0.368636  |
|      23 | pf_greedy_router16 |                  0.259917   |                       0.269805  |
|      23 | pf_row_alignment   |                  0.27559    |                       0.277837  |
|      23 | rv_greedy_all64    |                  0.811945   |                       0.0140034 |
|      23 | rv_greedy_router16 |                  0.687254   |                       0.681488  |
|      23 | rv_row_alignment   |                  0.763309   |                       0.107485  |

## Set overlap vs loss

|   layer | selector           |   mean_overlap_router |   mean_jaccard_router |   spearman_overlap_router_loss |
|--------:|:-------------------|----------------------:|----------------------:|-------------------------------:|
|      19 | ac_greedy_all64    |               2.14061 |              0.225321 |                     0.00344366 |
|      19 | ac_greedy_router16 |               2.97423 |              0.342781 |                     0.0174264  |
|      19 | ac_row_alignment   |               3.71405 |              0.469683 |                     0.0262684  |
|      19 | pc_greedy_all64    |               2.07592 |              0.220082 |                     0.0743842  |
|      19 | pc_greedy_router16 |               3.04375 |              0.355026 |                     0.0393353  |
|      19 | pc_row_alignment   |               2.58204 |              0.293486 |                    -0.0239578  |
|      19 | pf_greedy_all64    |               2.00524 |              0.213265 |                     0.0930751  |
|      19 | pf_greedy_router16 |               3.01405 |              0.350812 |                     0.0965022  |
|      19 | pf_row_alignment   |               2.15231 |              0.237613 |                     0.130669   |
|      19 | rv_greedy_all64    |               1.89077 |              0.198369 |                    -0.0795537  |
|      19 | rv_greedy_router16 |               4.19544 |              0.5542   |                     0.0339881  |
|      19 | rv_row_alignment   |               2.14734 |              0.241789 |                    -0.0928566  |
|      23 | ac_greedy_all64    |               2.04716 |              0.213864 |                     0.0296429  |
|      23 | ac_greedy_router16 |               2.92571 |              0.335821 |                     0.0185588  |
|      23 | ac_row_alignment   |               3.63068 |              0.459521 |                     0.107801   |
|      23 | pc_greedy_all64    |               1.58125 |              0.161848 |                     0.10151    |
|      23 | pc_greedy_router16 |               2.7576  |              0.313006 |                     0.0658991  |
|      23 | pc_row_alignment   |               1.79942 |              0.191168 |                    -0.00226731 |
|      23 | pf_greedy_all64    |               1.9912  |              0.211588 |                     0.0831547  |
|      23 | pf_greedy_router16 |               2.89005 |              0.332767 |                     0.0696787  |
|      23 | pf_row_alignment   |               2.12892 |              0.233649 |                     0.110466   |
|      23 | rv_greedy_all64    |               2.09699 |              0.226762 |                    -0.00627927 |
|      23 | rv_greedy_router16 |               4.11645 |              0.539742 |                    -0.00848551 |
|      23 | rv_row_alignment   |               2.39988 |              0.28152  |                    -0.0345416  |

## 解读提示

- greedy 第一步 = alignment top-1（同字典同候选）→ `frac_top1_align_vs_recon` 在 row/greedy 上应接近 1（all64）。
- `frac_top1_router_vs_recon` 低 → router 与原型字典 gap。
- `|α|`–logit Spearman 低 → 重建重要性排序 ≠ 路由 logit 排序。
- `cond_G` 很大时 α 数值不稳定，解释相关时需谨慎。
