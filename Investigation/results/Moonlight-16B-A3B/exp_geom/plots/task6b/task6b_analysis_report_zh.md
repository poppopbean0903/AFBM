# Task6b: 重建 vs 路由 / Alignment

数学说明见 `Investigation/reconstruction_math.md`。

## Top-1 一致率（按层×selector 均值）

|   layer | selector           | prototype   |   frac_top1_align_vs_recon |   frac_top1_router_vs_recon |   frac_top1_align_vs_router |
|--------:|:-------------------|:------------|---------------------------:|----------------------------:|----------------------------:|
|      19 | ac_greedy_all64    | ac          |                  1         |                 0.445023    |                 0.445023    |
|      19 | ac_greedy_router16 | ac          |                  0.978407  |                 0.450807    |                 0.445023    |
|      19 | ac_row_alignment   | ac          |                  1         |                 0.445023    |                 0.445023    |
|      19 | pc_greedy_all64    | pc          |                  1         |                 0.000287905 |                 0.000287905 |
|      19 | pc_greedy_router16 | pc          |                  0.0599628 |                 0.0130866   |                 0.000287905 |
|      19 | pc_row_alignment   | pc          |                  1         |                 0.000287905 |                 0.000287905 |
|      19 | pf_greedy_all64    | pf          |                  1         |                 0.154029    |                 0.154029    |
|      19 | pf_greedy_router16 | pf          |                  0.62677   |                 0.250896    |                 0.154029    |
|      19 | pf_row_alignment   | pf          |                  1         |                 0.154029    |                 0.154029    |
|      19 | rv_greedy_all64    | rv          |                  1         |                 0.00874185  |                 0.00874185  |
|      19 | rv_greedy_router16 | rv          |                  0.0203889 |                 0.232575    |                 0.00874185  |
|      19 | rv_row_alignment   | rv          |                  1         |                 0.00874185  |                 0.00874185  |
|      23 | ac_greedy_all64    | ac          |                  1         |                 0.49203     |                 0.49203     |
|      23 | ac_greedy_router16 | ac          |                  0.97045   |                 0.499961    |                 0.49203     |
|      23 | ac_row_alignment   | ac          |                  1         |                 0.49203     |                 0.49203     |
|      23 | pc_greedy_all64    | pc          |                  1         |                 0.00227707  |                 0.00227707  |
|      23 | pc_greedy_router16 | pc          |                  0.0599367 |                 0.0506713   |                 0.00227707  |
|      23 | pc_row_alignment   | pc          |                  1         |                 0.00227707  |                 0.00227707  |
|      23 | pf_greedy_all64    | pf          |                  1         |                 0.0980972   |                 0.0980972   |
|      23 | pf_greedy_router16 | pf          |                  0.449656  |                 0.223022    |                 0.0980972   |
|      23 | pf_row_alignment   | pf          |                  1         |                 0.0980972   |                 0.0980972   |
|      23 | rv_greedy_all64    | rv          |                  1         |                 0.031277    |                 0.031277    |
|      23 | rv_greedy_router16 | rv          |                  0.0323763 |                 0.286649    |                 0.031277    |
|      23 | rv_row_alignment   | rv          |                  1         |                 0.031277    |                 0.031277    |

## α ↔ router logit（集合内 Spearman 均值）

|   layer | selector           |   mean_spearman_alpha_logit |   mean_spearman_abs_alpha_logit |
|--------:|:-------------------|----------------------------:|--------------------------------:|
|      19 | ac_greedy_all64    |                  0.704648   |                       0.541662  |
|      19 | ac_greedy_router16 |                  0.623248   |                       0.497464  |
|      19 | ac_row_alignment   |                  0.445026   |                       0.360982  |
|      19 | pc_greedy_all64    |                  0.0105882  |                      -0.0883944 |
|      19 | pc_greedy_router16 |                 -0.00326717 |                      -0.145163  |
|      19 | pc_row_alignment   |                 -0.0728251  |                      -0.110866  |
|      19 | pf_greedy_all64    |                  0.336832   |                       0.301754  |
|      19 | pf_greedy_router16 |                  0.224048   |                       0.205281  |
|      19 | pf_row_alignment   |                  0.43839    |                       0.429466  |
|      19 | rv_greedy_all64    |                  0.633689   |                       0.107531  |
|      19 | rv_greedy_router16 |                  0.66185    |                       0.235842  |
|      19 | rv_row_alignment   |                  0.419601   |                      -0.369227  |
|      23 | ac_greedy_all64    |                  0.681589   |                       0.552513  |
|      23 | ac_greedy_router16 |                  0.619895   |                       0.510691  |
|      23 | ac_row_alignment   |                  0.493643   |                       0.401176  |
|      23 | pc_greedy_all64    |                  0.157454   |                       0.0141328 |
|      23 | pc_greedy_router16 |                  0.153596   |                      -0.0250059 |
|      23 | pc_row_alignment   |                 -0.0551679  |                      -0.169214  |
|      23 | pf_greedy_all64    |                  0.338153   |                       0.270846  |
|      23 | pf_greedy_router16 |                  0.270274   |                       0.215673  |
|      23 | pf_row_alignment   |                  0.342327   |                       0.345933  |
|      23 | rv_greedy_all64    |                  0.72411    |                       0.0954836 |
|      23 | rv_greedy_router16 |                  0.679217   |                       0.282654  |
|      23 | rv_row_alignment   |                  0.555335   |                      -0.480408  |

## Set overlap vs loss

|   layer | selector           |   mean_overlap_router |   mean_jaccard_router |   spearman_overlap_router_loss |
|--------:|:-------------------|----------------------:|----------------------:|-------------------------------:|
|      19 | ac_greedy_all64    |             2.26911   |            0.241581   |                    -0.0344971  |
|      19 | ac_greedy_router16 |             2.97843   |            0.342381   |                    -0.047854   |
|      19 | ac_row_alignment   |             3.6448    |            0.460822   |                    -0.00302361 |
|      19 | pc_greedy_all64    |             0.686183  |            0.0636477  |                     0.0173227  |
|      19 | pc_greedy_router16 |             1.985     |            0.206939   |                     0.0398925  |
|      19 | pc_row_alignment   |             0.0215929 |            0.00197346 |                    -0.0204246  |
|      19 | pf_greedy_all64    |             2.11163   |            0.222383   |                     0.0895437  |
|      19 | pf_greedy_router16 |             3.11124   |            0.364519   |                     0.0955393  |
|      19 | pf_row_alignment   |             1.76954   |            0.185067   |                     0.0781242  |
|      19 | rv_greedy_all64    |             1.2566    |            0.119607   |                     0.104314   |
|      19 | rv_greedy_router16 |             1.62389   |            0.16062    |                     0.069172   |
|      19 | rv_row_alignment   |             0.0688356 |            0.00696279 |                     0.0892239  |
|      23 | ac_greedy_all64    |             2.29981   |            0.245243   |                     0.00842248 |
|      23 | ac_greedy_router16 |             3.08551   |            0.358387   |                    -0.00951216 |
|      23 | ac_row_alignment   |             3.45256   |            0.424858   |                    -0.0216478  |
|      23 | pc_greedy_all64    |             1.30306   |            0.125366   |                     0.0171608  |
|      23 | pc_greedy_router16 |             2.17188   |            0.229048   |                     0.0410346  |
|      23 | pc_row_alignment   |             0.077813  |            0.00806428 |                     0.0204142  |
|      23 | pf_greedy_all64    |             1.96582   |            0.204681   |                     0.0717187  |
|      23 | pf_greedy_router16 |             2.94148   |            0.338468   |                     0.0927414  |
|      23 | pf_row_alignment   |             1.28599   |            0.129631   |                     0.0701158  |
|      23 | rv_greedy_all64    |             1.4986    |            0.14728    |                     0.146872   |
|      23 | rv_greedy_router16 |             1.73162   |            0.174311   |                     0.121106   |
|      23 | rv_row_alignment   |             0.13207   |            0.0172886  |                     0.041312   |

## 解读提示

- greedy 第一步 = alignment top-1（同字典同候选）→ `frac_top1_align_vs_recon` 在 row/greedy 上应接近 1（all64）。
- `frac_top1_router_vs_recon` 低 → router 与原型字典 gap。
- `|α|`–logit Spearman 低 → 重建重要性排序 ≠ 路由 logit 排序。
- `cond_G` 很大时 α 数值不稳定，解释相关时需谨慎。
