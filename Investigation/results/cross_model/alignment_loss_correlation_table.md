# Cross-model: alignment / missing_energy vs token loss

Aggregated from `task1_correlation_summary.csv` (subspace score_type).

## Deep layers — missing_energy Spearman(loss)

| model_canon       | layer_band   | definition          | metric         |   mean_spearman_loss |   median_spearman_loss |   n_layers |
|:------------------|:-------------|:--------------------|:---------------|---------------------:|-----------------------:|-----------:|
| DeepSeek-V2-Lite  | deep         | parameter_flow      | missing_energy |           0.264512   |              0.258263  |          8 |
| DeepSeek-V2-Lite  | deep         | activation_centroid | missing_energy |           0.00309215 |              0.0150353 |          8 |
| Moonlight-16B-A3B | deep         | parameter_flow      | missing_energy |          -0.0816769  |             -0.0833872 |          8 |
| DeepSeek-V2-Lite  | deep         | router_visible      | missing_energy |          -0.127655   |             -0.13414   |          8 |
| Moonlight-16B-A3B | deep         | router_visible      | missing_energy |          -0.19618    |             -0.224391  |          8 |

## Full table

See `alignment_loss_correlation_table.csv`.
