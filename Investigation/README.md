# Investigation: Causal Validation of Control Signal

This directory contains MoE routing/control experiments. The hand-off experiment
tests whether expert selection at MoE layer `l` causally produces high-quality
next-layer router control.

## Cross-Layer Hand-Off Experiment

The main entry point is:

```bash
python Investigation/run_handoff_intervention.py \
  --model_path /path/to/model \
  --output_dir Investigation/results/causal_validation_of_control_signal \
  --max_samples 10 \
  --max_length 128 \
  --max_tokens 64 \
  --layers auto \
  --top_k 6 \
  --seed 0 \
  --smoke
```

The experiment freezes all model parameters, runs baseline prefill forward
passes with `use_cache=False`, and applies token-local interventions at a target
MoE layer. Only the target token's routed expert aggregation is replaced at that
layer. All later layers run normally from the intervened residual stream, and
`L_i` is the target position's next-token cross-entropy loss.

Default output root:

```text
Investigation/results/causal_validation_of_control_signal/<run_id>/
```

Per-intervention shards are stored under:

```text
interventions/<intervention>/<weight_policy>/shard_*.parquet
```

If parquet writing is unavailable, the writer falls back to csv.

## Interventions

- `baseline_topk`
- `remove_top1`
- `remove_topk`
- `expand_top3k`
- `expand_top5k`
- `add_bottom1`
- `add_bottomk`
- `replace_top1_bottom1`
- `replace_topk_bottomk`
- `replace_random`
- `skip_current_moe` is always recorded as the zero-routed baseline `c_zero`.

## Weight Policies

`native_mass` is the default and main experiment. It does not rescale the
intervened expert aggregation to match the baseline top-k total mass. If the
baseline routed output is `sum_i alpha_i e_i`, removing an expert directly
removes that term, and adding an expert directly adds that expert's router
probability contribution.

`renormalized` is an optional contrast. It softmaxes the original router logits
over the intervened expert set.

## Control Metrics

The next-layer control vector is the component of the next-layer router input in
the router-visible row space:

```text
Q = orth(W.T)
c = Q @ (Q.T @ x_router)
```

The code constructs only the `D x rank` basis `Q`; it never constructs a
`D x D` projection matrix. If the model uses RMSNorm/LayerNorm before the
router, the experiment uses the actual normalized tensor sent to the router. It
does not add an extra L2 normalization step.

Important: control norm is a strength indicator. It is not equivalent to control
quality.

## Automatic Analysis

Unless `--skip_analysis` is set, the runner calls:

```bash
python Investigation/analyze_handoff.py --input_dir <run_dir>
```

Outputs:

```text
analysis/summary.md
analysis/tables/*.csv
analysis/figures/*.png
```

The analysis reports mean effects, standard errors, bootstrap confidence
intervals, Spearman correlations, paired comparisons, layer heatmaps,
intervention effect curves, and an OLS regression:

```text
delta_token_loss ~ control_relative_distance
                 + (1 - handoff_alignment)
                 + abs(control_norm_ratio - 1)
                 + router_logit_distance
                 + layer fixed effects
```

The runner also writes `runtime_summary.json` with elapsed time,
seconds-per-counterfactual-forward, baseline reproduction drift, and a rough
full-experiment runtime estimate.
