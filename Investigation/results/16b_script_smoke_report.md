# 16B Investigation Script Smoke Report

Date: 2026-06-30

## Script difference

`Investigation/run_all.sh` is the broader one-click workflow:

1. Prefetch datasets.
2. Build/load calibration subspaces.
3. Run Exp1 token-level correlation capture.
4. Analyze Exp1 plots/tables.
5. Run Exp2 routing-variant sweep.

`Investigation/run_experiment.sh` is the sweep + geometry follow-up workflow:

1. Run/resume the routing-variant sweep.
2. Run geometry capture.
3. Run geometry analysis tasks and plots.

So `run_all.sh` produces `sweep/` and `exp1/`; `run_experiment.sh` produces or resumes `sweep/`, then produces `exp_geom/`.

## New multi-model usage

Both scripts now accept model presets through `MODEL_SPECS`.

Run both 16B models:

```bash
MODEL_SPECS=16b bash Investigation/run_all.sh
MODEL_SPECS=16b bash Investigation/run_experiment.sh
```

Equivalent explicit form:

```bash
MODEL_SPECS=DeepSeek-MoE-16B,Moonlight-16B-A3B bash Investigation/run_all.sh
MODEL_SPECS=DeepSeek-MoE-16B,Moonlight-16B-A3B bash Investigation/run_experiment.sh
```

Each model writes under its own root:

- `Investigation/results/DeepSeek-MoE-16B/`
- `Investigation/results/Moonlight-16B-A3B/`

This keeps the original DeepSeek-V2-Lite defaults untouched when `MODEL_SPECS` is not set.

## Smoke commands run

The smoke tests used one visible idle NPU and wikitext-only short runs:

```bash
EVAL_NPUS=1 MODEL_SPECS=16b MAX_SAMPLES=10 CALIB_SAMPLES=10 MAX_LENGTH=32 \
LIMIT=1 NUM_FEWSHOT=0 EVAL_TASKS=wikitext INTERVENE_LAYERS=1 \
SWEEP_ALPHAS=0.3 SWEEP_SIGNALS=subspace_align SWEEP_DEFS=router_visible \
SWEEP_SCORE_TYPES=subspace TOP_M=8 TOP_K=6 SAMPLE_RATE=1.0 \
bash Investigation/run_all.sh
```

```bash
EVAL_NPUS=1 MODEL_SPECS=16b MAX_SAMPLES=10 CALIB_SAMPLES=10 MAX_LENGTH=32 \
LIMIT=1 NUM_FEWSHOT=0 EVAL_TASKS=wikitext SWEEP_LAYERS=1 \
SWEEP_ALPHAS=0.3 SWEEP_SIGNALS=subspace_align SWEEP_DEFS=router_visible \
SWEEP_SCORE_TYPES=subspace TOP_M=8 TOP_K=6 N_BOOT=20 \
bash Investigation/run_experiment.sh
```

## Result summary

| Model | Exp1 rows | Sweep rows | Geometry rows | Main outputs |
| --- | ---: | ---: | ---: | --- |
| DeepSeek-MoE-16B | 96 | 5 | 96 | `results/DeepSeek-MoE-16B/{sweep,exp1,exp_geom}` |
| Moonlight-16B-A3B | 86 | 5 | 86 | `results/Moonlight-16B-A3B/{sweep,exp1,exp_geom}` |

Sweep smoke PPL:

| Model | baseline | top_m rerank | top_m base_plus_signal | all_experts rerank | all_experts base_plus_signal |
| --- | ---: | ---: | ---: | ---: | ---: |
| DeepSeek-MoE-16B | 32.65 | 34.26 | 31.91 | 36.51 | 37.15 |
| Moonlight-16B-A3B | 60.62 | 58.20 | 58.07 | 59.85 | 61.29 |

These are smoke-scale results only, not statistical conclusions.

## Issues encountered and fixes

1. NPU id confusion / OOM:
   - `EVAL_NPUS=0` mapped to a busy visible NPU and failed with OOM.
   - `EVAL_NPUS=4` was a physical `npu-smi` id, but torch-npu expects visible ids `0..3`, so it fell back to CPU.
   - Resolution: used `EVAL_NPUS=1`, which torch-npu recognized as an NPU and had enough free memory.

2. DeepSeek-MoE-16B `moe_infer` signature mismatch:
   - Its remote code expects flat expert indices, while existing intervention code passed matrix top-k ids.
   - Resolution: added model-independent `weighted_expert_sum()` for intervention routing aggregation.

3. DeepSeek-MoE-16B remote code cache API mismatch:
   - Its forward path expects old cache methods such as `get_usable_length`; current Transformers passed a newer `DynamicCache`.
   - Resolution: PPL evaluation now calls model forward with `use_cache=False`.

4. DeepSeek-MoE-16B attention is not MLA:
   - `NextLayerScorer` assumed DeepSeek-V2/Moonlight MLA attributes such as `softmax_scale` and `qk_nope_head_dim`.
   - Resolution: `NextLayerScorer` now supports both MLA attention and standard LLaMA-style attention, with scale fallback `head_dim ** -0.5`.

5. Earlier hand-off adapter compatibility:
   - Token-local hand-off aggregation no longer depends on model-specific `moe_infer` shape.
   - Gate parsing accepts both two-value and three-value gate outputs, covering Moonlight and DeepSeek variants.

## Files changed for compatibility

- `Investigation/model_presets.sh`
- `Investigation/run_all.sh`
- `Investigation/run_experiment.sh`
- `Investigation/intervention.py`
- `Investigation/nextlayer.py`
- `Investigation/eval/ppl_eval.py`
- `Investigation/handoff_adapters.py`
- `Investigation/tests/test_model_presets.py`
- `Investigation/tests/test_intervention_moe_compat.py`
- `Investigation/tests/test_ppl_eval.py`
- `Investigation/tests/test_nextlayer.py`
- `Investigation/tests/test_handoff_adapter.py`
