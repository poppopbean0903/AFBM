# Model/ — architectures and algorithm adapters

Base architectures and routing-algorithm implementations are kept separate.

## Layout

```
Model/
  _algorithms/              # architecture-agnostic algorithm cores
    awr.py                  # AdaptiveWeightRouter (weight-derived routing)
    asamr.py                # ASAMRPerturbationMixin + compute_weighted_expert_params
  ds_v2_lite/               # DeepSeek-V2-Lite (fully implemented: reference)
    base.py                 # arch-only shared MoE helpers (BaseDeepseekMoE, gate base)
    configuration_deepseek.py   # base config + per-algorithm configs
    modeling_deepseek.py    # base architecture + AFBM
    AWR.py / ASAMR.py / ASAMWR.py   # algorithm adapters
    __init__.py             # MODEL_REGISTRY + get_model_class(model_type)
  ds/                       # DeepSeek-V1 (base-only; algorithm adapters = TODO)
    modeling_deepseek.py / config.json
  kimi/                     # Moonlight-16B-A3B (base-only; algorithm adapters = TODO)
    modeling_deepseek.py / config.json
```

## Algorithms (`model_type`)

- `DeepSeekV2_AFBM`  — variance + ortho auxiliary loss (paper method); base modeling.
- `DeepSeekV2_ASAMR` — SAM-style expert perturbation toward a "weak center".
- `DeepSeekV2_AWR`   — routing derived from expert `gate_proj` weights (no trained gate).
- `DeepSeekV2_ASAMWR`— AWR routing + ASAMR perturbation.

## Adding an algorithm to a new architecture

1. Create `Model/<arch>/base.py` + `configuration_deepseek.py` (base config + per-algo
   config subclasses) if not present; keep `modeling_deepseek.py` algorithm-free.
2. Add `Model/<arch>/<ALGO>.py` that subclasses the arch's MoE and reuses the shared core:
   - AWR routing: `self.gate = AdaptiveWeightRouter(config, layer_idx)`
   - ASAMR perturbation: mix in `ASAMRPerturbationMixin` and set the `asamr_*` attrs.
   Only the arch-specific wiring (MoE/MLP structure, forward) lives here.
3. Register in `Model/<arch>/__init__.py`:
   `MODEL_REGISTRY["<Arch>_<ALGO>"] = (ConfigClass, ForCausalLMClass)` and expose
   `get_model_class(model_type)`.

`Scripts/Train/batch_train.py` selects the package via the config field
`architecture` (default `ds_v2_lite`), so switching architecture = editing config.

`ds_v2_lite/` is the reference; its `AWR.py`/`ASAMR.py` mirror `_algorithms/` exactly.
