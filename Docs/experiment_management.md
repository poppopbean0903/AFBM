# AFBM experiment management

## Naming

- `train_tag` = `Train_Model-{model}_Alg-{algo}-Data_{data}_{hparams}`
- OBS SavedModels = `{OBS}/SavedModels/Train_Model-...-Data_{data}/{hparams}/model/`
- eval results = `{OBS}/eval_results/{train_tag|Pretrained_Model-{model}}/{bench}/`
- leaderboard = `{OBS}/eval_results/eval_results.csv`
- **MoE metrics** = `{OBS}/eval_results/moe_metrics.csv` (+ detail `{OBS}/eval_results/moe_metrics/{train_tag}.json`)
- **TensorBoard** = `{OBS}/tensorboard/{model}/{data}/{algo}/{hparams}/`
- job_logs = `{OBS}/job_logs/{success|fail}/{train|eval}/{train_tag|eval_tag}/`
- No timestamps in tags/OBS paths.

## TensorBoard / MoE metrics

> ModelArts 网页 TB、workspace 归属、冒烟测试与查看流程见 [tensorboard_and_modelarts_monitoring.md](./tensorboard_and_modelarts_monitoring.md)。

- **project** = `{model}/{data}`；**run** = `{algo}/{hparams}`
- Local: `Output/Tensorboard/{model}/{data}/{algo}/{hparams}/`
- Training: `logging_steps=1` (loss)；`moe_metrics_steps` (default 50) for light MoE metrics (MaxVio, Gini, CV, util, RoutingVariance, …)
- End of train: full metrics once (incl. Silhouette, Expert Overlap) → `moe_metrics_final.json` → upsert `moe_metrics.csv`
- MaxVio formula: `(max Load_i - mean) / mean` (not abs-dev from ideal)
- View: `bash Scripts/tb_from_obs.sh --model dsv2lite --data balanced_20k` then `tensorboard --logdir Output/Tensorboard/dsv2lite/balanced_20k`
- Offline: `python Scripts/Train/compute_moe_metrics.py --config config/DeepSeekV2Lite_SFT.yaml --model-path $CKPT --datasets flan --max-samples 256 --upsert-obs`

## Train data

| name | source | domain |
|---|---|---|
| numina / glue / flan | json_dataset | math / NLU / general |
| balanced_20k / 50k / 150k / 300k | mixed_dataset | mixed |
| math_heavy_150k / code_heavy_150k / general_heavy_150k | mixed_dataset | skewed |

`DATASETS=balanced_20k` auto-selects `data_source=mixed`.

## Eval groups (default all)

| ID | benches |
|---|---|
| G1 | mmlu_pro gsm8k |
| G2 | humaneval mbpp |
| G3 | bbh glue mmlu |
| G4 | gpqa math500 |
| G5 | livebench |
| G6 | live_code_bench |

```bash
# train only
bash submit_training/run_training_train_dist.sh --datasets balanced_20k

# after model on OBS
bash submit_training/submit_eval_groups.sh --train-tag 'Train_Model-...'
FORCE_REEVAL=1 bash submit_training/submit_eval_groups.sh --train-tag '...'
EVAL_GROUPS="G1 G3" bash submit_training/submit_eval_groups.sh --train-tag '...'
```

Submit checks OBS `{bench}/.eval_done`: done → print & skip; partial → resume; `FORCE_REEVAL=1` → delete & rerun.

## OBS roots (single source: `submit_training/obs_paths.sh` / `obs_paths.py`)

| var | path | use |
|---|---|---|
| `OBS_OUTPUT_BASE` | `obs://.../outputs/cxw/AFBM` | SavedModels / eval_results / job_logs / tensorboard / investigation |
| `OBS_CODE_DIR` | `obs://.../CXW_WORK/AFBM` | ModelArts code tree |
| `OBS_MODEL_BASE` | `obs://.../CXW_WORK/model_ckpt` | pretrained base ckpts |
| `OBS_EVAL_DATA_BASE` | `obs://.../CXW_WORK/eval_datasets` | offline eval datasets |
| `OBS_MOE_METRICS_CSV` | `.../eval_results/moe_metrics.csv` | MoE metrics leaderboard |

All submit/upload scripts must `source submit_training/obs_paths.sh` (or import `obs_paths.py`). Do **not** use `CXW_WORK/AFBM/outputs`.
