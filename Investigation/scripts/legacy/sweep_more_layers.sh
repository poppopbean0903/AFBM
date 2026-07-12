#!/usr/bin/env bash
set -euo pipefail

cd /home/ma-user/work/cxw/AFBM

MODEL=/home/ma-user/work/cxw/model_ckpt/DeepSeek-V2-Lite
BASE=Investigation/results/DeepSeek-v2-Lite/sweep

SKIP_CAPTURE=true SKIP_ANALYSIS=true SWEEP_LAYERS=4,19,24 bash Investigation/run_experiment.sh "$MODEL" "$BASE"

for L in 4 19 24; do
  OUT="${BASE}_layer${L}"
  python3 Investigation/analyze_sweep.py \
    --input_csv "${OUT}/results.csv" \
    --out_dir "$OUT"
done
