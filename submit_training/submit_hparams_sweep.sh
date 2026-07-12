#!/bin/bash
# Submit GLOBAL_BATCH x LR sweep for DeepSeek-V2-Lite + balanced_20k.
# GRAD_ACC=1, PER_DEVICE = GLOBAL_BATCH / NPROC (8 cards).
#
# Usage:
#   bash submit_hparams_sweep.sh
#   GBS_LIST="64 128" LR_LIST="1e-4" bash submit_hparams_sweep.sh
set -euo pipefail

cd "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

DATASETS="${DATASETS:-balanced_20k}"
ARCH="${ARCH:-ds_v2_lite}"
EPOCHS="${EPOCHS:-1}"
GRAD_ACC="${GRAD_ACC:-1}"
TRAIN_NPUS="${TRAIN_NPUS:-0,1,2,3,4,5,6,7}"
INLINE_EVAL="${INLINE_EVAL:-0}"
UPLOAD_MODEL="${UPLOAD_MODEL:-false}"
UPLOAD_RESULTS="${UPLOAD_RESULTS:-true}"
TRAIN_ROUTER_LORA="${TRAIN_ROUTER_LORA:-1}"

GBS_LIST="${GBS_LIST:-64 128 256 512}"
LR_LIST="${LR_LIST:-5e-5 1e-4 2e-4}"

NPROC=$(echo "$TRAIN_NPUS" | awk -F, '{print NF}')
SUMMARY=/tmp/afbm_hparams_sweep_$$.tsv
echo -e "gbs\tlr\tpdb\tga\tjob_id\ttrain_tag\tma_job" > "$SUMMARY"

FIRST=1
for GBS in $GBS_LIST; do
  PDB=$(( GBS / (NPROC * GRAD_ACC) ))
  if [ "$PDB" -lt 1 ]; then
    echo "!!! skip gbs=$GBS: per-device < 1"
    continue
  fi
  for LR in $LR_LIST; do
    if [ "$FIRST" = "1" ]; then
      UPLOAD_CODE=true
      FIRST=0
    else
      UPLOAD_CODE=false
    fi
    echo "======== submit gbs=${GBS} lr=${LR} pdb=${PDB} ga=${GRAD_ACC} upload_code=${UPLOAD_CODE} ========"
    LOG=$(mktemp /tmp/afbm_sweep_XXXXXX.log)
    set +e
    GLOBAL_BATCH=$GBS PER_DEVICE_BATCH=$PDB GRAD_ACC=$GRAD_ACC LR=$LR EPOCHS=$EPOCHS \
      DATASETS=$DATASETS ARCH=$ARCH TRAIN_NPUS=$TRAIN_NPUS INLINE_EVAL=$INLINE_EVAL \
      TRAIN_ROUTER_LORA=$TRAIN_ROUTER_LORA \
      UPLOAD_CODE=$UPLOAD_CODE UPLOAD_MODEL=$UPLOAD_MODEL UPLOAD_RESULTS=$UPLOAD_RESULTS \
      bash run_training_train_dist.sh 2>&1 | tee "$LOG"
    RC=${PIPESTATUS[0]}
    set -e
    JOB_ID=$(grep -oE 'ID: [0-9a-f-]{36}' "$LOG" | tail -1 | awk '{print $2}' || true)
    TRAIN_TAG=$(grep -E '^TRAIN_TAG:' "$LOG" | tail -1 | sed 's/^TRAIN_TAG: //' || true)
    MA_JOB=$(grep -E '^作业名称:' "$LOG" | tail -1 | sed 's/^作业名称: //' || true)
    [ -z "$MA_JOB" ] && MA_JOB=$(grep -E '^Job      :' "$LOG" | tail -1 | sed 's/^Job      : //' || true)
    echo -e "${GBS}\t${LR}\t${PDB}\t${GRAD_ACC}\t${JOB_ID:-FAIL_rc${RC}}\t${TRAIN_TAG}\t${MA_JOB}" >> "$SUMMARY"
    rm -f "$LOG"
    sleep 2
  done
done

echo
echo "======== sweep summary ========"
column -t -s $'\t' "$SUMMARY" 2>/dev/null || cat "$SUMMARY"
echo "saved: $SUMMARY"
