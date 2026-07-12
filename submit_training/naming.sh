#!/bin/bash
# AFBM train/eval identity helpers (source from submit + train scripts).
# train_tag = Train_Model-{model}_Alg-{algo}-Data_{data}_{hparams}
# OBS SavedModels = .../SavedModels/Train_Model-...-Data_{data}/{hparams}/model/

sanitize_tag() {
  echo "$1" | tr ' ,' '_+' | tr '[:upper:]' '[:lower:]' | sed -E 's/_+/_/g; s/^_//; s/_$//'
}

short_model_tag() {
  case "$1" in
    DeepSeek-MoE-16B|ds|ds16b) echo "ds16b" ;;
    DeepSeek-V2-Lite|ds_v2_lite|dsv2lite) echo "dsv2lite" ;;
    Moonlight-16B-A3B|kimi|moon16b) echo "moon16b" ;;
    *) sanitize_tag "$1" | cut -c1-12 ;;
  esac
}

short_arch_tag() {
  short_model_tag "$1"
}

short_algo_tag() {
  case "$(echo "${1:-}" | tr '[:upper:]' '[:lower:]')" in
    ""|sft|none|base) echo "sft" ;;
    deepseekv2_asamwr|asamwr) echo "asamwr" ;;
    deepseekv2_asamr|asamr) echo "asamr" ;;
    deepseekv2_awr|awr) echo "awr" ;;
    deepseekv2_afbm|afbm) echo "afbm" ;;
    deepseekv2_auxloss|auxloss) echo "auxloss" ;;
    deepseekv2_gshard|gshard) echo "gshard" ;;
    deepseekv2_stmoe|stmoe) echo "stmoe" ;;
    deepseekv2_lossfree|lossfree) echo "lossfree" ;;
    deepseekv2_auxloss_recon|auxloss_recon) echo "auxloss_recon" ;;
    deepseekv2_lossfree_recon|lossfree_recon) echo "lossfree_recon" ;;
    *) sanitize_tag "$1" ;;
  esac
}

# hparams: gbs = GLOBAL_BATCH (effective batch). Arg2 historically named bs.
build_hparams_tag() {
  local lr="$1" gbs="$2" ga="$3" epochs="$4" max_steps="$5" max_len="$6" lora_r="$7" lora_alpha="$8"
  if [ "${max_steps}" = "-1" ] || [ -z "${max_steps}" ]; then
    echo "lr${lr}_gbs${gbs}_ga${ga}_ep${epochs}_len${max_len}_r${lora_r}_a${lora_alpha}"
  else
    echo "lr${lr}_gbs${gbs}_ga${ga}_ms${max_steps}_len${max_len}_r${lora_r}_a${lora_alpha}"
  fi
}

# Short MA job name (<=~40 chars) so lr+gbs survive 64-char + timestamp fit.
# data: balanced_20k -> b20k
short_data_tag() {
  case "$1" in
    balanced_20k) echo "b20k" ;;
    balanced_50k) echo "b50k" ;;
    balanced_150k) echo "b150k" ;;
    balanced_300k) echo "b300k" ;;
    *) echo "$(sanitize_tag "$1" | cut -c1-8)" ;;
  esac
}

build_ma_short_train_job_name() {
  local model_tag="$1" algo_tag="$2" data_tag="$3" lr="$4" gbs="$5" epochs="$6"
  local dshort
  dshort=$(short_data_tag "$data_tag")
  echo "T_${model_tag}_${algo_tag}_${dshort}_lr${lr}_gbs${gbs}_ep${epochs}"
}

# legacy run_name still used by local SavedModels layout under arch/algo/ref/
build_run_name() {
  local datasets="$1" lr="$2" gbs="$3" ga="$4" epochs="$5" max_steps="$6" max_len="$7" lora_r="$8" lora_alpha="$9"
  local ds_tag hparams
  ds_tag=$(sanitize_tag "${datasets//,/_}")
  hparams=$(build_hparams_tag "$lr" "$gbs" "$ga" "$epochs" "$max_steps" "$max_len" "$lora_r" "$lora_alpha")
  echo "d-${ds_tag}_${hparams}"
}

build_train_tag() {
  local model_tag="$1" algo_tag="$2" data_tag="$3" hparams="$4"
  echo "Train_Model-${model_tag}_Alg-${algo_tag}-Data_${data_tag}_${hparams}"
}

build_train_tag_from_parts() {
  local arch="$1" algo="$2" data="$3" lr="$4" gbs="$5" ga="$6" epochs="$7" max_steps="$8" max_len="$9" lora_r="${10}" lora_alpha="${11}"
  local model_tag algo_tag data_tag hparams
  model_tag=$(short_arch_tag "$arch")
  algo_tag=$(short_algo_tag "$algo")
  data_tag=$(sanitize_tag "${data//,/_}")
  hparams=$(build_hparams_tag "$lr" "$gbs" "$ga" "$epochs" "$max_steps" "$max_len" "$lora_r" "$lora_alpha")
  build_train_tag "$model_tag" "$algo_tag" "$data_tag" "$hparams"
}

# OBS: SavedModels/Train_Model-...-Data_{data}/{hparams}/
obs_saved_models_family() {
  local model_tag="$1" algo_tag="$2" data_tag="$3"
  echo "Train_Model-${model_tag}_Alg-${algo_tag}-Data_${data_tag}"
}

obs_saved_models_relpath() {
  local model_tag="$1" algo_tag="$2" data_tag="$3" hparams="$4"
  echo "SavedModels/$(obs_saved_models_family "$model_tag" "$algo_tag" "$data_tag")/${hparams}"
}

# eval identity (no timestamp)
build_eval_tag_trained() {
  local train_tag="$1" bench_or_group="$2"
  echo "Eval_${train_tag#Train_}-Bench_$(sanitize_tag "$bench_or_group")"
}

build_eval_tag_pretrained() {
  local model_tag="$1" bench_or_group="$2"
  echo "Eval_Model-${model_tag}_Alg-base-Bench_$(sanitize_tag "$bench_or_group")"
}

build_pretrained_eval_root_name() {
  local model_tag="$1"
  echo "Pretrained_Model-${model_tag}"
}

# Parse Train_Model-... or Pretrained_Model-... into fields (stdout: key=value lines)
parse_source_tag() {
  local tag="$1"
  if [[ "$tag" =~ ^Pretrained_Model-(.+)$ ]]; then
    echo "kind=pretrained"
    echo "model=${BASH_REMATCH[1]}"
    echo "method=pretrained"
    echo "data="
    echo "hparams="
    return
  fi
  if [[ "$tag" =~ ^Train_Model-(.+)_Alg-(.+)-Data_([^_]+)_(.+)$ ]]; then
    echo "kind=train"
    echo "model=${BASH_REMATCH[1]}"
    echo "method=${BASH_REMATCH[2]}"
    echo "data=${BASH_REMATCH[3]}"
    echo "hparams=${BASH_REMATCH[4]}"
    return
  fi
  echo "kind=unknown"
  echo "model="
  echo "method="
  echo "data="
  echo "hparams="
}
