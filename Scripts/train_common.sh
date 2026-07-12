# Shared helpers for debug.sh / train_dist.sh
SAVED_MODELS_ROOT=${SAVED_MODELS_ROOT:-/cache/SavedModels}

_TRAIN_COMMON_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=../submit_training/naming.sh
source "${_TRAIN_COMMON_DIR}/../submit_training/naming.sh"

algo_config_suffix() {
  case "$(echo "${1:-}" | tr '[:upper:]' '[:lower:]')" in
    ""|sft)              echo "SFT" ;;
    deepseekv2_asamwr)   echo "ASAMWR" ;;
    deepseekv2_asamr)    echo "ASAMR" ;;
    deepseekv2_awr)      echo "AWR" ;;
    deepseekv2_afbm)     echo "AFBM" ;;
    deepseekv2_auxloss)  echo "AuxLoss" ;;
    deepseekv2_gshard)   echo "GShard" ;;
    deepseekv2_stmoe)   echo "STMoE" ;;
    deepseekv2_lossfree) echo "LossFree" ;;
    deepseekv2_auxloss_recon)  echo "AuxLoss_Recon" ;;
    deepseekv2_lossfree_recon) echo "LossFree_Recon" ;;
    *) echo "!!! unknown ALGO=$1"; return 1 ;;
  esac
}

arch_config_prefix() {
  case "$1" in
    ds_v2_lite) echo "DeepSeekV2Lite" ;;
    ds)         echo "DeepSeek" ;;
    kimi)       echo "Moonlight" ;;
    *) echo "!!! unknown ARCH=$1"; return 1 ;;
  esac
}

resolve_train_config() {
  local arch="${1:-ds_v2_lite}" algo="${2:-}" prefix suffix
  prefix=$(arch_config_prefix "$arch") || return 1
  suffix=$(algo_config_suffix "$algo") || return 1
  echo "config/${prefix}_${suffix}.yaml"
}

# Infer data_source: mixture names -> mixed; else json
infer_data_source() {
  local ds="$1"
  case "$ds" in
    balanced_*|math_heavy_*|code_heavy_*|general_heavy_*) echo "mixed" ;;
    *) echo "json" ;;
  esac
}

latest_saved_under_ref() {
  local arch="$1" algo="$2" ref="$3"
  local algo_tag
  algo_tag=$(short_algo_tag "$algo")
  ls -td "${SAVED_MODELS_ROOT}/${arch}/${algo_tag}/${ref}"/*/ 2>/dev/null | grep -v '_merged' | head -n 1
}

# 与 SavedModels 目录层级对齐: Eval/results/{arch}/{algo_tag}/{ref}/{run_name}
build_result_root() {
  local project_dir="$1" arch="$2" algo="$3" ref="$4" run_name="$5"
  local algo_tag
  algo_tag=$(short_algo_tag "$algo")
  echo "${project_dir}/Eval/results/${arch}/${algo_tag}/${ref}/${run_name}"
}

# 从评测模型路径反推结果目录 (支持 *_merged 与 SavedModels 下相对路径)
result_root_from_model_dir() {
  local project_dir="$1" model_dir="$2"
  local base saved_root rel
  base="${model_dir%/}"
  base="${base%_merged}"
  saved_root="${SAVED_MODELS_ROOT%/}"
  case "$base" in
    "${saved_root}"/*)
      rel="${base#${saved_root}/}"
      echo "${project_dir}/Eval/results/${rel}"
      ;;
    *)
      echo "${project_dir}/Eval/results/$(basename "$base")"
      ;;
  esac
}
