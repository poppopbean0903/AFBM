#!/bin/bash
# ModelArts job name helpers + naming/eval-group sources.
# Train/Eval identity: see naming.sh (no timestamp in tags/OBS paths).
# MA platform uniqueness: optional MA_JOB_NAME_SUFFIX=-MMDD_HHMM only for API job_name.

_TAGS_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
# shellcheck source=naming.sh
source "${_TAGS_DIR}/naming.sh"
# shellcheck source=../Eval/eval_groups.sh
source "${_TAGS_DIR}/../Eval/eval_groups.sh"

MAX_JOB_BASE_LEN=${MAX_JOB_BASE_LEN:-90}

bench_name_one() {
  local b
  b=$(sanitize_tag "$1")
  case "$b" in
    math500|math_500|math-500)     echo "math500" ;;
    live_code_bench|livecodebench|lcb) echo "live_code_bench" ;;
    swe_bench_verified|swebench_verified|swe-bench-verified) echo "swe_bench" ;;
    mmlu_pro|mmlu-pro|mmlupro)  echo "mmlu_pro" ;;
    vllm_probe)                 echo "vllm_probe" ;;
    *)                          echo "$b" ;;
  esac
}

benches_for_aspect() {
  case "$1" in
    multi-domain|multidomain|multi_domain|general) echo "mmlu mmlu_pro bbh glue" ;;
    code)  echo "humaneval mbpp" ;;
    math)  echo "gsm8k math500" ;;
    all)   echo "mmlu mmlu_pro bbh glue humaneval mbpp gsm8k math500" ;;
    *)     echo "" ;;
  esac
}

build_bench_segment() {
  local benches="$1" aspect="${2:-}"
  local list b seg segs

  if [ -n "$benches" ]; then
    list="$benches"
  else
    list=$(benches_for_aspect "${aspect:-math}")
  fi
  [ -n "$list" ] || { echo "unknown"; return; }

  segs=""
  for b in $list; do
    seg=$(bench_name_one "$b")
    segs="${segs:+${segs}_}${seg}"
  done
  echo "$segs"
}

build_bench_tag() {
  build_bench_segment "$@"
}

ma_job_datetime_tag() {
  date +%m%d_%H%M
}

# Stable train identity (= train_tag). Optional MA_JOB_NAME_SUFFIX for platform uniqueness only.
build_ma_train_job_name() {
  local arch="$1" algo="$2" data="$3" lr="$4" bs="$5" ga="$6" epochs="$7" max_steps="$8" max_len="$9" lora_r="${10}" lora_alpha="${11}"
  local tag
  tag=$(build_train_tag_from_parts "$arch" "$algo" "$data" "$lr" "$bs" "$ga" "$epochs" "$max_steps" "$max_len" "$lora_r" "$lora_alpha")
  if [ -n "${MA_JOB_NAME_SUFFIX:-}" ]; then
    echo "${tag}${MA_JOB_NAME_SUFFIX}"
  else
    echo "$tag"
  fi
}

# Eval job name = eval_tag (no timestamp). Optional MA_JOB_NAME_SUFFIX for API only.
build_ma_eval_job_name_from_train() {
  local train_tag="$1" bench_or_group="$2"
  local tag
  tag=$(build_eval_tag_trained "$train_tag" "$bench_or_group")
  if [ -n "${MA_JOB_NAME_SUFFIX:-}" ]; then
    echo "${tag}${MA_JOB_NAME_SUFFIX}"
  else
    echo "$tag"
  fi
}

build_ma_base_eval_job_name() {
  local _run_tag="$1" model_name="$2" benches="$3" _aspect="${4:-}"
  local model_tag bench_seg tag
  model_tag=$(short_model_tag "$model_name")
  bench_seg=$(build_bench_segment "$benches" "")
  tag=$(build_eval_tag_pretrained "$model_tag" "$bench_seg")
  if [ -n "${MA_JOB_NAME_SUFFIX:-}" ]; then
    echo "${tag}${MA_JOB_NAME_SUFFIX}"
  else
    echo "$tag"
  fi
}

# Back-compat wrappers used by older submit scripts
build_ma_eval_job_name() {
  local run_tag="$1" benches="$2" aspect="$3"
  local bench_seg
  bench_seg=$(build_bench_segment "$benches" "$aspect")
  if [[ "$run_tag" == Train_Model-* ]]; then
    build_ma_eval_job_name_from_train "$run_tag" "$bench_seg"
  else
    build_ma_base_eval_job_name "$run_tag" "$run_tag" "$benches" "$aspect"
  fi
}

build_ma_eval_description() {
  local kind="$1" run_tag="$2" model_name="$3" benches="$4" aspect="${5:-}"
  local bench_seg
  bench_seg=$(build_bench_segment "$benches" "$aspect")
  case "$kind" in
    base) echo "AFBM eval ${model_name} ${bench_seg}" ;;
    *)    echo "AFBM re-eval ${run_tag} ${bench_seg}" ;;
  esac
}
