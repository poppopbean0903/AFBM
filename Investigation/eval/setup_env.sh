#!/usr/bin/env bash
# Shared env for Investigation scripts: HF mirror cache + auto-detect visible NPUs/GPUs.
# Usage: source Investigation/eval/setup_env.sh

_investigation_root() {
  local d
  d="$(cd "$(dirname "${BASH_SOURCE[1]:-${BASH_SOURCE[0]}}")/../.." && pwd)"
  echo "$d"
}

setup_investigation_env() {
  local root
  root="$(_investigation_root)"
  cd "$root" || return 1
  export PYTHONPATH="${root}:${PYTHONPATH:-}"

  # HF mirror (required in CN / ModelArts; direct huggingface.co often fails via proxy)
  export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
  local hf_root="${HF_CACHE_ROOT:-${root}/Dataset/hf_dataset}"
  export HF_HOME="${HF_HOME:-${hf_root}}"
  export HF_HUB_CACHE="${HF_HUB_CACHE:-${hf_root}/hub}"
  export HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-${hf_root}/datasets}"
  export TRANSFORMERS_CACHE="${TRANSFORMERS_CACHE:-${hf_root}/transformers}"

  export FLASH_ATTENTION_FORCE_DISABLE="${FLASH_ATTENTION_FORCE_DISABLE:-1}"
  export DISABLE_FLASH_ATTN="${DISABLE_FLASH_ATTN:-1}"

  # Optional explicit override: EVAL_NPUS=0,1,2
  if [ -n "${EVAL_NPUS:-}" ]; then
    export ASCEND_RT_VISIBLE_DEVICES="${EVAL_NPUS}"
    export CUDA_VISIBLE_DEVICES="${EVAL_NPUS}"
  elif [ -z "${ASCEND_RT_VISIBLE_DEVICES:-}" ] && [ -z "${CUDA_VISIBLE_DEVICES:-}" ]; then
    local n
    n="$(python3 - <<'PY'
from Investigation.eval.dist_utils import detect_num_devices
print(detect_num_devices())
PY
)"
    if [ "${n}" -gt 0 ]; then
      export ASCEND_RT_VISIBLE_DEVICES="$(seq -s, 0 $((n - 1)))"
    else
      export ASCEND_RT_VISIBLE_DEVICES="0"
    fi
  fi
  export NPU_VISIBLE_DEVICES="${ASCEND_RT_VISIBLE_DEVICES:-${CUDA_VISIBLE_DEVICES:-0}}"

  INVESTIGATION_NUM_DEVICES="$(python3 - <<'PY'
from Investigation.eval.dist_utils import detect_num_devices
print(detect_num_devices())
PY
)"
  export INVESTIGATION_NUM_DEVICES
}
