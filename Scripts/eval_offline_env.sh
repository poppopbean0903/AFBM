#!/bin/bash
# 评测 HF 缓存 + ModelArts 离线模式 (无外网时禁止 datasets/hub 联网)
# 用法: source Scripts/eval_offline_env.sh && setup_eval_env

setup_eval_env() {
  local root="${1:-${PROJECT_DIR:-}}"
  [ -n "$root" ] || root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
  HF_CACHE_ROOT="${root}/Dataset/hf_dataset"
  export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
  export HF_HOME="${HF_CACHE_ROOT}"
  export HF_HUB_CACHE="${HF_CACHE_ROOT}/hub"
  export HF_DATASETS_CACHE="${HF_CACHE_ROOT}/datasets"
  export TRANSFORMERS_CACHE="${HF_CACHE_ROOT}/transformers"
  export HF_ALLOW_CODE_EVAL=1
  export FLASH_ATTENTION_FORCE_DISABLE=1 DISABLE_FLASH_ATTN=1
  export PYTORCH_NPU_ALLOC_CONF="${PYTORCH_NPU_ALLOC_CONF:-expandable_segments:True}"

  # decord 修复: 训练作业 PYTHONPATH 不含本地源码构建的 decord (~/decord/python),
  # 会退回到 ~/.local 里缺失 libdecord.so 的残缺安装, 导致 `import vllm` 失败
  # (vLLM 无法启动)。本地 shell 因 .bashrc 已含该路径故正常。此处补齐, 与本地对齐。
  if ! python3 -c "import decord" >/dev/null 2>&1; then
    local _d
    for _d in "${HOME}/decord/python" "${root}/decord/python"; do
      if [ -f "${_d}/decord/__init__.py" ] && PYTHONPATH="${_d}" python3 -c "import decord" >/dev/null 2>&1; then
        export PYTHONPATH="${_d}${PYTHONPATH:+:${PYTHONPATH}}"
        break
      fi
    done
  fi

  # ModelArts 作业或显式 EVAL_OFFLINE=1 -> 强制离线
  export MODELSCOPE_CACHE="${MODELSCOPE_CACHE:-${HOME}/.cache/modelscope}"
  if [ -n "${MA_JOB_NAME:-}" ] || [ "${EVAL_OFFLINE:-}" = "1" ]; then
    export HF_DATASETS_OFFLINE=1
    export HF_HUB_OFFLINE=1
    export TRANSFORMERS_OFFLINE=1
    unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
    echo ">>> [eval_env] offline mode (HF cache=${HF_CACHE_ROOT}, modelscope=${MODELSCOPE_CACHE})"
  fi
}

setup_vllm_npu_env() {
  # ModelArts 默认 LD_LIBRARY_PATH 不含 NNAL/ATB; vLLM Ascend KV-cache profile_run 需要 libatb.so
  local nnal_set_env="/usr/local/Ascend/nnal/atb/set_env.sh"
  if [ -f "$nnal_set_env" ]; then
    # Ascend set_env.sh 用 `[[ -n "$ZSH_VERSION" ]]`; 在 `set -u` 下未定义会直接 abort
    # (numina/vLLM 路径: eval_parallel.sh set -euo -> setup_vllm_npu_env -> source set_env)
    : "${ZSH_VERSION:=}"
    # shellcheck disable=SC1090
    set +u
    source "$nnal_set_env"
    set -u
    echo ">>> [eval_env] sourced NNAL ATB set_env (${ATB_HOME_PATH:-unknown})"
  fi
}

filter_out_local_only_benches() {
  # 去掉只能本地跑的 bench (numina/gpqa/livebench)
  local benches="$1" local_only="${BENCH_LOCAL_ONLY:-numina gpqa livebench}" out="" b
  for b in $benches; do
    echo " $local_only " | grep -q " ${b} " && continue
    out="${out} ${b}"
  done
  echo "${out# }"
}
