#!/bin/bash
# 将模型目录中的 modeling/configuration 恢复为 HuggingFace 官方版本 (base 评测用)。
# 训练/AFBM 算法评测仍走 ensure_custom_code() 覆盖项目 modeling (官方 MoEGate + NPU 补丁)。
set -euo pipefail

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJECT_DIR=${PROJECT_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}

DST="${1:?model dir required}"
ARCH="${2:-ds_v2_lite}"

case "$ARCH" in
  ds_v2_lite) HF_REPO=deepseek-ai/DeepSeek-V2-Lite ;;
  ds)         HF_REPO=deepseek-ai/DeepSeek-MoE-16B ;;
  *)          HF_REPO="" ;;
esac

OFFICIAL="${PROJECT_DIR}/Model/${ARCH}/official"
mkdir -p "$OFFICIAL"

_fetch() {
  local fn="$1" out="$2"
  local hf_name="$fn"
  [ "$fn" = "modeling_deepseek.py" ] && hf_name="modeling_deepseek.py"
  if [ -f "${OFFICIAL}/hf_${fn}" ] && python3 -m py_compile "${OFFICIAL}/hf_${fn}" 2>/dev/null; then
    :
  elif [ -n "$HF_REPO" ]; then
    echo ">>> [restore_official] fetch ${HF_REPO}/${fn}"
    curl -sfL --connect-timeout 30 --max-time 180 \
      "https://huggingface.co/${HF_REPO}/raw/main/${fn}" -o "${OFFICIAL}/hf_${fn}"
    python3 -m py_compile "${OFFICIAL}/hf_${fn}"
  fi
}

# 1) HF 官方 configuration
_fetch configuration_deepseek.py "${OFFICIAL}/hf_configuration_deepseek.py"
cp -f "${OFFICIAL}/hf_configuration_deepseek.py" "${OFFICIAL}/configuration_deepseek.py"
cp -f "${OFFICIAL}/configuration_deepseek.py" "${DST}/configuration_deepseek.py"

# 2) eval modeling = AFBM 兼容层 + 官方 MoEGate
_fetch modeling_deepseek.py "${OFFICIAL}/hf_modeling_deepseek.py"
python3 "${PROJECT_DIR}/Scripts/build_eval_modeling.py"
cp -f "${OFFICIAL}/modeling_deepseek.py" "${DST}/modeling_deepseek.py"

# transformers 会把 trust_remote_code 缓存到 modules; 同步以免仍加载 AFBM 旧版
_sync_modules_cache() {
  local fn="$1"
  local src="${OFFICIAL}/${fn}"
  [ -f "$src" ] || return 0
  for moddir in \
    "${HF_MODULES_CACHE:-}" \
    "${HF_HOME:-$HOME/.cache/huggingface}/modules" \
    "${PROJECT_DIR}/Dataset/hf_dataset/modules" \
    "${HOME}/.cache/huggingface/modules"; do
    [ -n "$moddir" ] || continue
    [ -d "$moddir/transformers_modules" ] || continue
    for d in "$moddir/transformers_modules"/DeepSeek_hyphen_V2_hyphen_Lite \
             "$moddir/transformers_modules"/DeepSeek-V2-Lite; do
      [ -d "$d" ] || continue
      cp -f "$src" "$d/$fn" 2>/dev/null || true
    done
  done
}
_sync_modules_cache modeling_deepseek.py
_sync_modules_cache configuration_deepseek.py

# 3) base chat: transformers>=4.43 优先读 chat_template.jinja; SFT jinja 会覆盖原生 User:/Assistant:
if [ -f "${DST}/chat_template.jinja" ]; then
  rm -f "${DST}/chat_template.jinja"
  echo ">>> [restore_official] removed chat_template.jinja (base eval uses tokenizer_config native template)"
fi

echo ">>> [restore_official] OK: ${DST} (arch=${ARCH})"
