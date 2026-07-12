#!/bin/bash
# ModelArts: 准备 base model 评测目录 (拉 ckpt + chat 模板 + custom code)
set -e

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
PROJECT_DIR=${PROJECT_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}

ARCH=${ARCH:-ds_v2_lite}
MODEL_CKPT_DIR=${MODEL_CKPT_DIR:-/home/ma-user/work/cxw/model_ckpt}
EVAL_MODEL_DIR=${EVAL_MODEL_DIR:?EVAL_MODEL_DIR required}

case "$ARCH" in
  ds_v2_lite) CKPT_NAME=DeepSeek-V2-Lite ;;
  ds)         CKPT_NAME=DeepSeek-MoE-16B ;;
  kimi)       CKPT_NAME=Moonlight-16B-A3B ;;
  *) echo "!!! unknown ARCH=$ARCH"; exit 1 ;;
esac

bash "${SCRIPT_DIR}/ma_fetch_model_ckpt.sh"

SRC="${MODEL_CKPT_DIR%/}/${CKPT_NAME}"
[ -f "${SRC}/config.json" ] || { echo "!!! base model not found: ${SRC}"; exit 1; }

mkdir -p "$EVAL_MODEL_DIR"
echo ">>> [ma_prepare_base] copy ${SRC} -> ${EVAL_MODEL_DIR}"
rsync -a --delete "${SRC}/" "${EVAL_MODEL_DIR}/" 2>/dev/null || cp -a "${SRC}/." "${EVAL_MODEL_DIR}/"

# base 评测必须用 HF 官方 modeling (AFBM 版 MoE gate 无 fp32 routing, 会显著拉低 gsm8k/math)
bash "${SCRIPT_DIR}/restore_official_model_code.sh" "$EVAL_MODEL_DIR" "$ARCH"

# base 预训练模型未学过 SFT 的 Llama-3 模板 token (<|eot_id|> 等不在词表), 套用会导致 prompt 失配 + 无停止 -> 0 分。
# 默认保留模型自带 chat 模板 (DeepSeek-V2-Lite: User:/Assistant:, eos=<｜end▁of▁sentence｜>)。
BASE_CHAT_TEMPLATE=${BASE_CHAT_TEMPLATE:-native}
if [ "$BASE_CHAT_TEMPLATE" = "sft" ]; then
  python3 "${PROJECT_DIR}/Scripts/Inference/chat_template.py" "$EVAL_MODEL_DIR"
else
  echo ">>> [ma_prepare_base] keep native chat template (BASE_CHAT_TEMPLATE=${BASE_CHAT_TEMPLATE})"
  rm -f "${EVAL_MODEL_DIR}/chat_template.jinja"
fi
echo ">>> [ma_prepare_base] ready: ${EVAL_MODEL_DIR}"
