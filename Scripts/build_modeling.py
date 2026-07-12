#!/usr/bin/env python3
"""HF 官方 modeling + NPU/transformers4.57 补丁 -> Model/ds_v2_lite/modeling_deepseek.py"""
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
HF = ROOT / "Model/ds_v2_lite/official/hf_modeling_deepseek.py"
OUT = ROOT / "Model/ds_v2_lite/modeling_deepseek.py"

NPU_BLOCK = """
from transformers.utils import is_torch_npu_available

if is_flash_attn_2_available():
    from flash_attn import flash_attn_func, flash_attn_varlen_func
    from flash_attn.bert_padding import index_first_axis, pad_input, unpad_input  # noqa

elif is_torch_npu_available():
    from transformers.integrations.npu_flash_attention import (
        npu_flash_attn_varlen_func as flash_attn_varlen_func,
        npu_flash_attn_func as flash_attn_func,
    )
    from transformers.modeling_flash_attention_utils import _index_first_axis as index_first_axis
    from transformers.modeling_flash_attention_utils import _pad_input as pad_input
    from transformers.modeling_flash_attention_utils import _unpad_input as unpad_input
"""


def main():
    if not HF.is_file():
        raise SystemExit(f"missing {HF}; run restore_official_model_code.sh fetch first")

    src = HF.read_text(encoding="utf-8")

    # NPU flash-attn branch
    src = re.sub(
        r"if is_flash_attn_2_available\(\):.*?from flash_attn\.bert_padding import index_first_axis, pad_input, unpad_input  # noqa\n",
        NPU_BLOCK.strip() + "\n",
        src,
        count=1,
        flags=re.DOTALL,
    )

    # transformers 4.57: Cache API
    src = src.replace(
        "past_key_value.get_usable_length(kv_seq_len, self.layer_idx)",
        "past_key_value.get_seq_length(self.layer_idx)",
    )
    src = src.replace(
        "past_key_values.get_usable_length(seq_length)",
        "past_key_values.get_seq_length()",
    )
    src = src.replace("dtype=torch.torch.int32", "dtype=torch.int32")

    # per-layer gate index (AFBM patch uses layer_idx at runtime)
    src = src.replace("def __init__(self, config):", "def __init__(self, config, idx=0):", 1)
    src = src.replace(
        "super().__init__()\n        self.config = config\n        self.top_k = config.num_experts_per_tok",
        "super().__init__()\n        self.layer_idx = idx\n        self.config = config\n        self.top_k = config.num_experts_per_tok",
        1,
    )
    src = src.replace("def __init__(self, config):\n        super().__init__()\n        self.config = config\n        self.num_experts_per_tok",
                      "def __init__(self, config, idx=0):\n        super().__init__()\n        self.config = config\n        self.layer_idx = idx\n        self.num_experts_per_tok",
                      1)
    src = src.replace("self.gate = MoEGate(config)", "self.gate = MoEGate(config, idx)")
    src = src.replace("DeepseekV2MoE(config)", "DeepseekV2MoE(config, layer_idx)")

    OUT.write_text(src, encoding="utf-8")
    import py_compile

    py_compile.compile(str(OUT), doraise=True)
    print(f">>> [build_modeling] wrote {OUT}")


if __name__ == "__main__":
    main()
