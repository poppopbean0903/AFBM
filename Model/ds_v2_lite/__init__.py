# coding=utf-8
"""DeepSeek V2 Lite Model Zoo with Multiple Routing Algorithms"""

from .configuration_deepseek import (
    DeepseekV2Config,
    DeepseekV2Config_AFBM,
    DeepseekV2Config_ASAMR,
    DeepseekV2Config_AWR,
    DeepseekV2Config_ASAMWR,
    DeepseekV2Config_AuxLoss,
    DeepseekV2Config_GShard,
    DeepseekV2Config_STMoE,
    DeepseekV2Config_LossFree,
)

# AFBM (训练时 runtime patch)
from .AFBM import MoEGate_AFBM, apply_afbm_to_model

# 基础模型 (官方 MoEGate fp32 + NPU 补丁)
from .modeling_deepseek import (
    DeepseekV2ForCausalLM,
    DeepseekV2Model,
    DeepseekV2MoE,
    MoEGate,
)

# ASAMR
from .ASAMR import (
    DeepseekV2ForCausalLM_ASAMR,
    DeepseekV2Model_ASAMR,
    DeepseekV2MoE_ASAMR,
)

# AWR
from .AWR import (
    DeepseekV2ForCausalLM_AWR,
    DeepseekV2Model_AWR,
    DeepseekV2MoE_AWR,
)

# ASAMWR
from .ASAMWR import (
    DeepseekV2ForCausalLM_ASAMWR,
    DeepseekV2Model_ASAMWR,
    DeepseekV2MoE_ASAMWR,
)

# Aux Loss (Switch)
from .AuxLoss import (
    DeepseekV2ForCausalLM_AuxLoss,
    DeepseekV2Model_AuxLoss,
    DeepseekV2MoE_AuxLoss,
)

# GShard
from .GShard import (
    DeepseekV2ForCausalLM_GShard,
    DeepseekV2Model_GShard,
    DeepseekV2MoE_GShard,
)

# ST-MoE
from .STMoE import (
    DeepseekV2ForCausalLM_STMoE,
    DeepseekV2Model_STMoE,
    DeepseekV2MoE_STMoE,
)

# Loss-Free Balancing
from .LossFree import (
    DeepseekV2ForCausalLM_LossFree,
    DeepseekV2Model_LossFree,
    DeepseekV2MoE_LossFree,
)

__all__ = [
    # Configs
    "DeepseekV2Config",
    "DeepseekV2Config_AFBM",
    "DeepseekV2Config_ASAMR",
    "DeepseekV2Config_AWR",
    "DeepseekV2Config_ASAMWR",
    "DeepseekV2Config_AuxLoss",
    "DeepseekV2Config_GShard",
    "DeepseekV2Config_STMoE",
    "DeepseekV2Config_LossFree",
    # AFBM
    "MoEGate_AFBM",
    "apply_afbm_to_model",
    # Base model
    "DeepseekV2ForCausalLM",
    "DeepseekV2Model",
    "DeepseekV2MoE",
    "MoEGate",
    # ASAMR
    "DeepseekV2ForCausalLM_ASAMR",
    "DeepseekV2Model_ASAMR",
    "DeepseekV2MoE_ASAMR",
    # AWR
    "DeepseekV2ForCausalLM_AWR",
    "DeepseekV2Model_AWR",
    "DeepseekV2MoE_AWR",
    # ASAMWR
    "DeepseekV2ForCausalLM_ASAMWR",
    "DeepseekV2Model_ASAMWR",
    "DeepseekV2MoE_ASAMWR",
    # Aux Loss
    "DeepseekV2ForCausalLM_AuxLoss",
    "DeepseekV2Model_AuxLoss",
    "DeepseekV2MoE_AuxLoss",
    # GShard
    "DeepseekV2ForCausalLM_GShard",
    "DeepseekV2Model_GShard",
    "DeepseekV2MoE_GShard",
    # ST-MoE
    "DeepseekV2ForCausalLM_STMoE",
    "DeepseekV2Model_STMoE",
    "DeepseekV2MoE_STMoE",
    # Loss-Free
    "DeepseekV2ForCausalLM_LossFree",
    "DeepseekV2Model_LossFree",
    "DeepseekV2MoE_LossFree",
]

# 算法映射表，用于统一训练脚本
MODEL_REGISTRY = {
    "DeepSeekV2_AFBM": (DeepseekV2Config_AFBM, DeepseekV2ForCausalLM),
    "DeepSeekV2_ASAMR": (DeepseekV2Config_ASAMR, DeepseekV2ForCausalLM_ASAMR),
    "DeepSeekV2_AWR": (DeepseekV2Config_AWR, DeepseekV2ForCausalLM_AWR),
    "DeepSeekV2_ASAMWR": (DeepseekV2Config_ASAMWR, DeepseekV2ForCausalLM_ASAMWR),
    "DeepSeekV2_AuxLoss": (DeepseekV2Config_AuxLoss, DeepseekV2ForCausalLM_AuxLoss),
    "DeepSeekV2_GShard": (DeepseekV2Config_GShard, DeepseekV2ForCausalLM_GShard),
    "DeepSeekV2_STMoE": (DeepseekV2Config_STMoE, DeepseekV2ForCausalLM_STMoE),
    "DeepSeekV2_LossFree": (DeepseekV2Config_LossFree, DeepseekV2ForCausalLM_LossFree),
}


def get_model_class(model_type: str):
    """根据 model_type 返回对应的 (Config, Model) 类"""
    if model_type not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model_type: {model_type}. Available: {list(MODEL_REGISTRY.keys())}")
    return MODEL_REGISTRY[model_type]
