# coding=utf-8
"""
Aux Loss: 标准学习型 router + Switch Transformer 负载均衡辅助损失
DeepSeek V2 Lite Implementation

aux = alpha * N * sum_i (f_i * P_i)
- f_i: 分配到专家 i 的 token 占比 (硬计数)
- P_i: 专家 i 的平均路由概率
支持 seq_aux (按序列聚合) 变体。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .configuration_deepseek import DeepseekV2Config_AuxLoss
from .base import (
    AddAuxiliaryLoss,
    BaseMoEGate,
    BaseDeepseekMoE,
    GenericDeepseekV2Model,
    GenericDeepseekV2ForCausalLM,
)


class MoEGate_AuxLoss(BaseMoEGate):
    """标准 softmax gate + Switch 负载均衡 aux loss。"""

    def forward(self, hidden_states):
        bsz, seq_len, h = hidden_states.shape
        hidden_states_flat = hidden_states.view(-1, h)

        logits = F.linear(hidden_states_flat, self.weight, None)
        if self.scoring_func == 'softmax':
            scores = logits.softmax(dim=-1)
        else:
            raise NotImplementedError(f'Unsupported scoring function: {self.scoring_func}')

        topk_weight, topk_idx = torch.topk(scores, k=self.top_k, dim=-1, sorted=False)
        if self.top_k > 1 and self.norm_topk_prob:
            denominator = topk_weight.sum(dim=-1, keepdim=True) + 1e-20
            topk_weight = topk_weight / denominator

        aux_loss = self.compute_aux_loss(scores, topk_idx, bsz, seq_len, hidden_states_flat)
        return topk_idx, topk_weight, aux_loss


class DeepseekV2MoE_AuxLoss(BaseDeepseekMoE):
    """标准 MoE + Switch aux loss。"""

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.experts = self._build_experts(config)
        self.gate = MoEGate_AuxLoss(config, layer_idx)

    def forward(self, hidden_states):
        identity = hidden_states
        topk_idx, topk_weight, aux_loss = self.gate(hidden_states)
        y = self.forward_experts(hidden_states, topk_idx, topk_weight, self.experts)
        y = AddAuxiliaryLoss.apply(y, aux_loss)
        if self.shared_experts is not None:
            y = y + self.shared_experts(identity)
        return y


class DeepseekV2Model_AuxLoss(GenericDeepseekV2Model):
    def __init__(self, config: DeepseekV2Config_AuxLoss):
        super().__init__(config, DeepseekV2MoE_AuxLoss)


class DeepseekV2ForCausalLM_AuxLoss(GenericDeepseekV2ForCausalLM):
    moe_cls = DeepseekV2MoE_AuxLoss

    def __init__(self, config: DeepseekV2Config_AuxLoss):
        super().__init__(config)
