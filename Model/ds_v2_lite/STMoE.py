# coding=utf-8
"""
ST-MoE: 训练稳定化 = router z-loss + 负载均衡 aux loss + router dropout
DeepSeek V2 Lite Implementation

- router z-loss = z_coef * mean_t (logsumexp(logits_t))^2  (抑制 logits 数值膨胀)
- aux = Switch 负载均衡损失
- router_dropout: 训练时对 router logits 施加 dropout
返回的辅助损失 = aux_loss + z_loss。
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .configuration_deepseek import DeepseekV2Config_STMoE
from .base import (
    AddAuxiliaryLoss,
    BaseMoEGate,
    BaseDeepseekMoE,
    GenericDeepseekV2Model,
    GenericDeepseekV2ForCausalLM,
)


class MoEGate_STMoE(BaseMoEGate):
    """标准 softmax gate + z-loss + aux loss + router dropout。"""

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.router_z_loss_coef = config.router_z_loss_coef
        self.router_dropout = config.router_dropout

    def forward(self, hidden_states):
        bsz, seq_len, h = hidden_states.shape
        hidden_states_flat = hidden_states.view(-1, h)

        logits = F.linear(hidden_states_flat, self.weight, None)
        if self.router_dropout > 0.0 and self.training:
            logits = F.dropout(logits, p=self.router_dropout, training=True)

        if self.scoring_func == 'softmax':
            scores = logits.softmax(dim=-1)
        else:
            raise NotImplementedError(f'Unsupported scoring function: {self.scoring_func}')

        topk_weight, topk_idx = torch.topk(scores, k=self.top_k, dim=-1, sorted=False)
        if self.top_k > 1 and self.norm_topk_prob:
            denominator = topk_weight.sum(dim=-1, keepdim=True) + 1e-20
            topk_weight = topk_weight / denominator

        aux_loss = self.compute_aux_loss(scores, topk_idx, bsz, seq_len, hidden_states_flat)

        if self.training and self.router_z_loss_coef > 0.0:
            z = torch.logsumexp(logits, dim=-1)
            z_loss = (z ** 2).mean() * self.router_z_loss_coef
        else:
            z_loss = torch.tensor(0.0, device=hidden_states_flat.device)

        return topk_idx, topk_weight, aux_loss + z_loss


class DeepseekV2MoE_STMoE(BaseDeepseekMoE):
    """ST-MoE MoE: z-loss + aux loss + router dropout。"""

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.experts = self._build_experts(config)
        self.gate = MoEGate_STMoE(config, layer_idx)

    def forward(self, hidden_states):
        identity = hidden_states
        topk_idx, topk_weight, aux_loss = self.gate(hidden_states)
        y = self.forward_experts(hidden_states, topk_idx, topk_weight, self.experts)
        y = AddAuxiliaryLoss.apply(y, aux_loss)
        if self.shared_experts is not None:
            y = y + self.shared_experts(identity)
        return y


class DeepseekV2Model_STMoE(GenericDeepseekV2Model):
    def __init__(self, config: DeepseekV2Config_STMoE):
        super().__init__(config, DeepseekV2MoE_STMoE)


class DeepseekV2ForCausalLM_STMoE(GenericDeepseekV2ForCausalLM):
    moe_cls = DeepseekV2MoE_STMoE

    def __init__(self, config: DeepseekV2Config_STMoE):
        super().__init__(config)
