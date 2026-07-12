# coding=utf-8
"""
Loss-Free Balancing (DeepSeek auxiliary-loss-free load balancing)
DeepSeek V2 Lite Implementation

- 标准学习型 router 产生 scores = softmax(logits)
- 每专家维护偏置 expert_bias[E]: 选择 top-k 时用 (scores + bias), 但门控权重用原始 scores
  (偏置仅影响"选谁", 不进入梯度, 不改变专家加权)
- 无辅助损失; 训练后按 bias_i += u * sign(avg_count - count_i) 更新偏置
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .configuration_deepseek import DeepseekV2Config_LossFree
from .base import (
    BaseDeepseekMoE,
    GenericDeepseekV2Model,
    GenericDeepseekV2ForCausalLM,
)


class MoEGate_LossFree(nn.Module):
    """标准 softmax gate + 偏置选择 + 无损失负载均衡偏置更新。"""

    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.top_k = config.num_experts_per_tok
        self.n_routed_experts = config.n_routed_experts
        self.gating_dim = config.hidden_size
        self.scoring_func = config.scoring_func
        self.norm_topk_prob = config.norm_topk_prob
        self.lfb_update_rate = config.lfb_update_rate
        self.lfb_update_rule = config.lfb_update_rule

        self.router_proj = nn.Linear(self.gating_dim, self.n_routed_experts, bias=False)
        self.register_buffer("expert_bias", torch.zeros(self.n_routed_experts))
        self.reset_parameters()
        self._register_load_state_dict_pre_hook(self._remap_legacy_gate_weight)

    @property
    def weight(self):
        return self.router_proj.weight

    @staticmethod
    def _remap_legacy_gate_weight(
        state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs
    ):
        old_key = prefix + "weight"
        new_key = prefix + "router_proj.weight"
        if old_key in state_dict and new_key not in state_dict:
            state_dict[new_key] = state_dict.pop(old_key)

    def reset_parameters(self):
        import torch.nn.init as init
        init.kaiming_uniform_(self.router_proj.weight, a=math.sqrt(5))

    def forward(self, hidden_states):
        h = hidden_states.shape[-1]
        hidden_states_flat = hidden_states.view(-1, h)

        logits = F.linear(hidden_states_flat, self.weight, None)
        if self.scoring_func == 'softmax':
            scores = logits.softmax(dim=-1)
        else:
            raise NotImplementedError(f'Unsupported scoring function: {self.scoring_func}')

        # 偏置仅用于选择, 不进入梯度
        biased_scores = scores + self.expert_bias.unsqueeze(0)
        _, topk_idx = torch.topk(biased_scores, k=self.top_k, dim=-1, sorted=False)
        # 门控权重取原始 scores
        topk_weight = torch.gather(scores, dim=-1, index=topk_idx)
        if self.top_k > 1 and self.norm_topk_prob:
            denominator = topk_weight.sum(dim=-1, keepdim=True) + 1e-20
            topk_weight = topk_weight / denominator

        # 偏置更新 (无梯度)
        if self.training and self.lfb_update_rate > 0.0:
            with torch.no_grad():
                counts = torch.bincount(
                    topk_idx.reshape(-1), minlength=self.n_routed_experts
                ).to(scores.dtype)
                avg = counts.mean()
                error = avg - counts  # 欠载>0, 过载<0
                if self.lfb_update_rule == "sign":
                    delta = torch.sign(error)
                elif self.lfb_update_rule == "linear":
                    delta = error
                else:
                    raise ValueError(f"Unknown lfb_update_rule: {self.lfb_update_rule}")
                self.expert_bias.add_(self.lfb_update_rate * delta)

        aux_loss = torch.tensor(0.0, device=hidden_states_flat.device)
        return topk_idx, topk_weight, aux_loss


class DeepseekV2MoE_LossFree(BaseDeepseekMoE):
    """Loss-Free Balancing MoE。"""

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.experts = self._build_experts(config)
        self.gate = MoEGate_LossFree(config, layer_idx)

    def forward(self, hidden_states):
        identity = hidden_states
        topk_idx, topk_weight, _ = self.gate(hidden_states)
        topk_weight = topk_weight.to(hidden_states.dtype)
        y = self.forward_experts(hidden_states, topk_idx, topk_weight, self.experts)
        if self.shared_experts is not None:
            y = y + self.shared_experts(identity)
        return y


class DeepseekV2Model_LossFree(GenericDeepseekV2Model):
    def __init__(self, config: DeepseekV2Config_LossFree):
        super().__init__(config, DeepseekV2MoE_LossFree)


class DeepseekV2ForCausalLM_LossFree(GenericDeepseekV2ForCausalLM):
    moe_cls = DeepseekV2MoE_LossFree

    def __init__(self, config: DeepseekV2Config_LossFree):
        super().__init__(config)
