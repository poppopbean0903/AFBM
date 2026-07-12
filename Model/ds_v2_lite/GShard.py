# coding=utf-8
"""
GShard: top-2 门控 + 专家容量(溢出 token 丢弃) + GShard 负载均衡损失
DeepSeek V2 Lite Implementation

参考 GShard / fairseq Top2Gate:
- gates = softmax(logits)
- top1 恒选, top2 由 second_expert_policy 决定 (all / sampling / random)
- 每专家容量 capacity = capacity_factor * T / E, 溢出 token 丢弃 (combine 权重置 0)
- combine 权重 gate1/gate2 归一化: g /= (g1 + g2)
- aux = alpha * E * sum_i (me_i * ce_i)  (me=softmax 均值, ce=top1 分配占比)
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from .configuration_deepseek import DeepseekV2Config_GShard
from .base import (
    AddAuxiliaryLoss,
    BaseDeepseekMoE,
    GenericDeepseekV2Model,
    GenericDeepseekV2ForCausalLM,
)


def gshard_top2_gating(logits, alpha, capacity_factor, second_expert_policy, drop_tokens, training):
    """GShard top-2 门控。logits: [T, E]。返回 (topk_idx[T,2], topk_weight[T,2], aux_loss)。"""
    gates = F.softmax(logits, dim=-1, dtype=torch.float)  # [T, E]
    num_tokens, num_experts = gates.shape

    # top-1
    indices1 = torch.argmax(gates, dim=-1)               # [T]
    mask1 = F.one_hot(indices1, num_experts)             # [T, E]

    # GShard aux loss (容量丢弃前计算)
    me = gates.mean(dim=0)                                # [E]
    ce = mask1.float().mean(dim=0)                        # [E]
    aux_loss = (me * ce).sum() * num_experts * alpha

    # top-2: 屏蔽 top-1 后再选
    logits_except1 = logits.masked_fill(mask1.bool(), float('-inf'))
    if second_expert_policy == "sampling" and training:
        # Gumbel 噪声采样第二专家 (fairseq sampling 策略)
        noise = -torch.log(-torch.log(torch.rand_like(logits_except1).clamp_min(1e-20)).clamp_min(1e-20))
        indices2 = torch.argmax(logits_except1 + noise, dim=-1)
    else:
        indices2 = torch.argmax(logits_except1, dim=-1)
    mask2 = F.one_hot(indices2, num_experts)             # [T, E]

    gates1_s = (gates * mask1).sum(dim=-1)               # [T]
    gates2_s = (gates * mask2).sum(dim=-1)               # [T]

    # random 策略: 以概率 min(1, 2*g2) 保留第二专家
    if second_expert_policy == "random":
        keep2 = (2.0 * gates2_s) > torch.rand_like(gates2_s)
        mask2 = mask2 * keep2.unsqueeze(-1).to(mask2.dtype)

    # 专家容量与溢出丢弃
    if drop_tokens:
        capacity = int(capacity_factor * num_tokens / num_experts)
        capacity = max(capacity, 1)
        locations1 = torch.cumsum(mask1, dim=0) - 1                       # [T, E]
        locations2 = torch.cumsum(mask2, dim=0) - 1
        locations2 = locations2 + mask1.sum(dim=0, keepdim=True)          # top2 排在 top1 之后
        mask1 = mask1 * (locations1 < capacity).to(mask1.dtype)
        mask2 = mask2 * (locations2 < capacity).to(mask2.dtype)

    kept1 = mask1.sum(dim=-1)                             # [T] 0/1
    kept2 = mask2.sum(dim=-1)
    gates1_s = gates1_s * kept1
    gates2_s = gates2_s * kept2

    # combine 权重归一化
    denom = gates1_s + gates2_s + 1e-9
    gates1_s = gates1_s / denom
    gates2_s = gates2_s / denom

    topk_idx = torch.stack([indices1, indices2], dim=-1)      # [T, 2]
    topk_weight = torch.stack([gates1_s, gates2_s], dim=-1)   # [T, 2]
    return topk_idx, topk_weight, aux_loss


class MoEGate_GShard(nn.Module):
    """GShard top-2 门控 (强制 k=2)。"""

    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.n_routed_experts = config.n_routed_experts
        self.gating_dim = config.hidden_size
        self.alpha = config.aux_loss_alpha
        self.capacity_factor = config.capacity_factor
        self.second_expert_policy = config.second_expert_policy
        self.drop_tokens = config.drop_tokens
        self.router_proj = nn.Linear(self.gating_dim, self.n_routed_experts, bias=False)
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
        return gshard_top2_gating(
            logits, self.alpha, self.capacity_factor,
            self.second_expert_policy, self.drop_tokens, self.training,
        )


class DeepseekV2MoE_GShard(BaseDeepseekMoE):
    """GShard MoE: top-2 容量路由。"""

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.experts = self._build_experts(config)
        self.gate = MoEGate_GShard(config, layer_idx)

    def forward(self, hidden_states):
        identity = hidden_states
        orig_shape = hidden_states.shape
        h_flat = hidden_states.view(-1, hidden_states.shape[-1])

        topk_idx, topk_weight, aux_loss = self.gate(hidden_states)
        topk_weight = topk_weight.to(hidden_states.dtype)
        k = topk_idx.shape[1]

        if self.training:
            flat_topk_idx = topk_idx.view(-1)
            h_rep = h_flat.repeat_interleave(k, dim=0)
            y = torch.empty_like(h_rep)
            for i, expert in enumerate(self.experts):
                mask = flat_topk_idx == i
                if mask.any():
                    y[mask] = expert(h_rep[mask])
            y = (y.view(*topk_weight.shape, -1) * topk_weight.unsqueeze(-1)).sum(dim=1)
            y = y.view(*orig_shape)
        else:
            y = self.moe_infer(h_flat, topk_idx, topk_weight, self.experts).view(*orig_shape)

        y = AddAuxiliaryLoss.apply(y, aux_loss)
        if self.shared_experts is not None:
            y = y + self.shared_experts(identity)
        return y


class DeepseekV2Model_GShard(GenericDeepseekV2Model):
    def __init__(self, config: DeepseekV2Config_GShard):
        super().__init__(config, DeepseekV2MoE_GShard)


class DeepseekV2ForCausalLM_GShard(GenericDeepseekV2ForCausalLM):
    moe_cls = DeepseekV2MoE_GShard

    def __init__(self, config: DeepseekV2Config_GShard):
        super().__init__(config)
