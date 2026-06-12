# coding=utf-8
"""
AWR: Adaptive Weight Router - 直接用专家权重行均值路由
DeepSeek V2 Lite Implementation

关键特点：
- 路由向量直接从专家 gate_proj 权重派生，无需单独训练 router
- 路由计算不参与梯度，避免显存爆炸
- 专家权重通过主 loss 更新，load balancing 通过权重自然分化实现
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from dataclasses import dataclass

from transformers.modeling_outputs import CausalLMOutputWithPast

from Model._algorithms.lora_eff import get_linear_weight_eff

from .configuration_deepseek import DeepseekV2Config_AWR
from .base import AddAuxiliaryLoss, BaseDeepseekMoE


@dataclass
class CausalLMOutputWithPast_AWR(CausalLMOutputWithPast):
    """Output with AWR-specific fields."""
    aux_loss: Optional[torch.FloatTensor] = None
    net_loss: Optional[torch.FloatTensor] = None


class AdaptiveWeightRouter(nn.Module):
    """
    AWR 风格的路由器：直接用专家 gate_proj 权重的行均值作为路由向量
    路由计算不参与梯度，避免显存爆炸
    
    可选集成 LossFree 负载均衡机制
    """
    
    def __init__(self, config, layer_idx):
        super().__init__()
        self.layer_idx = layer_idx
        self.num_experts = config.n_routed_experts
        self.top_k = config.num_experts_per_tok
        self.hidden_size = config.hidden_size
        self.temperature = config.router_temperature
        self.use_cosine_similarity = config.use_cosine_similarity
        self.normalize_routing_vectors = config.normalize_routing_vectors
        self.use_lossfree_balancing = config.use_lossfree_balancing
        self.lfb_update_rate = config.lfb_update_rate
        self.lfb_update_rule = config.lfb_update_rule
        self.lfb_use_multiplicative_bias = config.lfb_use_multiplicative_bias
        self.norm_topk_prob = config.norm_topk_prob
        
        if self.use_lossfree_balancing:
            init_bias = 1.0 if self.lfb_use_multiplicative_bias else 0.0
            self.register_buffer("expert_bias", torch.full((self.num_experts,), init_bias))
    
    @torch.no_grad()
    def _get_expert_routing_vectors(self, experts):
        """
        W_eff = W_base + LoRA delta; mean_row -> [hidden_size]
        不参与梯度计算，避免显存爆炸
        """
        routing_vectors = []
        for expert in experts:
            w_eff = get_linear_weight_eff(expert.gate_proj)
            routing_vectors.append(w_eff.mean(dim=0))
        routing_vectors = torch.stack(routing_vectors, dim=0)  # [num_experts, hidden_size]
        
        if self.normalize_routing_vectors:
            routing_vectors = F.normalize(routing_vectors, p=2, dim=-1)
        
        return routing_vectors
    
    def forward(self, hidden_states, experts):
        """
        hidden_states: [batch*seq, hidden_size]
        experts: nn.ModuleList of experts
        路由计算全程 no_grad，只用于选择专家，不反向传播
        """
        routing_vectors = self._get_expert_routing_vectors(experts)
        
        with torch.no_grad():
            if self.use_cosine_similarity:
                routing_vectors_norm = F.normalize(routing_vectors, p=2, dim=-1)
                hidden_states_norm = F.normalize(hidden_states, p=2, dim=-1)
                router_logits = torch.matmul(
                    hidden_states_norm, routing_vectors_norm.T
                ) / self.temperature
            else:
                router_logits = torch.matmul(
                    hidden_states, routing_vectors.T
                ) / self.temperature
            
            scores = F.softmax(router_logits, dim=-1, dtype=torch.float)
            
            # LossFree 负载均衡
            if self.use_lossfree_balancing:
                if self.lfb_use_multiplicative_bias:
                    biased_scores = scores * self.expert_bias.unsqueeze(0)
                else:
                    biased_scores = scores + self.expert_bias.unsqueeze(0)
                topk_logits, selected_experts = torch.topk(biased_scores, self.top_k, dim=-1)
                routing_weights = scores.gather(dim=-1, index=selected_experts)
            else:
                topk_logits, selected_experts = torch.topk(router_logits, self.top_k, dim=-1)
                routing_weights = F.softmax(topk_logits, dim=-1, dtype=torch.float)
            
            # 归一化
            if self.norm_topk_prob:
                routing_weights = routing_weights / (routing_weights.sum(dim=-1, keepdim=True) + 1e-20)
            
            # LossFree 负载均衡：更新 expert bias
            if self.use_lossfree_balancing and self.training and self.lfb_update_rate > 0.0:
                counts = torch.bincount(
                    selected_experts.view(-1),
                    minlength=self.num_experts,
                ).to(hidden_states.dtype)
                mean_count = counts.mean()
                error = counts - mean_count
                
                if self.lfb_update_rule == "sign":
                    delta = error.sign()
                elif self.lfb_update_rule == "linear":
                    delta = error
                else:
                    raise ValueError(f"Unknown lfb_update_rule: {self.lfb_update_rule}")
                
                self.expert_bias.add_(-self.lfb_update_rate * delta)
        
        return routing_weights, selected_experts, router_logits


class DeepseekV2MoE_AWR(BaseDeepseekMoE):
    """
    AWR MoE 模块：
    - 路由：从专家权重派生，不参与反向传播
    """
    
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.experts = self._build_experts(config)
        self.gate = AdaptiveWeightRouter(config, layer_idx)
    
    def forward(self, hidden_states):
        identity = hidden_states
        orig_shape = hidden_states.shape
        hidden_states_flat = hidden_states.view(-1, hidden_states.shape[-1])
        
        # AWR 风格路由（无梯度）
        routing_weights, selected_experts, router_logits = self.gate(hidden_states_flat, self.experts)
        routing_weights = routing_weights.to(hidden_states.dtype)
        
        # 执行专家前向
        y = self.forward_experts(hidden_states, selected_experts, routing_weights, self.experts)
        
        if self.shared_experts is not None:
            y = y + self.shared_experts(identity)
        
        return y


def _create_awr_decoder_layer(config, layer_idx):
    """创建使用 AWR MoE 的 DecoderLayer"""
    from .modeling_deepseek import DeepseekV2DecoderLayer, DeepseekV2MLP
    
    class DeepseekV2DecoderLayer_AWR(DeepseekV2DecoderLayer):
        def __init__(self, config, layer_idx):
            super().__init__(config, layer_idx)
            if (
                config.n_routed_experts is not None
                and layer_idx >= config.first_k_dense_replace
                and layer_idx % config.moe_layer_freq == 0
            ):
                self.mlp = DeepseekV2MoE_AWR(config, layer_idx)
    
    return DeepseekV2DecoderLayer_AWR(config, layer_idx)


class DeepseekV2Model_AWR(nn.Module):
    """AWR 版本的 DeepSeek V2 Model"""
    
    def __init__(self, config: DeepseekV2Config_AWR):
        super().__init__()
        self.config = config
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        
        from .modeling_deepseek import DeepseekV2RMSNorm
        
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList([
            _create_awr_decoder_layer(config, layer_idx)
            for layer_idx in range(config.num_hidden_layers)
        ])
        self.norm = DeepseekV2RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.gradient_checkpointing = False
    
    def get_input_embeddings(self):
        return self.embed_tokens
    
    def set_input_embeddings(self, value):
        self.embed_tokens = value
    
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
    ):
        from transformers.modeling_attn_mask_utils import _prepare_4d_causal_attention_mask
        from transformers.cache_utils import DynamicCache
        from transformers.modeling_outputs import BaseModelOutputWithPast
        
        output_attentions = output_attentions if output_attentions is not None else self.config.output_attentions
        output_hidden_states = output_hidden_states if output_hidden_states is not None else self.config.output_hidden_states
        use_cache = use_cache if use_cache is not None else self.config.use_cache
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        if input_ids is not None and inputs_embeds is not None:
            raise ValueError("Cannot specify both input_ids and inputs_embeds")
        elif input_ids is not None:
            batch_size, seq_length = input_ids.shape[:2]
        elif inputs_embeds is not None:
            batch_size, seq_length = inputs_embeds.shape[:2]
        else:
            raise ValueError("Must specify either input_ids or inputs_embeds")

        past_key_values_length = 0
        if use_cache:
            if not isinstance(past_key_values, DynamicCache):
                past_key_values = DynamicCache.from_legacy_cache(past_key_values) if past_key_values else DynamicCache()
            past_key_values_length = past_key_values.get_usable_length(seq_length)

        if position_ids is None:
            device = input_ids.device if input_ids is not None else inputs_embeds.device
            position_ids = torch.arange(
                past_key_values_length, seq_length + past_key_values_length,
                dtype=torch.long, device=device
            ).unsqueeze(0)

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)

        attention_mask = _prepare_4d_causal_attention_mask(
            attention_mask, (batch_size, seq_length), inputs_embeds, past_key_values_length
        )

        hidden_states = inputs_embeds
        all_hidden_states = () if output_hidden_states else None
        all_self_attns = () if output_attentions else None

        for decoder_layer in self.layers:
            if output_hidden_states:
                all_hidden_states += (hidden_states,)

            layer_outputs = decoder_layer(
                hidden_states,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_values,
                output_attentions=output_attentions,
                use_cache=use_cache,
            )

            hidden_states = layer_outputs[0]
            if output_attentions:
                all_self_attns += (layer_outputs[1],)

        hidden_states = self.norm(hidden_states)

        if output_hidden_states:
            all_hidden_states += (hidden_states,)

        if not return_dict:
            return tuple(v for v in [hidden_states, past_key_values, all_hidden_states, all_self_attns] if v is not None)
        
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values,
            hidden_states=all_hidden_states,
            attentions=all_self_attns,
        )


class DeepseekV2ForCausalLM_AWR(nn.Module):
    """
    AWR CausalLM for DeepSeek V2 Lite.
    
    特点：
    - 路由从专家 gate_proj 权重派生，无独立参数，不参与反向传播
    - 专家权重通过主 loss 更新，load balancing 通过权重自然分化实现
    """
    
    def __init__(self, config: DeepseekV2Config_AWR):
        super().__init__()
        self.config = config
        self.model = DeepseekV2Model_AWR(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
    
    def get_input_embeddings(self):
        return self.model.embed_tokens
    
    def set_input_embeddings(self, value):
        self.model.embed_tokens = value
    
    def get_output_embeddings(self):
        return self.lm_head
    
    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings
    
    def forward(
        self,
        input_ids=None,
        attention_mask=None,
        position_ids=None,
        past_key_values=None,
        inputs_embeds=None,
        labels=None,
        use_cache=None,
        output_attentions=None,
        output_hidden_states=None,
        return_dict=None,
    ):
        return_dict = return_dict if return_dict is not None else self.config.use_return_dict

        outputs = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=return_dict,
        )

        hidden_states = outputs[0] if not return_dict else outputs.last_hidden_state
        logits = self.lm_head(hidden_states).float()

        loss = None
        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = nn.CrossEntropyLoss()
            shift_logits = shift_logits.view(-1, self.config.vocab_size)
            shift_labels = shift_labels.view(-1).to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

        net_loss = loss.item() if loss is not None else None

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast_AWR(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values if return_dict else None,
            hidden_states=outputs.hidden_states if return_dict else None,
            attentions=outputs.attentions if return_dict else None,
            net_loss=net_loss,
        )
    
    def get_moe_layers(self):
        """返回所有 MoE layers。"""
        moe_layers = []
        for layer_idx, layer in enumerate(self.model.layers):
            if isinstance(layer.mlp, DeepseekV2MoE_AWR):
                moe_layers.append((layer_idx, layer.mlp))
        return moe_layers
