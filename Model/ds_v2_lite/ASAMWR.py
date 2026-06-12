# coding=utf-8
"""
ASAMWR: Adaptive Sharpness-Aware Minimization with Weight-derived Router
DeepSeek V2 Lite Implementation

结合 ASAMR 和 AWR 的特点：
- 专家更新：使用 ASAMR 的扰动逻辑（朝 weak center 方向扰动）
- 路由更新：使用 AWR 方式（从专家 gate_proj 权重派生路由向量，不参与反向传播）
"""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional
from dataclasses import dataclass

from transformers.modeling_outputs import CausalLMOutputWithPast

from Model._algorithms.asamr import ASAMRPerturbationMixin

from .configuration_deepseek import DeepseekV2Config_ASAMWR
from .base import BaseDeepseekMoE
from .AWR import AdaptiveWeightRouter


@dataclass
class CausalLMOutputWithPast_ASAMWR(CausalLMOutputWithPast):
    """Output with ASAMWR-specific fields."""
    aux_loss: Optional[torch.FloatTensor] = None
    net_loss: Optional[torch.FloatTensor] = None


class DeepseekV2MoE_ASAMWR(BaseDeepseekMoE, ASAMRPerturbationMixin):
    """
    ASAMWR MoE 模块：
    - 路由：AWR 风格，从专家 W_eff 派生，不参与反向传播
    - 专家：ASAMR 风格，朝 weak center 方向扰动 (基于 W_eff, functional hook)
    """

    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.experts = self._build_experts(config)
        self.gate = AdaptiveWeightRouter(config, layer_idx)

        self.asamr_rho = config.asamr_rho
        self.asamr_tau = config.asamr_tau
        self.asamr_enabled = config.asamr_enabled
        self.asamr_weak_center_mode = config.asamr_weak_center_mode
        self.asamr_activation_n = getattr(config, "asamr_activation_n", None)
        self.asamr_activation_m = getattr(config, "asamr_activation_m", None)

        self._asamr_active_perturbations = None
        self._asamr_is_perturbed = False
        self._asamr_hook_handles = []

    def forward(self, hidden_states):
        identity = hidden_states
        orig_shape = hidden_states.shape
        hidden_states_flat = hidden_states.view(-1, hidden_states.shape[-1])
        
        # AWR 风格路由（无梯度）
        routing_weights, selected_experts, router_logits = self.gate(hidden_states_flat, self.experts)
        routing_weights = routing_weights.to(hidden_states.dtype)
        
        # ASAMR: 训练时计算并应用扰动
        if self.training and self.asamr_enabled:
            perturbations = self.compute_expert_perturbations(
                router_logits.detach(), selected_experts.detach(), self.num_experts_per_tok
            )
            if perturbations:
                self.apply_perturbations(perturbations)
        
        # 执行专家前向
        y = self.forward_experts(hidden_states, selected_experts, routing_weights, self.experts)
        
        if self.shared_experts is not None:
            y = y + self.shared_experts(identity)
        
        return y


def _create_asamwr_decoder_layer(config, layer_idx):
    """创建使用 ASAMWR MoE 的 DecoderLayer"""
    from .modeling_deepseek import DeepseekV2DecoderLayer
    
    class DeepseekV2DecoderLayer_ASAMWR(DeepseekV2DecoderLayer):
        def __init__(self, config, layer_idx):
            super().__init__(config, layer_idx)
            if (
                config.n_routed_experts is not None
                and layer_idx >= config.first_k_dense_replace
                and layer_idx % config.moe_layer_freq == 0
            ):
                self.mlp = DeepseekV2MoE_ASAMWR(config, layer_idx)
    
    return DeepseekV2DecoderLayer_ASAMWR(config, layer_idx)


class DeepseekV2Model_ASAMWR(nn.Module):
    """ASAMWR 版本的 DeepSeek V2 Model"""
    
    def __init__(self, config: DeepseekV2Config_ASAMWR):
        super().__init__()
        self.config = config
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        
        from .modeling_deepseek import DeepseekV2RMSNorm
        
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = nn.ModuleList([
            _create_asamwr_decoder_layer(config, layer_idx)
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


class DeepseekV2ForCausalLM_ASAMWR(nn.Module):
    """
    ASAMWR CausalLM for DeepSeek V2 Lite.
    
    特点：
    - 路由：从专家 gate_proj 权重派生，无独立参数，不参与反向传播
    - 专家：ASAMR 式扰动，朝 weak center 方向，增强泛化
    - 手动恢复：backward 完成后需调用 restore_asamr_params()
    
    使用方法：
    1. 可开启 gradient_checkpointing
    2. 训练 loop 中每个 microbatch：
       loss = model(...).loss
       loss.backward()
       model.restore_asamr_params()  # backward 后立即恢复
    3. optimizer.step()
    """
    
    def __init__(self, config: DeepseekV2Config_ASAMWR):
        super().__init__()
        self.config = config
        self.model = DeepseekV2Model_ASAMWR(config)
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

        return CausalLMOutputWithPast_ASAMWR(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values if return_dict else None,
            hidden_states=outputs.hidden_states if return_dict else None,
            attentions=outputs.attentions if return_dict else None,
            net_loss=net_loss,
        )
    
    def restore_asamr_params(self):
        """恢复所有 MoE block 的原始参数。"""
        for layer in self.model.layers:
            if hasattr(layer.mlp, 'restore_params'):
                layer.mlp.restore_params()
    
    def get_moe_layers(self):
        """返回所有 MoE layers。"""
        moe_layers = []
        for layer_idx, layer in enumerate(self.model.layers):
            if isinstance(layer.mlp, DeepseekV2MoE_ASAMWR):
                moe_layers.append((layer_idx, layer.mlp))
        return moe_layers
