# coding=utf-8
"""DeepSeek V2 Lite Base Components - Shared utilities for all routing algorithms."""
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional


class AddAuxiliaryLoss(torch.autograd.Function):
    """
    The trick function of adding auxiliary (aux) loss, 
    which includes the gradient of the aux loss during backpropagation.
    """
    @staticmethod
    def forward(ctx, x, loss):
        assert loss.numel() == 1
        ctx.dtype = loss.dtype
        ctx.required_aux_loss = loss.requires_grad
        return x

    @staticmethod
    def backward(ctx, grad_output):
        grad_loss = None
        if ctx.required_aux_loss:
            grad_loss = torch.ones(1, dtype=ctx.dtype, device=grad_output.device)
        return grad_output, grad_loss


class BaseMoEGate(nn.Module):
    """Base class for MoE gating mechanisms."""
    
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.top_k = config.num_experts_per_tok
        self.n_routed_experts = config.n_routed_experts
        self.scoring_func = config.scoring_func
        self.alpha = config.aux_loss_alpha
        self.seq_aux = config.seq_aux
        self.norm_topk_prob = config.norm_topk_prob
        self.gating_dim = config.hidden_size
        # nn.Linear for PEFT LoRA (target_modules=["router_proj"]); keep gate.weight compat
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

    def compute_aux_loss(self, scores, topk_idx, bsz, seq_len, hidden_states):
        """计算标准 aux loss (load balancing loss)"""
        if not self.training or self.alpha <= 0.0:
            return torch.tensor(0.0, device=hidden_states.device)
        
        scores_for_aux = scores
        aux_topk = self.top_k
        topk_idx_for_aux_loss = topk_idx.view(bsz, -1)
        
        if self.seq_aux:
            scores_for_seq_aux = scores_for_aux.view(bsz, seq_len, -1)
            ce = torch.zeros(bsz, self.n_routed_experts, device=hidden_states.device)
            ce.scatter_add_(1, topk_idx_for_aux_loss, 
                          torch.ones(bsz, seq_len * aux_topk, device=hidden_states.device))
            ce = ce.div_(seq_len * aux_topk / self.n_routed_experts)
            aux_loss = (ce * scores_for_seq_aux.mean(dim=1)).sum(dim=1).mean() * self.alpha
        else:
            mask_ce = F.one_hot(topk_idx_for_aux_loss.view(-1), num_classes=self.n_routed_experts)
            ce = mask_ce.float().mean(0)
            Pi = scores_for_aux.mean(0)
            fi = ce * self.n_routed_experts
            aux_loss = (Pi * fi).sum() * self.alpha
        
        return aux_loss
    
    def forward(self, hidden_states):
        raise NotImplementedError("Subclasses must implement forward method")


class BaseDeepseekMoE(nn.Module):
    """Base class for DeepSeek MoE implementations."""
    
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.num_experts_per_tok = config.num_experts_per_tok
        self.n_routed_experts = config.n_routed_experts
        
        # Shared experts
        if config.n_shared_experts is not None:
            from .modeling_deepseek import DeepseekV2MLP
            intermediate_size = config.moe_intermediate_size * config.n_shared_experts
            self.shared_experts = DeepseekV2MLP(config=config, intermediate_size=intermediate_size)
        else:
            self.shared_experts = None
    
    def _build_experts(self, config):
        """Build expert modules."""
        from .modeling_deepseek import DeepseekV2MLP
        return nn.ModuleList([
            DeepseekV2MLP(config, intermediate_size=config.moe_intermediate_size)
            for _ in range(config.n_routed_experts)
        ])
    
    def forward_experts(self, hidden_states, topk_idx, topk_weight, experts):
        """Standard expert forward pass."""
        orig_shape = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
        flat_topk_idx = topk_idx.view(-1)
        
        if self.training:
            hidden_states = hidden_states.repeat_interleave(self.num_experts_per_tok, dim=0)
            y = torch.empty_like(hidden_states)
            for i, expert in enumerate(experts):
                mask = flat_topk_idx == i
                if mask.any():
                    y[mask] = expert(hidden_states[mask])
            y = (y.view(*topk_weight.shape, -1) * topk_weight.unsqueeze(-1)).sum(dim=1)
            y = y.view(*orig_shape)
        else:
            y = self.moe_infer(hidden_states, topk_idx, topk_weight, experts).view(*orig_shape)
        
        return y
    
    @torch.no_grad()
    def moe_infer(self, x, topk_ids, topk_weight, experts):
        """Inference-time MoE forward."""
        cnts = topk_ids.new_zeros((topk_ids.shape[0], len(experts)))
        cnts.scatter_(1, topk_ids, 1)
        tokens_per_expert = cnts.sum(dim=0)
        idxs = topk_ids.view(-1).argsort()
        sorted_tokens = x[idxs // topk_ids.shape[1]]
        tokens_per_expert = tokens_per_expert.cpu().numpy()

        outputs = []
        start_idx = 0
        for i, num_tokens in enumerate(tokens_per_expert):
            end_idx = start_idx + num_tokens
            if num_tokens == 0:
                continue
            expert = experts[i]
            tokens_for_this_expert = sorted_tokens[start_idx:end_idx]
            expert_out = expert(tokens_for_this_expert)
            outputs.append(expert_out)
            start_idx = end_idx

        outs = torch.cat(outputs, dim=0) if len(outputs) else sorted_tokens.new_empty(0)
        new_x = torch.empty_like(outs)
        new_x[idxs] = outs
        final_out = (
            new_x.view(*topk_ids.shape, -1)
            .type(topk_weight.dtype)
            .mul_(topk_weight.unsqueeze(dim=-1))
            .sum(dim=1)
            .type(new_x.dtype)
        )
        return final_out


def make_moe_decoder_layers(config, moe_cls):
    """构建 DecoderLayer 列表, 在 MoE 位置替换为给定的 moe_cls (registry/eval 路径用)。"""
    from .modeling_deepseek import DeepseekV2DecoderLayer

    class _DecoderLayer(DeepseekV2DecoderLayer):
        def __init__(self, config, layer_idx):
            super().__init__(config, layer_idx)
            if (
                config.n_routed_experts is not None
                and layer_idx >= config.first_k_dense_replace
                and layer_idx % config.moe_layer_freq == 0
            ):
                self.mlp = moe_cls(config, layer_idx)

    return nn.ModuleList([_DecoderLayer(config, i) for i in range(config.num_hidden_layers)])


class GenericDeepseekV2Model(nn.Module):
    """通用 DeepSeek V2 Model: 复用 base 架构, MoE 由 moe_cls 决定。"""

    def __init__(self, config, moe_cls):
        super().__init__()
        from .modeling_deepseek import DeepseekV2RMSNorm

        self.config = config
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.layers = make_moe_decoder_layers(config, moe_cls)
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


class GenericDeepseekV2ForCausalLM(nn.Module):
    """通用 CausalLM 包装: model + lm_head + LM loss。MoE 由 moe_cls 决定。"""

    moe_cls = None  # 子类设置

    def __init__(self, config):
        super().__init__()
        assert self.moe_cls is not None, "Subclass must set moe_cls"
        self.config = config
        self.model = GenericDeepseekV2Model(config, self.moe_cls)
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
        from transformers.modeling_outputs import CausalLMOutputWithPast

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

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values if return_dict else None,
            hidden_states=outputs.hidden_states if return_dict else None,
            attentions=outputs.attentions if return_dict else None,
        )

    def get_moe_layers(self):
        moe_layers = []
        for layer_idx, layer in enumerate(self.model.layers):
            if isinstance(layer.mlp, self.moe_cls):
                moe_layers.append((layer_idx, layer.mlp))
        return moe_layers


def compute_weighted_expert_params(experts, weight_sum):
    """根据权重向量计算加权平均的 expert W_eff (base + LoRA)。"""
    from Model._algorithms.lora_eff import expert_param_numel, get_expert_params_eff

    nonzero_mask = weight_sum > 0
    if not nonzero_mask.any():
        return None

    nonzero_weights = weight_sum[nonzero_mask]
    nonzero_indices = torch.where(nonzero_mask)[0]

    first_expert = experts[0]
    weak_model_params = torch.zeros(
        expert_param_numel(first_expert),
        device=weight_sum.device,
        dtype=first_expert.gate_proj.weight.dtype,
    )

    total_weight = nonzero_weights.sum()
    for idx, expert_idx in enumerate(nonzero_indices.tolist()):
        weight = nonzero_weights[idx]
        weak_model_params += (weight / total_weight) * get_expert_params_eff(experts[expert_idx])

    return weak_model_params
