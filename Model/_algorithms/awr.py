# coding=utf-8
"""
AWR core: Adaptive Weight Router (architecture-agnostic).

Routing vectors: mean_row(W_eff) of each expert gate_proj, W_eff = W_base + LoRA delta.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .lora_eff import get_linear_weight_eff


class AdaptiveWeightRouter(nn.Module):
    """Weight-derived router shared across DeepSeek architectures."""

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
        routing_vectors = []
        for expert in experts:
            w_eff = get_linear_weight_eff(expert.gate_proj)
            routing_vectors.append(w_eff.mean(dim=0))
        routing_vectors = torch.stack(routing_vectors, dim=0)

        if self.normalize_routing_vectors:
            routing_vectors = F.normalize(routing_vectors, p=2, dim=-1)

        return routing_vectors

    def forward(self, hidden_states, experts):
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

            if self.norm_topk_prob:
                routing_weights = routing_weights / (routing_weights.sum(dim=-1, keepdim=True) + 1e-20)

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
