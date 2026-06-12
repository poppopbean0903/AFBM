# coding=utf-8
"""
ASAMR core: expert perturbation towards a "weak center" (architecture-agnostic).

Perturbation is computed and applied on W_eff = W_base + LoRA delta.
Application uses forward hooks (functional), so frozen backbone is untouched.
"""
import torch
import torch.nn.functional as F

from .lora_eff import (
    PROJ_NAMES,
    apply_expert_perturbation_hooks,
    expert_param_numel,
    get_expert_params_eff,
    remove_forward_hooks,
)


def compute_weighted_expert_params(experts, weight_sum):
    """Weighted average of expert W_eff (gate/up/down) given a weight vector."""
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


class ASAMRPerturbationMixin:
    """Mixin providing ASAMR expert perturbation / restore for any arch MoE."""

    def compute_expert_perturbations(self, gate_logits, selected_experts, top_k):
        batch_size, num_experts = gate_logits.shape
        device = gate_logits.device

        if self.asamr_weak_center_mode == "tokenwise_top2k":
            weak_model_params = self._compute_weak_center_tokenwise(gate_logits, top_k, device)
        elif self.asamr_weak_center_mode == "batch_accum_top2k":
            weak_model_params = self._compute_weak_center_batch_accum(gate_logits, top_k, device)
        elif self.asamr_weak_center_mode.startswith("activation_count_"):
            weak_model_params = self._compute_weak_center_by_activation_count(
                selected_experts, top_k, device
            )
        else:
            raise ValueError(f"Unknown asamr_weak_center_mode: {self.asamr_weak_center_mode}")

        if weak_model_params is None:
            return {}

        active_flat = selected_experts.reshape(-1)
        unique_active = torch.unique(active_flat)

        perturbations = {}
        for expert_idx in unique_active.tolist():
            expert_params = get_expert_params_eff(self.experts[expert_idx])
            diff = weak_model_params - expert_params
            norm = torch.norm(diff) + self.asamr_tau
            perturbations[expert_idx] = (self.asamr_rho * diff / norm).detach()

        return perturbations

    def _compute_weak_center_tokenwise(self, gate_logits, top_k, device):
        batch_size, num_experts = gate_logits.shape
        _, top_2k_indices = torch.topk(gate_logits, min(2 * top_k, num_experts), dim=-1)

        if 2 * top_k <= num_experts:
            weak_candidates = top_2k_indices[:, top_k:2 * top_k]
        else:
            weak_candidates = top_2k_indices[:, top_k:]

        weak_logits = torch.gather(gate_logits, 1, weak_candidates)
        weak_weights = F.softmax(weak_logits, dim=-1)

        weak_flat = weak_candidates.reshape(-1)
        weights_flat = weak_weights.reshape(-1)

        weight_sum = torch.zeros(num_experts, device=device, dtype=weights_flat.dtype)
        weight_sum.scatter_add_(0, weak_flat, weights_flat)

        return compute_weighted_expert_params(self.experts, weight_sum)

    def _compute_weak_center_batch_accum(self, gate_logits, top_k, device):
        routing_probs = F.softmax(gate_logits, dim=-1).detach()
        score = routing_probs.sum(dim=0)

        _, sorted_indices = torch.sort(score, descending=True)
        weak_set = sorted_indices[top_k:min(2 * top_k, len(sorted_indices))]

        weak_scores = score[weak_set]
        weak_weights = weak_scores / weak_scores.sum()

        weight_sum = torch.zeros(len(score), device=device, dtype=weak_weights.dtype)
        weight_sum[weak_set] = weak_weights

        return compute_weighted_expert_params(self.experts, weight_sum)

    def _compute_weak_center_by_activation_count(self, selected_experts, top_k, device):
        num_experts = self.n_routed_experts
        selected_flat = selected_experts.reshape(-1)

        activation_counts = torch.zeros(num_experts, device=device, dtype=torch.float32)
        activation_counts.scatter_add_(0, selected_flat, torch.ones_like(selected_flat, dtype=torch.float32))

        mode = self.asamr_weak_center_mode

        if mode == "activation_count_exclude_topn":
            n = self.asamr_activation_n if self.asamr_activation_n is not None else top_k
            _, sorted_indices = torch.sort(activation_counts, descending=True)
            exclude_indices = sorted_indices[:n]
            weak_mask = torch.ones(num_experts, device=device, dtype=torch.bool)
            weak_mask[exclude_indices] = False
            weak_indices = torch.where(weak_mask)[0]
            if len(weak_indices) == 0:
                return None
            weight_sum = torch.zeros(num_experts, device=device, dtype=torch.float32)
            weight_sum[weak_indices] = 1.0 / len(weak_indices)

        elif mode == "activation_count_topk_2k":
            _, sorted_indices = torch.sort(activation_counts, descending=True)
            weak_set = sorted_indices[top_k:min(2 * top_k, len(sorted_indices))]
            if len(weak_set) == 0:
                return None
            weak_counts = activation_counts[weak_set]
            weight_sum = torch.zeros(num_experts, device=device, dtype=torch.float32)
            weight_sum[weak_set] = weak_counts / weak_counts.sum()

        elif mode == "activation_count_bottom_m":
            m = self.asamr_activation_m if self.asamr_activation_m is not None else top_k
            _, sorted_indices = torch.sort(activation_counts, descending=False)
            weak_set = sorted_indices[:min(m, len(sorted_indices))]
            if len(weak_set) == 0:
                return None
            weight_sum = torch.zeros(num_experts, device=device, dtype=torch.float32)
            weight_sum[weak_set] = 1.0 / len(weak_set)

        elif mode == "activation_count_inverse_weighted":
            epsilon = 1e-8
            inverse_weights = 1.0 / (activation_counts + epsilon)
            nonzero_mask = activation_counts > 0
            if not nonzero_mask.any():
                return None
            weight_sum = torch.zeros(num_experts, device=device, dtype=torch.float32)
            weight_sum[nonzero_mask] = inverse_weights[nonzero_mask]
            weight_sum = weight_sum / weight_sum.sum()

        else:
            raise ValueError(f"Unknown activation_count mode: {mode}")

        return compute_weighted_expert_params(self.experts, weight_sum)

    def apply_perturbations(self, perturbations):
        if self._asamr_is_perturbed:
            return self._asamr_active_perturbations

        active_perturbations = {}
        self._asamr_hook_handles = []

        for expert_idx, epsilon in perturbations.items():
            active, handles = apply_expert_perturbation_hooks(self.experts[expert_idx], epsilon)
            active_perturbations[expert_idx] = active
            self._asamr_hook_handles.extend(handles)

        self._asamr_active_perturbations = active_perturbations
        self._asamr_is_perturbed = True
        return active_perturbations

    def restore_params(self):
        if not self._asamr_is_perturbed or self._asamr_active_perturbations is None:
            return
        remove_forward_hooks(getattr(self, "_asamr_hook_handles", []))
        self._asamr_hook_handles = []
        self._asamr_active_perturbations = None
        self._asamr_is_perturbed = False
