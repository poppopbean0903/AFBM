# coding=utf-8
"""AFBM: variance + orthogonality routing losses (training-only patch)."""
import math
import types
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .base import AddAuxiliaryLoss

oloss_w = -1
vloss_w = -1


def reset_afbm_state():
    global oloss_w, vloss_w
    oloss_w = -1
    vloss_w = -1


def _iter_moe_layers(model):
    for layer_idx, layer in enumerate(model.model.layers):
        if hasattr(layer, "mlp") and hasattr(layer.mlp, "experts") and hasattr(layer.mlp, "gate"):
            yield layer_idx, layer.mlp


class MoEGate_AFBM(nn.Module):
    def __init__(self, config, layer_idx):
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.top_k = config.num_experts_per_tok
        self.n_routed_experts = config.n_routed_experts
        self.scoring_func = config.scoring_func
        self.alpha = config.aux_loss_alpha
        self.seq_aux = config.seq_aux
        self.variance_loss_target = getattr(config, "variance_loss_weight", 0.001)
        self.variance_loss_weight = -1
        self.ortho_loss_target = getattr(config, "ortho_loss_weight", 0.001)
        self.ortho_loss_weight = -1
        self.norm_topk_prob = config.norm_topk_prob
        self.gating_dim = config.hidden_size
        self.router_proj = nn.Linear(self.gating_dim, self.n_routed_experts, bias=False)
        self.reset_parameters()
        self._register_load_state_dict_pre_hook(self._remap_legacy_gate_weight)
        self._last_loss_scalars = {}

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

    def reset_parameters(self) -> None:
        import torch.nn.init as init

        init.kaiming_uniform_(self.router_proj.weight, a=math.sqrt(5))

    def compute_ortho_loss(self, expert_outputs):
        total_loss = 0.0
        for i in range(self.top_k):
            other_experts = torch.cat([expert_outputs[:, :i], expert_outputs[:, i + 1 :]], dim=1)
            u = []
            for j in range(other_experts.size(1)):
                v = other_experts[:, j]
                for u_vec in u:
                    proj = (u_vec * v).sum(dim=-1, keepdim=True) * u_vec
                    v = v - proj
                v = v / (torch.norm(v, dim=-1, keepdim=True) + 1e-6)
                u.append(v)
            current_expert = expert_outputs[:, i]
            proj_loss = 0.0
            for u_vec in u:
                proj = (u_vec * current_expert).sum(dim=-1, keepdim=True) * u_vec
                proj_loss = proj_loss + torch.sum(proj**2)
            total_loss = total_loss + proj_loss
        return total_loss / (self.top_k * expert_outputs.size(0))

    def compute_weight(self, hidden_states):
        global oloss_w, vloss_w

        if oloss_w == -1 and vloss_w == -1:
            with torch.no_grad():
                expert_outputs = self.weight.unsqueeze(0).expand(hidden_states.size(0), -1, -1)
                ortho_loss = self.compute_ortho_loss(expert_outputs)
                logits = F.linear(hidden_states.view(-1, hidden_states.size(-1)), self.weight, None)
                scores = logits.softmax(dim=-1)
                variance_loss = torch.var(scores, dim=-1).mean()

                if self.ortho_loss_target != 0:
                    ortho_loss_weight = self.ortho_loss_target / ortho_loss
                    ortho_loss_weight = 10 ** torch.round(torch.log10(ortho_loss_weight))
                else:
                    ortho_loss_weight = 0

                if self.variance_loss_target != 0:
                    variance_loss_weight = self.variance_loss_target / variance_loss
                    variance_loss_weight = 10 ** torch.round(torch.log10(variance_loss_weight))
                else:
                    variance_loss_weight = 0

                self.ortho_loss_weight = ortho_loss_weight
                self.variance_loss_weight = variance_loss_weight
                oloss_w = ortho_loss_weight
                vloss_w = variance_loss_weight
        else:
            self.ortho_loss_weight = oloss_w
            self.variance_loss_weight = vloss_w

    def forward(self, hidden_states, step=None):
        bsz, seq_len, h = hidden_states.shape

        if self.variance_loss_weight == -1 and self.ortho_loss_weight == -1:
            self.compute_weight(hidden_states)

        hidden_states = hidden_states.view(-1, h)
        logits = F.linear(hidden_states, self.weight, None)

        if self.scoring_func == "softmax":
            scores = logits.softmax(dim=-1)
            device = scores.device
            variance_loss_value = torch.var(scores, dim=-1).mean()
            if self.variance_loss_weight == 0:
                variance_loss = variance_loss_value * self.variance_loss_weight
            else:
                variance_loss = variance_loss_value * self.variance_loss_weight.to(device)
        else:
            raise NotImplementedError(f"insupportable scoring function for MoE gating: {self.scoring_func}")

        topk_weight, topk_idx = torch.topk(scores, k=self.top_k, dim=-1, sorted=False)

        if self.top_k > 1 and self.norm_topk_prob:
            denominator = topk_weight.sum(dim=-1, keepdim=True) + 1e-20
            topk_weight = topk_weight / denominator

        if self.training and self.alpha > 0.0:
            scores_for_aux = scores
            aux_topk = self.top_k
            topk_idx_for_aux_loss = topk_idx.view(bsz, -1)
            if self.seq_aux:
                scores_for_seq_aux = scores_for_aux.view(bsz, seq_len, -1)
                ce = torch.zeros(bsz, self.n_routed_experts, device=hidden_states.device)
                ce.scatter_add_(
                    1,
                    topk_idx_for_aux_loss,
                    torch.ones(bsz, seq_len * aux_topk, device=hidden_states.device),
                ).div_(seq_len * aux_topk / self.n_routed_experts)
                aux_loss = (ce * scores_for_seq_aux.mean(dim=1)).sum(dim=1).mean() * self.alpha
            else:
                mask_ce = F.one_hot(topk_idx_for_aux_loss.view(-1), num_classes=self.n_routed_experts)
                ce = mask_ce.float().mean(0)
                Pi = scores_for_aux.mean(0)
                fi = ce * self.n_routed_experts
                aux_loss = (Pi * fi).sum() * self.alpha
        else:
            aux_loss = torch.tensor(0.0, device=hidden_states.device)

        ortho_loss = torch.tensor(0.0, device=hidden_states.device)
        total_loss = aux_loss - variance_loss + ortho_loss
        self._last_loss_scalars = {
            "aux_loss": float(aux_loss.detach().item()) if torch.is_tensor(aux_loss) else float(aux_loss),
            "variance_loss": float(variance_loss_value.detach().item()),
        }
        return topk_idx, topk_weight, total_loss


def afbm_moe_forward(self, hidden_states):
    identity = hidden_states
    orig_shape = hidden_states.shape
    topk_idx, topk_weight, gate_loss = self.gate(hidden_states)
    hidden_states = hidden_states.view(-1, hidden_states.shape[-1])
    flat_topk_idx = topk_idx.view(-1)
    if self.training:
        hidden_states = hidden_states.repeat_interleave(self.num_experts_per_tok, dim=0)
        y = torch.empty_like(hidden_states)
        expert_outputs = []
        for i, expert in enumerate(self.experts):
            mask = flat_topk_idx == i
            if mask.any():
                expert_out = expert(hidden_states[mask])
                y[mask] = expert_out
                expert_outputs.append(expert_out)

        if len(expert_outputs) > 1:
            stacked_outputs = torch.cat(expert_outputs, dim=0)
            expert_outputs_reshaped = stacked_outputs.view(
                -1, self.num_experts_per_tok, stacked_outputs.size(-1)
            )
            ortho_loss_value = self.gate.compute_ortho_loss(expert_outputs_reshaped)
            device = ortho_loss_value.device
            ow = self.gate.ortho_loss_weight
            if not torch.is_tensor(ow):
                ow = torch.tensor(ow, device=device)
            else:
                ow = ow.to(device)
            ortho_loss = ortho_loss_value * ow
            gate_loss = gate_loss + ortho_loss
            scalars = getattr(self.gate, "_last_loss_scalars", {})
            scalars["ortho_loss"] = float(ortho_loss_value.detach().item())
            scalars["gate_loss"] = float(gate_loss.detach().item())
            self.gate._last_loss_scalars = scalars

        y = (y.view(*topk_weight.shape, -1) * topk_weight.unsqueeze(-1)).sum(dim=1)
        y = y.view(*orig_shape)
        y = AddAuxiliaryLoss.apply(y, gate_loss)
    else:
        y = self.moe_infer(hidden_states, topk_idx, topk_weight).view(*orig_shape)
    if self.config.n_shared_experts is not None:
        y = y + self.shared_experts(identity)
    return y


def apply_afbm_to_model(model, variance_target=0.001, ortho_target=0.001, logging_dir=None):
    # logging_dir kept for API compat; TB is handled by MoEMetricsLogger
    del logging_dir
    reset_afbm_state()
    model.config.variance_loss_weight = variance_target
    model.config.ortho_loss_weight = ortho_target

    for layer_idx, moe in _iter_moe_layers(model):
        old_gate = moe.gate
        device = next(moe.parameters()).device
        new_gate = MoEGate_AFBM(model.config, layer_idx).to(device)
        new_gate.variance_loss_target = variance_target
        new_gate.ortho_loss_target = ortho_target
        new_gate.weight.data.copy_(old_gate.weight.data)
        moe.gate = new_gate
        moe.forward = types.MethodType(afbm_moe_forward, moe)
