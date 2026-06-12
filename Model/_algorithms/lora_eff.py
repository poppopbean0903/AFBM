# coding=utf-8
"""W_eff = W_base + LoRA delta helpers for router / ASAMR under PEFT."""
import torch
import torch.nn.functional as F

PROJ_NAMES = ("gate_proj", "up_proj", "down_proj")


def _resolve_lora_adapter(linear_module):
    if not hasattr(linear_module, "get_delta_weight"):
        return None
    adapter = getattr(linear_module, "active_adapter", None)
    if adapter is None:
        return None
    if isinstance(adapter, (list, tuple)):
        adapter = adapter[0] if adapter else None
    if isinstance(adapter, dict):
        adapter = next(iter(adapter), None)
    return adapter


def get_linear_weight_eff(linear_module):
    """W_eff = W_base (+ LoRA delta when PEFT-wrapped)."""
    weight = linear_module.weight
    adapter = _resolve_lora_adapter(linear_module)
    if adapter is None:
        return weight
    delta = linear_module.get_delta_weight(adapter)
    return weight + delta.to(device=weight.device, dtype=weight.dtype)


def expert_param_numel(expert):
    return sum(get_linear_weight_eff(getattr(expert, n)).numel() for n in PROJ_NAMES)


def get_expert_params_eff(expert):
    return torch.cat([get_linear_weight_eff(getattr(expert, n)).flatten() for n in PROJ_NAMES])


def make_perturb_forward_hook(perturb_weight):
    def hook(_module, args, output):
        x = args[0]
        p = perturb_weight.to(device=x.device, dtype=x.dtype)
        return output + F.linear(x, p)

    return hook


def apply_expert_perturbation_hooks(expert_module, epsilon):
    """Register forward hooks for W_eff + epsilon. Returns (perturb_dict, handles)."""
    active = {}
    handles = []
    offset = 0
    for name in PROJ_NAMES:
        linear = getattr(expert_module, name)
        w_eff = get_linear_weight_eff(linear)
        numel = w_eff.numel()
        perturb = epsilon[offset:offset + numel].reshape(w_eff.shape)
        active[name] = perturb
        handles.append(linear.register_forward_hook(make_perturb_forward_hook(perturb)))
        offset += numel
    return active, handles


def remove_forward_hooks(handles):
    for handle in handles:
        handle.remove()
