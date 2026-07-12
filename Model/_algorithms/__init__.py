# coding=utf-8
"""
Architecture-agnostic cores for MoE routing algorithms (AWR / ASAMR).

These are the parts of AWR/ASAMR that do NOT depend on a specific DeepSeek
variant (V1 / V2-Lite / Kimi). A per-architecture adapter under
``Model/<arch>/<ALGO>.py`` only needs to:

  1. subclass that architecture's MoE module,
  2. set ``self.gate = AdaptiveWeightRouter(config, layer_idx)`` for AWR, and/or
     mix in ``ASAMRPerturbationMixin`` for ASAMR expert perturbation,
  3. wire the forward pass and register the resulting ForCausalLM in
     ``Model/<arch>/__init__.py`` (MODEL_REGISTRY).

The reference, fully-wired implementation lives in ``Model/ds_v2_lite/`` and is
behaviorally identical to these cores.

Requirements on the host MoE module / experts:
  - ``self.experts`` is an iterable of expert modules, each exposing
    ``gate_proj`` / ``up_proj`` / ``down_proj`` (plain Linear or PEFT LoRA).
  - the config exposes the AWR / ASAMR attributes documented in the configs.
"""
from .awr import AdaptiveWeightRouter
from .asamr import ASAMRPerturbationMixin, compute_weighted_expert_params
from .lora_eff import get_expert_params_eff, get_linear_weight_eff
from .moe_metrics import MoEMetricsLogger, compute_maxvio_global, install_router_stats_hooks

__all__ = [
    "AdaptiveWeightRouter",
    "ASAMRPerturbationMixin",
    "compute_weighted_expert_params",
    "get_expert_params_eff",
    "get_linear_weight_eff",
    "MoEMetricsLogger",
    "compute_maxvio_global",
    "install_router_stats_hooks",
]
