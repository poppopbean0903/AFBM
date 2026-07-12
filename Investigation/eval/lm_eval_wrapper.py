# coding=utf-8
"""lm_eval HFLM wrapper with routing intervention."""
from __future__ import annotations

import json
import os
import sys
from typing import Optional

import torch
import transformers

AFBM_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if AFBM_ROOT not in sys.path:
    sys.path.insert(0, AFBM_ROOT)

from Investigation.npu_compat import enable_npu_compat

enable_npu_compat()

from Investigation.intervention import RoutingInterventionConfig, apply_routing_intervention
from Investigation.stats import RoutingStatsCollector

_REGISTERED = False
_GLOBAL_CFG: Optional[RoutingInterventionConfig] = None
_GLOBAL_STATS: Optional[RoutingStatsCollector] = None


def set_intervention_config(cfg: RoutingInterventionConfig, stats: Optional[RoutingStatsCollector] = None):
    global _GLOBAL_CFG, _GLOBAL_STATS
    _GLOBAL_CFG = cfg
    _GLOBAL_STATS = stats or RoutingStatsCollector()


def get_global_stats() -> Optional[RoutingStatsCollector]:
    return _GLOBAL_STATS


def register_lm_eval_model():
    global _REGISTERED
    if _REGISTERED:
        return
    from lm_eval.api.registry import register_model
    from lm_eval.models.huggingface import HFLM

    @register_model("ds_v2_intervention")
    class DeepSeekV2InterventionLM(HFLM):
        def __init__(self, pretrained: str, **kwargs):
            kwargs.setdefault("trust_remote_code", True)
            kwargs.setdefault("attn_implementation", "eager")
            os.environ.setdefault("INVESTIGATION_MODEL_PATH", pretrained)
            super().__init__(pretrained=pretrained, **kwargs)
            if _GLOBAL_CFG is not None and _GLOBAL_CFG.routing_mode != "baseline":
                from Investigation.calibration import build_subspaces_for_cfg
                dev = next(self._model.parameters()).device
                subs = build_subspaces_for_cfg(self._model, self.tokenizer, dev, _GLOBAL_CFG)
                apply_routing_intervention(self._model, _GLOBAL_CFG, stats=_GLOBAL_STATS, subspaces=subs)

    _REGISTERED = True


def task_eval_limit(task: str, limit: int | None) -> int | None:
    """MMLU is a 57-subtask group; scale down limit to keep eval tractable."""
    if limit is None:
        return None
    if task.strip().lower() == "mmlu":
        return max(1, limit // 10)
    return limit


def run_lm_eval(
    model_path: str,
    tasks: str,
    cfg: RoutingInterventionConfig,
    num_fewshot: int = 5,
    batch_size: int = 1,
    limit: Optional[int] = None,
    output_path: Optional[str] = None,
    device: Optional[str] = None,
    stats: Optional[RoutingStatsCollector] = None,
) -> dict:
    register_lm_eval_model()
    stats = stats or RoutingStatsCollector()
    set_intervention_config(cfg, stats)

    from lm_eval import evaluator

    task_list = tasks.split(",") if isinstance(tasks, str) else tasks
    eval_limit = task_eval_limit(task_list[0], limit)
    model_args = f"pretrained={model_path},trust_remote_code=True,attn_implementation=eager,dtype=bfloat16"
    results = evaluator.simple_evaluate(
        model="ds_v2_intervention",
        model_args=model_args,
        tasks=task_list,
        num_fewshot=num_fewshot,
        batch_size=batch_size,
        limit=eval_limit,
        device=device,
        confirm_run_unsafe_code=True,
    )

    if output_path and results:
        os.makedirs(output_path, exist_ok=True)
        path = os.path.join(output_path, "lm_eval_results.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)

    return results or {}
