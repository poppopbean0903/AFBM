# coding=utf-8
"""WikiText PPL eval with sample-level DP."""
from __future__ import annotations

import math
import os
import sys
from typing import Any, Dict, Optional

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, DataCollatorForLanguageModeling

AFBM_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
if AFBM_ROOT not in sys.path:
    sys.path.insert(0, AFBM_ROOT)

from Investigation.npu_compat import enable_npu_compat

enable_npu_compat()

from Investigation.eval.dist_utils import (
    dist_info,
    get_accelerator,
    reduce_weighted_loss,
    shard_dataset,
)
from Investigation.eval.merge_stats import merge_routing_stats
from Investigation.intervention import RoutingInterventionConfig, apply_routing_intervention
from Investigation.stats import RoutingStatsCollector


def load_model(model_path: str, device: str):
    from transformers import AutoModelForCausalLM

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
    )
    model = model.to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model


def forward_for_loss(model, batch: Dict[str, torch.Tensor]):
    return model(**batch, use_cache=False)


def run_ppl_eval(
    model_path: str,
    cfg: RoutingInterventionConfig,
    max_samples: int = 500,
    max_length: int = 512,
    batch_size: int = 1,
    stats: Optional[RoutingStatsCollector] = None,
) -> Dict[str, Any]:
    acc = get_accelerator()
    rank, world_size, is_main = dist_info(acc)
    device = str(acc.device)

    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token

    from datasets import load_dataset

    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))
    ds = ds.filter(lambda x: len(x["text"].strip()) > 0)
    ds = ds.map(
        lambda ex: tokenizer(ex["text"], truncation=True, max_length=max_length),
        batched=True,
        remove_columns=ds.column_names,
    )
    ds = shard_dataset(ds, rank, world_size)

    if len(ds) == 0:
        loss_sum, n_tokens = 0.0, 0
        if stats is None:
            stats = RoutingStatsCollector()
        local_stats = stats.summarize()
    else:
        model = load_model(model_path, device)
        if stats is None:
            stats = RoutingStatsCollector()
        if cfg.routing_mode != "baseline":
            os.environ.setdefault("INVESTIGATION_MODEL_PATH", model_path)
            from Investigation.calibration import build_subspaces_for_cfg
            subs = build_subspaces_for_cfg(model, tokenizer, device, cfg)
            apply_routing_intervention(model, cfg, stats=stats, subspaces=subs)

        collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False, return_tensors="pt")
        loader = DataLoader(ds, batch_size=batch_size, collate_fn=collator, shuffle=False)

        loss_sum = 0.0
        n_tokens = 0
        model.eval()
        with torch.no_grad():
            for batch in loader:
                batch = {k: v.to(device) for k, v in batch.items()}
                out = forward_for_loss(model, batch)
                labels = batch.get("labels", batch["input_ids"])
                loss = out.loss.float().item()
                nt = (labels != tokenizer.pad_token_id).sum().item()
                loss_sum += loss * nt
                n_tokens += nt
        local_stats = stats.summarize()

    loss_sum, n_tokens = reduce_weighted_loss(acc, loss_sum, n_tokens)
    nll = loss_sum / max(n_tokens, 1)
    ppl = math.exp(min(nll, 20))

    from Investigation.eval.dist_utils import all_gather_object

    merged_stats = merge_routing_stats(all_gather_object(acc, local_stats))

    result = {
        "dataset": "wikitext",
        "nll": nll,
        "ppl": ppl,
        "sample_count": n_tokens,
        "num_devices": world_size,
        **{k: v for k, v in merged_stats.items() if not str(k).startswith("_")},
    }
    if is_main:
        print(f"[ppl] rank0 nll={nll:.4f} ppl={ppl:.2f} tokens={n_tokens} devices={world_size}")
    return result
