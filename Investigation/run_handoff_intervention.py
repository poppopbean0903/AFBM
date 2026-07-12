#!/usr/bin/env python3
# coding=utf-8
"""Causal validation of next-layer router control hand-off signals."""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, Iterable, List

import torch
import torch.nn.functional as F

AFBM_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if AFBM_ROOT not in sys.path:
    sys.path.insert(0, AFBM_ROOT)

from Investigation.npu_compat import enable_npu_compat

enable_npu_compat()

from Investigation.handoff_adapters import MoEHandoffAdapter
from Investigation.handoff_core import (
    INTERVENTIONS,
    SKIP_INTERVENTION,
    WEIGHT_POLICIES,
    InterventionInputs,
    ShardedInterventionWriter,
    build_intervention,
    compute_control_metrics,
    json_dumps_list,
    prepare_weights,
)


def parse_args():
    p = argparse.ArgumentParser(description="Token-local cross-layer MoE control hand-off interventions")
    p.add_argument("--model_path", required=True)
    p.add_argument("--output_dir", default="Investigation/results/causal_validation_of_control_signal")
    p.add_argument("--run_id", default="", help="default: timestamped smoke/full run id")
    p.add_argument("--layers", default="auto", help="auto, comma list, or ranges like 4,8-12")
    p.add_argument("--max_samples", type=int, default=10)
    p.add_argument("--max_length", type=int, default=128)
    p.add_argument("--max_tokens", type=int, default=64, help="total sampled token positions across samples; 0=all")
    p.add_argument("--top_k", type=int, default=0, help="0=use model gate top_k")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--interventions", default=",".join(INTERVENTIONS))
    p.add_argument("--weight_policies", default="native_mass")
    p.add_argument("--shard_size", type=int, default=20000)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--skip_analysis", action="store_true")
    p.add_argument("--estimate_full_samples", type=int, default=500)
    p.add_argument("--estimate_full_max_tokens", type=int, default=0, help="0=use max_length-1")
    p.add_argument("--device", default="", help="default: accelerator device")
    return p.parse_args()


def _device(args) -> str:
    if args.device:
        return args.device
    from Investigation.eval.dist_utils import get_accelerator

    return str(get_accelerator().device)


def _load_model_and_tokenizer(model_path: str, device: str):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        torch_dtype=torch.bfloat16,
        attn_implementation="eager",
    ).to(device)
    model.eval()
    for p in model.parameters():
        p.requires_grad = False
    return model, tok


def _parse_layers(spec: str, adapter: MoEHandoffAdapter) -> List[int]:
    valid = [l for l in adapter.moe_layers if adapter.next_moe_layer(l) is not None]
    if spec == "auto":
        return valid
    wanted = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            wanted.update(range(int(a), int(b) + 1))
        else:
            wanted.add(int(part))
    return [l for l in valid if l in wanted]


def _split_csv(spec: str, allowed: Iterable[str]) -> List[str]:
    allowed_set = set(allowed)
    out = [x.strip() for x in spec.split(",") if x.strip()]
    bad = [x for x in out if x not in allowed_set]
    if bad:
        raise ValueError(f"unknown values {bad}; allowed={sorted(allowed_set)}")
    return out


def _token_loss(logits: torch.Tensor, input_ids: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[0, :-1].float()
    shift_labels = input_ids[0, 1:]
    return F.cross_entropy(shift_logits, shift_labels, reduction="none")


def _forward_capture(model, adapter: MoEHandoffAdapter, input_ids: torch.Tensor, capture_layers=None):
    with adapter.capture_moe_inputs(capture_layers, cpu=True) as captured:
        out = model(input_ids=input_ids, use_cache=False)
    return out, captured


def _row_base(args, sample_id: int, pos: int, token_id: int, layer: int, next_layer: int, intervention: str, policy: str):
    return {
        "model": os.path.basename(os.path.abspath(args.model_path.rstrip("/"))),
        "sample_id": int(sample_id),
        "pos": int(pos),
        "token_id": int(token_id),
        "layer": int(layer),
        "next_moe_layer": int(next_layer),
        "intervention": intervention,
        "weight_policy": policy,
    }


def _metrics_payload(metrics: Dict, keep_vectors: bool = False) -> Dict:
    out = {k: v for k, v in metrics.items() if not torch.is_tensor(v)}
    if keep_vectors:
        for key in ("z_i", "z_star"):
            out[f"next_router_{key}"] = json_dumps_list(metrics[key].tolist())
        out["next_router_probs_i"] = json_dumps_list(torch.softmax(metrics["z_i"].float(), dim=-1).tolist())
        out["next_router_probs_star"] = json_dumps_list(torch.softmax(metrics["z_star"].float(), dim=-1).tolist())
    return out


def _write_meta(run_dir: Path, args, layers: List[int], interventions: List[str], policies: List[str], adapter: MoEHandoffAdapter):
    meta = {
        "args": vars(args),
        "model_path": os.path.abspath(args.model_path),
        "moe_layers": adapter.moe_layers,
        "experiment_layers": layers,
        "interventions": interventions,
        "weight_policies": policies,
        "skip_current_moe_semantics": "zero routed expert aggregation for the target token; shared expert is preserved when present",
        "control_note": "control norm is a strength measure, not a synonym for control quality",
    }
    with (run_dir / "run_meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)


def run_experiment(args) -> Path:
    t_start = time.perf_counter()
    run_id = args.run_id or time.strftime(("smoke_" if args.smoke else "run_") + "%Y%m%d_%H%M%S")
    run_dir = Path(args.output_dir) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    dev = _device(args)
    model, tok = _load_model_and_tokenizer(args.model_path, dev)
    adapter = MoEHandoffAdapter(model)
    layers = _parse_layers(args.layers, adapter)
    interventions = _split_csv(args.interventions, INTERVENTIONS)
    policies = _split_csv(args.weight_policies, WEIGHT_POLICIES)
    _write_meta(run_dir, args, layers, interventions, policies, adapter)

    from datasets import load_dataset

    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    if args.max_samples:
        ds = ds.select(range(min(args.max_samples, len(ds))))
    ds = ds.filter(lambda x: len(x["text"].strip()) > 0)
    writer = ShardedInterventionWriter(run_dir, shard_size=args.shard_size)

    n_positions = 0
    n_counterfactual_forwards = 0
    baseline_checks = []
    max_tokens = int(args.max_tokens)
    rng_seed_base = int(args.seed)

    with torch.no_grad():
        for sample_id, ex in enumerate(ds):
            enc = tok(ex["text"], truncation=True, max_length=args.max_length, return_tensors="pt")
            input_ids = enc["input_ids"].to(dev)
            S = int(input_ids.shape[1])
            if S < 2:
                continue

            baseline_out, baseline_capture = _forward_capture(model, adapter, input_ids)
            baseline_loss = _token_loss(baseline_out.logits, input_ids).detach().cpu()
            positions = list(range(S - 1))
            for pos in positions:
                if max_tokens and n_positions >= max_tokens:
                    break
                token_id = int(input_ids[0, pos + 1].item())
                n_positions += 1
                for layer in layers:
                    next_layer = adapter.next_moe_layer(layer)
                    if next_layer is None or layer not in baseline_capture or next_layer not in baseline_capture:
                        continue
                    h_l = baseline_capture[layer][0, pos].to(dev)
                    x_star = baseline_capture[next_layer][0, pos].to(dev)
                    state = adapter.router_state(layer, h_l)
                    top_k = int(args.top_k or state.topk_idx.numel())
                    original_experts = [int(x) for x in state.topk_idx.detach().cpu().tolist()]
                    original_weights = state.topk_weight.to(dev)
                    original_outputs = []
                    for eid, weight in zip(original_experts, original_weights):
                        eout = adapter.routed_aggregate(layer, h_l, [eid], weight.reshape(1))
                        original_outputs.append(float(eout.float().norm().item()))

                    inputs = InterventionInputs(
                        original_experts=original_experts,
                        ranked_experts=state.ranked_experts,
                        bottom_experts=state.bottom_experts,
                        router_scores=state.scores.detach().cpu(),
                        router_logits=state.logits.detach().cpu(),
                        original_weights=original_weights.detach().cpu(),
                        top_k=top_k,
                        seed=rng_seed_base + sample_id * 1000003 + pos * 9176 + layer,
                    )

                    # c_zero: target token with routed aggregation removed. Shared experts remain.
                    zero_weights = original_weights.new_zeros((0,))
                    t0 = time.perf_counter()
                    with adapter.patch_token_routed_output(layer, pos, [], zero_weights, skip_routed=True):
                        zero_out, zero_capture = _forward_capture(model, adapter, input_ids, [next_layer])
                    n_counterfactual_forwards += 1
                    x_zero = zero_capture[next_layer][0, pos].to(dev)
                    zero_loss = _token_loss(zero_out.logits, input_ids).detach().cpu()[pos]
                    zero_metrics = compute_control_metrics(
                        x_i=x_zero,
                        x_star=x_star,
                        x_zero=x_zero,
                        router_weight=adapter.router_weight(next_layer),
                        top_k=top_k,
                    )
                    zero_row = _row_base(args, sample_id, pos, token_id, layer, next_layer, SKIP_INTERVENTION, "native_mass")
                    zero_row.update(_metrics_payload(zero_metrics, keep_vectors=False))
                    zero_row.update({
                        "original_experts": json_dumps_list(original_experts),
                        "new_experts": json_dumps_list([]),
                        "original_weights": json_dumps_list(original_weights.detach().cpu().tolist()),
                        "new_weights": json_dumps_list([]),
                        "original_expert_output_norms": json_dumps_list(original_outputs),
                        "L_star": float(baseline_loss[pos].item()),
                        "L_i": float(zero_loss.item()),
                        "delta_token_loss": float(zero_loss.item() - baseline_loss[pos].item()),
                        "runtime_sec": time.perf_counter() - t0,
                    })
                    writer.add(zero_row)

                    for policy in policies:
                        for intervention in interventions:
                            spec = build_intervention(intervention, inputs)
                            weights = prepare_weights(
                                spec.experts,
                                inputs,
                                policy,
                                routed_scaling_factor=adapter.routed_scaling_factor(layer),
                            ).to(dev)
                            t0 = time.perf_counter()
                            with adapter.patch_token_routed_output(layer, pos, spec.experts, weights):
                                out_i, cap_i = _forward_capture(model, adapter, input_ids, [next_layer])
                            n_counterfactual_forwards += 1
                            loss_i = _token_loss(out_i.logits, input_ids).detach().cpu()[pos]
                            x_i = cap_i[next_layer][0, pos].to(dev)
                            metrics = compute_control_metrics(
                                x_i=x_i,
                                x_star=x_star,
                                x_zero=x_zero,
                                router_weight=adapter.router_weight(next_layer),
                                top_k=top_k,
                            )
                            row = _row_base(args, sample_id, pos, token_id, layer, next_layer, intervention, policy)
                            row.update(_metrics_payload(metrics, keep_vectors=args.smoke))
                            row.update({
                                "original_experts": json_dumps_list(original_experts),
                                "new_experts": json_dumps_list(spec.experts),
                                "original_weights": json_dumps_list(original_weights.detach().cpu().tolist()),
                                "new_weights": json_dumps_list(weights.detach().cpu().tolist()),
                                "original_expert_ranking": json_dumps_list(state.ranked_experts),
                                "original_expert_output_norms": json_dumps_list(original_outputs),
                                "L_star": float(baseline_loss[pos].item()),
                                "L_i": float(loss_i.item()),
                                "delta_token_loss": float(loss_i.item() - baseline_loss[pos].item()),
                                "runtime_sec": time.perf_counter() - t0,
                            })
                            writer.add(row)
                            if intervention == "baseline_topk" and policy == "native_mass":
                                baseline_checks.append(abs(float(loss_i.item() - baseline_loss[pos].item())))
                if max_tokens and n_positions >= max_tokens:
                    break
            if max_tokens and n_positions >= max_tokens:
                break

    writer.flush_all()
    elapsed = time.perf_counter() - t_start
    summary = {
        "run_dir": str(run_dir),
        "elapsed_sec": elapsed,
        "sampled_token_positions": n_positions,
        "counterfactual_forwards": n_counterfactual_forwards,
        "sec_per_counterfactual_forward": elapsed / max(n_counterfactual_forwards, 1),
        "baseline_topk_native_max_abs_delta_loss": max(baseline_checks) if baseline_checks else None,
    }
    full_tokens = args.estimate_full_max_tokens or max(1, args.max_length - 1)
    per_token_layer_forwards = 1 + len(interventions) * len(policies)
    full_units = args.estimate_full_samples * full_tokens * max(len(layers), 1) * per_token_layer_forwards
    summary["estimated_full_runtime_sec"] = summary["sec_per_counterfactual_forward"] * full_units
    with (run_dir / "runtime_summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

    if not args.skip_analysis:
        from Investigation.analyze_handoff import run_analysis

        run_analysis(str(run_dir), str(run_dir / "analysis"), seed=args.seed)
    return run_dir


def main():
    args = parse_args()
    run_experiment(args)


if __name__ == "__main__":
    main()
