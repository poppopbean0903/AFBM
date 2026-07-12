#!/usr/bin/env python3
# coding=utf-8
"""Task 5: router top-k vs parameter-flow alignment top-k.

This experiment extends the geometry report with expert-id overlap diagnostics and
whole-layer routing counterfactuals. It keeps the original DeepSeek-V2-Lite /
WikiText-2 setup by default.
"""
from __future__ import annotations

import argparse
import contextlib
import glob
import json
import os
import sys
import time
import types
from pathlib import Path
from typing import Iterable, List, Sequence

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

AFBM_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if AFBM_ROOT not in sys.path:
    sys.path.insert(0, AFBM_ROOT)
INVESTIGATION_DIR = Path(__file__).resolve().parent

from Investigation.npu_compat import enable_npu_compat

enable_npu_compat()

from Investigation.calibration import build_or_load_calibration
from Investigation.geom_stats import spearman
from Investigation.run_correlation import ShardWriter
from Investigation.subspace import SubspaceCache, subspace_score
from Investigation.task5_alignment import (
    alpha_blend_topk,
    conditional_trigger_mask,
    greedy_span_topk,
    keep_topn_plus_pf_tail,
    row_alignment_scores,
    rowwise_spearman,
    rowwise_topk_overlap,
    selected_subspace_scores,
    swap_low_router_with_pf,
)


EPS = 1e-8
PROTOTYPE_TAG = {
    "parameter_flow": "pf",
    "activation_centroid": "ac",
    "router_visible": "rv",
    "expert_pca": "pc",
}

PLAN_TEXT = """# Task 5 Plan: router top-k vs parameter-flow alignment top-k

## Objective

检验“越对齐越擅长”是否需要改写为：`parameter_flow` 全专家对齐高更像 token 的专家需求/困难强度；真正决定低 loss 的，是实际 router top-k 是否覆盖这些 PF 对齐方向。

## Offline Diagnostics

1. 对每个 token、每个 MoE layer 计算：
   - `RouterTopK`: 模型 gate 实际选中的 top-6 experts。
   - `AlignTopK(row)`: 按 PF row squared-cosine alignment 选出的 top-6 experts。
   - `AlignTopK(greedy)`: 贪心最大化 PF selected span coverage 的 top-6 experts，默认只在 L19/L23 计算。
2. 对每个 token-layer 记录：
   - `overlap_count = |RouterTopK ∩ AlignTopK|`。
   - `jaccard`。
   - `rank_corr = Spearman(router_scores, align_scores)`。
   - router-selected 与 alignment-selected 的 PF coverage/missing。
   - `coverage_gain = coverage(AlignTopK) - coverage(RouterTopK)`。
   - `missing_reduction = missing(RouterTopK) - missing(AlignTopK)`。
3. 分析：
   - 按 layer 看 overlap/rank_corr/coverage_gain 与 loss 的 Spearman。
   - 按 overlap_count 看 token mean loss 和 accuracy。
   - 按 loss quartile 看 overlap_count 分布。
   - 在固定 PF global quartile 内看 overlap_count 与 loss 的关系。

## Counterfactuals / Task 5b

在深层 L19/L23 做整层 routing counterfactual：

1. `replace_row_topk`: 将该层所有 token 的 routed experts 替换为 PF row alignment top-6。
2. `add_row_top3`: 保留原 router top-6，再加入 PF alignment 最高的 3 个未选专家。
3. `keep_top3_plus_pf_tail`: 只对 low-overlap/high-missing/uncertain token 触发，固定 router top3，在 router top-m 候选内用 PF alignment 填充 tail。
4. `swap1` / `swap2`: 只对触发 token 替换 router tail 1/2 个专家，候选限制在 router top-m。
5. `alpha_blend_X`: 只对触发 token 在 router top-m 候选内按 router logit 与 PF score 的 row-zscore blend 选 top-k。
6. 对每个 intervention 运行 `native_mass` 与 `renormalized` 两种权重策略。
7. 记录每个 token 的 `delta_loss = L_cf - L_base`、true-token logit、margin、entropy、KL，并按 offline overlap/missing/loss quartile 分组。

## Interpretation

若 high-loss/high-missing token 系统性低 overlap，并且 constrained PF rerank/swap/blend 只在这些 token 上降低 loss 或相对更少伤害，支持“coverage 不足/专家错配”解释。若 coverage gain 离线明显但受约束干预仍不改善，则 PF missing 更可能是困难 marker，而不是可修复的 routing 缺陷。
"""


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", default="/home/ma-user/work/cxw/model_ckpt/DeepSeek-V2-Lite")
    p.add_argument("--output_dir", default=str(INVESTIGATION_DIR / "results/exp_geom/task5"))
    p.add_argument("--plots_dir", default=str(INVESTIGATION_DIR / "results/exp_geom/plots"))
    p.add_argument("--calib_dir", default=str(INVESTIGATION_DIR / "results/sweep"))
    p.add_argument("--calib_file", default="")
    p.add_argument("--max_samples", type=int, default=500)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--calib_samples", type=int, default=500)
    p.add_argument("--top_k", type=int, default=6)
    p.add_argument("--layers", default="auto")
    p.add_argument("--greedy_layers", default="19,23")
    p.add_argument("--counterfactual_layers", default="19,23")
    p.add_argument("--counterfactual_interventions", default="replace_row_topk,add_row_top3,keep_top3_plus_pf_tail,swap1,swap2,alpha_blend_0.1,alpha_blend_0.2")
    p.add_argument("--weight_policies", default="native_mass,renormalized")
    p.add_argument("--router_candidate_m", type=int, default=16)
    p.add_argument("--trigger_overlap_threshold", type=float, default=1.0)
    p.add_argument("--trigger_missing_quantile", type=float, default=0.75)
    p.add_argument("--trigger_entropy_quantile", type=float, default=0.75)
    p.add_argument("--trigger_margin_quantile", type=float, default=0.25)
    p.add_argument("--skip_distribution_metrics", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--shard_size", type=int, default=100000)
    p.add_argument("--skip_offline", action="store_true")
    p.add_argument("--skip_counterfactual", action="store_true")
    p.add_argument("--skip_analysis", action="store_true")
    p.add_argument("--force_calib", action="store_true")
    p.add_argument("--prototype", default="parameter_flow",
                   choices=("parameter_flow", "activation_centroid", "router_visible", "expert_pca"))
    p.add_argument("--device", default="")
    return p.parse_args()


def _proto_prefix(prototype: str) -> str:
    return PROTOTYPE_TAG[prototype]


def _device(args) -> str:
    if args.device:
        return args.device
    from Investigation.eval.dist_utils import get_accelerator, local_device, device_type

    if device_type() == "npu":
        return local_device(0)
    return str(get_accelerator().device)


def _parse_int_list(spec: str, valid: Sequence[int] | None = None) -> List[int]:
    if spec == "auto":
        return list(valid or [])
    out = []
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    if valid is not None:
        valid_set = set(valid)
        out = [x for x in out if x in valid_set]
    return sorted(dict.fromkeys(out))


def _split_csv(spec: str) -> List[str]:
    return [x.strip() for x in spec.split(",") if x.strip()]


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


def _load_dataset(max_samples: int):
    from datasets import load_dataset

    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))
    return ds.filter(lambda x: len(x["text"].strip()) > 0)


def _capture_moe_inputs(model, layers: Iterable[int]):
    captured = {}
    handles = []
    decoder_layers = model.model.layers if hasattr(model, "model") else model.layers

    def make_hook(idx):
        def pre_hook(_module, inp):
            captured[idx] = inp[0].detach()
        return pre_hook

    for idx in layers:
        handles.append(decoder_layers[idx].mlp.register_forward_pre_hook(make_hook(idx)))
    return captured, handles


def _token_loss_and_correct(logits: torch.Tensor, input_ids: torch.Tensor):
    shift_logits = logits[0, :-1].float()
    shift_labels = input_ids[0, 1:]
    loss = F.cross_entropy(shift_logits, shift_labels, reduction="none")
    correct = (shift_logits.argmax(dim=-1) == shift_labels).long()
    return loss, correct, shift_labels


def _router_batch(moe, h: torch.Tensor):
    gate_out = moe.gate(h.reshape(1, h.shape[0], h.shape[1]).to(next(moe.parameters()).device))
    topk_idx = gate_out[0].reshape(h.shape[0], -1).detach()
    topk_weight = gate_out[1].reshape(h.shape[0], -1).detach()
    logits = F.linear(h.float(), moe.gate.weight.detach().float().to(h.device), None)
    scores = torch.softmax(logits, dim=-1)
    return topk_idx.long(), topk_weight, logits, scores


def _topk_not_in(scores: torch.Tensor, exclude_idx: torch.Tensor, n: int) -> torch.Tensor:
    if n <= 0:
        return torch.empty(scores.shape[0], 0, device=scores.device, dtype=torch.long)
    masked = scores.clone()
    masked.scatter_(1, exclude_idx.long(), -1.0)
    k = min(int(n), scores.shape[1])
    return torch.topk(masked, k=k, dim=-1, sorted=False).indices.long()


def _clear_shards(path: Path):
    path.mkdir(parents=True, exist_ok=True)
    for pattern in ("shard_*.parquet", "shard_*.csv"):
        for file in path.glob(pattern):
            file.unlink()


def _make_offline_columns(prefix: str) -> List[str]:
    return [
        "seq_id", "pos", "token_id", "loss", "correct", "layer", "selector",
        "overlap_count", "jaccard", "rank_corr", f"{prefix}_global",
        f"router_selected_{prefix}", f"align_selected_{prefix}",
        "router_coverage", "align_coverage",
        "router_missing", "align_missing",
        "coverage_gain", "missing_reduction",
        "router_rank", "align_rank",
    ]


def _add_selector_rows(
    writer: ShardWriter,
    seq_id: int,
    shift_labels: torch.Tensor,
    loss: torch.Tensor,
    correct: torch.Tensor,
    layer: int,
    selector: str,
    router_topk: torch.Tensor,
    align_topk: torch.Tensor,
    router_scores: torch.Tensor,
    align_scores: torch.Tensor,
    h: torch.Tensor,
    rows_proto: torch.Tensor,
    q_proto: torch.Tensor,
    prefix: str,
):
    proto_global = subspace_score(h, q_proto)
    router_sel, router_rank = selected_subspace_scores(h, rows_proto, router_topk)
    align_sel, align_rank = selected_subspace_scores(h, rows_proto, align_topk)
    overlap, jaccard = rowwise_topk_overlap(router_topk, align_topk)
    rank_corr = rowwise_spearman(router_scores, align_scores)
    router_cov = router_sel / (proto_global + EPS)
    align_cov = align_sel / (proto_global + EPS)
    router_missing = proto_global - router_sel
    align_missing = proto_global - align_sel
    coverage_gain = align_cov - router_cov
    missing_reduction = router_missing - align_missing

    for t in range(h.shape[0]):
        writer.add({
            "seq_id": int(seq_id),
            "pos": int(t),
            "token_id": int(shift_labels[t].item()),
            "loss": float(loss[t].item()),
            "correct": int(correct[t].item()),
            "layer": int(layer),
            "selector": selector,
            "overlap_count": int(overlap[t].item()),
            "jaccard": float(jaccard[t].item()),
            "rank_corr": float(rank_corr[t].item()),
            f"{prefix}_global": float(proto_global[t].item()),
            f"router_selected_{prefix}": float(router_sel[t].item()),
            f"align_selected_{prefix}": float(align_sel[t].item()),
            "router_coverage": float(router_cov[t].item()),
            "align_coverage": float(align_cov[t].item()),
            "router_missing": float(router_missing[t].item()),
            "align_missing": float(align_missing[t].item()),
            "coverage_gain": float(coverage_gain[t].item()),
            "missing_reduction": float(missing_reduction[t].item()),
            "router_rank": int(router_rank[t].item()),
            "align_rank": int(align_rank[t].item()),
        })


def run_offline(args, model, tok, subspaces, layers: List[int], greedy_layers: List[int], device: str):
    prefix = _proto_prefix(args.prototype)
    out_dir = Path(args.output_dir)
    offline_dir = out_dir / "offline"
    _clear_shards(offline_dir)
    writer = ShardWriter(str(offline_dir), args.shard_size, _make_offline_columns(prefix))
    ds = _load_dataset(args.max_samples)
    decoder_layers = model.model.layers if hasattr(model, "model") else model.layers
    n_tokens = 0
    t_start = time.perf_counter()

    with torch.no_grad():
        for seq_id, ex in enumerate(ds):
            enc = tok(ex["text"], truncation=True, max_length=args.max_length, return_tensors="pt")
            input_ids = enc["input_ids"].to(device)
            if input_ids.shape[1] < 2:
                continue
            captured, handles = _capture_moe_inputs(model, layers)
            out = model(input_ids=input_ids, use_cache=False)
            for hd in handles:
                hd.remove()
            loss, correct, shift_labels = _token_loss_and_correct(out.logits, input_ids)
            T = int(input_ids.shape[1] - 1)
            n_tokens += T

            for layer in layers:
                h = captured[layer][0, :-1].float()
                ls = subspaces.get(layer)
                rows_proto = ls.A[args.prototype].to(h.device)
                q_proto = ls.Q[args.prototype].to(h.device)
                moe = decoder_layers[layer].mlp
                router_topk, _router_weight, router_logits, router_scores = _router_batch(moe, h)
                k = min(args.top_k, rows_proto.shape[0])
                align_scores = row_alignment_scores(h, rows_proto)
                row_topk = torch.topk(align_scores, k=k, dim=-1, sorted=False).indices.long()
                _add_selector_rows(
                    writer, seq_id, shift_labels, loss, correct, layer, "row",
                    router_topk[:, :k], row_topk, router_scores, align_scores, h, rows_proto, q_proto, prefix,
                )
                if layer in greedy_layers:
                    greedy_topk = greedy_span_topk(h, rows_proto, k=k)
                    _add_selector_rows(
                        writer, seq_id, shift_labels, loss, correct, layer, "greedy",
                        router_topk[:, :k], greedy_topk, router_scores, align_scores, h, rows_proto, q_proto, prefix,
                    )
            if (seq_id + 1) % 25 == 0:
                print(f"[task5/offline] seq={seq_id + 1} tokens={n_tokens} elapsed={time.perf_counter() - t_start:.1f}s")
    writer.flush()
    return offline_dir


def _selected_weights(
    logits: torch.Tensor,
    scores: torch.Tensor,
    idx: torch.Tensor,
    gate,
    weight_policy: str,
) -> torch.Tensor:
    norm_topk_prob = bool(getattr(gate, "norm_topk_prob", False))
    scale = float(getattr(gate, "routed_scaling_factor", 1.0))
    if weight_policy == "renormalized":
        w = torch.softmax(logits.gather(1, idx.long()), dim=-1)
        if not norm_topk_prob:
            w = w * scale
        return w
    if weight_policy != "native_mass":
        raise ValueError(f"unknown weight_policy: {weight_policy}")
    w = scores.gather(1, idx.long())
    if norm_topk_prob and w.shape[1] > 1:
        w = w / w.sum(dim=-1, keepdim=True).clamp(min=1e-20)
    else:
        w = w * scale
    return w


def _router_uncertainty(scores: torch.Tensor, eps: float = EPS):
    probs = scores.float().clamp(min=eps)
    entropy = -(probs * probs.log()).sum(dim=-1)
    top2 = torch.topk(scores.float(), k=min(2, scores.shape[1]), dim=-1, sorted=True).values
    if top2.shape[1] == 1:
        margin = top2[:, 0]
    else:
        margin = top2[:, 0] - top2[:, 1]
    return entropy, margin


def _quantile_value(x: torch.Tensor, q: float) -> float:
    return float(torch.quantile(x.float(), float(q)).item())


def _parse_alpha(mode: str) -> float:
    if mode == "alpha_blend":
        return 0.1
    try:
        return float(mode.rsplit("_", 1)[1])
    except Exception as exc:
        raise ValueError(f"invalid alpha_blend intervention: {mode}") from exc


def _build_cf_indices(
    mode: str,
    h_flat: torch.Tensor,
    rows_pf: torch.Tensor,
    q_pf: torch.Tensor,
    router_topk: torch.Tensor,
    router_logits: torch.Tensor,
    router_scores: torch.Tensor,
    k: int,
    candidate_m: int,
    args,
):
    align_scores = row_alignment_scores(h_flat, rows_pf)
    if mode == "replace_row_topk":
        idx = torch.topk(align_scores, k=k, dim=-1, sorted=False).indices.long()
        triggered = torch.ones(h_flat.shape[0], device=h_flat.device, dtype=torch.bool)
        return idx, triggered, align_scores, None
    if mode == "add_row_top3":
        extra = _topk_not_in(align_scores, router_topk[:, :k], n=min(3, rows_pf.shape[0] - k))
        idx = torch.cat([router_topk[:, :k].long(), extra.long()], dim=1)
        triggered = torch.ones(h_flat.shape[0], device=h_flat.device, dtype=torch.bool)
        return idx, triggered, align_scores, None
    topm = min(max(int(candidate_m), k), router_logits.shape[1])
    router_candidates = torch.topk(router_logits.float(), k=topm, dim=-1, sorted=True).indices.long()
    if mode == "keep_top3_plus_pf_tail":
        proposed = keep_topn_plus_pf_tail(router_topk[:, :k], router_candidates, align_scores, k=k, keep_n=3)
    elif mode == "swap1":
        proposed = swap_low_router_with_pf(router_topk[:, :k], router_candidates, align_scores, k=k, n_swap=1)
    elif mode == "swap2":
        proposed = swap_low_router_with_pf(router_topk[:, :k], router_candidates, align_scores, k=k, n_swap=2)
    elif mode.startswith("alpha_blend"):
        proposed = alpha_blend_topk(router_candidates, router_logits, align_scores, k=k, alpha=_parse_alpha(mode))
    else:
        raise ValueError(f"unknown counterfactual intervention: {mode}")

    pf_global = subspace_score(h_flat, q_pf)
    router_sel, _ = selected_subspace_scores(h_flat, rows_pf, router_topk[:, :k])
    router_missing = pf_global - router_sel
    row_topk = torch.topk(align_scores, k=k, dim=-1, sorted=False).indices.long()
    overlap, _ = rowwise_topk_overlap(router_topk[:, :k], row_topk)
    entropy, margin = _router_uncertainty(router_scores)
    triggered = conditional_trigger_mask(
        overlap,
        router_missing,
        entropy,
        margin,
        overlap_threshold=args.trigger_overlap_threshold,
        missing_threshold=_quantile_value(router_missing, args.trigger_missing_quantile),
        entropy_threshold=_quantile_value(entropy, args.trigger_entropy_quantile),
        margin_threshold=_quantile_value(margin, args.trigger_margin_quantile),
    )
    base = router_topk[:, :k].long()
    idx = torch.where(triggered.unsqueeze(1), proposed.long(), base)
    diagnostics = {
        "overlap_count": overlap.detach(),
        "router_missing": router_missing.detach(),
        "router_entropy": entropy.detach(),
        "router_margin": margin.detach(),
    }
    return idx, triggered, align_scores, diagnostics


@contextlib.contextmanager
def patch_alignment_routing(
    model,
    layer_idx: int,
    rows_pf: torch.Tensor,
    q_pf: torch.Tensor,
    mode: str,
    top_k: int,
    weight_policy: str,
    candidate_m: int,
    args,
    stats_sink: dict | None = None,
):
    layers = model.model.layers if hasattr(model, "model") else model.layers
    layer = layers[layer_idx]
    original_forward = layer.forward

    def patched_forward(
        self_layer,
        hidden_states,
        attention_mask=None,
        position_ids=None,
        past_key_value=None,
        output_attentions=False,
        use_cache=False,
        **kwargs,
    ):
        residual = hidden_states
        hs = self_layer.input_layernorm(hidden_states)
        attn_out, self_attn_weights, present_key_value = self_layer.self_attn(
            hidden_states=hs,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_value=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            **kwargs,
        )
        hidden_after_attn = residual + attn_out
        residual = hidden_after_attn
        moe_input = self_layer.post_attention_layernorm(hidden_after_attn)
        B, S, D = moe_input.shape
        if B != 1:
            raise ValueError("Task5 counterfactual currently expects batch_size=1")
        h_flat = moe_input.reshape(-1, D)
        moe = self_layer.mlp
        router_topk, _router_weight, logits, scores = _router_batch(moe, h_flat.float())
        idx, triggered, _align_scores, diagnostics = _build_cf_indices(
            mode,
            h_flat.float(),
            rows_pf.to(h_flat.device),
            q_pf.to(h_flat.device),
            router_topk,
            logits,
            scores,
            min(top_k, router_topk.shape[1]),
            candidate_m,
            args,
        )
        if stats_sink is not None:
            stats_sink["triggered"] = triggered.detach().cpu()
            if diagnostics is not None:
                for key, value in diagnostics.items():
                    stats_sink[key] = value.detach().cpu()
        weights = _selected_weights(logits, scores, idx, moe.gate, weight_policy).to(dtype=h_flat.dtype)
        y = moe.moe_infer(h_flat, idx, weights).view(B, S, D)
        if getattr(moe.config, "n_shared_experts", None) is not None:
            y = y + moe.shared_experts(moe_input)
        hidden_states_out = residual + y
        outputs = (hidden_states_out,)
        if output_attentions:
            outputs += (self_attn_weights,)
        if use_cache:
            outputs += (present_key_value,)
        return outputs

    layer.forward = types.MethodType(patched_forward, layer)
    try:
        yield
    finally:
        layer.forward = original_forward


def _make_cf_columns() -> List[str]:
    return [
        "seq_id", "pos", "token_id", "layer", "intervention", "weight_policy",
        "loss_base", "loss_cf", "delta_loss", "correct_base", "correct_cf",
        "true_logit_base", "true_logit_cf", "delta_true_logit",
        "margin_base", "margin_cf", "delta_margin",
        "entropy_base", "entropy_cf", "delta_entropy",
        "kl_base_cf", "triggered",
        "overlap_count", "router_missing", "router_entropy", "router_margin",
    ]


def _next_token_distribution_metrics(logits: torch.Tensor, labels: torch.Tensor, include_distribution: bool = True):
    shift_logits = logits[0, :-1].float()
    labels = labels.long()
    true_logit = shift_logits.gather(1, labels.unsqueeze(1)).squeeze(1)
    top2 = torch.topk(shift_logits, k=2, dim=-1, sorted=True)
    top1_val = top2.values[:, 0]
    top2_val = top2.values[:, 1]
    top1_idx = top2.indices[:, 0]
    max_wrong = torch.where(top1_idx == labels, top2_val, top1_val)
    margin = true_logit - max_wrong
    out = {
        "true_logit": true_logit.detach(),
        "margin": margin.detach(),
    }
    if include_distribution:
        log_probs = torch.log_softmax(shift_logits, dim=-1)
        probs = torch.softmax(shift_logits, dim=-1)
        out["entropy"] = (-(probs * log_probs).sum(dim=-1)).detach()
        out["log_probs"] = log_probs.detach()
        out["probs"] = probs.detach()
    else:
        out["entropy"] = torch.full_like(true_logit, float("nan"))
    return out


def run_counterfactual(args, model, tok, subspaces, layers: List[int], device: str):
    cf_dir = Path(args.output_dir) / "counterfactual"
    _clear_shards(cf_dir)
    writer = ShardWriter(str(cf_dir), args.shard_size, _make_cf_columns())
    ds = _load_dataset(args.max_samples)
    interventions = _split_csv(args.counterfactual_interventions)
    policies = _split_csv(args.weight_policies)
    t_start = time.perf_counter()

    with torch.no_grad():
        for seq_id, ex in enumerate(ds):
            enc = tok(ex["text"], truncation=True, max_length=args.max_length, return_tensors="pt")
            input_ids = enc["input_ids"].to(device)
            if input_ids.shape[1] < 2:
                continue
            base_out = model(input_ids=input_ids, use_cache=False)
            base_loss, base_correct, shift_labels = _token_loss_and_correct(base_out.logits, input_ids)
            include_distribution = not args.skip_distribution_metrics
            base_metrics = _next_token_distribution_metrics(base_out.logits, shift_labels, include_distribution)
            for layer in layers:
                rows_proto = subspaces.get(layer).A[args.prototype].to(device)
                q_proto = subspaces.get(layer).Q[args.prototype].to(device)
                for intervention in interventions:
                    for policy in policies:
                        stats = {}
                        with patch_alignment_routing(
                            model,
                            layer,
                            rows_proto,
                            q_proto,
                            intervention,
                            args.top_k,
                            policy,
                            args.router_candidate_m,
                            args,
                            stats_sink=stats,
                        ):
                            cf_out = model(input_ids=input_ids, use_cache=False)
                        cf_loss, cf_correct, _ = _token_loss_and_correct(cf_out.logits, input_ids)
                        cf_metrics = _next_token_distribution_metrics(cf_out.logits, shift_labels, include_distribution)
                        if include_distribution:
                            kl = (
                                base_metrics["probs"]
                                * (base_metrics["log_probs"] - cf_metrics["log_probs"])
                            ).sum(dim=-1)
                        else:
                            kl = torch.full_like(base_loss, float("nan"))
                        triggered = stats.get("triggered")
                        overlap_count = stats.get("overlap_count")
                        router_missing = stats.get("router_missing")
                        router_entropy = stats.get("router_entropy")
                        router_margin = stats.get("router_margin")
                        for t in range(input_ids.shape[1] - 1):
                            trig = bool(triggered[t].item()) if triggered is not None and t < len(triggered) else True
                            writer.add({
                                "seq_id": int(seq_id),
                                "pos": int(t),
                                "token_id": int(shift_labels[t].item()),
                                "layer": int(layer),
                                "intervention": intervention,
                                "weight_policy": policy,
                                "loss_base": float(base_loss[t].item()),
                                "loss_cf": float(cf_loss[t].item()),
                                "delta_loss": float((cf_loss[t] - base_loss[t]).item()),
                                "correct_base": int(base_correct[t].item()),
                                "correct_cf": int(cf_correct[t].item()),
                                "true_logit_base": float(base_metrics["true_logit"][t].item()),
                                "true_logit_cf": float(cf_metrics["true_logit"][t].item()),
                                "delta_true_logit": float((cf_metrics["true_logit"][t] - base_metrics["true_logit"][t]).item()),
                                "margin_base": float(base_metrics["margin"][t].item()),
                                "margin_cf": float(cf_metrics["margin"][t].item()),
                                "delta_margin": float((cf_metrics["margin"][t] - base_metrics["margin"][t]).item()),
                                "entropy_base": float(base_metrics["entropy"][t].item()),
                                "entropy_cf": float(cf_metrics["entropy"][t].item()),
                                "delta_entropy": float((cf_metrics["entropy"][t] - base_metrics["entropy"][t]).item()),
                                "kl_base_cf": float(kl[t].item()),
                                "triggered": int(trig),
                                "overlap_count": float(overlap_count[t].item()) if overlap_count is not None and t < len(overlap_count) else float("nan"),
                                "router_missing": float(router_missing[t].item()) if router_missing is not None and t < len(router_missing) else float("nan"),
                                "router_entropy": float(router_entropy[t].item()) if router_entropy is not None and t < len(router_entropy) else float("nan"),
                                "router_margin": float(router_margin[t].item()) if router_margin is not None and t < len(router_margin) else float("nan"),
                            })
            if (seq_id + 1) % 25 == 0:
                print(f"[task5/cf] seq={seq_id + 1} elapsed={time.perf_counter() - t_start:.1f}s")
    writer.flush()
    return cf_dir


def _load_shards(path: str | Path) -> pd.DataFrame:
    files = sorted(glob.glob(os.path.join(str(path), "shard_*.parquet"))) + sorted(
        glob.glob(os.path.join(str(path), "shard_*.csv"))
    )
    if not files:
        raise FileNotFoundError(f"no shards found under {path}")
    dfs = [pd.read_parquet(f) if f.endswith(".parquet") else pd.read_csv(f) for f in files]
    return pd.concat(dfs, ignore_index=True)


def _loss_quartile(loss: pd.Series) -> pd.Series:
    labels = ["Q1_low", "Q2", "Q3", "Q4_high"]
    return pd.qcut(loss, q=4, labels=labels, duplicates="drop")


def _safe_mean(x):
    return float(np.mean(x)) if len(x) else float("nan")


def _plot_layer_correlations(summary: pd.DataFrame, out_dir: Path):
    row = summary[summary.selector == "row"].sort_values("layer")
    fig, ax = plt.subplots(figsize=(9, 4))
    for col, label in [
        ("spearman_overlap_loss", "overlap vs loss"),
        ("spearman_rank_corr_loss", "rank corr vs loss"),
        ("spearman_coverage_gain_loss", "coverage gain vs loss"),
    ]:
        ax.plot(row.layer, row[col], marker="o", label=label)
    ax.axhline(0, color="k", lw=0.5)
    ax.axvspan(19, 23, alpha=0.12, color="gray")
    ax.set_xlabel("MoE layer")
    ax.set_ylabel("Spearman")
    ax.set_title("Task5 row-alignment diagnostics vs token loss")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(out_dir / "task5_layer_correlations_row.png", dpi=120)
    plt.close(fig)


def _plot_focus_overlap(overlap_loss: pd.DataFrame, out_dir: Path, layers: Sequence[int]):
    for layer in layers:
        for selector in sorted(overlap_loss.selector.unique()):
            sub = overlap_loss[(overlap_loss.layer == layer) & (overlap_loss.selector == selector)].sort_values("overlap_count")
            if sub.empty:
                continue
            fig, ax1 = plt.subplots(figsize=(5.5, 3.8))
            ax1.plot(sub.overlap_count, sub.mean_loss, marker="o", color="#d62728", label="mean loss")
            ax1.set_xlabel("overlap count")
            ax1.set_ylabel("mean NLL", color="#d62728")
            ax2 = ax1.twinx()
            ax2.plot(sub.overlap_count, sub.accuracy, marker="s", color="#1f77b4", label="accuracy")
            ax2.set_ylabel("accuracy", color="#1f77b4")
            ax1.set_title(f"Task5 L{layer} {selector}: overlap vs loss/accuracy")
            fig.tight_layout()
            fig.savefig(out_dir / f"task5_overlap_loss_L{layer}_{selector}.png", dpi=120)
            plt.close(fig)


def _plot_quartile_distributions(qdist: pd.DataFrame, out_dir: Path, layers: Sequence[int]):
    for layer in layers:
        sub = qdist[(qdist.layer == layer) & (qdist.selector == "row")]
        if sub.empty:
            continue
        pivot = sub.pivot_table(index="loss_quartile", columns="overlap_count", values="frac", fill_value=0.0)
        fig, ax = plt.subplots(figsize=(6, 3.8))
        bottom = np.zeros(len(pivot))
        x = np.arange(len(pivot))
        for col in pivot.columns:
            vals = pivot[col].to_numpy()
            ax.bar(x, vals, bottom=bottom, label=str(col))
            bottom += vals
        ax.set_xticks(x)
        ax.set_xticklabels(pivot.index, rotation=0)
        ax.set_ylabel("fraction")
        ax.set_title(f"Task5 L{layer} row: overlap distribution by loss quartile")
        ax.legend(title="overlap", fontsize=7)
        fig.tight_layout()
        fig.savefig(out_dir / f"task5_loss_quartile_overlap_L{layer}_row.png", dpi=120)
        plt.close(fig)


def analyze_task5(args, offline_dir: Path, cf_dir: Path | None, focus_layers: Sequence[int]):
    prefix = _proto_prefix(args.prototype)
    plots_root = Path(args.plots_dir)
    task5_dir = plots_root / ("task5" if prefix == "pf" else f"task5_{prefix}")
    task5_dir.mkdir(parents=True, exist_ok=True)
    (plots_root / "task5_plan.md").write_text(PLAN_TEXT, encoding="utf-8")
    offline = _load_shards(offline_dir)
    offline["loss_quartile"] = _loss_quartile(offline["loss"])
    gcol = f"{prefix}_global"
    offline[f"{prefix}_global_quartile"] = _loss_quartile(offline[gcol])

    summary_rows = []
    for (selector, layer), g in offline.groupby(["selector", "layer"]):
        summary_rows.append({
            "selector": selector,
            "layer": int(layer),
            "count": int(len(g)),
            "mean_overlap": float(g["overlap_count"].mean()),
            "mean_jaccard": float(g["jaccard"].mean()),
            "mean_rank_corr": float(g["rank_corr"].mean()),
            "mean_router_coverage": float(g["router_coverage"].mean()),
            "mean_align_coverage": float(g["align_coverage"].mean()),
            "mean_coverage_gain": float(g["coverage_gain"].mean()),
            "mean_missing_reduction": float(g["missing_reduction"].mean()),
            "spearman_overlap_loss": spearman(g["overlap_count"].to_numpy(), g["loss"].to_numpy()),
            "spearman_jaccard_loss": spearman(g["jaccard"].to_numpy(), g["loss"].to_numpy()),
            "spearman_rank_corr_loss": spearman(g["rank_corr"].to_numpy(), g["loss"].to_numpy()),
            "spearman_coverage_gain_loss": spearman(g["coverage_gain"].to_numpy(), g["loss"].to_numpy()),
            "spearman_missing_reduction_loss": spearman(g["missing_reduction"].to_numpy(), g["loss"].to_numpy()),
        })
    summary = pd.DataFrame(summary_rows).sort_values(["selector", "layer"])
    summary.to_csv(task5_dir / "task5_overlap_summary_by_layer.csv", index=False)

    overlap_loss = (
        offline.groupby(["selector", "layer", "overlap_count"])
        .agg(
            count=("loss", "size"),
            mean_loss=("loss", "mean"),
            median_loss=("loss", "median"),
            accuracy=("correct", "mean"),
            mean_coverage_gain=("coverage_gain", "mean"),
            mean_missing_reduction=("missing_reduction", "mean"),
        )
        .reset_index()
    )
    overlap_loss.to_csv(task5_dir / "task5_overlap_loss_groups.csv", index=False)

    q_counts = (
        offline.groupby(["selector", "layer", "loss_quartile", "overlap_count"], observed=True)
        .size()
        .rename("count")
        .reset_index()
    )
    q_counts["frac"] = q_counts["count"] / q_counts.groupby(["selector", "layer", "loss_quartile"], observed=True)["count"].transform("sum")
    q_counts.to_csv(task5_dir / "task5_loss_quartile_overlap_distribution.csv", index=False)

    conditioned = (
        offline.groupby(["selector", "layer", f"{prefix}_global_quartile", "overlap_count"], observed=True)
        .agg(count=("loss", "size"), mean_loss=("loss", "mean"), accuracy=("correct", "mean"))
        .reset_index()
    )
    conditioned.to_csv(task5_dir / f"task5_conditioned_{prefix}_global_overlap_loss.csv", index=False)

    _plot_layer_correlations(summary, task5_dir)
    _plot_focus_overlap(overlap_loss, task5_dir, focus_layers)
    _plot_quartile_distributions(q_counts, task5_dir, focus_layers)

    cf_summary = None
    cf_group = None
    if cf_dir is not None and Path(cf_dir).exists():
        cf = _load_shards(cf_dir)
        cf_summary = (
            cf.groupby(["layer", "intervention", "weight_policy"])
            .agg(
                count=("delta_loss", "size"),
                triggered_frac=("triggered", "mean"),
                mean_delta_loss=("delta_loss", "mean"),
                median_delta_loss=("delta_loss", "median"),
                frac_delta_negative=("delta_loss", lambda x: float(np.mean(np.asarray(x) < 0))),
                mean_delta_true_logit=("delta_true_logit", "mean"),
                mean_delta_margin=("delta_margin", "mean"),
                mean_delta_entropy=("delta_entropy", "mean"),
                mean_kl_base_cf=("kl_base_cf", "mean"),
                base_loss=("loss_base", "mean"),
                cf_loss=("loss_cf", "mean"),
                base_accuracy=("correct_base", "mean"),
                cf_accuracy=("correct_cf", "mean"),
            )
            .reset_index()
        )
        cf_summary.to_csv(task5_dir / "task5_counterfactual_summary.csv", index=False)

        row_offline = offline[offline.selector == "row"][
            ["seq_id", "pos", "layer", "overlap_count", "router_missing", "coverage_gain", "loss_quartile"]
        ].copy()
        row_offline["high_missing"] = row_offline["router_missing"] >= row_offline.groupby("layer")["router_missing"].transform("median")
        row_offline["low_overlap"] = row_offline["overlap_count"] <= row_offline.groupby("layer")["overlap_count"].transform("median")
        row_offline = row_offline.rename(columns={
            "overlap_count": "offline_overlap_count",
            "router_missing": "offline_router_missing",
        })
        merged = cf.merge(row_offline, on=["seq_id", "pos", "layer"], how="left")
        cf_group = (
            merged.groupby(["layer", "intervention", "weight_policy", "low_overlap", "high_missing"], dropna=False)
            .agg(
                count=("delta_loss", "size"),
                triggered_frac=("triggered", "mean"),
                mean_delta_loss=("delta_loss", "mean"),
                frac_delta_negative=("delta_loss", lambda x: float(np.mean(np.asarray(x) < 0))),
                mean_delta_true_logit=("delta_true_logit", "mean"),
                mean_delta_margin=("delta_margin", "mean"),
                mean_kl_base_cf=("kl_base_cf", "mean"),
            )
            .reset_index()
        )
        cf_group.to_csv(task5_dir / "task5_counterfactual_by_overlap_missing.csv", index=False)

        cf_trigger = (
            merged.groupby(["layer", "intervention", "weight_policy", "triggered"], dropna=False)
            .agg(
                count=("delta_loss", "size"),
                mean_delta_loss=("delta_loss", "mean"),
                frac_delta_negative=("delta_loss", lambda x: float(np.mean(np.asarray(x) < 0))),
                mean_delta_true_logit=("delta_true_logit", "mean"),
                mean_delta_margin=("delta_margin", "mean"),
                mean_delta_entropy=("delta_entropy", "mean"),
                mean_kl_base_cf=("kl_base_cf", "mean"),
            )
            .reset_index()
        )
        cf_trigger.to_csv(task5_dir / "task5b_counterfactual_by_trigger.csv", index=False)

        for layer in focus_layers:
            sub = merged[merged.layer == layer]
            if sub.empty:
                continue
            group = (
                sub.groupby(["intervention", "weight_policy", "offline_overlap_count"])
                .agg(mean_delta=("delta_loss", "mean"), count=("delta_loss", "size"))
                .reset_index()
            )
            fig, ax = plt.subplots(figsize=(7, 4))
            for (intervention, policy), gg in group.groupby(["intervention", "weight_policy"]):
                gg = gg.sort_values("offline_overlap_count")
                ax.plot(gg.offline_overlap_count, gg.mean_delta, marker="o", label=f"{intervention}/{policy}")
            ax.axhline(0, color="k", lw=0.5)
            ax.set_xlabel("row overlap count")
            ax.set_ylabel("mean delta loss")
            ax.set_title(f"Task5 L{layer}: counterfactual delta by overlap")
            ax.legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(task5_dir / f"task5_counterfactual_delta_by_overlap_L{layer}.png", dpi=120)
            plt.close(fig)

    _write_report(task5_dir, summary, overlap_loss, q_counts, cf_summary, cf_group, focus_layers)
    print(f"[task5/analyze] wrote {task5_dir}")


def _fmt(x: float, digits: int = 4) -> str:
    if pd.isna(x):
        return "nan"
    return f"{float(x):.{digits}f}"


def _write_report(
    out_dir: Path,
    summary: pd.DataFrame,
    overlap_loss: pd.DataFrame,
    q_counts: pd.DataFrame,
    cf_summary: pd.DataFrame | None,
    cf_group: pd.DataFrame | None,
    focus_layers: Sequence[int],
):
    lines = [
        "# Task 5: Router Top-k vs PF Alignment Top-k",
        "",
        "## 目的",
        "",
        "本任务检验实际 router top-k experts 与 parameter-flow alignment top-k experts 是否一致，以及这种一致性和 token loss/correctness 的关系。默认 row selector 覆盖所有 MoE 层；greedy-span selector 只在重点层计算。",
        "",
        "## 主要结果",
        "",
    ]
    for layer in focus_layers:
        for selector in ["row", "greedy"]:
            sub = summary[(summary.layer == layer) & (summary.selector == selector)]
            if sub.empty:
                continue
            r = sub.iloc[0]
            lines.append(
                f"- L{layer} `{selector}`: mean overlap `{_fmt(r.mean_overlap, 3)}/6`, "
                f"mean jaccard `{_fmt(r.mean_jaccard, 3)}`, "
                f"Spearman(overlap, loss) `{_fmt(r.spearman_overlap_loss)}`, "
                f"Spearman(coverage_gain, loss) `{_fmt(r.spearman_coverage_gain_loss)}`, "
                f"mean coverage gain `{_fmt(r.mean_coverage_gain)}`."
            )
    lines += ["", "## Overlap 分组", ""]
    for layer in focus_layers:
        sub = overlap_loss[(overlap_loss.layer == layer) & (overlap_loss.selector == "row")].sort_values("overlap_count")
        if sub.empty:
            continue
        lo = sub.iloc[0]
        hi = sub.iloc[-1]
        lines.append(
            f"- L{layer} row: overlap={int(lo.overlap_count)} mean loss `{_fmt(lo.mean_loss)}`, "
            f"accuracy `{_fmt(lo.accuracy)}`; overlap={int(hi.overlap_count)} mean loss `{_fmt(hi.mean_loss)}`, "
            f"accuracy `{_fmt(hi.accuracy)}`."
        )
    lines += ["", "## Loss Quartile 中的 overlap 分布", ""]
    for layer in focus_layers:
        sub = q_counts[(q_counts.layer == layer) & (q_counts.selector == "row")]
        if sub.empty:
            continue
        high = sub[sub.loss_quartile.astype(str) == "Q4_high"].sort_values("frac", ascending=False).head(3)
        desc = ", ".join([f"overlap={int(r.overlap_count)} frac={_fmt(r.frac, 3)}" for _, r in high.iterrows()])
        lines.append(f"- L{layer} row Q4-high-loss top overlap bins: {desc}.")
    if cf_summary is not None:
        lines += ["", "## Counterfactual", ""]
        for _, r in cf_summary.sort_values(["layer", "intervention", "weight_policy"]).iterrows():
            lines.append(
                f"- L{int(r.layer)} `{r.intervention}/{r.weight_policy}`: "
                f"triggered `{_fmt(r.triggered_frac, 3)}`, "
                f"mean delta loss `{_fmt(r.mean_delta_loss)}`, "
                f"median `{_fmt(r.median_delta_loss)}`, "
                f"frac(delta<0) `{_fmt(r.frac_delta_negative)}`, "
                f"delta true-logit `{_fmt(r.mean_delta_true_logit)}`, "
                f"delta margin `{_fmt(r.mean_delta_margin)}`, "
                f"KL `{_fmt(r.mean_kl_base_cf)}`, "
                f"accuracy `{_fmt(r.base_accuracy)} -> {_fmt(r.cf_accuracy)}`."
            )
    if cf_group is not None:
        lines += ["", "## Low-overlap / High-missing 条件", ""]
        target = cf_group[(cf_group.low_overlap == True) & (cf_group.high_missing == True)]  # noqa: E712
        for _, r in target.sort_values(["layer", "intervention", "weight_policy"]).iterrows():
            lines.append(
                f"- L{int(r.layer)} `{r.intervention}/{r.weight_policy}` on low-overlap high-missing: "
                f"triggered `{_fmt(r.triggered_frac, 3)}`, "
                f"mean delta loss `{_fmt(r.mean_delta_loss)}`, "
                f"frac(delta<0) `{_fmt(r.frac_delta_negative)}`, "
                f"delta true-logit `{_fmt(r.mean_delta_true_logit)}`, "
                f"delta margin `{_fmt(r.mean_delta_margin)}`."
            )
    lines += [
        "",
        "## 输出文件",
        "",
        "- `task5_overlap_summary_by_layer.csv`",
        "- `task5_overlap_loss_groups.csv`",
        "- `task5_loss_quartile_overlap_distribution.csv`",
        "- `task5_conditioned_pf_global_overlap_loss.csv`",
        "- `task5_counterfactual_summary.csv` / `task5_counterfactual_by_overlap_missing.csv`（若运行 counterfactual）",
        "- `task5b_counterfactual_by_trigger.csv`（若运行 constrained Task 5b counterfactual）",
        "",
        "解释时需注意：offline alignment top-k 是 oracle diagnostic，不等同于模型训练时可直接采用的路由策略；旧 counterfactual 是整层替换/扩展，会同时改变序列中所有 token 的后续上下文；Task 5b constrained counterfactual 只对触发 token 修改，其余 token 保持原 router。",
    ]
    (out_dir / "task5_analysis_report_zh.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_meta(args, layers: List[int], greedy_layers: List[int], cf_layers: List[int]):
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {
        "model_path": os.path.abspath(args.model_path),
        "dataset": "wikitext-2-raw-v1/test",
        "max_samples": args.max_samples,
        "max_length": args.max_length,
        "calib_samples": args.calib_samples,
        "calib_file": os.path.abspath(args.calib_file) if args.calib_file else "",
        "top_k": args.top_k,
        "layers": layers,
        "greedy_layers": greedy_layers,
        "counterfactual_layers": cf_layers,
        "counterfactual_interventions": _split_csv(args.counterfactual_interventions),
        "weight_policies": _split_csv(args.weight_policies),
        "router_candidate_m": args.router_candidate_m,
        "trigger_overlap_threshold": args.trigger_overlap_threshold,
        "trigger_missing_quantile": args.trigger_missing_quantile,
        "trigger_entropy_quantile": args.trigger_entropy_quantile,
        "trigger_margin_quantile": args.trigger_margin_quantile,
        "skip_distribution_metrics": args.skip_distribution_metrics,
        "seed": args.seed,
        "prototype": args.prototype,
    }
    (out_dir / "task5_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


def main():
    args = parse_args()
    t0 = time.perf_counter()
    device = _device(args)
    model, tok = _load_model_and_tokenizer(args.model_path, device)
    if args.calib_file:
        print(f"[calib] load explicit calibration file: {args.calib_file}")
        calib = torch.load(args.calib_file, map_location="cpu")
    else:
        calib = build_or_load_calibration(
            model, tok, device, args.calib_dir, args.model_path,
            max_samples=args.calib_samples, max_length=args.max_length, force=args.force_calib,
        )
    subspaces = SubspaceCache().build_from_model(model, calib=calib).to(device)
    layers = _parse_int_list(args.layers, subspaces.moe_layer_indices)
    greedy_layers = _parse_int_list(args.greedy_layers, layers)
    cf_layers = _parse_int_list(args.counterfactual_layers, layers)
    _write_meta(args, layers, greedy_layers, cf_layers)
    plots_root = Path(args.plots_dir)
    plots_root.mkdir(parents=True, exist_ok=True)
    (plots_root / "task5_plan.md").write_text(PLAN_TEXT, encoding="utf-8")

    offline_dir = Path(args.output_dir) / "offline"
    cf_dir = Path(args.output_dir) / "counterfactual"
    if not args.skip_offline:
        offline_dir = run_offline(args, model, tok, subspaces, layers, greedy_layers, device)
    if not args.skip_counterfactual and cf_layers:
        cf_dir = run_counterfactual(args, model, tok, subspaces, cf_layers, device)
    if not args.skip_analysis:
        analyze_task5(args, offline_dir, cf_dir if not args.skip_counterfactual else None, cf_layers or greedy_layers)
    print(json.dumps({"elapsed_sec": time.perf_counter() - t0, "output_dir": args.output_dir}, indent=2))


if __name__ == "__main__":
    main()
