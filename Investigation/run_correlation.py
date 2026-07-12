#!/usr/bin/env python3
# coding=utf-8
"""Experiment 1: per-token subspace-alignment vs loss/correctness on WikiText-2.

Baseline routing. For every MoE layer L we capture the real router input h_L (gate
input = post_attn_ln output) and score it against layer L's expert subspace under the
3 modular definitions x {raw, subspace}. We also record per-token NLL and top-1
correctness (next-token). Only token-level scalars are streamed to sharded files; no
large activations are stored.
"""
from __future__ import annotations

import argparse
import os
import sys

import torch
import torch.nn.functional as F

AFBM_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if AFBM_ROOT not in sys.path:
    sys.path.insert(0, AFBM_ROOT)

from Investigation.npu_compat import enable_npu_compat

enable_npu_compat()

from Investigation.subspace import SUBSPACE_DEFS, SCORE_TYPES, SubspaceCache
from Investigation.calibration import build_or_load_calibration


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", required=True)
    p.add_argument("--output_dir", default="Investigation/results/exp1")
    p.add_argument("--calib_dir", default="Investigation/results/sweep")
    p.add_argument("--max_samples", type=int, default=500)
    p.add_argument("--max_length", type=int, default=512)
    p.add_argument("--calib_samples", type=int, default=500)
    p.add_argument("--sample_rate", type=float, default=1.0)
    p.add_argument("--shard_size", type=int, default=200000, help="rows per output shard")
    p.add_argument("--defs", default=",".join(SUBSPACE_DEFS))
    p.add_argument("--force_calib", action="store_true")
    p.add_argument("--num_devices", type=int, default=0, help="0=auto-detect visible devices")
    p.add_argument("--main_port", type=int, default=29702)
    return p.parse_args()


def _device():
    from Investigation.eval.dist_utils import get_accelerator

    return str(get_accelerator().device)


class ShardWriter:
    def __init__(self, output_dir: str, shard_size: int, columns, rank: int = 0):
        self.dir = output_dir
        self.shard_size = shard_size
        self.columns = columns
        self.rank = rank
        self.buf = []
        self.shard_id = 0
        os.makedirs(output_dir, exist_ok=True)
        try:
            import pandas  # noqa: F401
            self._fmt = "parquet"
        except Exception:
            self._fmt = "csv"

    def add(self, row: dict):
        self.buf.append(row)
        if len(self.buf) >= self.shard_size:
            self.flush()

    def flush(self):
        if not self.buf:
            return
        import pandas as pd

        df = pd.DataFrame(self.buf, columns=self.columns)
        path = os.path.join(self.dir, f"shard_{self.rank}_{self.shard_id:04d}.{self._fmt}")
        if self._fmt == "parquet":
            try:
                df.to_parquet(path, index=False)
            except Exception:
                path = path.replace(".parquet", ".csv")
                df.to_csv(path, index=False)
        else:
            df.to_csv(path, index=False)
        print(f"[exp1] rank{self.rank} wrote {len(self.buf)} rows -> {path}")
        self.shard_id += 1
        self.buf = []


def run_correlation(args, rank: int = 0, world_size: int = 1) -> None:
    dev = _device()
    defs = [d.strip() for d in args.defs.split(",") if d.strip()]

    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, trust_remote_code=True, torch_dtype=torch.bfloat16, attn_implementation="eager"
    ).to(dev)
    model.eval()
    for pm in model.parameters():
        pm.requires_grad = False

    calib = None
    if any(d != "router_visible" for d in defs):
        calib = build_or_load_calibration(
            model, tok, dev, args.calib_dir, args.model_path,
            max_samples=args.calib_samples, max_length=args.max_length, force=args.force_calib,
        )
    subspaces = SubspaceCache().build_from_model(model, calib=calib).to(dev)
    moe_idxs = subspaces.moe_layer_indices

    captured = {}
    handles = []
    layers = model.model.layers

    def make_hook(idx):
        def pre_hook(module, inp):
            captured[idx] = inp[0].detach()
        return pre_hook

    for idx in moe_idxs:
        handles.append(layers[idx].mlp.register_forward_pre_hook(make_hook(idx)))

    columns = ["seq_id", "pos", "token_id", "loss", "correct"]
    score_cols = {}
    for L in moe_idxs:
        for d in defs:
            for st in SCORE_TYPES:
                col = f"s_L{L}_{d}_{st}"
                score_cols[(L, d, st)] = col
                columns.append(col)
    writer = ShardWriter(args.output_dir, args.shard_size, columns, rank=rank)

    from datasets import load_dataset

    ds = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
    if args.max_samples:
        ds = ds.select(range(min(args.max_samples, len(ds))))
    ds = ds.filter(lambda x: len(x["text"].strip()) > 0)
    n_total = len(ds)
    seq_ids = list(range(rank, n_total, world_size))
    if world_size > 1:
        ds = ds.select(seq_ids)

    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for seq_id, ex in zip(seq_ids, ds):
            enc = tok(ex["text"], truncation=True, max_length=args.max_length, return_tensors="pt")
            input_ids = enc["input_ids"].to(dev)
            S = input_ids.shape[1]
            if S < 2:
                continue
            captured.clear()
            out = model(input_ids=input_ids, use_cache=False)
            logits = out.logits[0].float()
            shift_logits = logits[:-1]
            shift_labels = input_ids[0, 1:]
            nll = F.cross_entropy(shift_logits, shift_labels, reduction="none")
            pred = shift_logits.argmax(dim=-1)
            correct = (pred == shift_labels)

            layer_scores = {}
            for L in moe_idxs:
                h = captured[L][0]
                ls = subspaces.get(L)
                for d in defs:
                    for st in SCORE_TYPES:
                        layer_scores[(L, d, st)] = ls.score(h[:-1], d, st).cpu()

            for t in range(S - 1):
                if args.sample_rate < 1.0 and torch.rand(1, generator=g).item() > args.sample_rate:
                    continue
                row = {
                    "seq_id": seq_id,
                    "pos": t,
                    "token_id": int(shift_labels[t].item()),
                    "loss": float(nll[t].item()),
                    "correct": int(correct[t].item()),
                }
                for key, col in score_cols.items():
                    row[col] = float(layer_scores[key][t].item())
                writer.add(row)

    writer.flush()
    for hd in handles:
        hd.remove()
    print(f"[exp1] rank{rank} done. shards in {args.output_dir}")


def main():
    args = parse_args()
    from Investigation.eval.dist_utils import (
        detect_num_devices,
        dist_info,
        is_distributed_launched,
        relaunch_with_accelerate,
    )

    nd = detect_num_devices(args.num_devices if args.num_devices > 0 else None)
    if nd > 1 and not is_distributed_launched():
        worker_args = sys.argv[1:]
        if "--num_devices" not in worker_args:
            worker_args = [*worker_args, "--num_devices", "1"]
        rc = relaunch_with_accelerate(os.path.abspath(__file__), nd, worker_args, args.main_port)
        sys.exit(0 if rc == 0 else rc)

    from Investigation.eval.dist_utils import get_accelerator

    rank, world_size, is_main = dist_info(get_accelerator())
    if is_main:
        print(f"[exp1] devices={world_size} rank={rank}")
    run_correlation(args, rank=rank, world_size=world_size)


if __name__ == "__main__":
    main()
