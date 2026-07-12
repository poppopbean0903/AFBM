#!/usr/bin/env python3
"""Offline / end-of-train MoE metrics on a checkpoint (pretrained or trained)."""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

# Prefer NPU if available
try:
    import torch_npu  # noqa: F401
    from torch_npu.contrib import transfer_to_npu  # noqa: F401
except Exception:
    pass

import torch
import yaml
from torch.utils.data import DataLoader, Subset
from transformers import AutoTokenizer, DataCollatorForSeq2Seq

from Model._algorithms.moe_metrics import (
    MoEMetricsLogger,
    install_router_stats_hooks,
    save_metrics_json,
    unit_check_maxvio,
    unit_check_routing_var,
)


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", required=True)
    p.add_argument("--model-path", default=None, help="Override cfg model_path / pretrained dir")
    p.add_argument("--datasets", default=None, help="Override data_config.datasets / mixture")
    p.add_argument("--max-samples", type=int, default=512)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--max-length", type=int, default=None)
    p.add_argument("--source-tag", default=None)
    p.add_argument("--output-json", default=None)
    p.add_argument("--upsert-obs", action="store_true")
    p.add_argument("--no-obs", action="store_true")
    p.add_argument("--unit-check", action="store_true")
    p.add_argument("--device", default=None)
    args = p.parse_args()

    if args.unit_check:
        unit_check_maxvio()
        unit_check_routing_var()
        print("unit checks ok")
        return

    # Import train helpers after path setup
    sys.path.insert(0, str(SCRIPT_DIR))
    from batch_train import (  # noqa: WPS433
        get_model_and_tokenizer,
        load_data_from_hf,
        load_data_from_json,
        load_data_from_mixed,
        _algo_tag,
        _resolve_architecture,
        _short_model_tag,
    )

    cfg = load_yaml(args.config)
    if args.model_path:
        cfg["model_path"] = args.model_path
        cfg["use_custom_model"] = cfg.get("use_custom_model", False)
    if args.datasets:
        cfg.setdefault("data_config", {})
        cfg["data_config"]["datasets"] = args.datasets
        if str(args.datasets).startswith("balanced_") or str(args.datasets).endswith("_heavy_150k"):
            cfg["data_config"]["data_source"] = "mixed"
            cfg["data_config"]["mixture"] = args.datasets

    device = args.device
    if device is None:
        if hasattr(torch, "npu") and torch.npu.is_available():
            device = "npu:0"
        elif torch.cuda.is_available():
            device = "cuda:0"
        else:
            device = "cpu"

    print(f"[compute_moe_metrics] device={device}")
    model, tokenizer = get_model_and_tokenizer(cfg)
    # Prefer in-place move without duplicating full CPU+NPU copies when possible
    if device.startswith("npu") or device.startswith("cuda"):
        try:
            import gc
            gc.collect()
            if hasattr(torch, "npu"):
                torch.npu.empty_cache()
            model.to(device)
        except RuntimeError as e:
            print(f"[compute_moe_metrics] device move failed ({e}); staying on CPU")
            device = "cpu"
            model.cpu()
    else:
        model.cpu()
    model.eval()

    tc = cfg.get("training_config", {})
    dc = cfg.get("data_config", {})
    max_length = args.max_length or int(tc.get("max_length", 512))
    data_source = dc.get("data_source", "json")
    datasets_str = dc.get("datasets", "flan")
    datasets_list = [d.strip().lower() for d in str(datasets_str).split(",") if d.strip()]

    if data_source == "json":
        ds = load_data_from_json(datasets_list, tokenizer, max_length)
    elif data_source == "mixed":
        ds = load_data_from_mixed(dc, tokenizer, max_length)
    else:
        ds = load_data_from_hf(datasets_list, tokenizer, max_length)

    n = min(len(ds), args.max_samples)
    subset = Subset(ds, list(range(n)))
    loader = DataLoader(
        subset,
        batch_size=args.batch_size,
        collate_fn=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),
        shuffle=False,
    )

    num_experts = int(getattr(model.config, "n_routed_experts", getattr(model.config, "num_experts", 64)))
    top_k = int(getattr(model.config, "num_experts_per_tok", 6))
    arch = _resolve_architecture(cfg)
    algo = _algo_tag(cfg.get("model_type"))
    model_tag = _short_model_tag(arch)
    data_tag = str(datasets_str).replace(",", "_")
    source_tag = args.source_tag or os.environ.get("TRAIN_TAG") or f"Pretrained_Model-{model_tag}"
    out_json = args.output_json or str(
        PROJECT_ROOT / "Output" / "moe_metrics" / f"{source_tag}_moe_metrics.json"
    )

    logger = MoEMetricsLogger(
        logging_dir=str(Path(out_json).parent / "tb"),
        num_experts=num_experts,
        top_k=top_k,
        enabled=True,
    )
    install_router_stats_hooks(model)
    result = logger.compute_full(model, loader, max_samples=n, device=device)
    payload = {
        "source_tag": source_tag,
        "model_path": cfg.get("model_path") or args.model_path,
        "datasets": datasets_str,
        "architecture": arch,
        "algo_tag": algo,
        **result,
    }
    save_metrics_json(out_json, payload)
    print(json.dumps(payload["aggregate"], indent=2))
    print(f"[compute_moe_metrics] wrote {out_json}")

    if args.upsert_obs:
        import subprocess

        cmd = [
            sys.executable,
            str(PROJECT_ROOT / "Process_Results" / "update_moe_metrics_csv.py"),
            "--source-tag",
            source_tag,
            "--metrics-json",
            out_json,
        ]
        if args.no_obs:
            cmd.append("--no-obs")
        print("[compute_moe_metrics] upsert:", " ".join(cmd))
        subprocess.check_call(cmd)


if __name__ == "__main__":
    main()
