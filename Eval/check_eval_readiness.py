#!/usr/bin/env python3
"""Check local readiness for AFBM benchmark evaluation."""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


DEFAULT_MODELS = [
    "/home/ma-user/work/cxw/model_ckpt/DeepSeek-MoE-16B",
    "/home/ma-user/work/cxw/model_ckpt/DeepSeek-V2-Lite",
    "/home/ma-user/work/cxw/model_ckpt/Moonlight-16B-A3B",
]

MODELSCOPE_DATASETS = {
    "MATH500": "AI-ModelScope/MATH-500",
    "GPQA Diamond": "AI-ModelScope/gpqa_diamond",
    "LiveCodeBench": "AI-ModelScope/code_generation_lite",
}


@dataclass
class Check:
    name: str
    status: str
    detail: str
    action: str = ""
    external_help: bool = False


def has_module(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def check_packages() -> list[Check]:
    checks = []
    modules = {
        "lm_eval": "lm-eval-harness is required for GSM8K/MMLU/MMLU-Pro/BBH/GLUE.",
        "evalscope": "evalscope is required for GPQA/MATH500/LiveCodeBench/SWE-bench adapters.",
        "evalplus": "EvalPlus is required for HumanEval+/MBPP+.",
        "vllm": "vLLM is required for OpenAI-compatible local serving.",
        "vllm_ascend": "vllm-ascend is required for vLLM on Ascend NPU.",
        "modelscope": "modelscope is required for automatic dataset download/cache.",
        "swebench": "swebench is required for SWE-bench Verified.",
    }
    for mod, desc in modules.items():
        ok = has_module(mod)
        checks.append(
            Check(
                name=f"python:{mod}",
                status="ok" if ok else "missing",
                detail=desc,
                action="" if ok else f"Install package providing `{mod}` in the evaluation environment.",
                external_help=mod == "swebench" and not ok,
            )
        )
    return checks


def check_docker() -> Check:
    docker = shutil.which("docker")
    if not docker:
        return Check(
            name="docker",
            status="missing",
            detail="Docker command is not available; SWE-bench Verified and sandboxed code execution cannot run.",
            action="Run on a Docker-capable host or ask the platform owner to provide Docker/runtime support.",
            external_help=True,
        )
    try:
        proc = subprocess.run([docker, "--version"], text=True, capture_output=True, timeout=10)
        ok = proc.returncode == 0
        detail = (proc.stdout or proc.stderr).strip()
    except Exception as exc:
        ok = False
        detail = str(exc)
    return Check(
        name="docker",
        status="ok" if ok else "failed",
        detail=detail,
        action="" if ok else "Docker exists but is not usable; ask platform owner to fix permissions/runtime.",
        external_help=not ok,
    )


def check_model(path: Path) -> Check:
    required = ["config.json", "tokenizer_config.json"]
    missing = [name for name in required if not (path / name).is_file()]
    weight_ok = bool(list(path.glob("*.safetensors")) or list(path.glob("pytorch_model*.bin")))
    if not path.is_dir():
        return Check(str(path), "missing", "model directory does not exist", "Provide or mount this checkpoint path.", True)
    if missing or not weight_ok:
        detail = f"missing={missing}, weight_ok={weight_ok}"
        return Check(str(path), "failed", detail, "Check model export/copy; tokenizer and weights are required.", True)
    return Check(str(path), "ok", "model config, tokenizer_config, and weights found")


def modelscope_cache_candidates(dataset_id: str, cache_root: Path) -> list[Path]:
    owner, name = dataset_id.split("/", 1)
    return [
        cache_root / "hub" / "datasets" / owner / name,
        cache_root / "datasets" / owner / name,
        Path.home() / ".cache" / "modelscope" / "hub" / "datasets" / owner / name,
        Path.home() / ".cache" / "modelscope" / "hub" / "datasets" / owner.lower() / name,
    ]


def check_modelscope_dataset(label: str, dataset_id: str, cache_root: Path) -> Check:
    candidates = modelscope_cache_candidates(dataset_id, cache_root)
    existing = [p for p in candidates if p.exists()]
    if existing:
        return Check(f"dataset:{label}", "ok", f"found local cache: {existing[0]}")
    action = (
        f"Download `{dataset_id}` into ModelScope cache. Example: "
        f"`python -c \"from modelscope import snapshot_download; snapshot_download('{dataset_id}', repo_type='dataset')\"`"
    )
    return Check(
        name=f"dataset:{label}",
        status="missing",
        detail=f"not found under: {', '.join(str(p) for p in candidates)}",
        action=action,
        external_help=True,
    )


def check_npu() -> Check:
    smi = shutil.which("npu-smi")
    if not smi:
        return Check("npu-smi", "missing", "npu-smi command not found", "Run on Ascend host.", True)
    try:
        proc = subprocess.run([smi, "info"], text=True, capture_output=True, timeout=30)
    except Exception as exc:
        return Check("npu-smi", "failed", str(exc), "Check Ascend runtime.", True)
    text = proc.stdout + proc.stderr
    occupied = "No running processes found" not in text
    status = "warn" if occupied else "ok"
    detail = "NPU has running processes; distributed/full eval may OOM." if occupied else "no running NPU processes detected"
    return Check("npu-smi", status, detail, "Free NPUs or set EVAL_NPUS to idle cards before full eval." if occupied else "")


def write_reports(checks: list[Check], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {"generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"), "checks": [asdict(c) for c in checks]}
    (out_dir / "readiness_report.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")

    md = ["# Evaluation Readiness Report", "", f"- Generated at: {payload['generated_at']}", ""]
    md.append("| Check | Status | External Help | Detail | Action |")
    md.append("|---|---|---|---|---|")
    for c in checks:
        detail = c.detail.replace("|", "\\|")
        action = c.action.replace("|", "\\|")
        md.append(
            f"| {c.name} | {c.status} | {'yes' if c.external_help else 'no'} | "
            f"{detail} | {action} |"
        )
    blockers = [c for c in checks if c.external_help and c.status != "ok"]
    md.append("")
    md.append("## External Assistance Needed")
    md.append("")
    if blockers:
        for c in blockers:
            md.append(f"- `{c.name}`: {c.action or c.detail}")
    else:
        md.append("- None detected.")
    (out_dir / "readiness_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", default="logs/eval_readiness")
    parser.add_argument("--model", action="append", default=[])
    parser.add_argument("--modelscope-cache", default="/home/ma-user/.cache/modelscope")
    args = parser.parse_args()

    checks: list[Check] = []
    checks.extend(check_packages())
    checks.append(check_docker())
    checks.append(check_npu())
    model_paths = args.model or DEFAULT_MODELS
    checks.extend(check_model(Path(p)) for p in model_paths)
    cache_root = Path(args.modelscope_cache)
    for label, dataset_id in MODELSCOPE_DATASETS.items():
        checks.append(check_modelscope_dataset(label, dataset_id, cache_root))
    write_reports(checks, Path(args.out_dir))
    print(json.dumps({"out_dir": str(Path(args.out_dir).resolve()), "checks": len(checks)}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
