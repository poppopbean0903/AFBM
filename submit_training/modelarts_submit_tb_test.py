#!/usr/bin/env python3
"""Submit a short ModelArts job with native TensorBoard enabled."""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from modelarts.estimatorV2 import TrainingJob
from modelarts_assign_tasks import create_session, load_config, sanitize_job_description


def _obs_url(path: str) -> str:
    path = path.strip()
    if path.startswith("obs://"):
        return path
    if path.startswith("obs:/"):
        return "obs://" + path[len("obs:/") :].lstrip("/")
    return "obs://" + path.lstrip("/")


def build_body(
    config: dict,
    *,
    job_name: str,
    description: str,
    user_command: str,
    tb_summary_path: str,
    user_image_url: str,
) -> dict:
    tc = config["training_config"]
    env_vars = dict(config.get("environment_variables", {}))
    body = {
        "kind": "job",
        "metadata": {
            "name": job_name,
            "description": description,
            "annotations": {"tensorboard/enable": "true"},
        },
        "algorithm": {
            "command": user_command,
            "engine": {
                "image_url": user_image_url,
                "log_type": "tensorboard",
                "log_dir": {
                    "pfs": {"pfs_path": _obs_url(tb_summary_path)},
                },
            },
            "environments": env_vars,
            "summary": {
                "data_sources": [
                    {"pfs": {"pfs_path": _obs_url(tb_summary_path)}},
                ],
            },
        },
        "spec": {
            "resource": {
                "node_count": tc.get("train_instance_count", 1),
                "pool_id": tc["pool_id"],
            },
            "log_export_path": {
                "obs_url": _obs_url(tc["log_url"]),
                "host_path": "",
            },
        },
    }
    ws = config.get("workspace_id")
    if ws:
        body["metadata"]["workspace_id"] = str(ws)
    flavor = tc.get("train_instance_type")
    if flavor:
        body["spec"]["resource"]["flavor_id"] = flavor
    return body


def poll_tensorboard_url(tj: TrainingJob, job_id: str, timeout_s: int = 600) -> dict | None:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        info = tj.get_job_info(job_id)
        phase = info.get("status", {}).get("phase", "")
        tb = info.get("endpoints", {}).get("tensorboard", {}) or {}
        url = tb.get("url") or ""
        token = tb.get("token") or ""
        if url and token:
            return {"url": url, "token": token, "phase": phase}
        if phase in {"Failed", "Terminated", "Completed", "Abnormal"}:
            print(f"[tb_test] job ended phase={phase} before tensorboard endpoint ready")
            return None
        time.sleep(15)
    print(f"[tb_test] timeout waiting tensorboard endpoint ({timeout_s}s)")
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description="Submit ModelArts TensorBoard smoke job")
    parser.add_argument("--config", default=str(SCRIPT_DIR / "modelarts_config_train_dist.json"))
    parser.add_argument("--job-name", default="")
    parser.add_argument("--tb-summary-path", default="")
    parser.add_argument("--description", default="AFBM tensorboard smoke test")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--no-poll", action="store_true")
    args = parser.parse_args()

    config = load_config(args.config)
    tc = config["training_config"]
    custom = config.get("custom_image", {})
    ma_scripts = tc.get("working_dir", "/home/ma-user/work/cxw/AFBM/Scripts")
    obs_output = tc.get("obs_output_base") or "obs://yw-2030-extern/Partner_Huang/outputs/cxw/AFBM"
    if "OBS_OUTPUT_BASE" in config.get("environment_variables", {}):
        pass
    try:
        from obs_paths import OBS_OUTPUT_BASE

        obs_output = OBS_OUTPUT_BASE
    except ImportError:
        obs_output = "obs://yw-2030-extern/Partner_Huang/outputs/cxw/AFBM"

    run_tag = datetime.now().strftime("tb_smoke_%Y%m%d_%H%M%S")
    tb_summary = args.tb_summary_path or f"{obs_output.rstrip('/')}/tensorboard/{run_tag}/"
    job_name = args.job_name or f"TB-Smoke-{datetime.now().strftime('%m%d_%H%M%S')}"
    description = sanitize_job_description(args.description)

    user_command = (
        f"cd {ma_scripts} && "
        f"TB_LOG_DIR=/cache/tb_summary "
        f"OBS_TB_SUMMARY={tb_summary.rstrip('/')}/ "
        f"TB_TEST_STEPS=36 TB_TEST_INTERVAL=5 "
        f"python3 test_tensorboard_report.py"
    )
    body = build_body(
        config,
        job_name=job_name,
        description=description,
        user_command=user_command,
        tb_summary_path=tb_summary,
        user_image_url=custom["user_image_url"],
    )

    print("=== TensorBoard smoke job ===")
    print(f"job_name     : {job_name}")
    print(f"tb_summary   : {tb_summary}")
    print(f"user_command : {user_command}")
    if args.dry_run:
        print(json.dumps(body, ensure_ascii=False, indent=2))
        return 0

    session = create_session(config)
    tj = TrainingJob(session)
    resp = tj._training_job.create_training_job(body)
    job_id = resp.get("metadata", {}).get("id", "")
    if not job_id:
        print(f"submit failed: {resp}", file=sys.stderr)
        return 1
    print(f"✓ submitted job_id={job_id}")

    if args.no_poll:
        return 0

    tb = poll_tensorboard_url(tj, job_id)
    if not tb:
        return 2
    view_url = f"{tb['url']}?token={tb['token']}"
    print(f"phase        : {tb.get('phase', '')}")
    print(f"tensorboard  : {view_url}")
    print("Open the URL above in browser (account-scoped proxy).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
