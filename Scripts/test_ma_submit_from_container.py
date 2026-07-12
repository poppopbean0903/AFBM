#!/usr/bin/env python3
"""Test: submit a child ModelArts job from inside a training container."""
from __future__ import annotations

import os
import sys
from datetime import datetime
from pathlib import Path

root = Path(os.environ.get("MA_JOB_DIR", "/home/ma-user/work/cxw"))
if (root / "AFBM" / "submit_training").is_dir():
    AFBM_DIR = root / "AFBM"
elif (root / "submit_training").is_dir():
    AFBM_DIR = root
else:
    AFBM_DIR = Path("/home/ma-user/work/cxw/AFBM")

CONFIG_PATH = AFBM_DIR / "submit_training" / "modelarts_config_train_dist.json"
sys.path.insert(0, str(AFBM_DIR / "submit_training"))

from modelarts.estimatorV2 import TrainingJob
from modelarts.session import Session
from modelarts_assign_tasks import create_session, load_config as load_assign_config


def _strip_host(url: str) -> str:
    return url.replace("https://", "").replace("http://", "").strip("/")


def patch_session_host(session: Session) -> None:
    if session.host:
        return
    for key in ("MA_APIGW_ENDPOINT", "MODELARTS_ENDPOINT"):
        val = (os.environ.get(key) or "").strip()
        if val:
            session.host = _strip_host(val)
            return
    obs = getattr(session, "obs_server", None) or os.environ.get("S3_ENDPOINT", "")
    if obs:
        session.host = _strip_host(obs).replace("obs", "modelarts")


def _is_train_env() -> bool:
    return bool(os.environ.get("MA_JOB_DIR") or os.environ.get("AWS_SHARED_CREDENTIALS_FILE"))


def create_session_from_env() -> Session:
    project_id = os.environ.get("MA_IAM_PROJECT_ID") or os.environ.get("PROJECT_ID")
    region = os.environ.get("REGION_NAME", "cn-southwest-2")
    if not project_id:
        raise RuntimeError("missing MA_IAM_PROJECT_ID / PROJECT_ID")
    return Session(project_id=project_id, region_name=region)


def load_config(path: Path) -> dict:
    return load_assign_config(str(path))


def create_session_for_submit(config: dict, *, in_train: bool) -> Session:
    if in_train:
        # 容器 agency 凭证无 trainJob:create；用本地 config 的 AK/SK（与 Notebook 提交一致）
        session = create_session(config)
        patch_session_host(session)
        print("[incontainer_submit] auth=ak_sk_from_config")
        return session
    return create_session_from_env()


def ensure_ma_no_proxy() -> None:
    extra = [
        ".myhuaweicloud.com",
        "myhuaweicloud.com",
        "huaweicloud.com",
        "modelarts.cn-southwest-2.myhuaweicloud.com",
        "iam.cn-southwest-2.huaweicloud.com",
        "obs.cn-southwest-2.myhuaweicloud.com",
    ]
    for var in ("no_proxy", "NO_PROXY"):
        cur = os.environ.get(var, "")
        parts = [p.strip() for p in cur.split(",") if p.strip()]
        for item in extra:
            if item not in parts:
                parts.append(item)
        os.environ[var] = ",".join(parts)


def ensure_ma_endpoints() -> None:
    if not os.environ.get("MODELARTS_ENDPOINT"):
        for key in ("MA_APIGW_ENDPOINT", "GALLERY_ENDPOINT", "MODELARTS_CONSOLE_ENDPOINT"):
            val = (os.environ.get(key) or "").strip()
            if not val:
                continue
            host = val.replace("https://", "").replace("http://", "").strip("/")
            os.environ["MODELARTS_ENDPOINT"] = host
            break
    if not os.environ.get("IAM_ENDPOINT"):
        val = (os.environ.get("IAM_ENDPOINT") or os.environ.get("CES_ENDPOINT") or "").strip()
        if val:
            os.environ["IAM_ENDPOINT"] = val.replace("https://", "").replace("http://", "").strip("/")


def _obs_url(path: str) -> str:
    path = path.strip()
    if path.startswith("obs://"):
        return path
    if path.startswith("obs:/"):
        return "obs://" + path[len("obs:/") :].lstrip("/")
    return "obs://" + path.lstrip("/")


def build_child_body(config: dict, *, parent_job: str, job_name: str, in_train: bool) -> dict:
    tc = config["training_config"]
    custom = config.get("custom_image", {})
    body = {
        "kind": "job",
        "metadata": {
            "name": job_name,
            "description": f"child job spawned by {parent_job}",
        },
        "algorithm": {
            "command": (
                "echo '[child] spawned from training container' && "
                "echo parent=${MA_VJ_NAME:-unknown} && "
                "hostname && date && sleep 20 && echo '[child] done'"
            ),
            "engine": {"image_url": custom["user_image_url"]},
        },
        "spec": {
            "resource": {
                "node_count": 1,
                "pool_id": tc["pool_id"],
                "flavor_id": tc.get("train_instance_type"),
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
    return body


def main() -> int:
    parent = os.environ.get("MA_VJ_NAME") or os.environ.get("MA_JOB_NAME") or "unknown"
    print(f"[incontainer_submit] parent={parent}")
    print(f"[incontainer_submit] train_env={_is_train_env()}")
    print(f"[incontainer_submit] MA_JOB_DIR={os.environ.get('MA_JOB_DIR')}")
    print(f"[incontainer_submit] CREDENTIAL_PROFILES_FILE={os.environ.get('CREDENTIAL_PROFILES_FILE')}")
    print(f"[incontainer_submit] AFBM_DIR={AFBM_DIR}")

    if not CONFIG_PATH.is_file():
        print(f"[incontainer_submit] missing config: {CONFIG_PATH}", file=sys.stderr)
        return 2

    config = load_config(CONFIG_PATH)
    in_train = _is_train_env()
    ensure_ma_endpoints()
    ensure_ma_no_proxy()
    session = create_session_for_submit(config, in_train=in_train)
    if not session.host:
        patch_session_host(session)
    print(f"[incontainer_submit] session host={session.host}")

    job_name = f"InContainer-Child-{datetime.now().strftime('%m%d_%H%M%S')}"
    body = build_child_body(config, parent_job=parent, job_name=job_name, in_train=in_train)
    tc = config["training_config"]
    print(f"[incontainer_submit] submit child job_name={job_name}")
    print(f"[incontainer_submit] pool_id={tc['pool_id']}")

    tj = TrainingJob(session)
    resp = tj._training_job.create_training_job(body)
    child_id = resp.get("metadata", {}).get("id", "")
    if not child_id:
        print(f"[incontainer_submit] FAILED resp={resp}", file=sys.stderr)
        return 1

    print(f"[incontainer_submit] SUCCESS child_job_id={child_id}")
    print(f"[incontainer_submit] child_job_name={resp.get('metadata', {}).get('name', job_name)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
