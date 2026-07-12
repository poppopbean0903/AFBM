#!/usr/bin/env python3
"""Smoke test: write fake TensorBoard scalars (no real training)."""
from __future__ import annotations

import math
import os
import sys
import time
from pathlib import Path

try:
    from torch.utils.tensorboard import SummaryWriter
except ImportError:
    print("torch.utils.tensorboard unavailable", file=sys.stderr)
    raise


def _sync_to_obs(local_dir: Path, obs_dest: str) -> None:
    obs_dest = obs_dest.rstrip("/") + "/"
    try:
        import moxing as mox
    except ImportError:
        print(f"[tb_test] skip OBS sync (no moxing): {obs_dest}", flush=True)
        return
    local = str(local_dir).rstrip("/") + "/"
    print(f"[tb_test] sync {local} -> {obs_dest}", flush=True)
    mox.file.copy_parallel(local, obs_dest, threads=4)


def main() -> int:
    log_dir = Path(os.environ.get("TB_LOG_DIR", "/cache/tb_summary"))
    log_dir.mkdir(parents=True, exist_ok=True)
    obs_dest = os.environ.get("OBS_TB_SUMMARY", "").strip()
    steps = int(os.environ.get("TB_TEST_STEPS", "36"))
    interval = float(os.environ.get("TB_TEST_INTERVAL", "5"))

    writer = SummaryWriter(log_dir=str(log_dir))
    print(f"[tb_test] log_dir={log_dir} steps={steps} interval={interval}s", flush=True)
    if obs_dest:
        print(f"[tb_test] obs_summary={obs_dest}", flush=True)

    for step in range(steps):
        loss = math.exp(-step / 20.0) + 0.05 * math.sin(step / 3.0)
        acc = min(0.99, step / max(steps - 1, 1))
        writer.add_scalar("smoke/loss", loss, step)
        writer.add_scalar("smoke/accuracy", acc, step)
        writer.add_scalar("smoke/lr", 1e-4 * (0.99 ** (step // 10)), step)
        writer.flush()
        if step % 6 == 0:
            print(f"[tb_test] step={step} loss={loss:.4f} acc={acc:.4f}", flush=True)
        if obs_dest and step % 6 == 0:
            _sync_to_obs(log_dir, obs_dest)
        time.sleep(interval)

    writer.close()
    if obs_dest:
        _sync_to_obs(log_dir, obs_dest)
    print("[tb_test] done", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
