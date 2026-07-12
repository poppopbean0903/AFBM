#!/usr/bin/env python3
"""Keep Ascend NPU util > 0 so ModelArts does not kill CPU-only phases (e.g. LiveBench grading)."""
from __future__ import annotations

import os
import signal
import sys
import time


def main() -> int:
    device = sys.argv[1] if len(sys.argv) > 1 else os.environ.get("NPU_KEEPALIVE_DEVICE", "0")
    interval = float(os.environ.get("NPU_KEEPALIVE_INTERVAL", "45"))
    size = int(os.environ.get("NPU_KEEPALIVE_SIZE", "256"))
    os.environ["ASCEND_RT_VISIBLE_DEVICES"] = str(device)
    os.environ.setdefault("NPU_VISIBLE_DEVICES", str(device))

    stop = {"flag": False}

    def _stop(*_a):
        stop["flag"] = True

    signal.signal(signal.SIGTERM, _stop)
    signal.signal(signal.SIGINT, _stop)

    import torch
    import torch_npu  # noqa: F401

    dev = torch.device("npu:0")
    print(f"[npu_keepalive] device={device} interval={interval}s size={size}", flush=True)
    while not stop["flag"]:
        x = torch.randn(size, size, device=dev, dtype=torch.float16)
        y = x @ x
        torch.npu.synchronize()
        del x, y
        time.sleep(interval)
    print("[npu_keepalive] stop", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
