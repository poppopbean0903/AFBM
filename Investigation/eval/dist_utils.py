# coding=utf-8
"""Distributed inference helpers: auto-detect devices, shard data, merge metrics."""
from __future__ import annotations

import os
import subprocess
import sys
import time
from typing import Any, List, Tuple

import torch


def detect_num_devices(explicit: int | None = None) -> int:
    if explicit is not None and explicit > 0:
        return explicit
    if os.environ.get("INVESTIGATION_NUM_DEVICES"):
        return max(1, int(os.environ["INVESTIGATION_NUM_DEVICES"]))
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES") or os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        ids = [x for x in visible.split(",") if x.strip() != ""]
        if ids:
            return len(ids)
    try:
        import torch_npu  # noqa: F401

        n = torch.npu.device_count()
        if n > 0:
            return n
    except Exception:
        pass
    if torch.cuda.is_available():
        return max(1, torch.cuda.device_count())
    return 1


def device_type() -> str:
    try:
        import torch_npu  # noqa: F401

        if torch.npu.is_available():
            return "npu"
    except Exception:
        pass
    if torch.cuda.is_available():
        return "cuda"
    return "cpu"


def local_device(index: int = 0) -> str:
    return f"{device_type()}:{index}"


def get_accelerator():
    from accelerate import Accelerator

    return Accelerator()


def dist_info(acc=None) -> Tuple[int, int, bool]:
    if acc is None:
        acc = get_accelerator()
    return acc.process_index, acc.num_processes, acc.is_main_process


def is_distributed_launched() -> bool:
    return os.environ.get("INVESTIGATION_DIST_LAUNCHED") == "1"


def visible_device_ids(num_devices: int | None = None) -> List[str]:
    visible = os.environ.get("ASCEND_RT_VISIBLE_DEVICES") or os.environ.get("CUDA_VISIBLE_DEVICES")
    if visible:
        ids = [x.strip() for x in visible.split(",") if x.strip()]
        if ids:
            return ids
    n = num_devices or detect_num_devices()
    return [str(i) for i in range(n)]


_DIST_ENV_PREFIXES = (
    "RANK", "LOCAL_RANK", "WORLD_SIZE", "LOCAL_WORLD_SIZE",
    "MASTER_ADDR", "MASTER_PORT", "GROUP_RANK", "ROLE_",
    "TORCHELASTIC_", "ACCELERATE_", "NCCL_",
)


def worker_env_for_device(device_id: str) -> dict:
    """Env for one independent inference worker bound to a single device."""
    env = os.environ.copy()
    dt = device_type()
    if dt == "npu":
        env["ASCEND_RT_VISIBLE_DEVICES"] = device_id
        env["NPU_VISIBLE_DEVICES"] = device_id
    else:
        env["CUDA_VISIBLE_DEVICES"] = device_id
    for key in list(env.keys()):
        if any(key == p or key.startswith(p) for p in _DIST_ENV_PREFIXES):
            env.pop(key, None)
    if os.environ.get("HF_HUB_OFFLINE") == "1":
        env["HF_HUB_OFFLINE"] = "1"
        env["HF_DATASETS_OFFLINE"] = "1"
    return env


def _worker_stagger_sec() -> float:
    raw = os.environ.get("INVESTIGATION_WORKER_STAGGER_SEC")
    if raw is not None:
        return max(0.0, float(raw))
    return 20.0 if device_type() == "npu" and detect_num_devices() > 1 else 0.0


def launch_independent_workers(
    script_path: str,
    num_devices: int,
    worker_args: List[str],
    output_dir: str,
) -> int:
    """Launch sample-DP workers as isolated single-device processes."""
    ids = visible_device_ids(num_devices)
    stagger = _worker_stagger_sec()
    procs: list[tuple[int, str, subprocess.Popen, Any]] = []
    for rank in range(num_devices):
        if rank > 0 and stagger > 0:
            print(f"[dist] stagger {stagger:.0f}s before rank{rank} (avoid concurrent model load OOM)")
            time.sleep(stagger)
        dev = ids[rank % len(ids)]
        env = worker_env_for_device(dev)
        rank_out = os.path.join(output_dir, f"_rank{rank}")
        os.makedirs(rank_out, exist_ok=True)
        log_path = os.path.join(rank_out, "worker.log")
        cmd = [
            sys.executable, script_path,
            *worker_args,
            "--output_path", rank_out,
            "--worker_rank", str(rank),
            "--num_workers", str(num_devices),
        ]
        print(f"[dist] rank{rank} dev={dev} log={log_path}")
        log_f = open(log_path, "w", encoding="utf-8")
        procs.append((
            rank,
            log_path,
            subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT),
            log_f,
        ))
    rc = 0
    failed: list[tuple[int, str]] = []
    for rank, log_path, proc, log_f in procs:
        proc.wait()
        log_f.close()
        if proc.returncode != 0:
            rc = proc.returncode
            failed.append((rank, log_path))
    if failed:
        print("[dist] worker failure summary:")
        for rank, log_path in failed:
            tail = ""
            try:
                with open(log_path, encoding="utf-8", errors="replace") as f:
                    lines = f.readlines()
                    tail = "".join(lines[-20:])
            except OSError:
                pass
            print(f"  rank{rank} rc={rc} log={log_path}")
            if tail.strip():
                print("  --- log tail ---")
                for line in tail.rstrip().splitlines():
                    print(f"  | {line}")
    return rc


def relaunch_with_accelerate(script_path: str, num_devices: int, extra_args: List[str], main_port: int = 29700) -> int:
    """Re-invoke current script under accelerate launch (sample DP)."""
    if num_devices <= 1 or is_distributed_launched():
        return -1
    env = os.environ.copy()
    env["INVESTIGATION_DIST_LAUNCHED"] = "1"
    env["INVESTIGATION_NUM_DEVICES"] = str(num_devices)
    cmd = [
        sys.executable, "-m", "accelerate.commands.launch",
        "--num_processes", str(num_devices),
        "--main_process_port", str(main_port),
        script_path,
        *extra_args,
        "--num_devices", "1",  # worker: already sharded by accelerate
    ]
    print(f"[dist] relaunch: {' '.join(cmd)}")
    return subprocess.call(cmd, env=env)


def shard_dataset(ds, rank: int, world_size: int):
    if world_size <= 1:
        return ds
    n = len(ds)
    if n == 0:
        return ds
    return ds.select(list(range(rank, n, world_size)))


def all_gather_object(acc, obj: Any) -> List[Any]:
    if acc.num_processes <= 1:
        return [obj]
    gathered = [None for _ in range(acc.num_processes)]
    import torch.distributed as dist

    if dist.is_initialized():
        dist.all_gather_object(gathered, obj)
    else:
        gathered = [obj]
    return gathered


def reduce_weighted_loss(acc, loss_sum: float, token_count: int) -> Tuple[float, int]:
    if acc.num_processes <= 1:
        return loss_sum, token_count
    t = torch.tensor([loss_sum, float(token_count)], device=acc.device, dtype=torch.float32)
    import torch.distributed as dist

    if dist.is_initialized():
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
    return float(t[0].item()), int(t[1].item())


def reduce_tensors(acc, *tensors: torch.Tensor) -> None:
    """All-reduce tensors in-place (sample-DP merge)."""
    if acc.num_processes <= 1:
        return
    import torch.distributed as dist

    if not dist.is_initialized():
        return
    for t in tensors:
        dist.all_reduce(t, op=dist.ReduceOp.SUM)
