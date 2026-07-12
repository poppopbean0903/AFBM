# coding=utf-8
"""Ascend NPU workarounds for Investigation (int argsort -> float32 for AiCore)."""
from __future__ import annotations

import torch

_patched = False


def enable_npu_compat() -> None:
    global _patched
    if _patched:
        return
    if not (hasattr(torch, "npu") and torch.npu.is_available()):
        return
    _orig = torch.Tensor.argsort

    def _argsort(self, *args, **kwargs):
        if self.dtype in (torch.int32, torch.int64):
            return _orig(self.float(), *args, **kwargs)
        return _orig(self, *args, **kwargs)

    torch.Tensor.argsort = _argsort
    _patched = True
