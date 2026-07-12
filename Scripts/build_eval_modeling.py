#!/usr/bin/env python3
"""官方 MoEGate(fp32) + NPU/transformers 兼容 modeling -> eval 用 official/modeling_deepseek.py"""
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MAIN = ROOT / "Model/ds_v2_lite/modeling_deepseek.py"
OUT = ROOT / "Model/ds_v2_lite/official/modeling_deepseek.py"
CFG_OUT = ROOT / "Model/ds_v2_lite/official/configuration_deepseek.py"
HF_CFG = ROOT / "Model/ds_v2_lite/official/hf_configuration_deepseek.py"
BUILD = ROOT / "Scripts/build_modeling.py"


def main():
    import subprocess

    subprocess.check_call([sys.executable, str(BUILD)])
    if not MAIN.is_file():
        raise SystemExit(f"missing {MAIN}")
    shutil.copy2(MAIN, OUT)
    if HF_CFG.is_file():
        CFG_OUT.write_text(HF_CFG.read_text(encoding="utf-8"), encoding="utf-8")

    import py_compile

    py_compile.compile(str(OUT), doraise=True)
    print(f">>> [build_eval_modeling] wrote {OUT}")


if __name__ == "__main__":
    main()
