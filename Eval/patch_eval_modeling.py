#!/usr/bin/env python3
"""就地修补第三方 DeepSeek/Kimi modeling_*.py 以兼容 transformers>=4.53 的评测。

修复两类问题 (幂等, 无匹配则 no-op):
  1. past_key_values.seen_tokens -> get_seq_length()  (DynamicCache 已移除 seen_tokens)
  2. 生成解码期 attention_mask 与 kv_seq_len 差 1 的 off-by-one:
     旧版 eager attention 会硬断言 mask.size()==(bsz,1,q_len,kv_seq_len) 并 raise,
     在 transformers 新版 generate 的分层 DynamicCache 下偶发差 1 -> gsm8k/mmlu_pro 崩溃。
     改为将 mask 对齐到 kv_seq_len (右对齐: 过长切尾, 过短前补 0=可见)。
"""
import json
import os
import re
import sys
from pathlib import Path

ASSERT_RE = re.compile(
    r"(?P<indent>[ \t]*)if attention_mask\.size\(\) != \(bsz, 1, q_len, kv_seq_len\):\s*\n"
    r"[ \t]*raise ValueError\(\s*\n"
    r'[ \t]*f"Attention mask should be of size.*?\n'
    r"[ \t]*\)\s*\n",
    re.DOTALL,
)


def _mask_align_block(indent: str) -> str:
    i = indent
    return (
        f"{i}if attention_mask.size(-1) != kv_seq_len:\n"
        f"{i}    if attention_mask.size(-1) > kv_seq_len:\n"
        f"{i}        attention_mask = attention_mask[..., -kv_seq_len:]\n"
        f"{i}    else:\n"
        f"{i}        attention_mask = torch.nn.functional.pad(\n"
        f"{i}            attention_mask, (kv_seq_len - attention_mask.size(-1), 0)\n"
        f"{i}        )\n"
    )


def patch_text(text: str) -> tuple[str, list[str]]:
    changed = []
    if "past_key_values.get_max_length()" in text:
        text = text.replace(
            "past_key_values.get_max_length()",
            'getattr(past_key_values, "get_max_length", lambda: None)()',
        )
        changed.append("get_max_length->getattr")
    if "past_key_values.seen_tokens" in text:
        text = text.replace("past_key_values.seen_tokens", "past_key_values.get_seq_length()")
        changed.append("seen_tokens->get_seq_length")
    new_text, n = ASSERT_RE.subn(lambda m: _mask_align_block(m.group("indent")), text)
    if n:
        text = new_text
        changed.append(f"attention_mask_align x{n}")
    return text, changed


def _hf_module_cache_name(model_dir: Path) -> str:
    return model_dir.name.replace("-", "_hyphen_")


def _purge_pycache(root: Path) -> None:
    import shutil
    for p in root.rglob("__pycache__"):
        if p.is_dir():
            shutil.rmtree(p, ignore_errors=True)


def _find_v3_remote_dir(model_dir: Path, hf_homes: list[Path]) -> Path | None:
    name = _hf_module_cache_name(model_dir)
    conf_name = "configuration_deepseek.py"
    for home in hf_homes:
        cache = home / "modules" / "transformers_modules" / name
        conf = cache / conf_name
        if conf.is_file() and "DeepseekV3Config" in conf.read_text(encoding="utf-8"):
            return cache
    local_conf = model_dir / conf_name
    if local_conf.is_file() and "DeepseekV3Config" in local_conf.read_text(encoding="utf-8"):
        return model_dir
    return None


def sync_v3_remote_code(model_dir: Path, hf_home: Path) -> None:
    """Moonlight packaging ships V2-named remote code while config.json maps V3 classes."""
    cfg_path = model_dir / "config.json"
    if not cfg_path.is_file():
        return
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return
    if cfg.get("model_type") != "deepseek_v3":
        return
    conf = model_dir / "configuration_deepseek.py"
    if conf.is_file() and "DeepseekV3Config" in conf.read_text(encoding="utf-8"):
        return
    default_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    homes: list[Path] = []
    for h in (default_home, Path.home() / ".cache" / "huggingface", hf_home):
        if h not in homes:
            homes.append(h)
    src_dir = _find_v3_remote_dir(model_dir, homes)
    if src_dir is None:
        print(f">>> [patch_eval_modeling] no V3 remote code for {model_dir.name}, skip sync")
        return
    for fn in ("configuration_deepseek.py", "modeling_deepseek.py"):
        src = src_dir / fn
        if not src.is_file():
            continue
        text = src.read_text(encoding="utf-8")
        if fn.startswith("configuration") and "DeepseekV3Config" not in text:
            continue
        for dst_root in (model_dir, *(h / "modules" / "transformers_modules" / _hf_module_cache_name(model_dir) for h in homes)):
            if not dst_root.is_dir() and dst_root != model_dir:
                continue
            dst = dst_root / fn
            dst.write_text(text, encoding="utf-8")
            _purge_pycache(dst_root)
        print(f">>> [patch_eval_modeling] synced {fn} -> {model_dir} (+ HF caches)")


def patch_dir(model_dir: Path) -> int:
    files = sorted(model_dir.glob("modeling_*.py"))
    if not files:
        return 0
    import py_compile
    rc = 0
    for f in files:
        original = f.read_text(encoding="utf-8")
        patched, changed = patch_text(original)
        if not changed:
            continue
        f.write_text(patched, encoding="utf-8")
        try:
            py_compile.compile(str(f), doraise=True)
        except py_compile.PyCompileError as e:
            f.write_text(original, encoding="utf-8")
            print(f"!!! [patch_eval_modeling] revert {f} (compile failed): {e}", file=sys.stderr)
            rc = 1
            continue
        print(f">>> [patch_eval_modeling] patched {f}: {', '.join(changed)}")
    return rc


def patch_hf_modules_cache(hf_home: Path) -> int:
    """evalscope 可能从 HF modules 缓存加载 modeling, 而非已 patch 的 checkpoint。"""
    modules_root = hf_home / "modules" / "transformers_modules"
    if not modules_root.is_dir():
        return 0
    rc = 0
    for sub in sorted(modules_root.iterdir()):
        if sub.is_dir() and patch_dir(sub):
            rc = 1
    return rc


def main(argv: list[str]) -> int:
    if len(argv) < 2:
        print("usage: patch_eval_modeling.py <model_dir> [--hf-home PATH]", file=sys.stderr)
        return 2
    model_dir = Path(argv[1])
    hf_home = None
    for i, arg in enumerate(argv[2:], start=2):
        if arg == "--hf-home" and i + 1 < len(argv):
            hf_home = Path(argv[i + 1])
    if model_dir.is_dir():
        if hf_home is None:
            hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
        sync_v3_remote_code(model_dir, hf_home)
        files = list(model_dir.glob("modeling_*.py"))
        if not files:
            print(f">>> [patch_eval_modeling] no modeling_*.py under {model_dir}")
        elif patch_dir(model_dir):
            return 1
    if hf_home is None:
        hf_home = Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface"))
    if patch_hf_modules_cache(hf_home):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
