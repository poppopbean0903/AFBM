"""SFT 训练时使用的 chat 模板 (Llama-3 风格 header, 回答以 <|eot_id|> 结束)。

与 Scripts/Train/batch_train.py::make_process_func 中的 prompt 拼接保持一致:
    <|start_header_id|>user<|end_header_id|>\n\n{q}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n
合并保存模型时把该模板写入 tokenizer, 评测才能用同一分布的 prompt 并在 <|eot_id|> 停止。
"""
import os
import sys
from pathlib import Path

_TPL_FILE = Path(__file__).resolve().parent / "train_chat_template.jinja"
TRAIN_CHAT_TEMPLATE = _TPL_FILE.read_text(encoding="utf-8").strip()
EOT = "<|eot_id|>"


def set_train_chat_template(tokenizer):
    tokenizer.chat_template = TRAIN_CHAT_TEMPLATE
    return tokenizer


def _patch_dir(model_dir: str):
    """直接写 tokenizer_config.json, 绕过 transformers save_pretrained 版本差异
    (>=4.44 可能把 chat_template 写到 chat_template.json 而非 tokenizer_config.json)。
    打印到 stderr 避免被 bash $(eval_policy.py --shell) 捕获污染 eval "$pol"。"""
    import json
    from pathlib import Path

    model_path = Path(model_dir)
    cfg_path = model_path / "tokenizer_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    existing = cfg.get("chat_template")
    if isinstance(existing, str) and EOT in existing:
        print(f"[chat_template] already training template, skip {model_dir}", file=sys.stderr)
        return
    cfg["chat_template"] = TRAIN_CHAT_TEMPLATE
    cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")
    # Newer Transformers may prefer standalone chat template files. Keep all supported
    # locations aligned so AutoTokenizer cannot fall back to a native base template.
    (model_path / "chat_template.jinja").write_text(TRAIN_CHAT_TEMPLATE, encoding="utf-8")
    (model_path / "chat_template.json").write_text(
        json.dumps({"chat_template": TRAIN_CHAT_TEMPLATE}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    action = "replaced" if existing else "patched"
    print(f"[chat_template] {action} {model_dir}", file=sys.stderr)


if __name__ == "__main__":
    targets = sys.argv[1:]
    if not targets:
        print(f"usage: python {os.path.basename(__file__)} <model_dir> [<model_dir> ...]")
        sys.exit(1)
    for d in targets:
        _patch_dir(d)
