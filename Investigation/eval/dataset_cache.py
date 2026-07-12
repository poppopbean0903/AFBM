# coding=utf-8
"""Prefetch lm_eval datasets once, then run workers offline to avoid HF rate limits."""
from __future__ import annotations

import os

# (repo, config) — mmlu uses all subject configs
_TASK_LOAD = {
    "mmlu": ("cais/mmlu", None),
    "gsm8k": ("openai/gsm8k", "main"),
    "wikitext": ("wikitext", "wikitext-2-raw-v1"),
}


def configure_hf_download() -> None:
    """Use HF mirror + project cache dirs for dataset prefetch (needs network)."""
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    root = os.environ.get("HF_HOME") or os.environ.get("HF_CACHE_ROOT")
    if root:
        os.environ.setdefault("HF_HOME", root)
        os.environ.setdefault("HF_HUB_CACHE", os.path.join(root, "hub"))
        os.environ.setdefault("HF_DATASETS_CACHE", os.path.join(root, "datasets"))
        os.environ.setdefault("TRANSFORMERS_CACHE", os.path.join(root, "transformers"))


def enable_hf_offline() -> None:
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"


def _clear_hf_offline() -> None:
    for key in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ.pop(key, None)


def _try_load_offline(repo: str, config: str | None) -> bool:
    """Return True if the dataset is already in local cache (offline load succeeds)."""
    import os as _os
    old = {k: _os.environ.get(k) for k in ("HF_HUB_OFFLINE", "HF_DATASETS_OFFLINE")}
    _os.environ["HF_HUB_OFFLINE"] = "1"
    _os.environ["HF_DATASETS_OFFLINE"] = "1"
    try:
        from datasets import load_dataset as _load
        if config is not None:
            _load(repo, config)
        else:
            _load(repo)
        return True
    except Exception:
        return False
    finally:
        for k, v in old.items():
            if v is None:
                _os.environ.pop(k, None)
            else:
                _os.environ[k] = v


def prefetch_eval_datasets(tasks: list[str]) -> None:
    needed = {t.strip().lower() for t in tasks if t.strip().lower() in _TASK_LOAD}
    if not needed:
        return
    configure_hf_download()
    print(f"[prefetch] HF_ENDPOINT={os.environ.get('HF_ENDPOINT')}")
    print(f"[prefetch] HF_DATASETS_CACHE={os.environ.get('HF_DATASETS_CACHE', '~/.cache/huggingface/datasets')}")
    from datasets import get_dataset_config_names, load_dataset

    for task in sorted(needed):
        repo, config = _TASK_LOAD[task]
        if task == "mmlu":
            if _try_load_offline(repo, "abstract_algebra"):
                print(f"[prefetch] {repo} already cached (offline)")
                continue
            _clear_hf_offline()
            # temporarily clear proxy so HF mirror is reachable
            _proxy = {k: os.environ.pop(k, None)
                      for k in ("https_proxy", "http_proxy", "HTTPS_PROXY", "HTTP_PROXY")}
            try:
                configs = get_dataset_config_names(repo)
                print(f"[prefetch] {repo} ({len(configs)} configs)")
                for cfg in configs:
                    load_dataset(repo, cfg)
            finally:
                for k, v in _proxy.items():
                    if v is not None:
                        os.environ[k] = v
        else:
            if _try_load_offline(repo, config):
                print(f"[prefetch] {repo} ({config}) already cached (offline)")
                continue
            _clear_hf_offline()
            _proxy = {k: os.environ.pop(k, None)
                      for k in ("https_proxy", "http_proxy", "HTTPS_PROXY", "HTTP_PROXY")}
            try:
                print(f"[prefetch] {repo} ({config})")
                load_dataset(repo, config)
            finally:
                for k, v in _proxy.items():
                    if v is not None:
                        os.environ[k] = v
    enable_hf_offline()
