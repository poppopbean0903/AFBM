"""Load canonical mixed-dataset JSONL for SFT training."""

from __future__ import annotations

import os
from typing import Any, Dict, List, Optional

from datasets import load_dataset


MIXED_DATA_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "../../Dataset/mixed_dataset")
)


def resolve_mixture_path(mixture: str) -> str:
    mixture = mixture.strip()
    if os.path.isfile(mixture):
        return mixture
    candidate = os.path.join(MIXED_DATA_ROOT, "data/mixtures", mixture, "train.jsonl")
    if os.path.isfile(candidate):
        return candidate
    raise FileNotFoundError(f"Mixture not found: {mixture} (tried {candidate})")


def canonical_to_fields(example: dict) -> Optional[dict]:
    messages = example.get("messages") or []
    if len(messages) < 2:
        return None
    user = (messages[0].get("content") or "").strip()
    assistant = (messages[-1].get("content") or "").strip()
    if not user or not assistant:
        return None
    return {"instruction": user, "input": "", "output": assistant}


def make_mixed_process_func(tokenizer, max_length: int):
    """Tokenize canonical messages; loss only on assistant tokens."""

    def _fallback_prompt(user_text: str) -> str:
        return f"User: {user_text}\n\nAssistant:"

    def process_func(example: dict) -> dict:
        messages = example.get("messages") or []
        if len(messages) < 2:
            return {"input_ids": [], "attention_mask": [], "labels": []}

        user = (messages[0].get("content") or "").strip()
        assistant = (messages[-1].get("content") or "").strip()
        if not user or not assistant:
            return {"input_ids": [], "attention_mask": [], "labels": []}

        if getattr(tokenizer, "chat_template", None):
            prompt_msgs = messages[:-1]
            prompt_ids = tokenizer.apply_chat_template(
                prompt_msgs,
                tokenize=True,
                add_generation_prompt=True,
            )
            full_ids = tokenizer.apply_chat_template(
                messages,
                tokenize=True,
                add_generation_prompt=False,
            )
        else:
            prompt = _fallback_prompt(user)
            answer = assistant
            p = tokenizer(prompt, add_special_tokens=False)
            a = tokenizer(answer, add_special_tokens=False)
            prompt_ids = p["input_ids"]
            full_ids = prompt_ids + a["input_ids"]

        if len(full_ids) <= len(prompt_ids):
            return {"input_ids": [], "attention_mask": [], "labels": []}

        input_ids = full_ids[:max_length]
        prompt_len = min(len(prompt_ids), len(input_ids))
        labels = [-100] * prompt_len + input_ids[prompt_len:]
        attention_mask = [1] * len(input_ids)
        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

    return process_func


def load_mixed_dataset(
    mixture: str,
    tokenizer,
    max_length: int = 4096,
    *,
    num_proc: int = 4,
    max_samples: Optional[int] = None,
):
    path = resolve_mixture_path(mixture)
    ds = load_dataset("json", data_files=path, split="train")
    if max_samples is not None and max_samples > 0:
        ds = ds.select(range(min(max_samples, len(ds))))

    process_func = make_mixed_process_func(tokenizer, max_length)
    tokenized = ds.map(
        process_func,
        remove_columns=ds.column_names,
        num_proc=num_proc,
        desc=f"tokenize {os.path.basename(path)}",
    )
    tokenized = tokenized.filter(lambda x: len(x["input_ids"]) > 0)
    if len(tokenized) == 0:
        raise ValueError(f"Mixture empty after filtering: {path}")
    return tokenized


def smoke_test_load(mixture: str, model_path: str, max_length: int = 4096, n: int = 8) -> dict:
    from transformers import AutoTokenizer

    path = resolve_mixture_path(mixture)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    ds = load_mixed_dataset(mixture, tokenizer, max_length=max_length, num_proc=1, max_samples=n)
    sample = ds[0]
    return {
        "mixture_path": path,
        "rows_loaded": len(ds),
        "sample_len": len(sample["input_ids"]),
        "n_label_tokens": sum(1 for x in sample["labels"] if x != -100),
    }
