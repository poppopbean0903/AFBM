#!/usr/bin/env python3
"""Evaluation policy derived from canonical benchmark specs.

The launcher asks this module for per-benchmark few-shot count, generation
length, chat-template use, and service stop strings. It validates model/template
compatibility, but it does not mutate model files at evaluation time.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

try:
    from .benchmark_specs import get_spec
except ImportError:  # script execution: python Eval/eval_policy.py
    from benchmark_specs import get_spec

EOT_STR = "<|eot_id|>"
HEADER_STR = "<|start_header_id|>"
DEFAULT_EOS_ID = 100001
DEFAULT_EOS_STR = "<｜end▁of▁sentence｜>"
_GENERIC_MAX_GEN = 512


def _project_dir() -> Path:
    env = os.environ.get("PROJECT_DIR")
    if env:
        return Path(env)
    return Path(__file__).resolve().parent.parent


def _setup_hf_datasets_env() -> None:
    root = _project_dir() / "Dataset" / "hf_dataset"
    os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
    os.environ.setdefault("HF_DATASETS_CACHE", str(root / "datasets"))
    os.environ.setdefault("HF_HOME", str(root))


def _load_hf_dataset(dataset_id: str, split: str = "test", config: str | None = None):
    _setup_hf_datasets_env()
    from datasets import load_dataset

    kwargs = {"split": split}
    if config:
        kwargs["name"] = config
    prev_offline = os.environ.get("HF_DATASETS_OFFLINE")
    try:
        os.environ["HF_DATASETS_OFFLINE"] = "1"
        return load_dataset(dataset_id, **kwargs)
    except Exception:
        if prev_offline is None:
            os.environ.pop("HF_DATASETS_OFFLINE", None)
        else:
            os.environ["HF_DATASETS_OFFLINE"] = prev_offline
        return load_dataset(dataset_id, **kwargs)


def _read_json(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def model_chat_template(model_dir: str) -> str:
    md = Path(model_dir)
    cfg = _read_json(md / "tokenizer_config.json")
    tpl = cfg.get("chat_template")
    if isinstance(tpl, str) and tpl:
        return tpl
    ct = _read_json(md / "chat_template.json")
    tpl2 = ct.get("chat_template")
    if isinstance(tpl2, str) and tpl2:
        return tpl2
    jinja = md / "chat_template.jinja"
    if jinja.is_file():
        tpl3 = jinja.read_text(encoding="utf-8").strip()
        if tpl3:
            return tpl3
    return ""


def model_hf_type(model_dir: str) -> str:
    d = _read_json(Path(model_dir) / "config.json")
    mt = d.get("model_type")
    return mt if isinstance(mt, str) else ""


# Code gen: n-gram ban / repetition_penalty destroys valid repeats (indent, APIs, fences).
_NO_REPETITION_BENCHES = frozenset(
    {
        "live_code_bench",
        "humaneval",
        "mbpp",
        "swe_bench_verified",
    }
)


def build_generation_config(
    *,
    model_dir: str,
    max_tokens: int,
    eos_token_id: int,
    stop_strings: list[str] | None = None,
    vllm: bool = False,
    base_model: bool = True,
    bench: str | None = None,
) -> dict:
    """Evalscope generation_config; HF path needs repetition_penalty for DeepSeek base MoE."""
    stops = stop_strings or []
    extra: dict = {"eos_token_id": eos_token_id}
    cfg: dict = {
        "max_tokens": max_tokens,
        "temperature": 0.0,
        "extra_body": extra,
    }
    if not vllm:
        cfg["do_sample"] = False
    if stops:
        cfg["stop_seqs"] = stops
    allow_rp = True
    if bench:
        try:
            allow_rp = get_spec(bench).name not in _NO_REPETITION_BENCHES
        except Exception:
            allow_rp = bench not in _NO_REPETITION_BENCHES
    if (
        allow_rp
        and base_model
        and model_hf_type(model_dir) in ("deepseek_v2", "deepseek_v3")
    ):
        rp = float(os.environ.get("EVAL_REPETITION_PENALTY", "1.1"))
        ngram = int(os.environ.get("EVAL_NO_REPEAT_NGRAM", "12"))
        extra["repetition_penalty"] = rp
        extra["no_repeat_ngram_size"] = ngram
        cfg["repetition_penalty"] = rp
    return cfg


def model_eos(model_dir: str) -> tuple[int, str]:
    md = Path(model_dir)
    eos_id = DEFAULT_EOS_ID
    for fn in ("generation_config.json", "config.json"):
        d = _read_json(md / fn)
        if isinstance(d.get("eos_token_id"), int):
            eos_id = d["eos_token_id"]
            break
    tcfg = _read_json(md / "tokenizer_config.json")
    eos_tok = tcfg.get("eos_token")
    if isinstance(eos_tok, dict):
        eos_tok = eos_tok.get("content")
    if not isinstance(eos_tok, str) or not eos_tok:
        eos_tok = DEFAULT_EOS_STR
    return eos_id, eos_tok


def ensure_sft_chat_template(model_dir: str) -> bool:
    """Explicit model-prep helper; intentionally not called from build_policy/main."""
    if EOT_STR in model_chat_template(model_dir):
        return False
    infer_dir = Path(__file__).resolve().parent.parent / "Scripts" / "Inference"
    sys.path.insert(0, str(infer_dir))
    try:
        from chat_template import _patch_dir  # type: ignore

        _patch_dir(model_dir)
        return True
    finally:
        if str(infer_dir) in sys.path:
            sys.path.remove(str(infer_dir))


def detect_model_type(base_flag) -> str:
    return "base" if str(base_flag) in {"1", "true", "True"} else "sft"


def _env_override(bench: str, suffix: str) -> str | None:
    key = "".join(c if c.isalnum() else "_" for c in bench.upper()) + "_" + suffix
    val = os.environ.get(key)
    return val if val not in (None, "") else None


def _validate_sft_template(model_dir: str, chat_tpl: str) -> str:
    if not chat_tpl:
        return (
            f"SFT model {model_dir} has no tokenizer chat_template; "
            "write the training chat template during model preparation before evaluation."
        )
    missing = [token for token in (HEADER_STR, EOT_STR) if token not in chat_tpl]
    if missing:
        return (
            f"SFT model {model_dir} chat_template is not the training template; "
            f"missing {', '.join(missing)}. Refuse to auto-patch during evaluation."
        )
    return ""


def build_policy(model_dir: str, bench: str, base_flag) -> dict:
    from benchmark_specs import BASE_IDENTITY_CHAT_TEMPLATE

    spec = get_spec(bench)
    model_type = detect_model_type(base_flag)
    chat_tpl = model_chat_template(model_dir)
    eos_id, eos_str = model_eos(model_dir)

    validation_error = _validate_sft_template(model_dir, chat_tpl) if model_type == "sft" else ""

    fewshot = spec.default_num_fewshot
    fewshot_src = "benchmark_spec" if fewshot is not None else "task_default"
    env_fs = _env_override(spec.name, "NUM_FEWSHOT") or _env_override(bench, "NUM_FEWSHOT")
    if env_fs is not None:
        fewshot, fewshot_src = int(env_fs), "explicit_env"

    max_gen = spec.default_max_gen_toks if spec.default_max_gen_toks is not None else _GENERIC_MAX_GEN
    max_gen_src = "benchmark_spec" if spec.default_max_gen_toks is not None else "generic_default"
    env_mg = _env_override(spec.name, "MAX_GEN_TOKS") or _env_override(bench, "MAX_GEN_TOKS")
    if env_mg is not None:
        max_gen, max_gen_src = int(env_mg), "explicit_env"

    # SFT + lm_eval few-shot generation (BBH/GSM8K/MMLU-Pro): chat template must
    # wrap each shot as its own turn; otherwise the whole CoT block is one user
    # message and get-answer / #### extraction collapses.
    fewshot_as_multiturn = False
    evalscope_chat_template = ""
    if model_type == "base":
        apply_chat = False
        stop_strings: list[str] = []
        # Some evalscope prompts include "User:" / "Assistant:" markers; without
        # explicit turn stops the base model may loop dialogue and never emit EOS.
        stop_strings_service = [
            eos_str,
            "\n\nUser:",
            "\nUser:",
            "User:",
            "\n\nAssistant:",
            "\nAssistant:",
            "Assistant:",
        ]
        # LiveCodeBench: instruction+code fences, not dialogue. Keep only EOS so
        # "User:" / "Assistant:" do not truncate code or problem text echoes.
        if spec.name == "live_code_bench":
            stop_strings_service = [eos_str]
        # Base evalscope generative paths still apply tokenizer.chat_template to
        # ChatMessageUser. Identity rendering avoids User:/Assistant: loops.
        if spec.name in ("gpqa", "gpqa_gen", "math500"):
            evalscope_chat_template = BASE_IDENTITY_CHAT_TEMPLATE
        # GPQA also needs question-boundary stops because it is a short letter task.
        if spec.name in ("gpqa", "gpqa_gen"):
            stop_strings_service = [
                eos_str,
                "\n\nQuestion:",
                "\nQuestion:",
                "\n\nUser:",
                "\nUser:",
                "User:",
                "\n\nAssistant:",
                "\nAssistant:",
                "Assistant:",
            ]
    else:
        apply_chat = True
        # For lm_eval we preserve official YAML until lists. Service-style evaluators
        # still need the SFT literal stop because this model often does not emit EOS.
        stop_strings = []
        stop_strings_service = [EOT_STR]
        if (
            spec.backend == "lm_eval"
            and fewshot is not None
            and int(fewshot) > 0
        ):
            fewshot_as_multiturn = True

    return {
        "model_type": model_type,
        "bench": spec.name,
        "task": spec.task,
        "backend": spec.backend,
        "apply_chat_template": apply_chat,
        "fewshot_as_multiturn": fewshot_as_multiturn,
        "num_fewshot": fewshot,
        "num_fewshot_source": fewshot_src,
        "max_gen_toks": max_gen,
        "max_gen_toks_source": max_gen_src,
        "stop_strings": stop_strings,
        "stop_strings_service": stop_strings_service,
        "eos_token_id": eos_id,
        "eos_token": eos_str,
        "chat_template_present": bool(chat_tpl),
        "evalscope_chat_template": evalscope_chat_template,
        "validation_error": validation_error,
    }


def _shell_quote(s: str) -> str:
    return "'" + s.replace("'", "'\\''") + "'"


def emit_shell(p: dict) -> None:
    lines = [
        f"POLICY_MODEL_TYPE={p['model_type']}",
        f"POLICY_BACKEND={p['backend']}",
        f"POLICY_TASK={p['task']}",
        f"POLICY_APPLY_CHAT_TEMPLATE={1 if p['apply_chat_template'] else 0}",
        f"POLICY_FEWSHOT_AS_MULTITURN={1 if p.get('fewshot_as_multiturn') else 0}",
        f"POLICY_NUM_FEWSHOT={'' if p['num_fewshot'] is None else p['num_fewshot']}",
        f"POLICY_NUM_FEWSHOT_SOURCE={p['num_fewshot_source']}",
        f"POLICY_MAX_GEN_TOKS={p['max_gen_toks']}",
        f"POLICY_MAX_GEN_TOKS_SOURCE={p['max_gen_toks_source']}",
        "POLICY_STOP_STRINGS=" + _shell_quote("\n".join(p["stop_strings"])),
        "POLICY_STOP_STRINGS_SERVICE=" + _shell_quote("\n".join(p["stop_strings_service"])),
        "POLICY_STOP_STRINGS_JSON=" + _shell_quote(json.dumps(p["stop_strings_service"], ensure_ascii=False)),
        "POLICY_EVALSCOPE_CHAT_TEMPLATE=" + _shell_quote(p.get("evalscope_chat_template") or ""),
        f"POLICY_EOS_TOKEN_ID={p['eos_token_id']}",
        "POLICY_EOS_TOKEN=" + _shell_quote(p["eos_token"]),
        f"POLICY_VALIDATION_ERROR={_shell_quote(p['validation_error'])}",
    ]
    print("\n".join(lines))


def log_policy(p: dict, stream=sys.stderr) -> None:
    print(
        f">>> [eval_policy] bench={p['bench']} task={p['task']} backend={p['backend']} "
        f"model_type={p['model_type']} apply_chat_template={p['apply_chat_template']} "
        f"fewshot_as_multiturn={p.get('fewshot_as_multiturn', False)} "
        f"num_fewshot={p['num_fewshot']}({p['num_fewshot_source']}) "
        f"max_gen_toks={p['max_gen_toks']}({p['max_gen_toks_source']}) "
        f"stop_strings={p['stop_strings']} stop_strings_service={p['stop_strings_service']} "
        f"eos=({p['eos_token']!r},{p['eos_token_id']})",
        file=stream,
    )


def preview_prompt(model_dir: str, bench: str, p: dict, n: int = 1, stream=sys.stderr) -> None:
    questions = _load_sample_questions(bench, n)
    for i, q in enumerate(questions):
        rendered = _render_prompt(model_dir, bench, p, q)
        print(
            f">>> [eval_policy] rendered prompt preview ({bench} #{i}) "
            f"[model_type={p['model_type']} apply_chat={p['apply_chat_template']}]:",
            file=stream,
        )
        print("----------8<----------", file=stream)
        print(rendered, file=stream)
        print("---------->8----------", file=stream)


def _load_sample_questions(bench: str, n: int) -> list[str]:
    placeholder = "Natalia sold clips to 48 friends, then half as many. How many in total?"
    try:
        spec = get_spec(bench)
        if spec.name == "gsm8k":
            ds = _load_hf_dataset("openai/gsm8k", split="test", config="main")
            return [ds[i]["question"] for i in range(min(n, len(ds)))]
        if spec.name == "math500":
            ds = _load_hf_dataset("AI-ModelScope/MATH-500", split="test")
            key = "problem" if "problem" in ds.column_names else ds.column_names[0]
            return [ds[i][key] for i in range(min(n, len(ds)))]
    except Exception as exc:
        print(f">>> [eval_policy] preview: dataset load failed ({exc}); using placeholder", file=sys.stderr)
    return [placeholder for _ in range(n)]


def _render_prompt(model_dir: str, bench: str, p: dict, question: str) -> str:
    spec = get_spec(bench)
    if spec.name == "gsm8k":
        doc = f"Question: {question}\nAnswer:"
    elif spec.name == "math500":
        doc = f"{question}\nPlease reason step by step, and put your final answer within \\boxed{{}}."
    else:
        doc = question
    if not p["apply_chat_template"]:
        if spec.name == "gsm8k" and p.get("num_fewshot"):
            return "[official lm-eval 5-shot examples precede this question]\n\n" + doc
        return doc
    try:
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_dir, trust_remote_code=True)
        return tok.apply_chat_template(
            [{"role": "user", "content": doc}],
            tokenize=False,
            add_generation_prompt=True,
        )
    except Exception as exc:
        return f"[apply_chat_template failed: {exc}]\n{doc}"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--base-model", default=os.environ.get("EVAL_BASE_MODEL", "0"))
    ap.add_argument("--shell", action="store_true", help="emit shell var assignments")
    ap.add_argument("--check", action="store_true", help="validate only; exit non-zero on error")
    ap.add_argument("--preview", type=int, default=0, help="print N rendered prompts to stderr")
    ap.add_argument("--log", action="store_true", help="log policy to stderr")
    args = ap.parse_args()

    p = build_policy(args.model, args.bench, args.base_model)
    if args.log:
        log_policy(p)
    if p["validation_error"]:
        print(f"!!! [eval_policy] {p['validation_error']}", file=sys.stderr)
        if args.shell:
            emit_shell(p)
        if args.check or args.shell:
            sys.exit(3)
    if args.preview > 0:
        preview_prompt(args.model, args.bench, p, args.preview)
    if args.shell:
        emit_shell(p)
    elif not args.check:
        print(json.dumps(p, ensure_ascii=False))


if __name__ == "__main__":
    main()
