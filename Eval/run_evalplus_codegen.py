#!/usr/bin/env python3
"""evalplus.codegen wrapper: trust_remote_code + model-native EOS stop strings."""

from __future__ import annotations

import sys

from transformers import AutoTokenizer

_orig_from_pretrained = AutoTokenizer.from_pretrained


def _from_pretrained(*args, **kwargs):
    kwargs.setdefault("trust_remote_code", True)
    return _orig_from_pretrained(*args, **kwargs)


AutoTokenizer.from_pretrained = _from_pretrained  # type: ignore[method-assign]


def _model_path_from_argv(argv: list[str]) -> str | None:
    for i, a in enumerate(argv):
        if a in ("--model", "-m") and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith("--model="):
            return a.split("=", 1)[1]
    return None


def _eos_stop_strings(model_path: str) -> list[str]:
    try:
        tok = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
    except Exception as exc:
        print(f">>> [evalplus] tokenizer load failed ({exc}); skip eos stop inject", file=sys.stderr)
        return []
    stops: list[str] = []
    eos = getattr(tok, "eos_token", None)
    if isinstance(eos, str) and eos:
        stops.append(eos)
    for extra in (
        "<｜end▁of▁sentence｜>",
        "<|endoftext|>",
        "[EOS]",
        "<|eot_id|>",
    ):
        if extra in stops:
            continue
        try:
            tid = tok.convert_tokens_to_ids(extra)
            unk = getattr(tok, "unk_token_id", None)
            if tid is not None and tid != unk:
                stops.append(extra)
        except Exception:
            pass
    return stops


def _inject_eos_into_evalplus_stops(model_path: str) -> None:
    """Append model EOS to EvalPlus provider.utility.EOS (used by HF backend)."""
    extra = _eos_stop_strings(model_path)
    if not extra:
        return
    try:
        from evalplus.provider import utility as util
    except Exception as exc:
        print(f">>> [evalplus] cannot import provider.utility ({exc})", file=sys.stderr)
        return

    cur = list(getattr(util, "EOS", []) or [])
    for s in extra:
        if s not in cur:
            cur.append(s)
    util.EOS = cur
    print(f">>> [evalplus] patched provider.utility.EOS += {extra}", file=sys.stderr)

    # Keep in-memory DecoderBase instances that already copied EOS in sync if any.
    try:
        from evalplus.provider import base as pbase

        if hasattr(pbase, "DecoderBase"):
            # New instances read util.EOS; existing ones already constructed later.
            pass
    except Exception:
        pass


def main() -> None:
    model = _model_path_from_argv(sys.argv[1:])
    if model:
        _inject_eos_into_evalplus_stops(model)
    from evalplus.codegen import main as codegen_main

    codegen_main()


if __name__ == "__main__":
    main()
