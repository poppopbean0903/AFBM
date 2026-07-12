#!/usr/bin/env python3
"""统一 lm_eval (--log_samples) 与 evalscope (predictions/reviews) 的逐样本诊断。

产出 RESULT_ROOT/<bench>/diagnostics.jsonl, 每行:
  rank, global_sample_id, bench, backend, question, rendered_prompt, full_output,
  ground_truth, extracted_answer, input_tokens, output_tokens, stop_reason,
  hit_max_tokens, time_sec, correct
并打印统计 (hit_max_tokens_count/eos_stop_count/custom_stop_count/avg|max output_tokens/
avg|max time/extraction_failure_rate) + 按策略选出的代表样本 (可 grep: [DIAG_SAMPLE])。
统计写入 RESULT_ROOT/<bench>/diagnostics_stats.json (供 eval_parallel fail-fast 读取)。

输出策略 (env):
  EVAL_DEBUG_SAMPLES=N      前 N 条
  EVAL_LOG_FAILURES=1       错误样本 (correct==0)
  EVAL_LOG_INTERVAL=N       每隔 N 条
  EVAL_LOG_MAX_TOKEN_CASES=N 命中 max_tokens 的样本 (上限 N)
"""
import argparse
import glob
import json
import os
import re
import sys

TAG = "[DIAG_SAMPLE]"


def _envi(name, default):
    try:
        return int(os.environ.get(name, default))
    except (TypeError, ValueError):
        return int(default)


def _norm_text(s):
    if s is None:
        return ""
    if isinstance(s, (list, tuple)):
        s = s[0] if s else ""
    return str(s)


# ---------------- lm_eval ----------------
def _latest(paths):
    paths = [p for p in paths if os.path.isfile(p)]
    return max(paths, key=os.path.getmtime) if paths else None


def parse_lm_eval(out_dir, bench, max_gen_toks, eos_str, tokenizer):
    """读取 lm_eval samples_*.jsonl (优先 flexible-extract / 末个 filter)。"""
    files = glob.glob(os.path.join(out_dir, "**", "samples_*.jsonl"), recursive=True)
    f = _latest(files)
    if not f:
        return []
    # 同一 doc_id 可能有多个 filter 行; 用最后出现的 (通常 flexible-extract) 覆盖
    by_doc = {}
    with open(f, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except json.JSONDecodeError:
                continue
            by_doc[d.get("doc_id")] = d
    records = []
    for doc_id, d in sorted(by_doc.items(), key=lambda kv: (kv[0] is None, kv[0])):
        doc = d.get("doc", {}) or {}
        question = doc.get("question") or doc.get("problem") or doc.get("input") or ""
        args = d.get("arguments") or {}
        rendered = ""
        if isinstance(args, dict) and args:
            first = next(iter(args.values()))
            if isinstance(first, dict):
                rendered = _norm_text(first.get("arg_0"))
            elif isinstance(first, (list, tuple)):
                rendered = _norm_text(first[0] if first else "")
        resps = d.get("resps") or []
        full_output = ""
        if resps and isinstance(resps[0], (list, tuple)) and resps[0]:
            full_output = _norm_text(resps[0][0])
        extracted = _norm_text(d.get("filtered_resps"))
        target = _norm_text(d.get("target"))
        # correct: 取该行的 metric 分数 (exact_match/acc/...)
        correct = None
        for k in ("exact_match", "acc", "acc_norm", "score"):
            if k in d and isinstance(d[k], (int, float)):
                correct = float(d[k]); break
        out_tokens = _count_tokens(full_output, tokenizer)
        in_tokens = _count_tokens(rendered, tokenizer) if rendered else None
        hit_max = out_tokens is not None and out_tokens >= max_gen_toks
        stop_reason = _classify_stop(full_output, None, hit_max, eos_str)
        records.append({
            "global_sample_id": f"{bench}:{doc_id}",
            "bench": bench, "backend": "lm_eval",
            "question": question, "rendered_prompt": rendered,
            "full_output": full_output, "ground_truth": target,
            "extracted_answer": extracted,
            "input_tokens": in_tokens, "output_tokens": out_tokens,
            "stop_reason": stop_reason, "hit_max_tokens": bool(hit_max),
            "time_sec": None, "correct": correct,
        })
    return records


def _count_tokens(text, tokenizer):
    if not text:
        return 0
    if tokenizer is not None:
        try:
            return len(tokenizer.encode(text, add_special_tokens=False))
        except Exception:
            pass
    return len(text.split())


# ---------------- evalscope ----------------
def parse_evalscope(out_dir, bench, max_gen_toks, eos_str):
    pred_files = glob.glob(os.path.join(out_dir, "**", "predictions", "**", "*.jsonl"), recursive=True)
    rev_files = glob.glob(os.path.join(out_dir, "**", "reviews", "**", "*.jsonl"), recursive=True)
    # reviews: 以 (basename) -> {index/sample_id: review}
    reviews = {}
    for rf in rev_files:
        base = os.path.basename(rf)
        for d in _iter_jsonl(rf):
            sid = d.get("sample_id", d.get("index"))
            reviews[(base, sid)] = d
    records = []
    for pf in pred_files:
        base = os.path.basename(pf)
        for d in _iter_jsonl(pf):
            idx = d.get("index")
            mo = d.get("model_output") or {}
            choices = mo.get("choices") or []
            content, stop_reason = "", None
            if choices:
                msg = choices[0].get("message") or {}
                content = _norm_text(msg.get("content"))
                stop_reason = choices[0].get("stop_reason")
            usage = mo.get("usage") or {}
            in_tok = usage.get("input_tokens")
            out_tok = usage.get("output_tokens")
            time_sec = mo.get("time")
            meta = d.get("metadata") or {}
            qid = meta.get("question_id", idx)
            rev = reviews.get((base, idx)) or reviews.get((base, qid)) or {}
            question = rev.get("input", "")
            target = _norm_text(rev.get("target"))
            extracted, correct = "", None
            ss = rev.get("sample_score") or {}
            score = ss.get("score") or {}
            if score:
                extracted = _norm_text(score.get("extracted_prediction"))
                val = score.get("value")
                if isinstance(val, dict):
                    for k in ("acc", "score"):
                        if isinstance(val.get(k), (int, float)):
                            correct = float(val[k]); break
                elif isinstance(val, (int, float)):
                    correct = float(val)
            hit_max = (stop_reason == "max_tokens") or (
                isinstance(out_tok, int) and out_tok >= max_gen_toks)
            cls = _classify_stop(content, stop_reason, hit_max, eos_str)
            records.append({
                "global_sample_id": f"{bench}:{qid}",
                "bench": bench, "backend": "evalscope",
                "question": question, "rendered_prompt": question,
                "full_output": content, "ground_truth": target,
                "extracted_answer": extracted,
                "input_tokens": in_tok, "output_tokens": out_tok,
                "stop_reason": cls, "hit_max_tokens": bool(hit_max),
                "time_sec": time_sec, "correct": correct,
            })
    return records


def _iter_jsonl(path):
    try:
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    yield json.loads(line)
                except json.JSONDecodeError:
                    continue
    except OSError:
        return


def _classify_stop(output_text, stop_reason, hit_max, eos_str):
    """归一化为 max_tokens / eos / custom_stop。"""
    if hit_max or stop_reason == "max_tokens":
        return "max_tokens"
    tail = (output_text or "")[-64:]
    if eos_str and eos_str in tail:
        return "eos"
    if stop_reason in ("stop", "eos", "stop_sequence", None):
        # 无法明确区分时: 文本尾含 eos 视作 eos, 否则视作 custom_stop
        return "custom_stop"
    return str(stop_reason)


# BBH CoT get-answer filter expects "the answer is ..."; missing phrase => EM≈0.
_BBH_ANSWER_RE = re.compile(r"the answer is\s+", re.IGNORECASE)
_GPQA_VALID_LETTERS = frozenset("ABCD")


def _bbh_answer_phrase_hit(text: str) -> bool:
    return bool(_BBH_ANSWER_RE.search(text or ""))


def _gpqa_letter_valid(extracted: str) -> bool:
    s = (extracted or "").strip().upper()
    if not s:
        return False
    # take first A-Z letter if present
    for ch in s:
        if ch.isalpha():
            return ch in _GPQA_VALID_LETTERS
    return False


# ---------------- 统计 & 输出 ----------------
def compute_stats(records, bench: str = ""):
    n = len(records)
    out_toks = [r["output_tokens"] for r in records if isinstance(r["output_tokens"], (int, float))]
    times = [r["time_sec"] for r in records if isinstance(r["time_sec"], (int, float))]
    extract_fail = sum(1 for r in records if not str(r["extracted_answer"]).strip())
    scored = [r for r in records if isinstance(r["correct"], (int, float))]
    acc = (sum(r["correct"] for r in scored) / len(scored)) if scored else None
    # 前 N 条 hit_max 比例 (fail-fast 用): 多数前若干样本跑满 -> 模板/停止符异常
    fn = _envi("EVAL_FAILFAST_N", 8)
    first = records[:fn]
    first_hit = sum(1 for r in first if r["hit_max_tokens"])
    stats = {
        "n_samples": n,
        "first_n": len(first),
        "first_n_hit_max_count": first_hit,
        "first_n_hit_max_ratio": round(first_hit / len(first), 4) if first else 0.0,
        "hit_max_tokens_count": sum(1 for r in records if r["hit_max_tokens"]),
        "eos_stop_count": sum(1 for r in records if r["stop_reason"] == "eos"),
        "custom_stop_count": sum(1 for r in records if r["stop_reason"] == "custom_stop"),
        "max_tokens_stop_count": sum(1 for r in records if r["stop_reason"] == "max_tokens"),
        "avg_output_tokens": round(sum(out_toks) / len(out_toks), 1) if out_toks else None,
        "max_output_tokens": max(out_toks) if out_toks else None,
        "avg_time_sec": round(sum(times) / len(times), 2) if times else None,
        "max_time_sec": round(max(times), 2) if times else None,
        "extraction_failure_count": extract_fail,
        "extraction_failure_rate": round(extract_fail / n, 4) if n else None,
        "accuracy": round(acc, 4) if acc is not None else None,
    }
    bench_l = (bench or "").lower().replace("-", "_")
    if bench_l == "bbh" and n:
        hits = sum(1 for r in records if _bbh_answer_phrase_hit(r.get("full_output") or ""))
        stats["bbh_answer_phrase_hit_count"] = hits
        stats["bbh_answer_phrase_hit_rate"] = round(hits / n, 4)
    if bench_l in ("gpqa", "gpqa_diamond", "gpqa_gen") and n:
        invalid = sum(1 for r in records if not _gpqa_letter_valid(r.get("extracted_answer") or ""))
        stats["gpqa_invalid_letter_count"] = invalid
        stats["gpqa_invalid_letter_rate"] = round(invalid / n, 4)
    return stats


def check_bench_fail_reasons(stats: dict, bench: str) -> list[dict]:
    """Return structured fail-fast reasons beyond hit_max_tokens."""
    reasons: list[dict] = []
    bench_l = (bench or "").lower().replace("-", "_")
    n = int(stats.get("n_samples") or 0)
    if n <= 0:
        return reasons
    if bench_l == "bbh":
        rate = float(stats.get("bbh_answer_phrase_hit_rate") or 0.0)
        thr = float(os.environ.get("EVAL_BBH_ANSWER_PHRASE_MIN", "0.2"))
        if rate < thr:
            reasons.append({
                "reason": "bbh_missing_answer_phrase",
                "bbh_answer_phrase_hit_rate": rate,
                "threshold": thr,
            })
    if bench_l in ("gpqa", "gpqa_diamond", "gpqa_gen"):
        rate = float(stats.get("gpqa_invalid_letter_rate") or 0.0)
        thr = float(os.environ.get("EVAL_GPQA_INVALID_LETTER_MAX", "0.5"))
        if rate >= thr:
            reasons.append({
                "reason": "gpqa_invalid_letter",
                "gpqa_invalid_letter_rate": rate,
                "threshold": thr,
            })
    return reasons


def select_samples(records):
    """按策略 env 选出要打印的样本下标集合。"""
    n = len(records)
    chosen = {}
    dbg = _envi("EVAL_DEBUG_SAMPLES", 0)
    for i in range(min(dbg, n)):
        chosen.setdefault(i, "first_n")
    if os.environ.get("EVAL_LOG_FAILURES", "0") not in ("0", "", "false"):
        for i, r in enumerate(records):
            if isinstance(r["correct"], (int, float)) and r["correct"] == 0:
                chosen.setdefault(i, "failure")
    interval = _envi("EVAL_LOG_INTERVAL", 0)
    if interval > 0:
        for i in range(0, n, interval):
            chosen.setdefault(i, "interval")
    maxcases = _envi("EVAL_LOG_MAX_TOKEN_CASES", 0)
    if maxcases > 0:
        c = 0
        for i, r in enumerate(records):
            if r["hit_max_tokens"]:
                chosen.setdefault(i, "max_token_case"); c += 1
                if c >= maxcases:
                    break
    # 提取失败样本 (始终给少量代表, 受 EVAL_LOG_FAILURES 控制)
    if os.environ.get("EVAL_LOG_FAILURES", "0") not in ("0", "", "false"):
        c = 0
        for i, r in enumerate(records):
            if not str(r["extracted_answer"]).strip():
                chosen.setdefault(i, "extract_fail"); c += 1
                if c >= max(1, _envi("EVAL_DEBUG_SAMPLES", 3)):
                    break
    return chosen


def _truncate(s, n=1200):
    s = str(s)
    return s if len(s) <= n else s[:n] + f"...<+{len(s)-n} chars>"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--result-root", required=True)
    ap.add_argument("--bench", required=True)
    ap.add_argument("--max-gen-toks", type=int, default=2048)
    ap.add_argument("--model", default="")
    ap.add_argument("--eos", default="<｜end▁of▁sentence｜>")
    ap.add_argument("--rank", default=os.environ.get("RANK", os.environ.get("LOCAL_RANK", "0")))
    args = ap.parse_args()

    out_dir = os.path.join(args.result_root, args.bench)
    if not os.path.isdir(out_dir):
        print(f">>> [diag] no result dir {out_dir}", file=sys.stderr)
        return

    # lm_eval 需 tokenizer 估 token 数 (evalscope 自带 usage)
    tokenizer = None
    if glob.glob(os.path.join(out_dir, "**", "samples_*.jsonl"), recursive=True) and args.model:
        try:
            from transformers import AutoTokenizer
            tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
        except Exception as e:
            print(f">>> [diag] tokenizer load failed ({e}); approximating token counts", file=sys.stderr)

    records = parse_lm_eval(out_dir, args.bench, args.max_gen_toks, args.eos, tokenizer)
    records += parse_evalscope(out_dir, args.bench, args.max_gen_toks, args.eos)
    if not records:
        print(f">>> [diag] no parseable samples under {out_dir}", file=sys.stderr)
        return

    for r in records:
        r["rank"] = args.rank

    diag_path = os.path.join(out_dir, "diagnostics.jsonl")
    with open(diag_path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")

    stats = compute_stats(records, bench=args.bench)
    fail_reasons = check_bench_fail_reasons(stats, args.bench)
    if fail_reasons:
        stats["fail_reasons"] = fail_reasons
    stats_path = os.path.join(out_dir, "diagnostics_stats.json")
    with open(stats_path, "w", encoding="utf-8") as fh:
        json.dump(stats, fh, ensure_ascii=False, indent=2)

    print(f">>> [diag] {args.bench} rank={args.rank}: {json.dumps(stats, ensure_ascii=False)}")
    print(f">>> [diag] diagnostics.jsonl -> {diag_path}")
    if fail_reasons:
        fail_marker = os.path.join(out_dir, "diagnostics_failure.json")
        payload = {"bench": args.bench, **stats, "fail_reasons": fail_reasons}
        # Prefer the first structured reason as primary.
        payload["reason"] = fail_reasons[0]["reason"]
        with open(fail_marker, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, ensure_ascii=False, indent=2)
        print(
            f"!!! [diag] FAIL markers for {args.bench}: "
            + ", ".join(r["reason"] for r in fail_reasons),
            file=sys.stderr,
        )

    chosen = select_samples(records)
    for i in sorted(chosen):
        r = dict(records[i])
        r["_reason"] = chosen[i]
        r["full_output"] = _truncate(r["full_output"])
        r["rendered_prompt"] = _truncate(r["rendered_prompt"], 800)
        r["question"] = _truncate(r["question"], 600)
        print(TAG + " " + json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
