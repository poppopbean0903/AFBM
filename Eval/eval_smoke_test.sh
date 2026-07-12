#!/usr/bin/env bash
# 评测冒烟门禁: 小样本跑通 GSM8K(~10) + MATH-500(~10), 校验
#   prompt 渲染 / 格式 / EOS&停止 / token / 提取 / vLLM health / 多卡可见 / 耗时。
# 任一硬性检查不过 -> 退出码 1 (调用方据此禁止全量评测)。
#
# 必填: EVAL_MODEL
# 可选: EVAL_NPUS RESULT_ROOT SMOKE_GSM8K_N(=10) SMOKE_MATH_PER_LEVEL(=2, 5 Level=10)
#       SMOKE_BENCHES(="gsm8k math500") EVAL_BASE_MODEL(必填语义: base=1 / SFT=0) VLLM_EVAL
set -uo pipefail
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

EVAL_MODEL="${EVAL_MODEL:?EVAL_MODEL required}"
SMOKE_BENCHES="${SMOKE_BENCHES:-gsm8k math500}"
RESULT_ROOT="${RESULT_ROOT:-/tmp/eval_smoke_$(date +%s)}"
mkdir -p "$RESULT_ROOT"

# EVAL_BASE_MODEL 为唯一权威; 未显式设置时根据路径提示 (不 override eval_policy)
if [ -z "${EVAL_BASE_MODEL+x}" ] || [ -z "${EVAL_BASE_MODEL}" ]; then
  if python3 - "$EVAL_MODEL" <<'PY' 2>/dev/null; then
import sys
from pathlib import Path
p = Path(sys.argv[1]).resolve()
base_names = ("DeepSeek-V2-Lite", "DeepSeek-MoE-16B", "Moonlight-16B-A3B")
sys.exit(0 if (p.name in base_names and p.parent.name == "model_ckpt") else 1)
PY
    export EVAL_BASE_MODEL=1
    echo "[SMOKE] EVAL_BASE_MODEL 未设置, 路径为官方 base ckpt -> EVAL_BASE_MODEL=1"
  else
    export EVAL_BASE_MODEL=0
    echo "[SMOKE] EVAL_BASE_MODEL 未设置, 默认 SFT -> EVAL_BASE_MODEL=0 (base 模型请显式 EVAL_BASE_MODEL=1)"
  fi
else
  export EVAL_BASE_MODEL
fi

echo "==================== EVAL SMOKE TEST ===================="
echo "model       : $EVAL_MODEL"
echo "model_type  : EVAL_BASE_MODEL=$EVAL_BASE_MODEL ($([ "$EVAL_BASE_MODEL" = "1" ] && echo base || echo sft))"
echo "benches     : $SMOKE_BENCHES"
echo "result_root : $RESULT_ROOT"

# ---- 多卡可见性 ----
NPU_VIS="${EVAL_NPUS:-${ASCEND_RT_VISIBLE_DEVICES:-}}"
NPU_CNT=$(python3 - <<'PY' 2>/dev/null || echo 0
try:
    import torch, torch_npu  # noqa
    print(torch.npu.device_count())
except Exception:
    print(0)
PY
)
echo "npu_visible : '${NPU_VIS:-auto}' device_count=${NPU_CNT}"
[ "${NPU_CNT:-0}" -ge 1 ] || { echo "[SMOKE][FAIL] 未检测到可用 NPU"; exit 1; }

# ---- 小样本 + 诊断全开 ----
# 冒烟默认单卡顺序跑 (MoE 全模型 ~28GB/卡, 多卡 DP 易 OOM); math500 不走 vLLM (Ascend MoE 不稳定)
export EVAL_MODEL RESULT_ROOT EVAL_BASE_MODEL
export BENCHES="$SMOKE_BENCHES"
export LM_EVAL_LIMIT="${SMOKE_GSM8K_N:-10}"
export EVALSCOPE_LIMIT="${SMOKE_MATH_PER_LEVEL:-2}"
export EVALSCOPE_MATH_SUBSETS="${SMOKE_MATH_SUBSETS:-[\"Level 1\", \"Level 2\", \"Level 3\", \"Level 4\", \"Level 5\"]}"
export EVAL_DEBUG_SAMPLES="${EVAL_DEBUG_SAMPLES:-999}"
export EVAL_NPUS="${SMOKE_EVAL_NPUS:-0}"
export VLLM_EVAL="${SMOKE_VLLM_EVAL:-0}"
export EVAL_BATCH_SIZE="${SMOKE_EVAL_BATCH_SIZE:-1}"
export EVALSCOPE_BATCH="${SMOKE_EVALSCOPE_BATCH:-1}"
export EVAL_LOG_FAILURES="${EVAL_LOG_FAILURES:-1}"
export EVAL_LOG_MAX_TOKEN_CASES="${EVAL_LOG_MAX_TOKEN_CASES:-3}"
export EVAL_PROMPT_PREVIEW="${EVAL_PROMPT_PREVIEW:-1}"
export EVAL_FAILFAST=0   # 冒烟阶段只观察, 不中途 abort, 末尾统一判定

_math_n=$(python3 -c "import json; print(len(json.loads('${EVALSCOPE_MATH_SUBSETS}'))*${EVALSCOPE_LIMIT})")
echo "smoke_cfg   : gsm8k_n=${LM_EVAL_LIMIT} math500_n≈${_math_n} (per_level=${EVALSCOPE_LIMIT}) npus=${EVAL_NPUS} vllm=${VLLM_EVAL}"

t0=$(date +%s)
bash "${SCRIPT_DIR}/eval_parallel.sh"
rc_run=$?
elapsed=$(( $(date +%s) - t0 ))
echo "[SMOKE] eval_parallel rc=${rc_run} elapsed=${elapsed}s"

# ---- vLLM health (若启用) ----
if grep -q "vLLM server ready" "${RESULT_ROOT}"/logs/vllm_server.log 2>/dev/null \
   || grep -rq "vLLM server ready" "${RESULT_ROOT}" 2>/dev/null; then
  echo "[SMOKE] vLLM: ready (TP 路径)"
elif grep -rq "vLLM unavailable" "${RESULT_ROOT}" 2>/dev/null; then
  echo "[SMOKE] vLLM: 不可用 -> 已回退样本级 DP / 单卡 (设计内行为)"
fi

# ---- 逐 bench 诊断校验 ----
fail=0
for bench in $SMOKE_BENCHES; do
  stats="${RESULT_ROOT}/${bench}/diagnostics_stats.json"
  if [ ! -f "$stats" ]; then
    echo "[SMOKE][FAIL] ${bench}: 无 diagnostics_stats.json (评测可能未产出样本)"
    fail=1; continue
  fi
  echo "----- ${bench} -----"
  cat "$stats"
  verdict=$(python3 - "$stats" "$bench" <<'PY'
import json, sys
s = json.load(open(sys.argv[1])); b = sys.argv[2]
n = s.get("n_samples") or 0
issues = []
if n <= 0:
    issues.append("n_samples=0")
# 多数跑满 max_tokens -> 停止符/模板异常
if s.get("first_n") and s.get("first_n_hit_max_ratio", 0) >= 0.8:
    issues.append("前 N 条多数 hit_max_tokens(疑似 EOS/停止符未对齐)")
# 提取失败率过高
efr = s.get("extraction_failure_rate")
if efr is not None and efr >= 0.5:
    issues.append(f"extraction_failure_rate={efr}(答案提取失败过多)")
# token 异常: 平均输出为 0
if s.get("avg_output_tokens") == 0:
    issues.append("avg_output_tokens=0(无输出)")
print("FAIL:" + ";".join(issues) if issues else "PASS")
PY
)
  echo "[SMOKE] ${bench}: ${verdict}"
  [[ "$verdict" == FAIL:* ]] && fail=1
done

# ---- 打印逐样本模型输出 ----
echo "==================== MODEL OUTPUTS ===================="
python3 - "$RESULT_ROOT" "$SMOKE_BENCHES" <<'PY'
import json, sys
root, benches = sys.argv[1], sys.argv[2].split()
for bench in benches:
    path = f"{root}/{bench}/diagnostics.jsonl"
    try:
        rows = [json.loads(l) for l in open(path) if l.strip()]
    except OSError:
        print(f"[{bench}] (no diagnostics.jsonl)"); continue
    print(f"\n===== {bench} ({len(rows)} samples) =====")
    for i, r in enumerate(rows):
        q = (r.get("question") or "")[:120].replace("\n", " ")
        out = (r.get("full_output") or "").strip()
        ext = r.get("extracted_answer", "")
        gt = r.get("ground_truth", "")
        ok = r.get("correct")
        print(f"--- [{i}] correct={ok} extracted={ext!r} gt={gt!r}")
        print(f"Q: {q}{'...' if len(r.get('question') or '') > 120 else ''}")
        print(f"OUT:\n{out}\n")
PY

echo "========================================================"
if [ "$rc_run" -ne 0 ]; then
  echo "[SMOKE][FAIL] eval_parallel 退出码非 0"; fail=1
fi
if [ "$fail" -ne 0 ]; then
  echo "[SMOKE][RESULT] FAIL -> 禁止全量评测, 请先修复上述问题。"
  exit 1
fi
echo "[SMOKE][RESULT] PASS -> 可进行全量评测。"
exit 0
