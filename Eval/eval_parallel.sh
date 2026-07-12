#!/usr/bin/env bash
# 混合并行评测 (MoE 安全: 每卡完整模型, 不做 tensor/pipeline/ZeRO 模型并行)
#
# 策略:
#   benchmark 串行; 每轮独占全部可见 NPU
#   lm_eval:   accelerate launch 多样本 DP (rank/world_size 切分)
#   evalplus:  id_range 分片并行 + merge jsonl
#   evalscope: 单卡 (框架无多卡推理)
#   numina:    run_numina_eval.py 单卡 (SC-TIR, vLLM)
#
# 环境变量:
#   EVAL_MODEL, RESULT_ROOT, BENCHES (必填)
#   EVAL_NPUS       逗号分隔; 空则自动检测可见 NPU
#   LM_EVAL_LIMIT, EVALSCOPE_LIMIT, EVAL_BATCH_SIZE, PROJECT_DIR
#   NUMINA_MAX_SAMPLES, NUMINA_VALIDATION_SET, NUMINA_NUM_SAMPLES, NUMINA_NUM_GENERATIONS
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="${PROJECT_DIR:-$(cd "${SCRIPT_DIR}/.." && pwd)}"
# shellcheck source=../submit_training/obs_paths.sh
source "${PROJECT_DIR}/submit_training/obs_paths.sh"

EVAL_MODEL="${EVAL_MODEL:?EVAL_MODEL required}"
RESULT_ROOT="${RESULT_ROOT:?RESULT_ROOT required}"
BENCHES="${BENCHES:?BENCHES required}"

# base 评测: 确保使用 HF 官方 modeling (勿用 AFBM 训练版污染 MoE routing)
# 注意: restore_official_model_code.sh + build_eval_modeling.py 目前只针对 ds_v2_lite 实现完整
# (build_eval_modeling.py 路径写死为 Model/ds_v2_lite)。ds/kimi 走这条路会把错误架构的官方代码
# 覆盖进 checkpoint 目录 (曾导致 DeepSeek-MoE-16B / Moonlight-16B-A3B 评测因 AutoConfig 加载
# 到错误的 configuration_deepseek.py 而报 AttributeError)。这些 base checkpoint 是从 OBS 直接
# 拉取、未被 AFBM 训练代码污染的原始文件，跳过 restore 即可。
if [ "${EVAL_BASE_MODEL:-0}" = "1" ]; then
  _eval_arch="${EVAL_ARCH:-ds_v2_lite}"
  if [ "$_eval_arch" = "ds_v2_lite" ]; then
    bash "${PROJECT_DIR}/Scripts/restore_official_model_code.sh" "$EVAL_MODEL" "$_eval_arch"
  else
    echo ">>> [eval_parallel] skip restore_official_model_code (arch=${_eval_arch}; checkpoint 已是官方代码)"
  fi
fi
# 兼容性修复: 第三方 modeling_deepseek.py (如 kimi/Moonlight) 在 transformers=4.57 下的两个问题:
#   1) past_key_values.seen_tokens 已被 DynamicCache 移除 -> AttributeError;
#   2) 分层 DynamicCache 使解码期 attention_mask 与 kv_seq_len 偶发差 1 -> 旧版 eager attention
#      硬断言 raise "Attention mask should be of size ..." (gsm8k/mmlu_pro 崩溃)。
# patch_eval_modeling.py 幂等修补 (无匹配 no-op)。同时 patch HF modules 缓存副本。
_HF_HOME="${HF_HOME:-${PROJECT_DIR}/Dataset/hf_dataset}"
python3 "${SCRIPT_DIR}/patch_eval_modeling.py" "${EVAL_MODEL}" --hf-home "${_HF_HOME}" || echo "[WARN] patch_eval_modeling failed"
LM_EVAL_LIMIT="${LM_EVAL_LIMIT:-}"
EVALSCOPE_LIMIT="${EVALSCOPE_LIMIT:-}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-1}"
MASTER_PORT_BASE="${MASTER_PORT_BASE:-29600}"

backend_of() { python3 "${SCRIPT_DIR}/benchmark_specs.py" "$1" --field backend 2>/dev/null || echo unknown; }
task_of() { python3 "${SCRIPT_DIR}/benchmark_specs.py" "$1" --field task 2>/dev/null || echo "$1"; }
evalscope_dataset_args_of() { python3 "${SCRIPT_DIR}/benchmark_specs.py" "$1" --evalscope-dataset-args 2>/dev/null || echo '{}'; }
materialize_local_dataset_args() {
  python3 - "$1" <<'PY'
import json
import sys
from pathlib import Path

raw = sys.argv[1] if len(sys.argv) > 1 else "{}"
try:
    data = json.loads(raw)
except Exception:
    print(raw)
    raise SystemExit(0)

for _task, cfg in (data.items() if isinstance(data, dict) else []):
    if not isinstance(cfg, dict):
        continue
    ds = cfg.get("dataset_id")
    if not isinstance(ds, str) or ds.startswith("/"):
        continue
    if "/" not in ds:
        continue
    local = Path.home() / ".cache" / "modelscope" / "hub" / "datasets" / ds
    if local.exists():
        cfg["dataset_id"] = str(local)

print(json.dumps(data, ensure_ascii=False, separators=(",", ":")))
PY
}

# -------- 自动检测 NPU --------
auto_npus() {
  if [ -n "${EVAL_NPUS:-}" ]; then echo "$EVAL_NPUS"; return; fi
  if [ -n "${ASCEND_RT_VISIBLE_DEVICES:-}" ]; then echo "$ASCEND_RT_VISIBLE_DEVICES"; return; fi
  local cnt
  cnt=$(python3 - <<'PY' 2>/dev/null || echo 1
import torch
try:
    import torch_npu  # noqa: F401
    print(torch.npu.device_count())
except Exception:
    print(1)
PY
)
  [ "${cnt:-0}" -lt 1 ] && cnt=1
  seq -s, 0 $((cnt - 1))
}

EVAL_NPUS="$(auto_npus)"

# -------- 环境 --------
# shellcheck source=../Scripts/eval_offline_env.sh
source "${PROJECT_DIR}/Scripts/eval_offline_env.sh"
setup_eval_env "$PROJECT_DIR"
[ "${RUN_LOCAL_EVAL:-}" = "1" ] && unset HF_DATASETS_OFFLINE HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
export HCCL_CONNECT_TIMEOUT="${HCCL_CONNECT_TIMEOUT:-1200}"
: "${ASCEND_LAUNCH_BLOCKING:=0}"
export ASCEND_LAUNCH_BLOCKING

MODEL_ARGS="pretrained=${EVAL_MODEL},trust_remote_code=True,dtype=bfloat16,attn_implementation=eager"

# 停止符: SFT 模型用 <|eot_id|>; base/原生模板用 tokenizer eos (如 <｜end▁of▁sentence｜>)
detect_eval_stop_token() {
  python3 - "$EVAL_MODEL" <<'PY'
import json, sys
from pathlib import Path
cfg_path = Path(sys.argv[1]) / "tokenizer_config.json"
if not cfg_path.is_file():
    print("<|eot_id|>")
    raise SystemExit
cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
tpl = cfg.get("chat_template") or ""
if "eot_id" in tpl:
    print("<|eot_id|>")
else:
    eos = cfg.get("eos_token")
    if isinstance(eos, dict):
        eos = eos.get("content", "")
    print(eos or "<｜end▁of▁sentence｜>")
PY
}
EOT="${EVAL_STOP_TOKEN:-$(detect_eval_stop_token)}"
# evalscope 本地 checkpoint 默认 fp16, 但 DeepSeek-V2-Lite 为 bf16, fp16 易数值异常 -> 指定 bf16
EVALSCOPE_MODEL_ARGS="${EVALSCOPE_MODEL_ARGS:-{\"revision\":\"master\",\"precision\":\"torch.bfloat16\"}}"
# chat 模板已在 ma_fetch_* / lora_merge 写入 tokenizer; evalscope 直接读 tokenizer_config

# -------- per-bench 策略 (eval_policy.py 单一事实源) --------
# 设置 POLICY_* 变量; base/SFT × benchmark 的 chat_template/few-shot/max_gen_toks/stop。
# 校验失败 (SFT chat_template 缺 eot_id 等) 返回 1, 由调用方跳过该 bench。
EVAL_PROMPT_PREVIEW="${EVAL_PROMPT_PREVIEW:-1}"   # 启动时打印渲染后前 N 条 prompt
load_policy() {
  local bench="$1" pol rc
  # 仅读 json, 不导入重型库 -> stdout 干净, 可直接 eval
  pol="$(EVAL_BASE_MODEL="${EVAL_BASE_MODEL:-0}" python3 "${SCRIPT_DIR}/eval_policy.py" \
        --model "$EVAL_MODEL" --bench "$bench" --shell)"; rc=$?
  unset POLICY_VALIDATION_ERROR
  eval "$pol"
  if [ "$rc" -ne 0 ] || [ -n "${POLICY_VALIDATION_ERROR:-}" ]; then
    echo "!!! [eval_parallel] policy validation failed for ${bench}: ${POLICY_VALIDATION_ERROR:-rc=$rc}"
    return 1
  fi
  # 日志 + 渲染 prompt 预览 (写到 stderr -> 终端可见; stdout 丢弃以免污染)
  EVAL_BASE_MODEL="${EVAL_BASE_MODEL:-0}" python3 "${SCRIPT_DIR}/eval_policy.py" \
    --model "$EVAL_MODEL" --bench "$bench" --log --preview "${EVAL_PROMPT_PREVIEW}" >/dev/null || true
  return 0
}

# -------- 诊断 + fail-fast --------
EVAL_FAILFAST="${EVAL_FAILFAST:-0}"          # 1 = 前 N 条多数跑满 max_tokens 则终止剩余 bench
EVAL_FAILFAST_N="${EVAL_FAILFAST_N:-8}"
EVAL_FAILFAST_RATIO="${EVAL_FAILFAST_RATIO:-0.9}"
export EVAL_FAILFAST_N

# 跑诊断 (统一 lm_eval/evalscope 逐样本); 设置 _DIAG_FAILFAST=1 表示触发 fail-fast
run_diagnostics() {
  local bench="$1"
  _DIAG_FAILFAST=0
  python3 "${SCRIPT_DIR}/eval_diagnostics.py" \
    --result-root "$RESULT_ROOT" --bench "$bench" \
    --max-gen-toks "${POLICY_MAX_GEN_TOKS:-2048}" \
    --model "$EVAL_MODEL" --eos "${POLICY_EOS_TOKEN:-<｜end▁of▁sentence｜>}" \
    2>&1 | tee -a "${LOG_DIR}/${bench}_diag.log" || true
  local stats="${RESULT_ROOT}/${bench}/diagnostics_stats.json"
  local fail_marker="${RESULT_ROOT}/${bench}/diagnostics_failure.json"
  [ -f "$stats" ] || return 0
  local ratio
  ratio=$(python3 -c "import json;print(json.load(open('$stats')).get('first_n_hit_max_ratio',0))" 2>/dev/null || echo 0)
  if python3 -c "import sys; sys.exit(0 if float('$ratio')>=float('$EVAL_FAILFAST_RATIO') else 1)" 2>/dev/null; then
    python3 - "$stats" "$fail_marker" "$bench" "$ratio" "$EVAL_FAILFAST_RATIO" <<'PY' || true
import json
import sys
from pathlib import Path

stats_path, out_path, bench, ratio, threshold = sys.argv[1:6]
try:
    stats = json.loads(Path(stats_path).read_text(encoding="utf-8"))
except Exception:
    stats = {}
# Keep any prior fail_reasons (bbh/gpqa) written by eval_diagnostics.
prior = []
if Path(out_path).is_file():
    try:
        prior = json.loads(Path(out_path).read_text(encoding="utf-8")).get("fail_reasons") or []
    except Exception:
        prior = []
stats.update({
    "bench": bench,
    "reason": "hit_max_tokens",
    "first_n_hit_max_ratio": float(ratio),
    "threshold": float(threshold),
})
if prior:
    stats["fail_reasons"] = prior
Path(out_path).write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
PY
    echo "!!! [eval_parallel] FAIL-FAST WARNING: ${bench} 前 ${EVAL_FAILFAST_N} 条 hit_max_tokens 比例=${ratio} >= ${EVAL_FAILFAST_RATIO}"
    echo "!!! 多半是 chat 模板/停止符未对齐导致不发射 EOS。请检查 eval_policy 输出与渲染 prompt。"
    [ "$EVAL_FAILFAST" = "1" ] && _DIAG_FAILFAST=1
  fi
  # BBH missing "the answer is" / GPQA invalid letters: diagnostics already wrote
  # diagnostics_failure.json; honor EVAL_FAILFAST the same way.
  if [ -f "$fail_marker" ]; then
    local reason
    reason=$(python3 -c "import json;print(json.load(open('$fail_marker')).get('reason',''))" 2>/dev/null || echo "")
    if [ -n "$reason" ] && [ "$reason" != "hit_max_tokens" ]; then
      echo "!!! [eval_parallel] FAIL-FAST WARNING: ${bench} diagnostics reason=${reason}"
      [ "$EVAL_FAILFAST" = "1" ] && _DIAG_FAILFAST=1
    fi
  fi
  return 0
}

IFS=',' read -r -a NPUS <<< "$EVAL_NPUS"
IFS=$' \t\n'
N_NPU="${#NPUS[@]}"
[ "$N_NPU" -ge 1 ] || { echo "!!! invalid EVAL_NPUS=$EVAL_NPUS"; exit 1; }

read -r -a BENCH_ARR <<< "$BENCHES"
[ "${#BENCH_ARR[@]}" -ge 1 ] || { echo "!!! empty BENCHES"; exit 1; }

mkdir -p "$RESULT_ROOT"
LOG_DIR="${RESULT_ROOT}/_eval_logs"
mkdir -p "$LOG_DIR"

echo ">>> [eval_parallel] hybrid | model=$EVAL_MODEL"
echo ">>> [eval_parallel] stop_token=$EOT"
echo ">>> [eval_parallel] result=$RESULT_ROOT"
echo ">>> [eval_parallel] npus=${NPUS[*]} (${N_NPU} cards)"
echo ">>> [eval_parallel] benches=${BENCH_ARR[*]}"

# -------- 增量上传: 单个 bench 跑完即传 OBS (best-effort, 失败不阻断评测) --------
MA_UPLOAD_SCRIPT="${MA_UPLOAD_SCRIPT:-${PROJECT_DIR}/Scripts/ma_upload_results.sh}"
upload_bench() {
  local bench="$1"
  [ "${UPLOAD_EACH_BENCH:-false}" = "true" ] || return 0
  [ -f "$MA_UPLOAD_SCRIPT" ] || return 0
  [ -d "${RESULT_ROOT}/${bench}" ] || return 0
  echo ">>> [eval_parallel] incremental upload ${bench}"
  RESULT_ROOT="$RESULT_ROOT" RESULT_SUBDIR="$bench" UPLOAD_PHASE=eval \
    bash "$MA_UPLOAD_SCRIPT" || echo "[WARN] incremental upload failed: ${bench}"
}

# -------- resume: 跳过已成功的 benchmark --------
# 机制: 某 bench rc=0 -> 写 ${out}/.eval_done 并把该 bench 目录快照到稳定 OBS 路径
#       (按 MODEL_NAME 归档, 与 RUN_ID 无关)。作业重启/重新提交时先从 OBS 还原快照,
#       循环里检测到 .eval_done 即跳过 (避免重跑 gsm8k/mmlu 等已成功项, 尤其耗时的 mmlu_pro)。
EVAL_RESUME="${EVAL_RESUME:-1}"
RESUME_TAG="${RESUME_TAG:-$(basename "$RESULT_ROOT")}"
RESUME_OBS_BASE="${RESUME_OBS_BASE:-$OBS_RESUME_BASE}"
RESUME_OBS_DIR="${RESUME_OBS_BASE%/}/${RESUME_TAG}"

bench_done() { [ -f "${RESULT_ROOT}/${1}/.eval_done" ]; }

restore_resume_snapshot() {
  [ "$EVAL_RESUME" = "1" ] || return 0
  RESULT_ROOT="$RESULT_ROOT" RESUME_OBS_DIR="$RESUME_OBS_DIR" python3 - <<'PY' || true
import os
try:
    import moxing as mox
except Exception:
    print(">>> [eval_parallel] resume: moxing unavailable, skip restore"); raise SystemExit(0)
src = os.environ["RESUME_OBS_DIR"].rstrip("/") + "/"
dst = os.environ["RESULT_ROOT"].rstrip("/") + "/"
try:
    if mox.file.exists(src.rstrip("/")):
        mox.file.copy_parallel(src, dst)
        print(f">>> [eval_parallel] resume: restored snapshot {src} -> {dst}")
    else:
        print(f">>> [eval_parallel] resume: no prior snapshot at {src}")
except Exception as e:
    print(f">>> [eval_parallel] resume: restore skipped ({e})")
PY
}

save_resume_snapshot() {
  local bench="$1"
  [ "$EVAL_RESUME" = "1" ] || return 0
  [ -d "${RESULT_ROOT}/${bench}" ] || return 0
  touch "${RESULT_ROOT}/${bench}/.eval_done"
  local src="${RESULT_ROOT}/${bench}" dst="${RESUME_OBS_DIR%/}/${bench}"
  SRC="$src" DST="$dst" python3 - <<'PY' || true
import os
try:
    import moxing as mox
except Exception:
    raise SystemExit(0)
src = os.environ["SRC"].rstrip("/") + "/"
dst = os.environ["DST"].rstrip("/") + "/"
try:
    mox.file.copy_parallel(src, dst)
    print(f">>> [eval_parallel] resume: snapshot {src} -> {dst}")
except Exception as e:
    print(f">>> [eval_parallel] resume: snapshot skipped ({e})")
PY
}

# -------- lm_eval: benchmark 内多卡样本 DP (默认 isolated: 无 HCCL) --------
# accelerate launch 在长 generate_until (mmlu_pro) 上易因 rank 慢样本 + HCCL barrier 超时崩溃。
# isolated DP: 每卡独立 lm_eval + --samples 分片, 跑完 merge (同 evalplus/math500 模式)。
LM_EVAL_ISOLATED_DP="${LM_EVAL_ISOLATED_DP:-1}"

run_lm_eval_dp() {
  local bench="$1" task="$2" out="$3" port="$4"
  mkdir -p "$out"
  local lim=() log="${LOG_DIR}/${bench}.log"
  [ -n "$LM_EVAL_LIMIT" ] && lim=(--limit "$LM_EVAL_LIMIT")

  load_policy "$bench" || return 1

  # Preserve the official lm-eval YAML generation_kwargs, especially task-specific
  # until lists and extraction assumptions. CLI gen_kwargs only overrides length.
  local gen_kwargs="max_gen_toks=${POLICY_MAX_GEN_TOKS}"
  local chat=()
  [ "${POLICY_APPLY_CHAT_TEMPLATE}" = "1" ] && chat=(--apply_chat_template)
  # SFT few-shot CoT (BBH/GSM8K/MMLU-Pro): each shot must be its own chat turn.
  [ "${POLICY_FEWSHOT_AS_MULTITURN:-0}" = "1" ] && chat+=(--fewshot_as_multiturn)
  local fewshot=(); [ -n "${POLICY_NUM_FEWSHOT}" ] && fewshot=(--num_fewshot "${POLICY_NUM_FEWSHOT}")

  echo ">>> [eval_parallel] lm_eval DP ${bench} (${N_NPU} proc, isolated=${LM_EVAL_ISOLATED_DP}) type=${POLICY_MODEL_TYPE} chat=${POLICY_APPLY_CHAT_TEMPLATE} multiturn=${POLICY_FEWSHOT_AS_MULTITURN:-0} fewshot=${POLICY_NUM_FEWSHOT:-task_default}(${POLICY_NUM_FEWSHOT_SOURCE}) max_gen=${POLICY_MAX_GEN_TOKS}(${POLICY_MAX_GEN_TOKS_SOURCE}) gen_kwargs='${gen_kwargs}' -> $out"

  if [ "$N_NPU" -le 1 ]; then
    ASCEND_RT_VISIBLE_DEVICES="${NPUS[0]}" \
      lm_eval --model hf \
        --model_args "$MODEL_ARGS" \
        --confirm_run_unsafe_code "${chat[@]}" "${fewshot[@]}" \
        --gen_kwargs "${gen_kwargs}" \
        --log_samples \
        --tasks "$task" --batch_size "$EVAL_BATCH_SIZE" --device npu:0 \
        "${lim[@]}" --output_path "$out" 2>&1 | tee "$log"
    return "${PIPESTATUS[0]}"
  fi

  if [ "$LM_EVAL_ISOLATED_DP" != "1" ]; then
    export ASCEND_RT_VISIBLE_DEVICES="${EVAL_NPUS}"
    accelerate launch --num_processes "$N_NPU" --main_process_port "$port" -m lm_eval \
      --model hf \
        --model_args "$MODEL_ARGS" \
        --confirm_run_unsafe_code "${chat[@]}" "${fewshot[@]}" \
        --gen_kwargs "${gen_kwargs}" \
        --log_samples \
        --tasks "$task" --batch_size "$EVAL_BATCH_SIZE" \
        "${lim[@]}" --output_path "$out" 2>&1 | tee "$log"
    return "${PIPESTATUS[0]}"
  fi

  local shard_plan="${out}/_shard_plan.jsonl"
  python3 "${SCRIPT_DIR}/lm_eval_shards.py" --task "$task" --shards "$N_NPU" \
    ${LM_EVAL_LIMIT:+--limit "$LM_EVAL_LIMIT"} >"$shard_plan" || return 1

  : >"$log"
  local pids=() tags=() idx samples_json shard_root done_marker
  mapfile -t shard_lines <"$shard_plan"
  for idx in "${!shard_lines[@]}"; do
    samples_json="${shard_lines[$idx]}"
    [ -n "$samples_json" ] || continue
    shard_root="${out}/_shard${idx}"
    done_marker="${shard_root}/.done"
    mkdir -p "$shard_root"
    if [ -f "$done_marker" ]; then
      echo "[shard${idx}] resume: already done, skip" | tee -a "$log"
      continue
    fi
    (
      export ASCEND_RT_VISIBLE_DEVICES="${NPUS[$idx]}"
      echo "[shard${idx}] NPU=${NPUS[$idx]} samples=${samples_json}" | tee -a "$log"
      lm_eval --model hf \
        --model_args "$MODEL_ARGS" \
        --confirm_run_unsafe_code "${chat[@]}" "${fewshot[@]}" \
        --gen_kwargs "${gen_kwargs}" \
        --log_samples \
        --tasks "$task" --batch_size "$EVAL_BATCH_SIZE" --device npu:0 \
        --samples "$samples_json" \
        --output_path "$shard_root" 2>&1 | tee -a "${LOG_DIR}/${bench}_shard${idx}.log"
      rc=${PIPESTATUS[0]}
      [ "$rc" -eq 0 ] && touch "$done_marker"
      exit "$rc"
    ) >>"$log" 2>&1 &
    pids+=("$!"); tags+=("shard${idx}")
  done

  local fail=0
  for idx in "${!pids[@]}"; do
    wait "${pids[$idx]}" || { echo "[FAIL] lm_eval ${tags[$idx]}" | tee -a "$log"; fail=1; }
  done
  [ "$fail" -eq 0 ] || return 1

  local shard_dirs=()
  for idx in "${!shard_lines[@]}"; do
    shard_dirs+=("${out}/_shard${idx}")
  done
  python3 "${SCRIPT_DIR}/merge_lm_eval_results.py" \
    --shard-dirs "${shard_dirs[@]}" --output-dir "$out" 2>&1 | tee -a "$log"
  return "${PIPESTATUS[0]}"
}

# -------- evalplus: id_range 分片 + merge --------
run_evalplus_dp() {
  local bench="$1" task="$2" out="$3"
  mkdir -p "$out"
  local log="${LOG_DIR}/${bench}.log"
  mapfile -t ranges < <(python3 "${SCRIPT_DIR}/evalplus_shards.py" --dataset "$task" --shards "$N_NPU")

  echo ">>> [eval_parallel] evalplus DP ${bench} (${#ranges[@]} id ranges from official ${task} task ids)"
  : >"$log"
  local pids=() tags=() idx line low high npu_idx

  for idx in "${!ranges[@]}"; do
    line="${ranges[$idx]}"
    read -r low high <<<"$line"
    [ -n "${low:-}" ] && [ -n "${high:-}" ] || continue
    npu_idx=$((idx % N_NPU))
    local shard_root="${out}/_shard${idx}"
    mkdir -p "$shard_root"
    (
      export ASCEND_RT_VISIBLE_DEVICES="${NPUS[$npu_idx]}"
      echo "[shard${idx}] NPU=${NPUS[$npu_idx]} id_range=[${low},${high})"
      python3 "${SCRIPT_DIR}/run_evalplus_codegen.py" --model "${EVAL_MODEL}" --backend hf --dataset "$task" \
        --greedy --root "$shard_root" --id_range="${low},${high}" --trust_remote_code=True
    ) >>"$log" 2>&1 &
    pids+=("$!"); tags+=("shard${idx}")
  done

  local fail=0
  for idx in "${!pids[@]}"; do
    wait "${pids[$idx]}" || { echo "[FAIL] evalplus ${tags[$idx]}"; fail=1; }
  done
  [ "$fail" -eq 0 ] || return 1

  local dest="${out}/${task}"
  mkdir -p "$dest"
  local merged="" f rf
  for idx in "${!ranges[@]}"; do
    for f in "${out}/_shard${idx}/${task}"/*.jsonl; do
      [[ -f "$f" && "$f" != *.raw.jsonl ]] || continue
      if [ -z "$merged" ]; then
        merged="$f"
        cp -f "$f" "${dest}/$(basename "$f")"
      else
        tail -n +1 "$f" >>"${dest}/$(basename "$merged")"
      fi
      for rf in "${out}/_shard${idx}/${task}"/*.raw.jsonl; do
        [[ -f "$rf" ]] || continue
        cp -n "$rf" "${dest}/$(basename "$rf")" 2>/dev/null || true
      done
    done
  done
  [ -n "$merged" ] || { echo "[FAIL] evalplus ${bench}: no jsonl produced"; return 1; }
  echo ">>> [eval_parallel] evalplus merged -> ${dest}/$(basename "$merged")"
  return 0
}

# -------- numina: run_numina_eval.py 单卡 (与 eval_numina.sh 一致) --------
run_numina_eval() {
  local bench="$1" out="$2"
  mkdir -p "$out"
  local log="${LOG_DIR}/${bench}.log"
  local max_samples=()
  [ -n "${NUMINA_MAX_SAMPLES:-}" ] && max_samples=(--max_samples "$NUMINA_MAX_SAMPLES")
  setup_vllm_npu_env
  echo ">>> [eval_parallel] numina ${bench} on NPU ${NPUS[0]} -> $out"
  ASCEND_RT_VISIBLE_DEVICES="${NPUS[0]}" \
    python3 "${SCRIPT_DIR}/run_numina_eval.py" \
      --model_id "${EVAL_MODEL}" \
      --validation_set "${NUMINA_VALIDATION_SET:-AI-MO/aimo-validation-amc}" \
      --num_samples "${NUMINA_NUM_SAMPLES:-48}" \
      --num_generations "${NUMINA_NUM_GENERATIONS:-4}" \
      --temperature "${NUMINA_TEMPERATURE:-0.8}" \
      --output_file "${out}/numina_results.json" \
      "${max_samples[@]}" 2>&1 | tee "$log"
  return "${PIPESTATUS[0]}"
}

# -------- vLLM OpenAI server: 用满所有 NPU (tensor parallel) 加速 evalscope 推理 --------
# 失败根因 (非 NPU 限制): 冷启动慢 (插件 init + TBE 编译 + MoE 多分片) + 自定义算子未编译 +
# 旧 stop 只杀主 PID 致 worker 残留显存。修复: 自检 + 长超时 + 进程组清理 + DP 兜底。
VLLM_EVAL="${VLLM_EVAL:-1}"               # 1=evalscope 走 vLLM service; 0/失败=样本级 DP / 单卡
EVALSCOPE_TP="${EVALSCOPE_TP:-$N_NPU}"    # vLLM tensor-parallel 卡数 (默认全部可见 NPU)
EVALSCOPE_BATCH="${EVALSCOPE_BATCH:-64}"  # service 模式并发请求数 (vLLM 连续批处理)
VLLM_PORT="${VLLM_PORT:-8200}"
VLLM_GPU_UTIL="${VLLM_GPU_UTIL:-0.9}"
# 需容纳最长 benchmark 的 prompt+生成 (LiveCodeBench max_gen_toks=4096 且 prompt 可达数千 token;
# 4096 会导致 vLLM 400 "maximum context length" 报错)。
VLLM_MAX_MODEL_LEN="${VLLM_MAX_MODEL_LEN:-16384}"
VLLM_START_TIMEOUT="${VLLM_START_TIMEOUT:-1800}"   # Ascend 冷启动慢, 默认放宽到 30min
VLLM_SERVED_NAME="eval_model"
# vLLM 进程间通信 IP (HOST_IP 已弃用 -> VLLM_HOST_IP)
export VLLM_HOST_IP="${VLLM_HOST_IP:-127.0.0.1}"
_VLLM_PID=""
_VLLM_PGID=""
_LIVEBENCH_VLLM_PIDS=()
_LIVEBENCH_VLLM_PGIDS=()
_LIVEBENCH_VLLM_PORTS=()
_LIVEBENCH_API_BASES=()

# Cap --max-model-len to model config (Moonlight=8192, DeepSeek-MoE-16B=4096).
# Otherwise vLLM raises ValueError and server exits immediately.
resolve_vllm_max_model_len() {
  local requested="${VLLM_MAX_MODEL_LEN:-16384}"
  local capped
  capped="$(python3 - "$EVAL_MODEL" "$requested" <<'PY'
import json, os, sys
model, req = sys.argv[1], int(sys.argv[2])
pos = None
try:
    from transformers import AutoConfig
    cfg = AutoConfig.from_pretrained(model, trust_remote_code=True)
    pos = getattr(cfg, "max_position_embeddings", None) or getattr(cfg, "model_max_length", None)
except Exception:
    cfg_path = os.path.join(model, "config.json")
    if os.path.isfile(cfg_path):
        with open(cfg_path, encoding="utf-8") as f:
            d = json.load(f)
        pos = d.get("max_position_embeddings") or d.get("model_max_length")
if pos:
    print(min(req, int(pos)))
else:
    print(req)
PY
)"
  VLLM_MAX_MODEL_LEN="$capped"
  echo ">>> [eval_parallel] VLLM_MAX_MODEL_LEN=${VLLM_MAX_MODEL_LEN} (requested=${requested})"
}
resolve_vllm_max_model_len

# vLLM 自检: import + 平台插件可用 (不分配显存)。失败 -> 直接判定 vLLM 不可用。
vllm_selfcheck() {
  python3 - <<'PY' >>"${LOG_DIR}/vllm_selfcheck.log" 2>&1
import importlib, sys
try:
    import vllm  # noqa
    print("vllm", getattr(vllm, "__version__", "?"))
    try:
        import vllm_ascend  # noqa
        print("vllm_ascend OK")
    except Exception as e:
        print("vllm_ascend import warn:", e)
    sys.exit(0)
except Exception as e:
    print("vllm import FAILED:", e)
    sys.exit(1)
PY
}

_vllm_visible_npus() {
  local tp="${EVALSCOPE_TP:-1}" npu_csv="" i
  for i in $(seq 0 $((tp - 1))); do
    [ -n "${NPUS[$i]:-}" ] || break
    npu_csv="${npu_csv:+$npu_csv,}${NPUS[$i]}"
  done
  [ -n "$npu_csv" ] || npu_csv="${EVAL_NPUS}"
  echo "$npu_csv"
}

start_vllm_server() {
  local log="${LOG_DIR}/vllm_server.log"
  local vllm_npus
  setup_vllm_npu_env
  vllm_npus="$(_vllm_visible_npus)"
  echo ">>> [eval_parallel] vLLM self-check ..."
  if ! vllm_selfcheck; then
    echo "!!! [eval_parallel] vLLM self-check failed (see ${LOG_DIR}/vllm_selfcheck.log)"; return 1
  fi
  echo ">>> [eval_parallel] start vLLM server tp=${EVALSCOPE_TP} npus=${vllm_npus} (pool=${EVAL_NPUS}) port=${VLLM_PORT} timeout=${VLLM_START_TIMEOUT}s"
  # setsid 新建进程组 -> 可整组清理 (含 TP worker 子进程), 避免残留显存
  ASCEND_RT_VISIBLE_DEVICES="${vllm_npus}" \
    setsid python3 -m vllm.entrypoints.openai.api_server \
      --model "${EVAL_MODEL}" --served-model-name "${VLLM_SERVED_NAME}" \
      --trust-remote-code --tensor-parallel-size "${EVALSCOPE_TP}" \
      --gpu-memory-utilization "${VLLM_GPU_UTIL}" \
      --max-model-len "${VLLM_MAX_MODEL_LEN}" \
      --port "${VLLM_PORT}" --enforce-eager >"$log" 2>&1 &
  _VLLM_PID=$!
  _VLLM_PGID="$(ps -o pgid= -p "$_VLLM_PID" 2>/dev/null | tr -d ' ' || echo "$_VLLM_PID")"
  local waited=0
  while [ "$waited" -lt "$VLLM_START_TIMEOUT" ]; do
    if ! kill -0 "$_VLLM_PID" 2>/dev/null; then
      echo "!!! [eval_parallel] vLLM server exited early, see $log"
      if [ -f "$log" ]; then
        echo "!!! [eval_parallel] ----- vllm_server.log (tail) -----"
        tail -n 80 "$log" || true
        echo "!!! [eval_parallel] ----- end vllm_server.log -----"
      fi
      stop_vllm_server; return 1
    fi
    if python3 - "$VLLM_PORT" <<'PY' 2>/dev/null
import sys, urllib.request
try:
    urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/health", timeout=3)
    sys.exit(0)
except Exception:
    sys.exit(1)
PY
    then
      echo ">>> [eval_parallel] vLLM server ready (${waited}s)"; return 0
    fi
    sleep 5; waited=$((waited + 5))
  done
  echo "!!! [eval_parallel] vLLM server timeout (${VLLM_START_TIMEOUT}s)"
  if [ -f "$log" ]; then
    echo "!!! [eval_parallel] ----- vllm_server.log (tail) -----"
    tail -n 80 "$log" || true
    echo "!!! [eval_parallel] ----- end vllm_server.log -----"
  fi
  stop_vllm_server; return 1
}

# Ascend MoE 在 tp>1 时易 OOM/early-exit; 与 VLLM_PROBE 一致 fallback tp=1。
start_vllm_server_with_fallback() {
  local saved_tp="${EVALSCOPE_TP:-2}"
  if start_vllm_server; then return 0; fi
  stop_vllm_server
  if [ "$saved_tp" = "1" ]; then return 1; fi
  echo ">>> [eval_parallel] vLLM tp=${saved_tp} failed, retry tp=1"
  EVALSCOPE_TP=1
  start_vllm_server
}

# 杀进程组 + 兜底 pkill + 等待显存释放, 避免后续 (DP/单卡) OOM
stop_vllm_server() {
  [ -n "$_VLLM_PID$_VLLM_PGID" ] || return 0
  if [ -n "$_VLLM_PGID" ]; then
    kill -TERM "-${_VLLM_PGID}" 2>/dev/null || true
    sleep 3
    kill -KILL "-${_VLLM_PGID}" 2>/dev/null || true
  fi
  [ -n "$_VLLM_PID" ] && { kill "$_VLLM_PID" 2>/dev/null || true; wait "$_VLLM_PID" 2>/dev/null || true; }
  # 兜底: 清理可能残留的 vLLM api server / worker 进程
  pkill -KILL -f "vllm.entrypoints.openai.api_server" 2>/dev/null || true
  pkill -KILL -f "VllmWorkerProcess" 2>/dev/null || true
  _VLLM_PID=""; _VLLM_PGID=""
  # 等待 NPU 显存释放
  sleep 8
  echo ">>> [eval_parallel] vLLM stopped & cleaned (waited for NPU mem release)"
}

_livebench_plan_vllm_servers() {
  local server_tp="$1" data_parallel="$2" base_port="$3"
  PYTHONPATH="${PROJECT_DIR}:${PYTHONPATH:-}" python3 - "$EVAL_NPUS" "$server_tp" "$data_parallel" "$base_port" <<'PY'
import sys
from Eval.livebench_shards import plan_vllm_servers

npus = [x for x in sys.argv[1].split(",") if x]
server_tp = int(sys.argv[2])
data_parallel = int(sys.argv[3])
base_port = int(sys.argv[4])
for p in plan_vllm_servers(
    npus, server_tp=server_tp, data_parallel=data_parallel, base_port=base_port
):
    print(f"{p.rank}\t{p.npu_csv}\t{p.port}")
PY
}

_launch_livebench_vllm_server() {
  local rank="$1" npu_csv="$2" port="$3" server_tp="$4"
  local log="${LOG_DIR}/livebench_vllm_server_${rank}.log"
  echo ">>> [eval_parallel] start LiveBench vLLM shard=${rank} tp=${server_tp} npus=${npu_csv} port=${port}"
  ASCEND_RT_VISIBLE_DEVICES="${npu_csv}" \
    setsid python3 -m vllm.entrypoints.openai.api_server \
      --model "${EVAL_MODEL}" --served-model-name "${VLLM_SERVED_NAME}" \
      --trust-remote-code --tensor-parallel-size "${server_tp}" \
      --gpu-memory-utilization "${VLLM_GPU_UTIL}" \
      --max-model-len "${VLLM_MAX_MODEL_LEN}" \
      --port "${port}" --enforce-eager >"$log" 2>&1 &
  local pid=$!
  local pgid
  pgid="$(ps -o pgid= -p "$pid" 2>/dev/null | tr -d ' ' || echo "$pid")"
  _LIVEBENCH_VLLM_PIDS+=("$pid")
  _LIVEBENCH_VLLM_PGIDS+=("$pgid")
  _LIVEBENCH_VLLM_PORTS+=("$port")
  _LIVEBENCH_API_BASES+=("http://127.0.0.1:${port}/v1")
}

_wait_livebench_vllm_servers() {
  local timeout="${VLLM_START_TIMEOUT}" waited=0 i all_ready
  local ready=()
  for i in "${!_LIVEBENCH_VLLM_PIDS[@]}"; do ready[$i]=0; done
  while [ "$waited" -lt "$timeout" ]; do
    all_ready=1
    for i in "${!_LIVEBENCH_VLLM_PIDS[@]}"; do
      [ "${ready[$i]}" = "1" ] && continue
      all_ready=0
      local pid="${_LIVEBENCH_VLLM_PIDS[$i]}" port="${_LIVEBENCH_VLLM_PORTS[$i]}"
      local log="${LOG_DIR}/livebench_vllm_server_${i}.log"
      if ! kill -0 "$pid" 2>/dev/null; then
        echo "!!! [eval_parallel] LiveBench vLLM shard=${i} exited early, see $log"
        [ -f "$log" ] && tail -n 80 "$log" || true
        return 1
      fi
      if python3 - "$port" <<'PY' 2>/dev/null
import sys, urllib.request
try:
    urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/health", timeout=3)
    sys.exit(0)
except Exception:
    sys.exit(1)
PY
      then
        ready[$i]=1
        echo ">>> [eval_parallel] LiveBench vLLM shard=${i} ready (${waited}s)"
      fi
    done
    all_ready=1
    for i in "${!ready[@]}"; do [ "${ready[$i]}" = "1" ] || all_ready=0; done
    [ "$all_ready" = "1" ] && return 0
    sleep 5
    waited=$((waited + 5))
  done
  echo "!!! [eval_parallel] LiveBench vLLM shards timeout (${timeout}s)"
  for i in "${!_LIVEBENCH_VLLM_PIDS[@]}"; do
    local log="${LOG_DIR}/livebench_vllm_server_${i}.log"
    [ -f "$log" ] && { echo "!!! [eval_parallel] ----- ${log} tail -----"; tail -n 80 "$log" || true; }
  done
  return 1
}

start_livebench_vllm_servers() {
  local server_tp="${LIVEBENCH_SERVER_TP:-2}"
  local data_parallel="${LIVEBENCH_DATA_PARALLEL:-0}"
  local plan_file="${LOG_DIR}/livebench_vllm_plan.tsv"
  local rank npu_csv port
  [ "$server_tp" -gt "$N_NPU" ] && server_tp="$N_NPU"
  setup_vllm_npu_env
  echo ">>> [eval_parallel] LiveBench vLLM self-check ..."
  if ! vllm_selfcheck; then
    echo "!!! [eval_parallel] vLLM self-check failed (see ${LOG_DIR}/vllm_selfcheck.log)"; return 1
  fi
  if ! _livebench_plan_vllm_servers "$server_tp" "$data_parallel" "$VLLM_PORT" >"$plan_file"; then
    echo "!!! [eval_parallel] failed to plan LiveBench vLLM servers"
    return 1
  fi
  _LIVEBENCH_VLLM_PIDS=()
  _LIVEBENCH_VLLM_PGIDS=()
  _LIVEBENCH_VLLM_PORTS=()
  _LIVEBENCH_API_BASES=()
  while IFS=$'\t' read -r rank npu_csv port; do
    [ -n "${rank:-}" ] || continue
    _launch_livebench_vllm_server "$rank" "$npu_csv" "$port" "$server_tp"
  done <"$plan_file"
  if [ "${#_LIVEBENCH_VLLM_PIDS[@]}" -eq 0 ]; then
    echo "!!! [eval_parallel] no LiveBench vLLM servers planned"
    return 1
  fi
  echo ">>> [eval_parallel] LiveBench vLLM data_parallel=${#_LIVEBENCH_VLLM_PIDS[@]} server_tp=${server_tp}"
  _wait_livebench_vllm_servers
}

stop_livebench_vllm_servers() {
  [ "${#_LIVEBENCH_VLLM_PIDS[@]}" -gt 0 ] || return 0
  local pgid pid
  for pgid in "${_LIVEBENCH_VLLM_PGIDS[@]}"; do
    [ -n "$pgid" ] || continue
    kill -TERM "-${pgid}" 2>/dev/null || true
  done
  sleep 3
  for pgid in "${_LIVEBENCH_VLLM_PGIDS[@]}"; do
    [ -n "$pgid" ] || continue
    kill -KILL "-${pgid}" 2>/dev/null || true
  done
  for pid in "${_LIVEBENCH_VLLM_PIDS[@]}"; do
    [ -n "$pid" ] && wait "$pid" 2>/dev/null || true
  done
  pkill -KILL -f "vllm.entrypoints.openai.api_server" 2>/dev/null || true
  pkill -KILL -f "VllmWorkerProcess" 2>/dev/null || true
  _LIVEBENCH_VLLM_PIDS=()
  _LIVEBENCH_VLLM_PGIDS=()
  _LIVEBENCH_VLLM_PORTS=()
  _LIVEBENCH_API_BASES=()
  sleep 8
  echo ">>> [eval_parallel] LiveBench vLLM shards stopped & cleaned"
}

# evalscope benchmark 编排: vLLM 自检->TP; 不可用则安全清理后走 样本级 DP (多卡) / 单卡。
# Base generative GPQA (gpqa_gen) must NOT use openai_api chat wrapping:
# vLLM chat injects **User**: and base MoE loops Assistant: E/I -> below-random acc.
# Default `gpqa` is now lm-eval loglikelihood (gpqa_diamond_zeroshot).
run_evalscope_bench() {
  local bench="$1" task="$2" out="$3"
  local use_vllm="$VLLM_EVAL"
  if [ "${EVAL_BASE_MODEL:-0}" = "1" ] && { [ "$bench" = "gpqa" ] || [ "$bench" = "gpqa_gen" ]; }; then
    if [ "$use_vllm" = "1" ]; then
      echo ">>> [eval_parallel] base GPQA generative: force HF path (disable vLLM openai chat wrap)"
    fi
    use_vllm=0
  fi
  if [ "$use_vllm" = "1" ] && [ -z "$_VLLM_PID" ]; then
    if ! start_vllm_server; then
      echo "[WARN] vLLM unavailable; 安全清理后改用样本级 DP / 单卡"
      use_vllm=0
      VLLM_EVAL=0
    fi
  fi
  # vLLM 可用 -> service 路径
  if [ "$use_vllm" = "1" ]; then
    VLLM_EVAL=1 run_evalscope_single "$bench" "$task" "$out"; return $?
  fi
  # HF 路径: math_500 / base gpqa_gen 走样本级 DP (多卡); 其它/单卡走 single
  if [ "$task" = "math_500" ] && [ "$N_NPU" -gt 1 ]; then
    run_math500_dp "$bench" "$task" "$out"; return $?
  fi
  if [ "$task" = "math_500" ] && [ "$N_NPU" -le 1 ]; then
    echo ">>> [eval_parallel] math500 单卡顺序推理, 预计 ~17-33h/500 题 (无可用多卡)。"
  fi
  if { [ "$bench" = "gpqa" ] || [ "$bench" = "gpqa_gen" ]; } && [ "$task" = "gpqa_diamond" ] \
      && [ "${EVAL_BASE_MODEL:-0}" = "1" ] && [ "$N_NPU" -gt 1 ]; then
    run_gpqa_dp "$bench" "$task" "$out"; return $?
  fi
  if { [ "$bench" = "gpqa" ] || [ "$bench" = "gpqa_gen" ]; } && [ "$task" = "gpqa_diamond" ] \
      && [ "${EVAL_BASE_MODEL:-0}" = "1" ] && [ "$N_NPU" -le 1 ]; then
    echo ">>> [eval_parallel] base GPQA generative 单卡 HF (identity chat_template), 预计数小时/198 题。"
  fi
  VLLM_EVAL=0 run_evalscope_single "$bench" "$task" "$out"; return $?
}

# 样本级 DP: 调 eval_math500_dp.py (每卡完整模型跑子集, 合并重算指标)
run_math500_dp() {
  local bench="$1" task="$2" out="$3"
  mkdir -p "$out"
  local log="${LOG_DIR}/${bench}.log"
  load_policy "$bench" || return 1
  local lim=()
  [ -n "$EVALSCOPE_LIMIT" ] && lim=(--limit "$EVALSCOPE_LIMIT")
  local fewshot_arg=()
  [ -n "${POLICY_NUM_FEWSHOT:-}" ] && [ "${POLICY_NUM_FEWSHOT}" -gt 0 ] 2>/dev/null \
    && fewshot_arg=(--few-shot "${POLICY_NUM_FEWSHOT}")
  echo ">>> [eval_parallel] math500 样本级 DP: npus=${EVAL_NPUS} max_tokens=${POLICY_MAX_GEN_TOKS} few_shot=${POLICY_NUM_FEWSHOT:-0} chat_tpl=${POLICY_EVALSCOPE_CHAT_TEMPLATE:+identity}"
  _math500_local="${HOME}/.cache/modelscope/hub/datasets/AI-ModelScope/MATH-500"
  _math500_ds_id="AI-ModelScope/MATH-500"
  [ -d "$_math500_local" ] && _math500_ds_id="$_math500_local"
  PROJECT_DIR="$PROJECT_DIR" HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-}" \
    MATH500_DATASET_ID="$_math500_ds_id" \
    MATH500_CHAT_TEMPLATE="${POLICY_EVALSCOPE_CHAT_TEMPLATE:-}" \
    python3 "${SCRIPT_DIR}/eval_math500_dp.py" \
      --model "$EVAL_MODEL" --npus "$EVAL_NPUS" --work-dir "$out" \
      --max-tokens "${POLICY_MAX_GEN_TOKS}" \
      --eval-model-args "${EVALSCOPE_MODEL_ARGS}" \
      --stop-json "${POLICY_STOP_STRINGS_JSON:-[]}" \
      "${fewshot_arg[@]}" \
      "${lim[@]}" 2>&1 | tee "$log"
  return "${PIPESTATUS[0]}"
}

# Base GPQA Diamond 样本级 DP (identity chat_template + 0-shot letter prompt)
run_gpqa_dp() {
  local bench="$1" task="$2" out="$3"
  mkdir -p "$out"
  local log="${LOG_DIR}/${bench}.log"
  load_policy "$bench" || return 1
  local lim=()
  [ -n "$EVALSCOPE_LIMIT" ] && lim=(--limit "$EVALSCOPE_LIMIT")
  local model_args
  model_args="$(
    POLICY_EVALSCOPE_CHAT_TEMPLATE="${POLICY_EVALSCOPE_CHAT_TEMPLATE:-}" \
    EVALSCOPE_MODEL_ARGS="${EVALSCOPE_MODEL_ARGS}" \
    python3 - <<'PY'
import json, os
args = json.loads(os.environ.get("EVALSCOPE_MODEL_ARGS") or "{}")
tpl = os.environ.get("POLICY_EVALSCOPE_CHAT_TEMPLATE") or ""
if tpl:
    args["chat_template"] = tpl
print(json.dumps(args, ensure_ascii=False))
PY
  )"
  echo ">>> [eval_parallel] gpqa 样本级 DP: npus=${EVAL_NPUS} max_tokens=${POLICY_MAX_GEN_TOKS} chat_tpl=${POLICY_EVALSCOPE_CHAT_TEMPLATE:+identity}"
  _gpqa_local="${HOME}/.cache/modelscope/hub/datasets/AI-ModelScope/gpqa_diamond"
  _gpqa_ds_id="AI-ModelScope/gpqa_diamond"
  [ -d "$_gpqa_local" ] && _gpqa_ds_id="$_gpqa_local"
  PROJECT_DIR="$PROJECT_DIR" HF_DATASETS_CACHE="${HF_DATASETS_CACHE:-}" \
    GPQA_DATASET_ID="$_gpqa_ds_id" \
    python3 "${SCRIPT_DIR}/eval_gpqa_dp.py" \
      --model "$EVAL_MODEL" --npus "$EVAL_NPUS" --work-dir "$out" \
      --max-tokens "${POLICY_MAX_GEN_TOKS}" \
      --eval-model-args "${model_args}" \
      --stop-json "${POLICY_STOP_STRINGS_JSON:-[]}" \
      --batch "${EVAL_BATCH_SIZE:-1}" \
      "${lim[@]}" 2>&1 | tee "$log"
  return "${PIPESTATUS[0]}"
}

run_evalscope_single() {
  local bench="$1" task="$2" out="$3"
  mkdir -p "$out"
  local log="${LOG_DIR}/${bench}.log"
  local lim=() ds_args=()
  [ -n "$EVALSCOPE_LIMIT" ] && lim=(--limit "$EVALSCOPE_LIMIT")
  # Do not override official evalscope dataset ids by default. If an offline HF
  # mirror is intentionally prepared, opt in with EVALSCOPE_USE_HF_CACHE=1.
  if [ "${EVALSCOPE_USE_HF_CACHE:-0}" = "1" ] && [ -n "${HF_DATASETS_CACHE:-}" ]; then
    ds_args+=(--dataset-hub huggingface --dataset-dir "${HF_DATASETS_CACHE}")
  fi
  local spec_ds_args
  spec_ds_args="$(evalscope_dataset_args_of "$bench")"
  spec_ds_args="$(materialize_local_dataset_args "$spec_ds_args")"
  if [ -n "$spec_ds_args" ] && [ "$spec_ds_args" != "{}" ]; then
    ds_args+=(--dataset-args "$spec_ds_args")
  fi

  load_policy "$bench" || return 1
  # generation-config: per-bench max_tokens; sft 追加 stop string (base 不加, 依赖 eos)
  local gen_cfg
  gen_cfg="$(POLICY_MAX_GEN_TOKS="${POLICY_MAX_GEN_TOKS}" \
    POLICY_STOP_STRINGS_JSON="${POLICY_STOP_STRINGS_JSON:-[]}" \
    POLICY_EOS_TOKEN_ID="${POLICY_EOS_TOKEN_ID:-100001}" \
    POLICY_MODEL_TYPE="${POLICY_MODEL_TYPE:-base}" \
    POLICY_BENCH="${bench}" \
    EVAL_MODEL="${EVAL_MODEL}" \
    VLLM_EVAL="${VLLM_EVAL}" \
    PROJECT_DIR="${PROJECT_DIR}" \
    python3 - <<'PY'
import json, os, sys
sys.path.insert(0, os.environ.get("PROJECT_DIR", "") + "/Eval")
from eval_policy import build_generation_config
mx = int(os.environ["POLICY_MAX_GEN_TOKS"])
vllm = os.environ.get("VLLM_EVAL", "0") == "1"
base = os.environ.get("POLICY_MODEL_TYPE", "base") == "base"
eos_id = int(os.environ.get("POLICY_EOS_TOKEN_ID", "100001"))
stops = json.loads(os.environ.get("POLICY_STOP_STRINGS_JSON", "[]"))
cfg = build_generation_config(
    model_dir=os.environ["EVAL_MODEL"],
    max_tokens=mx,
    eos_token_id=eos_id,
    stop_strings=stops,
    vllm=vllm,
    base_model=base,
    bench=os.environ.get("POLICY_BENCH") or None,
)
print(json.dumps(cfg, ensure_ascii=False))
PY
)"
  local model_args="${EVALSCOPE_MODEL_ARGS}"
  if [ -n "${POLICY_EVALSCOPE_CHAT_TEMPLATE:-}" ]; then
    model_args="$(
      POLICY_EVALSCOPE_CHAT_TEMPLATE="${POLICY_EVALSCOPE_CHAT_TEMPLATE}" \
      EVALSCOPE_MODEL_ARGS="${EVALSCOPE_MODEL_ARGS}" \
      python3 - <<'PY'
import json, os
args = json.loads(os.environ.get("EVALSCOPE_MODEL_ARGS") or "{}")
args["chat_template"] = os.environ["POLICY_EVALSCOPE_CHAT_TEMPLATE"]
print(json.dumps(args, ensure_ascii=False))
PY
    )"
  fi

  if [ "$VLLM_EVAL" = "1" ]; then
    echo ">>> [eval_parallel] evalscope (vLLM service) ${bench} (${task}) type=${POLICY_MODEL_TYPE} tp=${EVALSCOPE_TP} batch=${EVALSCOPE_BATCH} gen_cfg=${gen_cfg}"
    evalscope eval --model "${VLLM_SERVED_NAME}" --datasets "$task" \
      --eval-type openai_api --api-url "http://127.0.0.1:${VLLM_PORT}/v1" --api-key EMPTY \
      --eval-batch-size "${EVALSCOPE_BATCH}" \
      --generation-config "${gen_cfg}" \
      "${ds_args[@]}" \
      "${lim[@]}" --work-dir "$out" 2>&1 | tee "$log"
    return "${PIPESTATUS[0]}"
  fi

  echo ">>> [eval_parallel] evalscope single ${bench} (${task}) type=${POLICY_MODEL_TYPE} on NPU ${NPUS[0]} gen_cfg=${gen_cfg}"
  ASCEND_RT_VISIBLE_DEVICES="${NPUS[0]}" \
    evalscope eval --model "${EVAL_MODEL}" --datasets "$task" \
      --model-args "${model_args}" \
      --generation-config "${gen_cfg}" \
      "${ds_args[@]}" \
      "${lim[@]}" --work-dir "$out" 2>&1 | tee "$log"
  return "${PIPESTATUS[0]}"
}

# ModelArts hang detector: UtilAbnormal after ~30min NPU util=0.
# LiveBench grading is CPU-only (sympy etc.) and can take many hours → keep util warm.
_NPU_KEEPALIVE_PID=""
start_npu_keepalive() {
  local dev="${1:-${NPUS[0]:-0}}"
  stop_npu_keepalive
  echo ">>> [eval_parallel] start NPU keepalive on device=${dev} (anti hang during CPU grading)"
  NPU_KEEPALIVE_INTERVAL="${NPU_KEEPALIVE_INTERVAL:-45}" \
    python3 "${SCRIPT_DIR}/npu_keepalive.py" "$dev" \
    >"${LOG_DIR}/npu_keepalive.log" 2>&1 &
  _NPU_KEEPALIVE_PID=$!
}

stop_npu_keepalive() {
  if [ -n "${_NPU_KEEPALIVE_PID}" ] && kill -0 "${_NPU_KEEPALIVE_PID}" 2>/dev/null; then
    kill -TERM "${_NPU_KEEPALIVE_PID}" 2>/dev/null || true
    wait "${_NPU_KEEPALIVE_PID}" 2>/dev/null || true
    echo ">>> [eval_parallel] NPU keepalive stopped"
  fi
  _NPU_KEEPALIVE_PID=""
}

# -------- livebench: LiveBench runner (仅本地) --------
run_livebench_phase1_single() {
  local out="$1" log="$2"
  local rc=0
  if [ -z "$_VLLM_PID" ]; then
    if ! start_vllm_server_with_fallback; then
      echo "[FAIL] livebench: vLLM server 无法启动 (见 ${LOG_DIR}/vllm_server.log)"
      if [ -f "${LOG_DIR}/vllm_server.log" ]; then
        echo "!!! [livebench] ----- vllm_server.log (tail) -----"
        tail -n 80 "${LOG_DIR}/vllm_server.log" || true
        echo "!!! [livebench] ----- end vllm_server.log -----"
      fi
      return 1
    fi
  fi
  echo ">>> [eval_parallel] livebench phase1 inference single API (vLLM port=${VLLM_PORT} tp=${EVALSCOPE_TP}) -> $out"
  set +e
  RESULT_ROOT="$out" \
  LIVEBENCH_API_BASE="http://127.0.0.1:${VLLM_PORT}/v1" \
  LIVEBENCH_MODEL_ID="${VLLM_SERVED_NAME}" \
  LIVEBENCH_QUESTION_SOURCE="${LIVEBENCH_QUESTION_SOURCE:-jsonl}" \
  LIVEBENCH_BENCH_NAME="${LIVEBENCH_BENCH_NAME:-live_bench}" \
  LIVEBENCH_PARALLEL="${LIVEBENCH_PARALLEL:-16}" \
  LIVEBENCH_SKIP_GRADING=1 \
  LIVEBENCH_SKIP_AGG=1 \
    bash "${SCRIPT_DIR}/eval_livebench.sh" "${NPUS[0]}" "${EVAL_MODEL}" 2>&1 | tee "$log"
  rc=${PIPESTATUS[0]}
  set -e
  stop_vllm_server
  return "$rc"
}

run_livebench_phase1_sharded() {
  local out="$1" log="$2"
  local rc=0 api_bases bench_names
  if ! start_livebench_vllm_servers; then
    stop_livebench_vllm_servers
    return 1
  fi
  api_bases="$(IFS=,; echo "${_LIVEBENCH_API_BASES[*]}")"
  read -r -a bench_names <<< "${LIVEBENCH_BENCH_NAME:-live_bench}"
  local cmd=(python3 "${SCRIPT_DIR}/livebench_shards.py"
    --model "${VLLM_SERVED_NAME}"
    --model-display-name "${VLLM_SERVED_NAME}"
    --api-bases "${api_bases}"
    --question-source "${LIVEBENCH_QUESTION_SOURCE:-jsonl}"
    --livebench-release-option "${LIVEBENCH_RELEASE:-2024-11-25}"
    --parallel "${LIVEBENCH_PARALLEL:-16}"
    --log-dir "${LOG_DIR}/livebench_shards"
    --bench-name "${bench_names[@]}")
  [ -n "${LIVEBENCH_MAX_TOKENS:-}" ] && cmd+=(--max-tokens "${LIVEBENCH_MAX_TOKENS}")
  [ -n "${LIVEBENCH_FORCE_TEMPERATURE:-}" ] && cmd+=(--force-temperature "${LIVEBENCH_FORCE_TEMPERATURE}")
  [ -n "${LIVEBENCH_NUM_CHOICES:-}" ] && cmd+=(--num-choices "${LIVEBENCH_NUM_CHOICES}")
  [ "${LIVEBENCH_STREAM:-0}" = "1" ] && cmd+=(--stream)
  echo ">>> [eval_parallel] livebench phase1 inference sharded APIs=${api_bases} parallel_per_api=${LIVEBENCH_PARALLEL:-16} -> $out"
  echo ">>> ${cmd[*]}"
  set +e
  "${cmd[@]}" 2>&1 | tee "$log"
  rc=${PIPESTATUS[0]}
  set -e
  stop_livebench_vllm_servers
  return "$rc"
}

run_livebench_eval() {
  local out="$1"
  mkdir -p "$out"
  local log="${LOG_DIR}/livebench.log"
  local rc=0
  : >"$log"
  # LiveBench 是 API-first (非本地前向): 起 vLLM OpenAI server, 用本地 jsonl 问题集
  # (data/live_bench/**/question.jsonl) 评测全部 6 个类别; 规则判分不需 LLM judge/docker。
  # 分两阶段: (1) vLLM 生成 (2) 停 vLLM + NPU keepalive + CPU 判分
  # 避免判分数小时 NPU util=0 被 ModelArts hang kill。
  if [ "${LIVEBENCH_SHARDED_API:-1}" = "1" ] && [ "$N_NPU" -gt 1 ]; then
    if run_livebench_phase1_sharded "$out" "$log"; then
      rc=0
    else
      echo "[WARN] livebench sharded API phase1 failed; fallback to single API path" | tee -a "$log"
      stop_livebench_vllm_servers
      run_livebench_phase1_single "$out" "$log"
      rc=$?
    fi
  else
    run_livebench_phase1_single "$out" "$log"
    rc=$?
  fi
  if [ "$rc" -ne 0 ]; then
    echo "[FAIL] livebench phase1 inference rc=${rc}"
    return "$rc"
  fi
  # Upload answers early so hang/kill during grading does not lose generation.
  upload_bench "livebench" || true

  echo ">>> [eval_parallel] livebench phase2 grading (CPU + NPU keepalive, parallel=${LIVEBENCH_PARALLEL_GRADING:-16})"
  start_npu_keepalive "${NPUS[0]}"
  set +e
  RESULT_ROOT="$out" \
  LIVEBENCH_MODEL_ID="${VLLM_SERVED_NAME}" \
  LIVEBENCH_QUESTION_SOURCE="${LIVEBENCH_QUESTION_SOURCE:-jsonl}" \
  LIVEBENCH_BENCH_NAME="${LIVEBENCH_BENCH_NAME:-live_bench}" \
  LIVEBENCH_PARALLEL_GRADING="${LIVEBENCH_PARALLEL_GRADING:-16}" \
  LIVEBENCH_SKIP_INFERENCE=1 \
  LIVEBENCH_RESUME_GRADING="${LIVEBENCH_RESUME_GRADING:-0}" \
  LIVEBENCH_REMOVE_EXISTING_JUDGMENT_FILE="${LIVEBENCH_REMOVE_EXISTING_JUDGMENT_FILE:-1}" \
  LIVEBENCH_API_BASE="" \
    bash "${SCRIPT_DIR}/eval_livebench.sh" "${NPUS[0]}" "${EVAL_MODEL}" 2>&1 | tee -a "$log"
  rc=${PIPESTATUS[0]}
  set -e
  stop_npu_keepalive
  return "$rc"
}

# -------- 计时辅助 --------
declare -A _BENCH_SECS _BENCH_STATUS
_JOB_START=$(date +%s)

full_n_of() {
  if [ "$1" = "numina" ]; then echo "${NUMINA_NUM_SAMPLES:-48}"; return; fi
  python3 "${SCRIPT_DIR}/benchmark_specs.py" "$1" --field expected_n 2>/dev/null || echo 0
}

smoke_n_of() {
  local _kind; _kind=$(backend_of "$1")
  case "$_kind" in
    lm_eval)   [ -n "${LM_EVAL_LIMIT:-}"   ] && echo "$LM_EVAL_LIMIT"   || echo "$(full_n_of "$1")" ;;
    evalscope) [ -n "${EVALSCOPE_LIMIT:-}" ] && echo "$EVALSCOPE_LIMIT" || echo "$(full_n_of "$1")" ;;
    numina)    [ -n "${NUMINA_MAX_SAMPLES:-}" ] && echo "$NUMINA_MAX_SAMPLES" || echo "$(full_n_of "$1")" ;;
    *)         echo "$(full_n_of "$1")" ;;
  esac
}

_fmt_secs() {
  local s="$1"
  if   [ "$s" -ge 3600 ]; then printf '%dh%02dm%02ds' $((s/3600)) $(( (s%3600)/60 )) $((s%60))
  elif [ "$s" -ge 60 ];   then printf '%dm%02ds' $((s/60)) $((s%60))
  else printf '%ds' "$s"; fi
}

print_timing_summary() {
  local total=$(( $(date +%s) - _JOB_START ))
  echo ""
  echo ">>> [eval_parallel] ===== TIMING SUMMARY ====="
  printf "%-12s  %-6s  %7s  %7s  %9s  %10s\n" "Benchmark" "Status" "n_smoke" "n_full" "Elapsed" "Est.Full"
  printf "%-12s  %-6s  %7s  %7s  %9s  %10s\n" "------------" "------" "-------" "-------" "---------" "----------"
  local b sn fn s elapsed est
  for b in "${BENCH_ARR[@]}"; do
    sn=$(smoke_n_of "$b"); fn=$(full_n_of "$b")
    s="${_BENCH_SECS[$b]:-}"; elapsed="N/A"; est="N/A"
    if [ -n "$s" ]; then
      elapsed=$(_fmt_secs "$s")
      if [ "${sn:-0}" -gt 0 ] && [ "${fn:-0}" -gt 0 ] && [ "$sn" -lt "$fn" ]; then
        est=$(_fmt_secs $(( s * fn / sn )))
      elif [ "${sn:-0}" -ge "${fn:-0}" ] && [ "${fn:-0}" -gt 0 ]; then
        est="${elapsed} (full)"
      fi
    fi
    printf "%-12s  %-6s  %7s  %7s  %9s  %10s\n" \
      "$b" "${_BENCH_STATUS[$b]:-SKIP}" "${sn:-?}" "${fn:-?}" "$elapsed" "$est"
  done
  printf "%-12s  %-6s  %7s  %7s  %9s\n" "------------" "------" "-------" "-------" "---------"
  printf "%-12s  %-6s  %7s  %7s  %9s\n" "TOTAL" "" "" "" "$(_fmt_secs "$total")"
  echo ">>> [eval_parallel] ============================="
}

# -------- vLLM 启动探测 (VLLM_PROBE_ONLY=1) --------
run_vllm_probe() {
  local tp tried=() rc=0 probe_json="${RESULT_ROOT}/vllm_probe_result.json"
  mkdir -p "$LOG_DIR"
  echo ">>> [eval_parallel] vLLM probe model=${EVAL_MODEL} npus=${EVAL_NPUS}"
  if [ -n "${VLLM_PROBE_TP_LIST:-}" ]; then
    read -r -a tried <<< "${VLLM_PROBE_TP_LIST//,/ }"
  else
    tried=("${EVALSCOPE_TP}")
    [ "${EVALSCOPE_TP:-1}" -gt 1 ] && tried+=("1")
  fi
  for tp in "${tried[@]}"; do
    EVALSCOPE_TP="$tp"
    echo ">>> [eval_parallel] vLLM probe try tp=${tp}"
    stop_vllm_server
    if start_vllm_server; then
      local http_ok=0 comp_ok=0 comp_err=""
      if python3 - "$VLLM_PORT" <<'PY' 2>/dev/null; then http_ok=1; fi
import sys, urllib.request
urllib.request.urlopen(f"http://127.0.0.1:{sys.argv[1]}/health", timeout=5)
PY
      if python3 - "$VLLM_PORT" "$VLLM_SERVED_NAME" <<'PY' >>"${LOG_DIR}/vllm_probe_completion.log" 2>&1; then comp_ok=1; else comp_err="completion_failed"; fi
import json, sys, urllib.request
port, model = sys.argv[1], sys.argv[2]
body = json.dumps({"model": model, "messages": [{"role": "user", "content": "Say OK"}], "max_tokens": 8}).encode()
req = urllib.request.Request(
    f"http://127.0.0.1:{port}/v1/chat/completions",
    data=body, headers={"Content-Type": "application/json"}, method="POST")
with urllib.request.urlopen(req, timeout=120) as r:
    out = json.loads(r.read().decode())
print(json.dumps(out, ensure_ascii=False)[:500])
PY
      python3 - "$probe_json" "$EVAL_MODEL" "$EVAL_NPUS" "$tp" "$http_ok" "$comp_ok" "$comp_err" <<'PY'
import json, sys
from datetime import datetime, timezone
path, model, npus, tp, http_ok, comp_ok, comp_err = sys.argv[1:8]
payload = {
    "status": "ok" if http_ok == "1" and comp_ok == "1" else "partial" if http_ok == "1" else "fail",
    "model": model, "eval_npus": npus, "tensor_parallel_size": int(tp),
    "http_ok": http_ok == "1", "completion_ok": comp_ok == "1",
    "completion_error": comp_err or None,
    "vllm_log": "_eval_logs/vllm_server.log",
    "ts": datetime.now(timezone.utc).isoformat(),
}
open(path, "w", encoding="utf-8").write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
print(json.dumps(payload, ensure_ascii=False))
PY
      stop_vllm_server
      [ "$http_ok" = "1" ] && return 0
    fi
    rc=1
  done
  python3 - "$probe_json" "$EVAL_MODEL" "$EVAL_NPUS" "${tried[*]}" <<'PY'
import json, sys
from datetime import datetime, timezone
path, model, npus, tps = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4].split()
payload = {
    "status": "fail", "model": model, "eval_npus": npus,
    "tensor_parallel_sizes_tried": [int(x) for x in tps if x],
    "vllm_log": "_eval_logs/vllm_server.log",
    "ts": datetime.now(timezone.utc).isoformat(),
}
open(path, "w", encoding="utf-8").write(json.dumps(payload, indent=2, ensure_ascii=False) + "\n")
print(json.dumps(payload, ensure_ascii=False))
PY
  return "$rc"
}

_cleanup_eval_parallel() {
  stop_npu_keepalive
  stop_livebench_vllm_servers
  stop_vllm_server
}

if [ "${VLLM_PROBE_ONLY:-0}" = "1" ]; then
  trap _cleanup_eval_parallel EXIT
  run_vllm_probe
  exit $?
fi

# -------- 串行跑各 benchmark --------
trap _cleanup_eval_parallel EXIT
failed=0
port="$MASTER_PORT_BASE"
restore_resume_snapshot
for bench in "${BENCH_ARR[@]}"; do
  kind=$(backend_of "$bench")
  task=$(task_of "$bench")
  out="${RESULT_ROOT}/${bench}"
  if [ "$EVAL_RESUME" = "1" ] && bench_done "$bench"; then
    echo ">>> [eval_parallel] === ${bench} (${kind}) === resume: already done, skip"
    _BENCH_STATUS[$bench]="DONE"; _BENCH_SECS[$bench]=0
    port=$((port + 1)); continue
  fi
  echo ">>> [eval_parallel] === ${bench} (${kind}) ==="
  _DIAG_FAILFAST=0
  _t0=$(date +%s)
  _bench_rc=0
  case "$kind" in
    lm_eval)
      run_lm_eval_dp "$bench" "$task" "$out" "$port" || { echo "[FAIL] $bench"; failed=1; _bench_rc=1; }
      run_diagnostics "$bench" ;;
    evalplus)
      run_evalplus_dp "$bench" "$task" "$out" || { echo "[FAIL] $bench"; failed=1; _bench_rc=1; } ;;
    numina)
      run_numina_eval "$bench" "$out" || { echo "[FAIL] $bench"; failed=1; _bench_rc=1; } ;;
    evalscope)
      run_evalscope_bench "$bench" "$task" "$out" || { echo "[FAIL] $bench"; failed=1; _bench_rc=1; }
      run_diagnostics "$bench" ;;
    livebench)
      run_livebench_eval "$out" || { echo "[FAIL] $bench"; failed=1; _bench_rc=1; } ;;
    *) echo "[SKIP] unknown benchmark: $bench" ;;
  esac
  _BENCH_SECS[$bench]=$(( $(date +%s) - _t0 ))
  _BENCH_STATUS[$bench]=$([ "$_bench_rc" = "0" ] && echo "OK" || echo "FAIL")
  # evalplus 的 pass@k 在循环后才产出, 此处不标记 done (由后续阶段处理)
  [ "$_bench_rc" = "0" ] && [ "$kind" != "evalplus" ] && save_resume_snapshot "$bench"
  upload_bench "$bench"
  port=$((port + 1))
  if [ "${_DIAG_FAILFAST:-0}" = "1" ]; then
    echo "!!! [eval_parallel] EVAL_FAILFAST=1 triggered by ${bench}; 终止剩余 benchmark 以免浪费算力。"
    failed=1
    break
  fi
done

# vLLM server 评测全部 evalscope bench 后即释放 NPU
stop_vllm_server

# -------- evalplus CPU pass@k --------
for bench in humaneval mbpp; do
  echo "$BENCHES" | grep -qw "$bench" || continue
  task=$(task_of "$bench")
  out="${RESULT_ROOT}/${bench}"
  S="$(ls -1 "${out}/${task}/"*.jsonl 2>/dev/null | grep -v '\.raw\.jsonl$' | head -n 1 || true)"
  if [ -n "$S" ]; then
    echo ">>> [eval_parallel] evalplus.evaluate ${bench}"
    if ! evalplus.evaluate --dataset "$task" --samples "$S" --parallel "$(nproc)" \
      | tee -a "${LOG_DIR}/evalplus_eval_${bench}.log"; then
      echo "[FAIL] evalplus.evaluate ${bench}"
      failed=1
    else
      save_resume_snapshot "$bench"
    fi
    upload_bench "$bench"   # pass@k eval_results.json 在此步才产出, 重新上传
  else
    echo "[WARN] no samples for ${bench}"
  fi
done

print_timing_summary
echo ">>> [eval_parallel] done. results -> $RESULT_ROOT"
exit "$failed"
