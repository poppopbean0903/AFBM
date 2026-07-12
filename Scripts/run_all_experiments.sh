#!/bin/bash
# 运行论文 "Advancing Expert Specialization for Better MoE" 的全部实验矩阵:
#   矩阵 = 架构(ARCHS) x 算法(ALGOS) x benchmark(BENCHES)
# 调度策略: 每个实验占 1 张 NPU (train+infer 同卡), 跨 NPUS 做 embarrassingly-parallel,
#   空闲卡立刻领取下一个任务 —— 对大量独立 LoRA 小作业, 这是吞吐最高的方案
#   (优于对单个作业做 8 卡 ZeRO-3, 因为后者通信开销大且并行度低)。
#
# 用法:
#   NPUS="0,1,2,3,4,5,6,7" bash Scripts/run_all_experiments.sh
#   ARCHS=ds_v2_lite ALGOS="DeepSeekV2_AuxLoss DeepSeekV2_AFBM" BENCHES="gsm8k mmlu" \
#     NPUS="0,1" bash Scripts/run_all_experiments.sh
#   DRY_RUN=1 bash Scripts/run_all_experiments.sh        # 只打印将要运行的实验
set -u

SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)

# -------- 实验矩阵 (可覆盖) --------
ARCHS=${ARCHS:-"ds_v2_lite"}                              # 算法适配器目前完整支持 ds_v2_lite
ALGOS=${ALGOS:-"DeepSeekV2_AuxLoss DeepSeekV2_GShard DeepSeekV2_STMoE DeepSeekV2_LossFree DeepSeekV2_AFBM DeepSeekV2_ASAMWR"}
BENCHES=${BENCHES:-"gsm8k math500 numina mmlu mmlu_pro bbh glue gpqa livebench humaneval mbpp"}

# -------- 调度 --------
NPUS=${NPUS:-"0,1,2,3,4,5,6,7"}
IFS=',' read -r -a NPU_ARR <<< "$NPUS"
N_NPU=${#NPU_ARR[@]}
DRY_RUN=${DRY_RUN:-0}
MAX_LEN=${MAX_LEN:-512}

RUN_ID="$(date +%Y%m%d_%H%M%S)"
LOG_DIR="${SCRIPT_DIR}/../Eval/results/run_${RUN_ID}/logs"
mkdir -p "$LOG_DIR"

# -------- 生成任务列表 --------
JOBS=()
for arch in $ARCHS; do
  for algo in $ALGOS; do
    for bench in $BENCHES; do
      JOBS+=("${arch}|${algo}|${bench}")
    done
  done
done
echo "=== ${#JOBS[@]} experiments on ${N_NPU} NPUs (${NPUS}) | run=${RUN_ID} ==="

if [ "$DRY_RUN" = "1" ]; then
  i=0
  for job in "${JOBS[@]}"; do
    echo "  [$i] ${job//|/ }"; i=$((i+1))
  done
  exit 0
fi

# -------- 每卡一个 worker, 从共享队列顺序领取任务 --------
QUEUE="${LOG_DIR}/queue.txt"
LOCK="${LOG_DIR}/queue.lock"
printf "%s\n" "${JOBS[@]}" > "$QUEUE"

# 原子出队: 取队首一行并从文件删除 (flock 串行化)
dequeue() {
  exec 9>"$LOCK"
  flock 9
  local line
  line=$(head -n 1 "$QUEUE")
  if [ -n "$line" ]; then
    tail -n +2 "$QUEUE" > "${QUEUE}.tmp" && mv "${QUEUE}.tmp" "$QUEUE"
  fi
  flock -u 9
  printf '%s' "$line"
}

worker() {
  local npu="$1"
  while true; do
    local job
    job=$(dequeue)
    [ -z "$job" ] && break
    IFS='|' read -r arch algo bench <<< "$job"
    local tag="${arch}_${algo:-sft}_${bench}"
    echo "[npu${npu}] START $tag"
    ARCH="$arch" ALGO="$algo" BENCH="$bench" NPU="$npu" MAX_LEN="$MAX_LEN" \
      bash "${SCRIPT_DIR}/run_experiment.sh" > "${LOG_DIR}/${tag}.npu${npu}.log" 2>&1 \
      && echo "[npu${npu}] OK   $tag" \
      || echo "[npu${npu}] FAIL $tag (see ${LOG_DIR}/${tag}.npu${npu}.log)"
  done
}

for npu in "${NPU_ARR[@]}"; do
  worker "$npu" &
done
wait

echo "=== ALL DONE | logs: ${LOG_DIR} | results: ${SCRIPT_DIR}/../Eval/results/ ==="
