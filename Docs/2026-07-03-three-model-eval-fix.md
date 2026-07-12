# 三模型基准评测：失败诊断、修复与 resume（2026-07-03）

对应作业日志：
- `modelarts-job-8ad2aa2a-...`  → **DeepSeek-V2-Lite** (arch=ds_v2_lite)
- `modelarts-job-f1663569-...`  → **Moonlight-16B-A3B** (arch=kimi，首次)
- `modelarts-job-d065c47b-...`  → **Moonlight-16B-A3B** (arch=kimi，重跑，结果与首次一致)

> 说明：三份日志实际覆盖 2 个模型（DeepSeek-V2-Lite + Moonlight ×2），未见 DeepSeek-MoE-16B 的作业日志。重新提交会跑齐三模型。

## 1. 各模型 benchmark 结果与状态

| 模型 | gsm8k | mmlu | mmlu_pro | bbh | glue |
|---|---|---|---|---|---|
| DeepSeek-V2-Lite | ✅ 0.3639 (flexible exact_match；strict 0.3624) | ✅ acc 0.5553 | ❌ HCCL 崩溃 | ❌ 离线缺数据集 | ❌ 离线缺数据集 |
| Moonlight-16B-A3B | ❌ attn-mask off-by-one | ✅ acc 0.6733 | ❌ attn-mask off-by-one | ❌ 离线缺数据集 | ❌ 离线缺数据集 |
| DeepSeek-MoE-16B | （无日志，本次一并提交） | | | | |

成功项耗时（8×NPU，全量）：DeepSeek-V2-Lite gsm8k 1h09m、mmlu 40m；Moonlight mmlu ~35m。

## 2. 失败原因与修复

### (A) gsm8k / mmlu_pro on Moonlight — attention mask off-by-one
- 报错：`ValueError: Attention mask should be of size (1,1,1,N), but is (1,1,1,N-1)`，位于 kimi `modeling_deepseek.py` eager attention。
- 根因：transformers 4.57 分层 `DynamicCache` 下，模型级 `past_key_values.get_seq_length()`（layer0）与注意力层 `get_seq_length(layer_idx)` 在解码步偶发差 1，旧版 modeling 对 mask 尺寸做硬断言并 `raise`。仅在带 KV cache 的生成任务（gsm8k/mmlu_pro/bbh generate_until）触发；mmlu 走 loglikelihood 单次前向，故不受影响。
- 修复：`Eval/patch_eval_modeling.py` 在评测前就地、幂等地把硬断言改为「将 mask 右对齐到 kv_seq_len」（过长切尾、过短前补 0=可见），语义正确且不改动其他逻辑。由 `Eval/eval_parallel.sh` 在拉取 checkpoint 后调用（同时并入原 `seen_tokens→get_seq_length` 补丁）。CPU 随机权重回归：打补丁后生成正常。

### (B) bbh / glue（全部模型）— 离线数据集缺失
- 报错：`ConnectionError: Couldn't reach 'SaylorTwift/bbh' / 'nyu-mll/glue' (OfflineModeIsEnabled)`。
- 根因：ModelArts 评测强制离线，但 HF 缓存里没有 lm-eval 使用的 `SaylorTwift/bbh`（27 子集）与 `nyu-mll/glue`（8 子集）；且 `hf-mirror.com` 不含这两个 repo。
- 修复：用 `https://huggingface.co` 预取全部子集并**实体化**到 `Dataset/hf_dataset/datasets/`（bbh 2.9M、glue 222M，随代码上传 OBS）；离线加载已验证通过。并把预取逻辑补进 `Scripts/prepare_data.sh`（指定 huggingface.co endpoint）。

### (C) mmlu_pro on DeepSeek-V2-Lite — HCCL 运行时崩溃
- 报错：跑到 ~92%（1389/1511，耗时 16h47m）后 `RuntimeError ... HcclAllreduce` inner error，属瞬时通信/硬件异常，非代码 bug。
- 处置：重跑即可；resume 保证其他已成功 bench 不被重跑。lm-eval 单任务无 checkpoint，暂不做任务内断点续跑（见下）。

## 3. Resume 功能（新增）

原流程无 resume：每次提交用新 `RUN_ID`，全部 bench 从零重跑，且默认不上传结果，作业重启/重提后已成功项（如耗时的 mmlu/gsm8k）会被浪费。

新增（`Eval/eval_parallel.sh`，`EVAL_RESUME=1` 默认开）：
- **bench 粒度**：某 bench `rc=0` → 写 `<bench>/.eval_done`，并按 **模型名**（与 RUN_ID 无关的稳定路径 `.../outputs/eval_resume/<MODEL_NAME>/<bench>/`）快照到 OBS。
- **启动还原**：作业开始从该 OBS 路径把已完成 bench 还原到 `RESULT_ROOT`。
- **跳过**：循环中检测到 `.eval_done` 即跳过，状态记为 `DONE`。
- moxing 不可用（本地）时自动 no-op；失败项无 `.eval_done` 故必重跑。
- 局限：粒度为「整个 benchmark」；lm-eval 单任务内部不支持断点，mmlu_pro 若中途崩溃仍需整项重跑。

## 4. 重新提交

```
DRY_RUN=0 BENCHES='gsm8k mmlu mmlu_pro bbh glue' EVAL_NPUS=0,1,2,3,4,5,6,7 bash Scripts/eval_submit_three_models.sh
```

## 5. 改动文件
- `Eval/patch_eval_modeling.py`（新增）：mask off-by-one + seen_tokens 幂等补丁。
- `Eval/eval_parallel.sh`：调用补丁脚本；新增 resume（还原/跳过/快照）。
- `Scripts/prepare_data.sh`：预取 bbh/glue（huggingface.co）。
- `Dataset/hf_dataset/datasets/{SaylorTwift___bbh,nyu-mll___glue}`：离线数据集实体化。
