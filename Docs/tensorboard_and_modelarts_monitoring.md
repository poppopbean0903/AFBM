# TensorBoard 与 ModelArts 实验监控

本文汇总 AFBM 在华为云 ModelArts 上的训练监控需求、当前实现与查看方式。命名与 OBS 路径见 [experiment_management.md](./experiment_management.md)。

---

## 1. 需求摘要

| 需求 | 结论 |
|------|------|
| 训练指标能否在网页查看？ | **可以**。ModelArts 训练作业支持原生 TensorBoard（`tensorboard/enable: true`）。 |
| 网页是每作业一个还是按 project 合并？ | **每作业单独 URL**（含 job id + token）；不按 project 名自动合成一个 TB 页。 |
| 多人作业能否归到同一账户/workspace？ | **可以**。固定 `project_id` + `workspace_id` 即可；账户名本身不是 API 参数。 |
| TB 数据能否多 run 一起看？ | **可以**。固定同一 OBS summary 父目录，子目录区分 run；Notebook 本地 `tensorboard --logdir` 聚合查看。 |
| wandb 是否必要？ | **非首选**。专属资源池外网受限时不稳定；优先 ModelArts TB + OBS 落盘。 |

---

## 2. ModelArts 三层归属

配置在 `submit_training/modelarts_config_train_dist.json`：

| 层级 | 字段 | 当前值（示例） | 作用 |
|------|------|----------------|------|
| IAM 项目 | `session.project_id` | `850756130e444855a5605ee1a9f24801` | 鉴权、区域资源 |
| 工作空间 | `workspace_id` | `f84d8f0411874a98808b368769392b5a` | 控制台作业列表归属 |
| 训练实验（可选） | `training_config.experiment_name` | `AFBM train_dist` | 控制台实验分组 |

团队共用：所有人提交时使用**同一份** config（或相同 `project_id` + `workspace_id`）。换账户需提供新 `project_id` / `workspace_id`（控制台可查），不能仅写账户名字符串。

---

## 3. TensorBoard 机制

### 3.1 ModelArts 原生网页 TB（作业内嵌）

创建作业时需：

```json
{
  "metadata": {
    "annotations": { "tensorboard/enable": "true" }
  },
  "algorithm": {
    "summary": {
      "data_sources": [{ "pfs": { "pfs_path": "obs://.../tensorboard/<run>/" } }]
    },
    "engine": {
      "log_type": "tensorboard",
      "log_dir": { "pfs": { "pfs_path": "obs://.../tensorboard/<run>/" } }
    }
  }
}
```

作业 **Running** 后，查询作业详情：

- `endpoints.tensorboard.url`
- `endpoints.tensorboard.token`

浏览器打开：`{url}?token={token}`（账户级代理，类似 Notebook 的 `TENSORBOARD_PROXY_URL`）。

**注意**：每个训练作业一套 url/token；workspace 相同不会合并网页入口。

### 3.2 TB 数据路径（AFBM 规范）

| 概念 | 路径 |
|------|------|
| OBS | `{OBS_OUTPUT_BASE}/tensorboard/{model}/{data}/{algo}/{hparams}/` |
| 训练容器本地 | `{PROJECT}/Output/Tensorboard/{model}/{data}/{algo}/{hparams}/` |
| TB project | `{model}/{data}` |
| TB run | `{algo}/{hparams}` |

`OBS_OUTPUT_BASE` = `obs://yw-2030-extern/Partner_Huang/outputs/cxw/AFBM`（见 `submit_training/obs_paths.sh`）。

多 run 对比：对父目录启动 TB，例如 `tensorboard --logdir Output/Tensorboard/dsv2lite/balanced_20k`。

---

## 4. 当前实现状态

### 4.1 已具备

| 组件 | 说明 |
|------|------|
| 训练写 TB | `batch_train.py`：`report_to="tensorboard"`，`logging_dir` 按 `{model}/{data}/{algo}/{hparams}` |
| 训练结束上传 OBS | `train_dist.sh` → `ma_upload_results.sh`（`UPLOAD_PHASE=tensorboard`） |
| Notebook 本地查看 | `Scripts/tb_from_obs.sh` 拉 OBS → 本地 `tensorboard --logdir` |
| 作业归属 workspace | `modelarts_assign_tasks.py` 已传 `workspace_id` |
| 作业登记 | `Docs/ma_jobs_registry.csv`（`record_ma_job.py` 追加） |
| 评测榜单 | `eval_results/eval_results.csv` |
| MoE 指标 | `eval_results/moe_metrics.csv` + 各 run 的 `moe_metrics_final.json` |
| **TB 冒烟测试提交** | `submit_training/submit_tensorboard_test.sh`（启用原生网页 TB） |

### 4.2 尚未接入（正式 train_dist）

| 项 | 状态 |
|----|------|
| `run_training_train_dist.sh` 开启 `tensorboard/enable` | ❌ 未接 |
| 正式训练作业返回网页 TB URL | ❌ 需接上一项 |
| `experiment_name` 传入 Estimator | ❌ config 有值，`fit(experiment_name=...)` 被注释 |
| wandb | ❌ 未集成 |

正式训练流程：**训练时写本地 TB → 结束后上传 OBS → Notebook 用 `tb_from_obs.sh` 查看**。无作业内实时网页 TB。

---

## 5. 使用方式

### 5.1 提交训练（常规）

```bash
cd AFBM/submit_training
bash run_training_train_dist.sh --datasets numina --algo DeepSeekV2_ASAMWR
```

提交后记录写入 `Docs/ma_jobs_registry.csv`（含 `run_tag`、`ma_job_id`、OBS 路径）。

### 5.2 TensorBoard 冒烟测试（验证网页 TB）

不跑真实训练，仅写假 scalar（约 3 分钟，占 1 张 NPU）：

```bash
cd AFBM/submit_training

# 预览 API 请求体
DRY_RUN=1 bash submit_tensorboard_test.sh

# 实际提交；成功后打印 tensorboard URL
bash submit_tensorboard_test.sh

# 只提交、不轮询 URL
NO_POLL=1 bash submit_tensorboard_test.sh
```

相关文件：

- `Scripts/test_tensorboard_report.py` — 写 `smoke/loss`、`smoke/accuracy` 等
- `submit_training/modelarts_submit_tb_test.py` — 带 TB 配置的 API 提交

### 5.3 训练后评测

```bash
bash submit_training/submit_eval_groups.sh --train-tag 'Train_Model-...'
```

---

## 6. 查看实验

### 6.1 ModelArts 控制台

1. 登录账户 → 区域 `cn-southwest-2`
2. 魔坊 ModelArts → 训练作业
3. 筛选对应 **workspace**（config 中 `workspace_id`）
4. 点进作业看日志、状态、资源监控
5. 若作业启用了 TB（仅冒烟测试或未来正式接入）：详情页 **TensorBoard** 或 `endpoints.tensorboard`

### 6.2 本地登记与路径

```bash
# 已提交作业列表（run_tag、job_id、OBS 路径）
cat AFBM/Docs/ma_jobs_registry.csv

# 按 run_tag 查 OBS 模型 / 评测结果路径（见 csv 列 obs_model_path、obs_output_path）
```

### 6.3 TensorBoard（训练曲线 + MoE 轻量指标）

```bash
cd AFBM

# 从 OBS 拉取某 project 下所有 run
bash Scripts/tb_from_obs.sh --model dsv2lite --data numina --algo asamwr --hparams d-numina_lr1e-4_bs32_ga1_ep3_len1024_r32_a128

# 启动本地 TB（在 Notebook 可用 Launcher → TensorBoard，Log Dir 填相对 work 的路径）
tensorboard --logdir Output/Tensorboard/dsv2lite/numina
```

训练日志：`logging_steps=1`（loss）；`moe_metrics_steps`（默认 50，MaxVio/Gini/CV 等）。训练结束写 `moe_metrics_final.json` 并 upsert `moe_metrics.csv`。

### 6.4 评测结果

| 数据源 | 内容 |
|--------|------|
| `obs://.../eval_results/eval_results.csv` | 全量评测榜单 |
| `obs://.../eval_results/{train_tag}/{bench}/` | 单次 run 各 benchmark 明细 |
| `obs://.../eval_results/moe_metrics.csv` | MoE 路由指标汇总 |

### 6.5 作业日志

- 平台托管：`obs://.../CXW_WORK/AFBM/logs/`（config `log_url`）
- 结构化：`obs://.../outputs/cxw/AFBM/job_logs/{success|fail}/{train|eval}/{train_tag}/`

---

## 7. 后续可选改动

若正式 `train_dist` 也要**训练中途网页看 TB**：

1. 在 `modelarts_assign_tasks.py`（或独立 submit 路径）注入 `tensorboard/enable` + `summary.data_sources`
2. `pfs_path` 与 `train_dist.sh` 的 `OBS_TB_REL` 对齐：`tensorboard/{model}/{data}/{algo}/{hparams}/`
3. 恢复 `experiment_name` 传入 `Estimator.fit()`，控制台实验分组

若需**多 run 同一网页对比**：不依赖 ModelArts 每作业 URL，统一用 OBS 父目录 + Notebook `tb_from_obs.sh` / `tensorboard --logdir`。

---

## 8. 参考

- 华为云：[基于自定义镜像创建 Tensorboard 训练作业](https://support.huaweicloud.com/api-modelarts/modelarts_03_0411.html)
- 华为云：[JupyterLab 中使用 TensorBoard](https://support.huaweicloud.com/devtool-modelarts/develop-modelarts-0069.html)
- 本仓库：`Docs/experiment_management.md`、`submit_training/obs_paths.sh`
