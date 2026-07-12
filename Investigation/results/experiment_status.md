# 实验完成度与缺口（2026-07-09）

时长为单卡 910B、`max_samples=500`、WikiText-2 的粗估（含模型加载）。Sweep / Handoff 不在本轮主线。

## 已有

| 模型 | 已有 |
|---|---|
| **DeepSeek-v2-Lite**（旧目录） | geom Task1–4（**仅 RV+PF**）；Task5 **PF** offline+CF；Task6 **PF/RV** offline+CF（旧列，无 α/logit/top1） |
| **DeepSeek-V2-Lite** | calib；`exp_geom_ac` Task1（**RV+AC+PF**，无 PC）；无统一 `exp_geom` |
| **Moonlight-16B-A3B** | calib；Exp1；geom Task1–4（**仅 RV+PF**）；sweep 部分（45/66） |
| **DeepSeek-MoE-16B** | calib；Exp1；sweep 极少（2 行）；**无 geom / Task5 / Task6** |
| **cross_model** | 已从现有 Task1 CSV 聚合一版（缺 PC、缺 MoE-16B geom） |

## 缺少（按建议执行顺序：短 → 长）

| # | 实验 | 模型 | 估时 | 产物判定 |
|---|---|---|---|---|
| 1 | Task6b 分析（需**新** offline 列；旧 shard 不够） | — | — | 见 #8 之后 |
| 2 | subspace overlap（RV/AC/PF/PC） | V2-Lite | **20–40 min** | `.../exp_geom/plots/subspace_overlap/pairwise_by_layer.csv` |
| 3 | subspace overlap | Moonlight | **45–90 min** | 同上 |
| 4 | subspace overlap | MoE-16B | **45–90 min** | 同上 |
| 5 | cross_model 重聚合 | all | **<1 min** | `results/cross_model/*.csv` |
| 6 | geom capture **四定义含 PC**（+analyze） | V2-Lite | **2–3.5 h** | `DeepSeek-V2-Lite/exp_geom/geom_meta.json` 且 defs 含 `expert_pca` |
| 7 | Task5 offline+CF：AC / RV / PC（PF 已有可跳过） | V2-Lite | **各 2–4 h**（×3 ≈ **6–12 h**） | `plots/task5_<proto>/task5_overlap_summary_by_layer.csv` |
| 8 | Task6 offline（12 selectors，**skip CF**）+ Task6b | V2-Lite | **3–5 h** | `plots/task6/task6_offline_summary.csv` + `plots/task6b/` |
| 9 | Task6 counterfactual（可选，更长） | V2-Lite | **6–12 h** | `plots/task6/task6_counterfactual_summary.csv` |
| 10 | geom capture 四定义 + analyze | Moonlight | **5–8 h** | `Moonlight-.../exp_geom/geom_meta.json` 含 PC |
| 11 | Task5 PF+AC offline（CF 可后补） | Moonlight | **各 3–5 h** | `task5_*` |
| 12 | Task6 offline + Task6b | Moonlight | **5–8 h** | task6 / task6b |
| 13 | geom capture 四定义 + analyze | MoE-16B | **5–8 h** | geom_meta 含 PC |
| 14 | Task5 PF offline | MoE-16B | **3–5 h** | task5 |
| 15 | Task6 offline + Task6b | MoE-16B | **5–8 h** | task6 / task6b |
| 16 | Exp1 含 PC（可选） | V2-Lite | **1–2 h** | `exp1/plots/correlation_summary.csv` 含 expert_pca |
| — | Exp2 Sweep 补全 / Handoff | — | **很多小时** | 本轮脚本默认 **SKIP** |

**合计主线（V2-Lite 优先，无 Task6-CF / 无 Sweep）**：约 **12–22 h** 单卡；三模型全开约 **40–70 h** 单卡（可用多卡并行模型）。

## 目录约定

新结果写入 `results/DeepSeek-V2-Lite/`（大写 V）。旧 `DeepSeek-v2-Lite/` 只读保留。

## 挂跑脚本

**并行（当前）** [`scripts/run_missing_experiments_parallel.sh`](../scripts/run_missing_experiments_parallel.sh)：每张空闲 NPU 各跑 1 个 job（`ASCEND_RT_VISIBLE_DEVICES=<单卡>`），优先不同模型。

```bash
FREE_NPUS=3,6,7 nohup bash Investigation/scripts/run_missing_experiments_parallel.sh \
  > Investigation/logs/missing_parallel_main.log 2>&1 &
echo $! > Investigation/logs/missing_parallel_main.pid
tail -f Investigation/logs/missing_parallel_main.log
```

串行版 `run_missing_experiments.sh` 已停用。3 卡并行墙钟约 **18–25h**（相对串行 ~51h）。  
pid：`logs/missing_parallel_main.pid`；NPU 4 为他人占用，默认 `BUSY_NPUS=4`。
