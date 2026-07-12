# Investigation 结果索引

研究问题与补齐计划：`Docs/2026-07-09-moe-subspace-experiment-cleanup-plan.md`  
重建数学：`Investigation/reconstruction_math.md`  
总览：`results/experiments_summary_zh.md`

## Curated / Paper-ready 入口

整理后的派生产物位于 `results/curated/`，原始结果不移动：

| 文件 | 说明 |
|---|---|
| `curated/manifest.csv` | 扫描当前 `results/` 得到的 artifact 清单，含 model / experiment / task / artifact_type / paper_candidate |
| `curated/status_matrix.md` | 模型 × 实验任务完成度矩阵 |
| `curated/gallery.md` | 现有 PNG 图的候选索引 |
| `curated/paper_figures/figure_index.md` | 重新生成的论文候选图索引 |

生成命令：

```bash
python Investigation/scripts/curate_results.py --results-root Investigation/results
python Investigation/scripts/make_paper_figures.py --results-root Investigation/results --formats png
```

## 子空间定义

| Tag | 键名 | 含义 |
|---|---|---|
| RV | `router_visible` | `gate.weight` 行 |
| AC | `activation_centroid` | 软路由加权 token centroid |
| PF | `parameter_flow` | `normalize(mean(silu(W h)) @ W)`（含 SiLU） |
| PC | `expert_pca` | 每专家 `W_gate` 第一右奇异向量 |

## 统一入口

```bash
MODEL_SPECS=DeepSeek-V2-Lite PHASE=capture,analyze,overlap,task5,task6,task6b,cross \
  bash Investigation/scripts/run_full_pipeline.sh
```

模型目录名：checkpoint basename（`DeepSeek-V2-Lite` / `DeepSeek-MoE-16B` / `Moonlight-16B-A3B`）。

## 实验 → 脚本 → 主产物

| 实验 | 脚本 | 主 CSV / 报告 |
|---|---|---|
| Calib | `calibration.py` | `<model>/sweep/subspaces/calib_*.pt` |
| Exp1 | `run_correlation.py` → `analyze_correlation.py` | `<model>/exp1/plots/correlation_summary.csv` |
| Geom Task1–4 | `run_geometry_capture.py` → `analyze_geometry.py` | `<model>/exp_geom/plots/task*/` |
| Subspace overlap | `analyze_subspace_overlap.py` | `.../plots/subspace_overlap/pairwise_by_layer.csv` |
| Task5 | `run_task5_alignment_overlap.py` | `.../task5_*/` 或 `plots/task5/` |
| Task6 | `run_task6_reconstruction_router.py` | `.../plots/task6/` |
| Task6b | `analyze_task6_recon_vs_router.py` | `.../plots/task6b/` |
| Cross-model | `analyze_cross_model.py` | `results/cross_model/alignment_loss_correlation_table.csv` |

## 遗留路径

- `DeepSeek-v2-Lite/`（小写 v）与 `DeepSeek-V2-Lite/exp_geom_ac/`：旧 run，只读；新跑写入 `DeepSeek-V2-Lite/exp_geom/`。
