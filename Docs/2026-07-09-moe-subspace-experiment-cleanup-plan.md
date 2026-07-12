---
name: MoE subspace experiment cleanup
overview: 梳理 AFBM/Investigation：新增 PC 与 RV/AC/PF 并列；子空间重叠以 Grassmann/投影能量为主（CKA 附录）；澄清 PF 含 SiLU 非线性；Task6 四原型重建并分析 ridge 适定性与 vs 路由/alignment。不做字典学习。
todos:
  - id: pc-def
    content: 新增 expert_pca(PC)：每专家 W_gate 第一右奇异向量；接入 SubspaceCache / capture / Exp1 / signals
    status: pending
  - id: arch-cleanup
    content: 统一模型目录名与 exp_geom；INDEX.md；run_full_pipeline.sh；修 model_presets all3 大小写
    status: pending
  - id: subspace-overlap
    content: analyze_subspace_overlap.py：主度量 Grassmann/投影能量重叠 + 行级 cos；CKA 作辅；含 PF↔PC
    status: pending
  - id: cross-model-table
    content: analyze_cross_model.py：三模型 alignment/missing_energy vs loss 相关系数总表
    status: pending
  - id: task5-ac-rv-pc
    content: Task5 对 AC/RV/PC 对称跑 offline+重点层 counterfactual
    status: pending
  - id: task6-pc-selectors
    content: Task6 对 RV/AC/PF/PC 四原型对称跑 row/greedy；offline dump ids/alpha/logits；记录 cond(G_SS)
    status: pending
  - id: task6b-recon-vs-router
    content: analyze_task6_recon_vs_router.py：set overlap、α↔logit、top1 三方一致率；说明 ridge 适定性
    status: pending
  - id: rerun-v2lite
    content: V2-Lite：补 PC geom + Task5/6 多 prototype + Task6b
    status: pending
  - id: rerun-16b
    content: MoE-16B + Moonlight：四定义 geom/Exp1/Task5 offline，填 cross_model 表
    status: pending
  - id: docs-summary
    content: 更新 experiments_summary_zh.md 与 INDEX，写入主结论检验点
    status: pending
isProject: false
---

# MoE 子空间实验梳理与补齐

## 研究问题（收敛表述）

1. **对齐 ≠ 擅长**：global alignment / missing energy 高是否只是 difficulty marker，而非可修复的路由缺陷？
2. **选哪个子空间做分工**：RV / AC / PF / **PC** 之间几何关系如何，哪一个更适合选专家？
3. **重建 vs 路由**：least-squares / OMP 选出的专家集合与 router / alignment top-k 的 overlap、系数–logit 一致性、top-1 重合率如何，并与 token loss 相关？

## 现状缺口（对照你的 todo）

| Todo | 现状 | 缺口 |
|---|---|---|
| AC 结果 | `exp_geom_ac` 仅有 Task1 CSV；Task5/6 AC 未完整 | 补 AC 全链路 + 写入总表 |
| PF vs 专家主成分 | PF=`normalize(mean_act@W_gate)`，无 PCA | **新增 PC**，并量化 PF↔PC |
| 三子空间 overlap | 无 Grassmann/角度分析 | 新增 RV×AC×PF×PC 子空间重叠 |
| 多 MoE 共性表 | V2-Lite 全；Moonlight Task1–4；MoE-16B 仅 Exp1+sweep | 统一跑并汇总相关系数表 |
| 干预仅 PF | Task5 默认 PF；Sweep 有 RV/AC 但散乱 | Task5/6 对 AC/RV/**PC** 对称跑 |
| 重建 vs 路由深度对比 | Task6 有 set-overlap / recon_score，缺 α↔logit、top1 一致率 | **Task6b 分析扩展** |
| 字典学习 | — | **不做** |

## 架构整理（先清再跑）

```text
Investigation/
  subspace.py              # + PC
  calibration.py           # PC 不依赖 calib；PF/AC 不变
  analyze_subspace_overlap.py   # NEW: 四定义两两 overlap
  analyze_cross_model.py        # NEW: 跨模型相关表
  run_task6_reconstruction_router.py  # + PC selectors + 细粒度 dump
  analyze_task6_recon_vs_router.py    # NEW: α/logit/top1 分析
  scripts/run_full_pipeline.sh        # NEW: 统一入口
  results/
    INDEX.md                          # NEW: 实验索引
    cross_model/                      # NEW: 共性表
    <CanonicalModel>/exp_geom/        # 统一目录（消掉 v2 vs V2 双轨）
```

**约定**：
- 模型目录名统一为 checkpoint basename：`DeepSeek-V2-Lite` / `DeepSeek-MoE-16B` / `Moonlight-16B-A3B`（修 [`model_presets.sh`](AFBM/Investigation/model_presets.sh) 里 `all3` 的 `DeepSeek-v2-Lite` 大小写）。
- 几何主目录统一 `exp_geom`（含 RV+AC+PF+PC）；废弃 `exp_geom_ac` 双轨，旧结果只读迁移/软链。
- 入口：一个 `scripts/run_full_pipeline.sh`（calib → capture → analyze Task1–4 → subspace_overlap → Task5 → Task6 → cross_model table）。旧 `run_all.sh` / `run_experiment.sh` / `run_geom_ac_all.sh` 改为薄包装或标注 deprecated。

---

## 1. 新增 PC 子空间

**定义**（与 RV/AC/PF 同形：每专家一行 `A[e] ∈ R^D`）：

对每个专家 `e`，取 `W_gate_e ∈ R^{I×D}` 的 **第一右奇异向量**（输入空间最大主成分）：

```text
W_gate_e = U Σ V^T
PC_e = V[:, 0]   # 或 Vh[0]，L2-normalize
```

- 不依赖校准语料（与 RV 一样纯参数）。
- 与 PF 对照见下节：PF **不是**线性 pullback；PC 是 `W_gate` 无监督第一主成分。

**改动点**：
- [`subspace.py`](AFBM/Investigation/subspace.py)：`SUBSPACE_DEFS` 增加 `expert_pca`；tag `pc`。
- [`SubspaceCache.build_from_model`](AFBM/Investigation/subspace.py)：从 `moe.experts[e].gate_proj.weight` 算 PC（可缓存进 calib `.pt` 的 `expert_pca` 键，避免重复 SVD）。
- [`run_geometry_capture.py`](AFBM/Investigation/run_geometry_capture.py)、[`run_correlation.py`](AFBM/Investigation/run_correlation.py)、Task5/6、`signals/subspace_signal.py`：defs 列表纳入 `expert_pca`。
- 文档：[`results/experiments_summary_zh.md`](AFBM/Investigation/results/experiments_summary_zh.md) 更新四定义表。

---

## 1b. PF 定义中的非线性（必须写清）

当前实现（[`calibration.py`](AFBM/Investigation/calibration.py)）：

```text
a_t = silu(W_gate @ h_t)          # 中间激活，含 SiLU 非线性
mean_act_e = mean_{t routed to e} a_t     # [I]
PF_e = normalize(mean_act_e @ W_gate)     # [D]
```

**不是** `mean(h) @ W` 或 `W^T mean(h)` 这类线性映射。

### 为何还能写回输入空间？

线性情形下，若 `a = W h`，则 `a^T W = h^T (W^T W)`，是把中间向量经 `W^T` 拉回输入侧的二次型方向。  
有 **SiLU** 后：

```text
mean_act @ W_gate = E[silu(W h)]^T W
```

这 **不是** 某个真实输入向量的线性恢复，而是启发式：把「典型中间激活模式」当作通道权重，对 `W_gate` 的各输入行做加权平均，得到一个 **输入空间中的合成方向**——语义是「哪些输入方向会驱动该专家典型 gate 通道模式」，而非「从激活精确反解 h」。

因此：
- PF 与 PC（`W` 的右奇异向量）**不必接近**；若 SiLU 工作在近似线性区且激活集中在主奇异方向，二者可能相关——这正是 PF↔PC cos 要检验的。
- 报告/代码注释禁止再写「线性 pullback / 无非线性」；统一表述为 **nonlinear activation-weighted input direction**。
- 可选对照（低优先级，不进主表）：`PF_linear_e = normalize(mean(W_gate h) @ W_gate)` 或 `normalize(W_gate.T @ mean_act)` 与现行 PF 的 cos，用于量化非线性贡献。主实验仍用现行 PF。

**PF↔PC 专项**（挂在 overlap 脚本）：
- 逐专家 `cos(PF_e, PC_e)` 的层均值/分位数；
- 同 id 行空间 Grassmann（见下）；
- 不把「PF≈PC」当作先验。

---

## 2. 四子空间 overlap：度量细化（不用 CKA 做主指标）

**决策：主度量 = Grassmann / 投影能量重叠；CKA 仅作附录辅指标。**

理由：RV/AC/PF/PC 都已整理成同维行矩阵 `A∈R^{E×D}` 与正交基 `Q∈R^{D×r}`，直接比 **子空间几何** 比 CKA（样本核对齐）更贴「专家分工落在哪个子空间」；CKA 需要选表征（行作样本 vs 列作样本）且对尺度/中心化敏感，解释成本高。

新脚本 `analyze_subspace_overlap.py`（读缓存 `A`/`Q`，无需 forward）。

### 2.1 子空间级（主）

对定义 `d1,d2`，取 `Q1∈R^{D×r1}`、`Q2∈R^{D×r2}`（`orthonormal_basis` 已得）：

1. **Principal angles**  
   `M = Q1^T Q2`（`r1×r2`），对 `M` 做 SVD：`M = U diag(σ) V^T`，  
   `σ_i = cos θ_i ∈ [0,1]`，`θ_i = arccos(clip(σ_i))` 为第 i 个主角度。

2. **Projection energy overlap（主标量，写入总表）**  
   ```text
   overlap_proj = ||Q1^T Q2||_F^2 / min(r1, r2)
                = (Σ_i σ_i²) / min(r1, r2) ∈ [0, 1]
   ```  
   含义：较小子空间中有多大比例能量落在较大子空间的投影里。秩不同时用 `min(r1,r2)` 归一。

3. **Grassmann 距离（辅）**  
   ```text
   d_Grassmann² = Σ_i θ_i²
   ```  
   或 chordal：`d_chordal² = Σ_i sin²θ_i = min(r1,r2) - ||Q1^T Q2||_F^2`（与 overlap_proj 一一对应）。

实现：`torch.linalg.svdvals(Q1.T @ Q2)` → σ；不必显式角度也可先报 `mean(σ²)` / `overlap_proj`。

### 2.2 行级（专家原型对齐，辅）

同层、同专家 id（行已按 expert index 对齐）：
- `mean_e |cos(A1[e], A2[e])|`、分位数；
- PF↔PC 重点报这个。

Hungarian 匹配（允许「定义重排专家」）：代价 `|cos|`，报匹配后 mean cos——仅附录，主结论用同 id。

### 2.3 CKA（附录，可选）

对每层把 `A`（E×D，行=专家）中心化后算 linear CKA：
```text
CKA(X,Y) = ||Y^T X||_F² / (||X^T X||_F · ||Y^T Y||_F)
```
（X,Y 为中心化后的 A）。**不替代** Grassmann；若与 `overlap_proj` 同序则一句带过。

### 2.4 输出

- `results/<model>/exp_geom/plots/subspace_overlap/pairwise_by_layer.csv`  
  列：`layer, def_a, def_b, overlap_proj, mean_cos2_sigma, d_chordal, mean_abs_cos_row, cka_linear(optional)`
- `results/cross_model/subspace_overlap_summary.csv`（深层均值）

---

## 3. 对齐 vs token loss（含 AC、PC）+ 跨模型表

**重跑 / 补跑**（三模型同一协议：WikiText-2，`max_samples=500`）：

1. **Exp1**：RV/AC/PF/PC × raw/subspace vs NLL  
2. **exp_geom Task1–4**：四定义的 global/selected/coverage/**missing_energy** vs loss  
3. 聚合脚本 `analyze_cross_model.py` 产出主表：

`results/cross_model/alignment_loss_correlation_table.csv`（及 markdown）：

| model | layer_band | def | metric | spearman_loss | ... |

重点行：各模型深层 `missing_energy`（PF/AC/PC/RV）是否一致为正、量级是否可比。

**AC 状态处理**：V2-Lite 的 `exp_geom_ac` Task1 已有 → 迁入统一 `exp_geom` 后补 Task2–4 + PC；16B 两模型从 calib 起完整跑。

---

## 4. 路由干预：AC / RV / PC（对称于现有 PF）

复用现有代码，改默认与批跑配置即可：

- **Task5**（[`run_task5_alignment_overlap.py`](AFBM/Investigation/run_task5_alignment_overlap.py)）：对 `prototype ∈ {parameter_flow, activation_centroid, router_visible, expert_pca}` 各跑 offline + 重点层 counterfactual（L19/L23 或各模型深层等价层）。
- **Task6**：四原型对称 selectors  
  `{pf,rv,ac,pc}_{row_alignment,greedy_all64,greedy_router16}`  
  （exact 默认关；数学与 Task6b 见 §5）。
- **Exp2 Sweep**：保持现有 `subspace_align`×defs；补跑时纳入 `expert_pca`；结果写入各模型 `sweep/`，不作为主结论（已有“难转成下游精度”先验）。

干预触发仍可用 missing energy；分析时与重建选中集合做对照（见下节）。

---

## 5. Token 最小二乘 / OMP 重建：原型、适定性、与路由对比

### 5.1 当前用的专家原型是什么？

Task6（[`task6_reconstruction.py`](AFBM/Investigation/task6_reconstruction.py)）对选定 prototype 矩阵 `P∈R^{E×D}`（行=专家）：

```text
P ← L2-normalize rows(A_def)     # A_def 来自 SubspaceCache
c = x P^T                         # 相关 / 未中心化投影系数
G = P P^T                         # Gram
```

- **row alignment top-k**：`argmax` 最大的 k 个 `c_e²`（忽略冗余）。
- **greedy / OMP**：在候选集上逐步最大化对 `x` 的 **span 投影能量** `c_S^T G_SS^{-1} c_S`（实现里对 residual 做增量；最终 α 用 ridge 解）。
- 重建目标是 router 输入 **`x = h`**（hidden），不是中间激活；字典原子是 **原型行**，不是完整 expert MLP。

**现状**：V2-Lite 结果里主要是 **PF / RV**；AC 在 selector 列表里但未完整进主报告；**PC 尚未接入**。

**本方案**：对 **RV / AC / PF / PC** 四套原型对称跑同一套 selector：
`{def}_{row_alignment, greedy_all64, greedy_router16}`。  
「原始路由」不作为重建字典，而是 **对照集合** `RouterTopK`（及 router logits）。

### 5.2 Ridge α 与正交性 / 是否无穷多解

固定已选集合 `S`（|S|=k），原型列（转置后）为 `P_S^T∈R^{D×k}`，最小二乘

```text
min_α || x - P_S^T α ||²
⇔  (P_S P_S^T) α = P_S x
⇔  G_SS α = c_S
```

| 情况 | 结论 |
|---|---|
| 行原型 **线性无关**（`G_SS` 满秩） | 解 **唯一**，即使彼此不正交。正交只让 `G_SS=I`、`α=c_S`，不是唯一性条件。 |
| 行原型 **近似共线**（`G_SS` 病态） | 普通 LS 数值不稳或名义上「多解」（零空间）；**ridge** `α=(G_SS+λI)^{-1}c_S`（代码 `λ=1e-4`）给出唯一的最小范数型解。 |
| 投影能量 | `x` 在 `span{p_e:e∈S}` 上的能量 = `c_S^T α`（ridge 下为偏置估计，λ 小时接近真投影）。 |

因此：**不正交 ≠ 无穷解**；**线性相关 / 病态** 才需要 ridge。OMP 选点过程用 QR/残差正交化保证逐步增广时几何稳定；最终报的 `alpha_ridge` 仍在原始（可能相关的）原型上求解。

Task6b 额外记录：
- `cond(G_SS)` 或 `min eig(G_SS)`，按层/定义汇总——若 PF 条件数系统性差于 PC/RV，解释 α–logit 不可比时的数值原因；
- 主相关用 `spearman(|α|, logit)` 与 `spearman(α, logit)` 并列（α 可负；路由权重非负）。

### 5.3 Task6b：重建集合 vs 路由 / alignment

Offline dump（不必重跑全部 counterfactual）后由 `analyze_task6_recon_vs_router.py` 聚合。

对每个 token、层、**prototype def**、selector：

| 量 | 定义 |
|---|---|
| `overlap_router` / `jaccard_router` | recon top-k ∩ router top-k |
| `overlap_align` / `jaccard_align` | recon top-k ∩ **同 def** alignment top-k |
| `alpha` | `ridge_alpha_for_idx` |
| `router_logit` / `router_rank` | 选中专家上的 gate logit / 全局秩 |
| `align_score` / `align_rank` | 同 def 行 alignment |
| `spearman(α, logit)` / `spearman(\|α\|, logit)` | **集合内** 系数 vs logit |
| `top1_align_vs_recon` | alignment top-1 vs recon 第一步/能量最大专家 |
| `top1_router_vs_recon` | router top-1 vs recon top-1 |
| `top1_align_vs_router` | alignment top-1 vs router top-1 |
| `cond_G` | `cond(G_SS+λI)` |

**top-1 约定**：recon top-1 = greedy 第一步选中的专家（与 `|c_e|` 最大在 step0 等价）；alignment top-1 = `argmax c_e²`；router top-1 = logit argmax。主表报 **重合比例**（按层×def×selector）。

聚合输出：
- `task6b_set_overlap_summary.csv`
- `task6b_alpha_logit_rankcorr.csv`
- `task6b_top1_agreement.csv`
- `task6b_gram_conditioning.csv`
- `task6b_analysis_report_zh.md`

```mermaid
flowchart LR
  h[token_h] --> router[RouterTopK]
  h --> align[AlignTopK_per_def]
  h --> recon[ReconOMP_per_def]
  subgraph defs [PrototypeDict]
    RV
    AC
    PF
    PC
  end
  defs --> align
  defs --> recon
  router --> cmp[Overlap_AlphaLogit_Top1]
  align --> cmp
  recon --> cmp
  cmp --> lossCorr[Corr_with_token_loss]
```

---

## 6. 推荐跑数优先级

1. **代码**：PC 定义 + overlap 脚本 + Task6b 分析 + 目录/入口统一 + cross_model 表  
2. **V2-Lite**：用现有 calib/shards 补 PC capture + Task5/6（ac/rv/pc）+ Task6b（最快出主结论）  
3. **Moonlight / MoE-16B**：calib → geom(四定义) → Exp1 表 → Task5 offline（counterfactual 可只跑深层）→ 填 cross_model 表  
4. Sweep 含 PC：低优先级

---

## 7. 交付物（清晰结果面）

- `results/INDEX.md`：实验 → 脚本 → 主 CSV 一页索引  
- `results/cross_model/alignment_loss_correlation_table.md`：**多 MoE 相关系数总表**  
- `results/cross_model/subspace_overlap_summary.csv`：RV/AC/PF/PC 重叠  
- `results/<model>/exp_geom/plots/task6b/*`：重建 vs 路由/alignment  
- 更新 `experiments_summary_zh.md`：四定义 + 主结论条目

**主结论预期检验点**（跑完后写进 summary）：
- missing_energy 是否跨模型一致重要（尤其 PF/PC）  
- PF 与 PC 是否近似（决定“参数主成分”叙事是否成立）  
- alignment top-k / recon top-k / router top-k 三集合关系；top-1 一致率  
- α 与 router logit 秩相关是否低 → 支撑 “router–专家参数 gap”  
- 干预是否仍不降 loss → 强化 “对齐/缺能是 marker 而非可替换路由目标”
