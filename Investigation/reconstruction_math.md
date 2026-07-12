# Token 专家原型 Span 重建：思想、数学与实现

对应代码：`task6_reconstruction.py`、`run_task6_reconstruction_router.py`。  
目标：用专家原型字典对 token hidden `x` 做稀疏 span 重建，选出 top-k 专家集合，并与 router / row-alignment 对照。

---

## 1. 核心思想

- **Row alignment（Task5）**：按单个专家与 `x` 的平方相关 `c_e²` 取 top-k，**忽略专家之间冗余**。
- **Span reconstruction（Task6）**：选集合 `S`，使原型张成的子空间对 `x` 的**投影能量**最大，显式去冗余。
- 重建对象是 router 输入 **`x = h ∈ R^D`**；字典原子是各定义下的专家原型行，**不是**完整 expert MLP 输出。
- 原型定义可换：`RV / AC / PF / PC`；router top-k 只作对照集合，不作重建字典。

---

## 2. 线性无关 vs 正交

设已选原型行组成 `P_S ∈ R^{k×D}`（实现里行已 L2 归一化）。

| 概念 | 含义 | 对最小二乘的影响 |
|---|---|---|
| **线性无关** | 不存在非零 `α` 使 `P_S^T α = 0`，即 `rank(P_S)=k`，Gram `G_SS = P_S P_S^T` **满秩可逆** | 普通 LS **解唯一** |
| **正交** | `⟨p_i, p_j⟩=0`（`i≠j`），即 `G_SS = I`（行已单位化时） | 解简化为 `α = c_S`；是无关的**充分不必要**条件 |

要点：

- **正交 ⇒ 线性无关**；反之不然（例如夹角 30° 的两个单位向量仍无关）。
- **不正交 ≠ 无穷多解**。只要线性无关，`G_SS α = c_S` 仍有唯一解，只是要求解线性系统，不能直接取相关分数。
- **无穷多解 / 数值不稳** 来自 **线性相关或近似共线**（`G_SS` 奇异或病态），不是「不正交」本身。

二维示意：`p1=(1,0)`，`p2=(1/√2, 1/√2)` —— 不正交但无关，投影系数唯一；若 `p2≈p1`，则 `G_SS` 接近奇异，普通 LS 不稳定。

---

## 3. 最小二乘与 Ridge

固定集合 `S`，目标：

```text
min_α  || x - P_S^T α ||²
```

正规方程：

```text
(P_S P_S^T) α = P_S x
G_SS α = c_S ,   c = x P^T ,  c_S = c|_S
```

无 ridge 时投影能量（Parseval）：

```text
|| Π_{span(S)} x ||² = c_S^T G_SS^{-1} c_S = c_S^T α
```

### 3.1 Ridge 在做什么？

实现（`ridge_alpha_for_idx`，默认 `λ=1e-4`）：

```text
α = (G_SS + λ I)^{-1} c_S
```

等价于带 **ℓ2 范数正则** 的目标：

```text
min_α  || x - P_S^T α ||²  +  λ ||α||²
```

因此：

1. `G_SS + λI` **恒正定** → 解**总是唯一**（即使原型共线）。
2. 在 `G_SS` 奇异时，普通 LS 的解集是仿射空间；ridge 在其中（及附近）选出 **偏向小范数** 的解——正是 Tikhonov / ridge 的标准作用。
3. `λ→0` 且 `G_SS` 满秩时，ridge 解 → 普通 LS；`λ` 过大会收缩系数、低估投影能量。

**不是**「因为加了范数所以随便有个解」，而是：正则项把病态/欠定问题改成严格凸问题，从而有唯一极小点，且该极小点在无正则多解时偏向最小 `||α||`。

### 3.2 与正交的关系（再强调）

- 正交：`α_e = c_e`，无需求逆。
- 无关非正交：求 `G_SS^{-1} c_S` 即可，**不必** ridge；ridge 只是数值稳定与统一实现。
- 相关/病态：必须 ridge（或截断 SVD / 换正交基）才能稳定报系数。

---

## 4. 选择集合的目标

理想组合优化：

```text
S* = argmax_{|S|=k}  c_S^T (G_SS + λ I)^{-1} c_S
```

- **Row alignment**：用 `Σ_{e∈S} c_e²` 近似（等价于假装 `G_SS=I`），贪心即对 `c_e²` 取 top-k。
- **Greedy / OMP**（`greedy_recon_topk`）：每步选对**当前残差**增益最大的专家；实现上对已选 span 做 Gram–Schmidt，用残差相关算边际投影能量，等价于贪心最大化上述重建分数。
- **Exact**：在 router top-m 内枚举 `C(m,k)`（成本高，默认关）。

第一步 greedy 选出的专家 = `argmax c_e²`（在全候选或 mask 内），故 **recon top-1 与 alignment top-1 在同字典、同候选下必然一致**；分歧从第 2 个专家开始（去冗余）。

---

## 5. 实现要点（与代码对齐）

| 步骤 | 代码 | 说明 |
|---|---|---|
| 行归一化 | `normalize_rows(P)` | 每专家原型单位长度 |
| 相关 / Gram | `correlations`, `gram_matrix` | `c=xP^T`, `G=PP^T` |
| Alignment | `row_alignment_topk` | top-k on `c²` |
| Greedy | `greedy_recon_topk` | OMP 式残差增益；返回 `selected_ids`, `marginal_gains`, `alpha_ridge`, `coverage_score` |
| Ridge 系数 | `ridge_alpha_for_idx` | 在**原始（可能相关）原型**上解 α，不是在 QR 基上 |
| 门控权重 | `compute_gate_weights_for_selected` | α 可负 → `ridge_alpha_pos_norm` 用 ReLU 再归一；或改用 router logits softmax |

反事实前向时：用选出的 expert id 替换/拼接 router top-k，再按 weight policy 赋门控质量。几何 coverage 升不代表 NLL 降——这是实验要区分的「诊断 vs 可修复路由」。

---

## 6. 与 router / alignment 的对照（Task6b）

对同一 token、同一原型定义：

1. **集合 overlap / Jaccard**：recon top-k ∩ router top-k；∩ alignment top-k。
2. **系数 vs logit**：集合内 `spearman(α, logit)` 与 `spearman(|α|, logit)`（α 可负，路由质量非负）。
3. **Top-1 一致率**：router top-1 / alignment top-1 / recon top-1（greedy 第一步）。
4. **条件数**：`cond(G_SS+λI)`，解释 α 不稳定或与 logit 不可比时的数值原因。

若 overlap 低且 α–logit 秩相关低 → 支持「router 可见几何」与「专家原型字典」之间存在 gap；若 coverage 升而 ΔNLL≥0 → missing energy 更像 difficulty marker。

---

## 7. 原型定义（字典从哪来）

| Tag | 定义 | 是否依赖 calib |
|---|---|---|
| RV | `gate.weight` 行 | 否 |
| AC | 软路由加权 token centroid | 是 |
| PF | `normalize(mean(silu(W_gate h)) @ W_gate)`（**含 SiLU**，非线性加权输入方向） | 是 |
| PC | `W_gate` 第一右奇异向量（每专家一个） | 否 |

PF 不是线性 `W^T a` 反解；见实验 plan §1b。四套字典应对称跑同一套 selector，再比与 router 的关系。

---

## 8. 公式速查

```text
P ∈ R^{E×D}          # 行归一化原型
c = P x               # 实现: x @ P.T → [E] 或 [T,E]
G = P P^T

alignment:   S_align = topk_e (c_e²)
recon score: R(S) = c_S^T (G_SS + λI)^{-1} c_S
ridge LS:    α = (G_SS + λI)^{-1} c_S
             ⇔ argmin ||x - P_S^T α||² + λ||α||²

无关 ⇒ G_SS 可逆 ⇒ λ=0 时 α 唯一
正交 ⇒ G_SS=I ⇒ α=c_S
病态/相关 ⇒ 用 λ>0 保证唯一且小范数偏向
```
