# MoE PF/RV Reconstruction Router：数学原理、与 PF Alignment Top-k 的差异、实验设计与实现说明

## 0. 一句话结论

报告里的 `greedy` 基本就是你说的“寻找 selected span 最大、coverage 最大的 top-k 专家集合”的贪心近似版本。它和简单 `PF alignment top-k` 的根本区别是：

- `PF alignment top-k` 是逐专家独立打分：选每个专家与 token 最相似的 top-k。
- `PF/RV reconstruction top-k` 是集合优化：选一组专家，使它们的 prototype span 对 token hidden state 或 token PF component 的重建/投影能量最大。

因此，`greedy reconstruction` 比 `top-k alignment` 更符合“找 coverage 尽可能大的专家集合”的目标，因为它会显式惩罚专家之间的冗余，优先选择对当前 residual 有新增解释量的专家。

但需要非常谨慎：这个目标仍然是几何 coverage oracle，不等价于最终 loss utility oracle。报告中已有结果显示，PF alignment top-k 是强错配诊断信号，但直接用 PF alignment 替换 router top-k 会升高 loss。因此新实验的关键价值是：验证“span-level reconstruction selector 是否比 row-alignment selector 更接近可执行路由”，而不是默认它一定能提升模型效果。

---

## 1. 研究问题与当前缺口

当前报告 Task 5 已经比较了实际 router top-k 与 PF alignment top-k，并发现：

1. 深层实际 router top-6 与 PF alignment top-6 overlap 很低。
2. PF alignment oracle 可以显著提高离线 PF coverage / missing reduction。
3. 但直接用 PF row-alignment top-k 替换 router top-k，模型 loss 反而升高。

这说明：简单 PF row alignment 是有效的 mismatch diagnostic，但不是可直接替代 router 的 routing policy。

现在要补的关键实验是：

> 不再按单个专家的 PF alignment 排序，而是用 reconstruction / span coverage 目标寻找 top-k 专家集合，再把 router 替换成这个 reconstruction selector，观察模型前向效果。

也就是比较下面几类 routing selector：

1. 原始 router top-k。
2. 简单 PF row alignment top-k。
3. PF reconstruction / greedy coverage top-k。
4. RV reconstruction / greedy coverage top-k。
5. router top-m constrained PF/RV reconstruction top-k。
6. hybrid router-logit + reconstruction score。

核心问题是：

- 如果 reconstruction selector 比 row alignment selector 更好，说明 Task 5 的失败可能来自“row alignment 不是正确的 coverage objective”。
- 如果 reconstruction selector 仍然不能改善 loss，说明 PF missing / coverage 更可能是 difficulty/mismatch marker，而不是当前模型中可通过专家 id 替换直接修复的 causal bottleneck。

---

## 2. 报告里的 `greedy` 是否就是“最大 span 的 top-k 专家集合”？

是，但要精确表述。

报告里的 `greedy` 指：

> 贪心选择能最大增加 PF selected-span coverage 的专家集合。

这等价于对如下目标做 greedy approximation：

$$
S^\star = \arg\max_{|S|=k} \|\Pi_{\operatorname{span}(P_S)}x\|_2^2.
$$

其中：

- $P=[p_1,\dots,p_E]\in\mathbb{R}^{d\times E}$ 是专家 prototype 矩阵。
- $P_S$ 是 selected experts 的 prototype 子矩阵。
- $\Pi_{\operatorname{span}(P_S)}$ 是投影到 selected expert span 的正交投影。

因此，报告里的 `greedy` 不是简单 `top-k alignment`。它更接近 Orthogonal Matching Pursuit，即每一步选一个对当前 residual / selected span 增益最大的专家。

但要注意两点：

1. 报告中的 `greedy` 是贪心近似，不是枚举所有 $\binom{E}{k}$ 个集合的全局最优。
2. 报告 Task 5 的整层反事实主要做的是 `replace_row_topk` 和 `add_row_top3`，也就是基于 row-alignment 的替换/添加；它没有充分测试“用 greedy reconstruction top-k 替换 router top-k”的前向效果。

所以你现在想做的新实验不是重复 Task 5，而是补上最关键的一步：

> 用真正的 span-level reconstruction selector 替代 row-alignment selector，重新做 router replacement / constrained intervention。

---

## 3. 记号定义

设某个 MoE layer 有 $E$ 个 routed experts，hidden dim 为 $d$，每个专家有一个 prototype：

$$
p_i\in\mathbb{R}^d,\quad i=1,\dots,E.
$$

将所有专家 prototype 按列拼成：

$$
P=[p_1,p_2,\dots,p_E]\in\mathbb{R}^{d\times E}.
$$

对某个 token hidden state：

$$
x\in\mathbb{R}^d.
$$

通常先 normalize prototypes：

$$
\|p_i\|_2=1.
$$

定义：

$$
c=P^\top x\in\mathbb{R}^E,
$$

$$
G=P^\top P\in\mathbb{R}^{E\times E}.
$$

其中：

- $c_i=p_i^\top x$ 是 token 与专家 prototype 的相关性。
- $G_{ij}=p_i^\top p_j$ 是专家 prototype 之间的相似度。
- $G$ 的 off-diagonal 越大，说明专家之间越冗余。

本实验应分别构造两类 $P$：

1. `P_rv`：router-visible prototypes，即 router gate weight rows。
2. `P_pf`：parameter-flow prototypes，即用 calibration 激活和 expert gate projection 构造出的专家参数流原型。

---

## 4. 简单 PF/RV alignment top-k：逐专家独立排序

### 4.1 数学定义

简单 alignment top-k 计算：

$$
a_i = \frac{(p_i^\top x)^2}{\|p_i\|_2^2\|x\|_2^2}.
$$

若 $p_i$ 已归一化，对同一个 token，$\|x\|_2^2$ 是常数，因此等价于：

$$
a_i\propto c_i^2.
$$

于是：

$$
S_{align}=\operatorname{TopK}_i\ c_i^2.
$$

### 4.2 隐含目标

简单 alignment top-k 等价于：

$$
S_{align}=\arg\max_{|S|=k}\sum_{i\in S}(p_i^\top x)^2.
$$

这个目标没有考虑专家之间是否相似。它只问：每个专家自己和 token 像不像。

### 4.3 数学缺陷

如果两个专家方向高度相似：

$$
p_1\approx p_2,
$$

并且二者都与 $x$ 高度对齐，那么 alignment top-k 很可能同时选择 $p_1,p_2$。但从 selected span 角度，$p_2$ 对 $p_1$ 已经解释过的方向没有太多新增 coverage。

因此，简单 alignment top-k 可能最大化了单点 affinity，却没有最大化专家集合的 coverage。

---

## 5. Reconstruction / coverage top-k：集合 span 投影最大化

### 5.1 无 top-k 约束时的最小二乘闭式解

如果不限制专家数，目标为：

$$
\min_{\alpha\in\mathbb{R}^E}\|P\alpha-x\|_2^2.
$$

闭式解是：

$$
\alpha^\star=(P^\top P)^{-1}P^\top x.
$$

如果 $P^\top P$ 不可逆，用 Moore-Penrose 伪逆：

$$
\alpha^\star=P^+x.
$$

更稳定的是 ridge 版本：

$$
\alpha_\lambda^\star=(P^\top P+\lambda I)^{-1}P^\top x.
$$

这个 dense 解可用于分析全专家 global PF/RV span 对 $x$ 的解释能力，但它不是 MoE routing，因为它通常会激活所有专家。

### 5.2 固定专家集合 $S$ 时的闭式解

给定一个专家集合 $S$，$|S|=k$，定义：

$$
P_S=[p_i]_{i\in S}.
$$

固定 $S$ 后，最优组合系数为：

$$
\alpha_S^\star=(P_S^\top P_S)^{-1}P_S^\top x.
$$

ridge 版本：

$$
\alpha_{S,\lambda}^\star=(P_S^\top P_S+\lambda I)^{-1}P_S^\top x.
$$

对应的投影能量为：

$$
\|\Pi_S x\|_2^2
=x^\top P_S(P_S^\top P_S)^{-1}P_S^\top x.
$$

令：

$$
c_S=P_S^\top x,
$$

$$
G_{SS}=P_S^\top P_S.
$$

则：

$$
\|\Pi_S x\|_2^2=c_S^\top G_{SS}^{-1}c_S.
$$

ridge 版本为：

$$
\operatorname{score}_\lambda(S)=c_S^\top(G_{SS}+\lambda I)^{-1}c_S.
$$

### 5.3 top-k 集合选择问题

真正的 reconstruction routing 目标是：

$$
S^\star=\arg\max_{|S|=k}c_S^\top G_{SS}^{-1}c_S.
$$

等价地：

$$
S^\star=\arg\min_{|S|=k}\min_{\alpha_S}\|P_S\alpha_S-x\|_2^2.
$$

这是 sparse least squares / subset selection，一般没有简单闭式解。因为除了求 $\alpha$，还要从 $E$ 个专家中选 $k$ 个专家，组合数为：

$$
\binom{E}{k}.
$$

例如 $E=64,k=6$ 时，暴力枚举约有 $7.5\times 10^7$ 个集合，不适合逐 token 训练或推理。

---

## 6. Reconstruction 与 top-k alignment 的数学差异

### 6.1 最关键的差异：是否使用 $G_{SS}^{-1}$

alignment top-k 最大化：

$$
\sum_{i\in S}c_i^2.
$$

reconstruction top-k 最大化：

$$
c_S^\top G_{SS}^{-1}c_S.
$$

二者只在 $G_{SS}\approx I$ 时接近：

$$
G_{SS}^{-1}\approx I
\Rightarrow
c_S^\top G_{SS}^{-1}c_S\approx\sum_{i\in S}c_i^2.
$$

因此：

- 如果专家 prototypes 近似正交，alignment top-k 和 reconstruction top-k 接近。
- 如果专家 prototypes 高度相关，alignment top-k 会重复计算冗余方向；reconstruction top-k 会通过 $G_{SS}^{-1}$ 去冗余。

### 6.2 二专家例子

设 top-k=2，候选专家为 $p_1,p_2$，均归一化，且：

$$
\rho=p_1^\top p_2.
$$

令：

$$
c_1=p_1^\top x,
\quad
c_2=p_2^\top x.
$$

alignment score 是：

$$
A=c_1^2+c_2^2.
$$

reconstruction score 是：

$$
R=\begin{bmatrix}c_1&c_2\end{bmatrix}
\begin{bmatrix}1&\rho\\ \rho&1\end{bmatrix}^{-1}
\begin{bmatrix}c_1\\c_2\end{bmatrix}
=
\frac{c_1^2-2\rho c_1c_2+c_2^2}{1-\rho^2}.
$$

如果 $p_1,p_2$ 高度相似，即 $\rho\to 1$，那么二者提供的新增 span 很小。alignment 会把 $c_1^2+c_2^2$ 都算进去；reconstruction 会通过 Gram inverse 校正这种重复解释。

### 6.3 residual 视角

reconstruction greedy 每一步不是选与原始 $x$ 最像的专家，而是选最能解释当前 residual 的专家。

初始化：

$$
r_0=x,
\quad S_0=\varnothing.
$$

第 $t$ 步：

$$
e_t=\arg\max_{e\notin S_{t-1}}\Delta(e\mid S_{t-1}).
$$

选中后重新拟合：

$$
\alpha_{S_t}^\star=(P_{S_t}^\top P_{S_t})^{-1}P_{S_t}^\top x,
$$

$$
r_t=x-P_{S_t}\alpha_{S_t}^\star.
$$

这会自动避免选择对 residual 没有新增解释力的冗余专家。

---

## 7. 快速求解方案

## 7.1 方案 A：row alignment top-k

用于 baseline。

计算：

$$
c=P^\top x.
$$

选择：

$$
S=\operatorname{TopK}(c_i^2).
$$

复杂度：

$$
O(dE)+O(E\log k).
$$

优点：极快。

缺点：不考虑专家之间的冗余，不是真正的 span coverage 最大化。

## 7.2 方案 B：Greedy reconstruction / OMP

目标：近似求解：

$$
\arg\max_{|S|=k}c_S^\top G_{SS}^{-1}c_S.
$$

每一步用边际增益：

$$
\Delta(e\mid S)=
\frac{
(c_e-G_{eS}G_{SS}^{-1}c_S)^2
}{
G_{ee}-G_{eS}G_{SS}^{-1}G_{Se}
}.
$$

选择：

$$
e^\star=\arg\max_{e\notin S}\Delta(e\mid S).
$$

该式的直观含义是：先把候选专家 $p_e$ 中已经被当前 selected span 解释掉的部分去掉，再看它对当前 residual 的新增解释力。

实现建议：

1. 每层预计算 $P$ 和 $G=P^\top P$。
2. 对每个 batch token 计算 $c=XP$。
3. 每个 token 贪心选 $k$ 次。
4. 用小矩阵 Cholesky 或直接 solve 计算 $G_{SS}^{-1}c_S$。

因为 $E=64,k=6$，即使逐 token 做 greedy 也可行。真正主要开销是 $c=XP$ 这一矩阵乘。

## 7.3 方案 C：router top-m constrained greedy reconstruction

先由原始 router 给出候选集：

$$
C=\operatorname{TopM}(s^{router}),\quad M\in\{12,16,24\}.
$$

然后只在 $C$ 内做 greedy reconstruction：

$$
S=\operatorname{GreedyRecon}(x,P,C,k).
$$

优点：保留原 router 认为可执行的专家候选，减少从全 64 experts 中选出训练分布外专家组合的风险。

这是最推荐的第一优先级实验，因为报告中全局 PF alignment replacement 已经失败，说明完全丢弃 router 可能过于激进。

## 7.4 方案 D：exact exhaustive search，仅作小规模 sanity check

当 $E$ 很小或只在小子集上测试时，可以枚举所有 $\binom{E}{k}$ 个集合，计算：

$$
score(S)=c_S^\top(G_{SS}+\lambda I)^{-1}c_S.
$$

在 DeepSeek-V2-Lite 的 $E=64,k=6$ 下，全量枚举不适合大规模 token。但可以在 router top12 候选中枚举：

$$
\binom{12}{6}=924.
$$

这很可行，可用于验证 greedy 与 exact constrained optimum 的差距。

## 7.5 方案 E：LASSO / sparse coding，不建议第一版实现

目标：

$$
\min_\alpha \|P\alpha-x\|_2^2+\lambda\|\alpha\|_1.
$$

然后取 top-k $|\alpha_i|$。

优点：标准 sparse coding。

缺点：逐 token 迭代优化较慢，超参敏感；不如 OMP 清晰可控。

第一版不建议做。

---

## 8. 组合系数 $\alpha$ 与 gate weight 的几种方案

这里要区分两个问题：

1. **选专家集合**：选哪些专家进入 top-k。
2. **分配 gate 权重**：这些专家各自拿多少 mixture weight。

reconstruction objective 可以用于选集合，但不自动给出符合 MoE gate 约束的权重。因为最小二乘解 $\alpha$ 可能为负，也不一定和为 1。

### 8.1 权重方案 1：原始 router logits restricted to new set

选出新的专家集合 $S$ 后，用原始 router logits 在 $S$ 上重新 softmax：

$$
g_i=\frac{\exp(s_i^{router})}{\sum_{j\in S}\exp(s_j^{router})},\quad i\in S.
$$

优点：保留 router 的权重标定信息。

缺点：如果新集合包含原 router logits 很低的专家，它们仍可能拿不到足够权重。

### 8.2 权重方案 2：native rank-mass / matched mass

保留 baseline router top-k 的 gate mass 排序，例如将原 top-k gate weights 按 rank 赋给新 selected experts：

$$
g_{S_t}=g^{base}_{rank=t}.
$$

优点：保持该 token 的 gate mass 分布形状，不引入额外归一化漂移。

缺点：新专家和旧 rank 的对应关系没有严格语义。

### 8.3 权重方案 3：unconstrained LS / ridge $\alpha$

固定 $S$ 后求：

$$
\alpha_{S,\lambda}=(G_{SS}+\lambda I)^{-1}c_S.
$$

然后转成 gate：

- `abs_softmax`：$g=\operatorname{softmax}(\gamma |\alpha|)$。
- `pos_relu_norm`：$g_i=\max(\alpha_i,0)/\sum_j\max(\alpha_j,0)$。
- `signed_not_allowed`：不建议直接使用 signed alpha 作为 MoE gate，因为 gate 通常非负。

优点：权重来自重建贡献。

缺点：无约束 $\alpha$ 不符合 MoE 非负 mixture；负系数处理方式会影响结果。

### 8.4 权重方案 4：NNLS 非负最小二乘

求：

$$
\min_{\alpha_S\ge 0}\|P_S\alpha_S-x\|_2^2.
$$

然后归一化：

$$
g_i=\frac{\alpha_i}{\sum_j\alpha_j+\epsilon}.
$$

优点：非负，较符合 MoE gate。

缺点：需要小规模 QP/NNLS 求解；但 $k=6$ 时完全可行。

### 8.5 权重方案 5：simplex-constrained least squares

直接求：

$$
\min_{\alpha_S}\|P_S\alpha_S-x\|_2^2,
$$

subject to：

$$
\alpha_i\ge 0,\quad \sum_{i\in S}\alpha_i=1.
$$

这最接近 MoE gate 权重。

优点：语义最好。

缺点：需要小 QP。由于 $k=6$，可以用 active set、projected gradient、或者枚举 active set 的简单实现。

### 8.6 权重方案 6：marginal gain softmax

在 greedy selection 中记录每个专家被选中时的边际增益：

$$
\Delta_i.
$$

然后：

$$
g_i=\operatorname{softmax}(\gamma\Delta_i).
$$

优点：直接根据 coverage 增益分配权重。

缺点：$\Delta$ 是几何投影增益，不一定等价于专家输出 utility。

### 8.7 第一版推荐权重优先级

建议第一版按以下顺序实现：

1. `router_logits_restricted_softmax`：最稳，保留原 router 标定。
2. `matched_native_mass`：对齐 Task 5 的 native_mass 思路。
3. `ridge_alpha_pos_norm`：检验 LS 系数是否能提供更好 gate。
4. `marginal_gain_softmax`：检验 coverage gain 是否能直接分配权重。
5. `simplex_ls`：作为更严谨但实现稍复杂的版本。

---

## 9. PF 是否能代表专家原型？

### 9.1 PF 的优点

PF prototype 的优势是它来自专家参数和专家激活统计，更接近专家实际处理 hidden state 的输入侧方向。相比 router gate row，PF 更像 expert-side processing geometry。

报告中也观察到，深层 `parameter_flow` 比 `router_visible` 更稳定地刻画困难 token，尤其 L19-L23 中 PF global/missing 与高 loss 相关更强。

因此，PF 很适合作为：

- expert demand diagnostic；
- coverage oracle；
- router rerank critic；
- prototype router 的候选专家原型。

### 9.2 PF 的局限

PF 不能自动代表专家的完整 utility，因为它主要是输入侧几何，未必包含：

1. expert FFN 的非线性输出效果；
2. down projection 后对 residual stream 的影响；
3. 后续层是否适配该 expert output；
4. 当前 token 的 true-token logit 是否被提升；
5. gate mass 如何标定。

因此：

$$
\text{PF alignment / reconstruction high}
\not\Rightarrow
\text{expert utility high}.
$$

这也是为什么需要把 PF reconstruction routing 与真实 forward loss 做反事实验证。

### 9.3 应同时测试 RV 与 PF

建议同时做两套 prototype：

1. `RV reconstruction router`：用 router gate rows 作为 $P$。
2. `PF reconstruction router`：用 parameter_flow rows 作为 $P$。

对比意义：

- 如果 RV reconstruction 更好，说明原 router-visible geometry 仍包含更可执行的 routing policy 信息。
- 如果 PF reconstruction 更好，说明 expert-side geometry 的 coverage 更接近有效路由。
- 如果 PF coverage 离线更高但 forward 更差，说明 PF 是 diagnostic，不是 utility。
- 如果 router top-m constrained PF reconstruction 有改善，说明 PF 有用，但必须保留原 router 的可执行候选约束。

---

## 10. 新实验与报告 Task 5 / Task 5b sweep 的区别

### 10.1 与 Task 5 的区别

报告 Task 5 已做：

- `row` selector：按每个专家 PF prototype 与 token hidden state 的 squared-cosine alignment 选 top-6。
- `greedy` selector：离线计算 span-level coverage 增益。
- counterfactual routing：主要是 `replace_row_topk` 和 `add_row_top3`，即基于 row alignment 的整层替换/添加。

当前新实验要做的是：

- 用 `greedy reconstruction top-k` 作为真正的 forward routing selector；
- 不只统计 offline coverage gain，也实际替换/干预 MoE forward；
- 同时比较 PF reconstruction 与 RV reconstruction；
- 系统扫描不同 gate 权重方案。

所以新实验的核心增量是：

> 把报告中只作为离线 selector 的 greedy coverage objective，推进到真实 counterfactual forward routing 中。

### 10.2 与 Task 5b / sweep 的区别

Task 5b 建议的是更受约束的 PF routing intervention，例如：

- high-risk token trigger；
- router top12/top16/top24 candidate；
- keep top3 plus PF tail；
- swap1/swap2；
- alpha blend；
- token-local patch；
- 多种负对照。

当前新实验可以看作 Task 5b 的一个核心子方向，但 selector 从 `PF row alignment` 换成 `PF/RV reconstruction`。

主要区别：

1. **选择目标不同**：
   - Task 5 / 部分 sweep：多基于单专家 PF score。
   - 新实验：基于 selected span projection / reconstruction score。

2. **组合系数不同**：
   - Task 5：主要使用 native_mass / renormalized。
   - 新实验：额外测试 LS alpha、ridge alpha、NNLS、simplex LS、marginal gain softmax。

3. **候选专家集合不同**：
   - Task 5 replace：可从全 64 PF alignment top-k 直接替换。
   - 新实验：同时测试 all-expert reconstruction 和 router top-m constrained reconstruction。

4. **数学解释不同**：
   - top-k alignment 解释的是 individual affinity。
   - reconstruction 解释的是 set-level coverage / residual explanation。

5. **因果结论不同**：
   - 如果 row alignment 失败但 reconstruction 成功，说明之前失败可能是因为 selector 太弱。
   - 如果 reconstruction 也失败，说明 missing/coverage 更可能只是 marker，或真正 bottleneck 在 expert utility / residual state / downstream adaptation，而不是 expert-id selection。

---

## 11. 实验矩阵

### 11.1 层选择

第一阶段只做：

```text
layers = [19, 23]
```

理由：

- L19 更像 PF demand 形成/放大层。
- L23 更像 missing-energy 后果最强层。

第二阶段再扩展：

```text
layers = [18, 19, 20, 22, 23, 24]
```

### 11.2 Selector 列表

必须实现：

```text
baseline_router_topk
pf_row_alignment_topk
pf_greedy_reconstruction_topk_all64
rv_row_alignment_topk
rv_greedy_reconstruction_topk_all64
pf_greedy_reconstruction_topk_router_top12
pf_greedy_reconstruction_topk_router_top16
pf_greedy_reconstruction_topk_router_top24
rv_greedy_reconstruction_topk_router_top12
rv_greedy_reconstruction_topk_router_top16
rv_greedy_reconstruction_topk_router_top24
```

建议额外实现：

```text
pf_exact_reconstruction_topk_router_top12
rv_exact_reconstruction_topk_router_top12
```

用于验证 greedy 和 exact constrained optimum 的差距。

### 11.3 Intervention 类型

第一优先级：

```text
replace_selected_experts
```

即该层目标 token 的 top-k experts 完全替换成新 selector 给出的 top-k。

第二优先级：

```text
keep_router_top3_plus_recon_tail
```

保留原 router top3，只用 reconstruction selector 选择剩余 3 个专家。

第三优先级：

```text
swap1
swap2
```

只替换原 router top6 中 gate mass 最低的 1 或 2 个专家。

第四优先级：

```text
add_recon_top3_native_mass
```

保留原 top6，再额外加入 reconstruction top3 未选专家。这个用于对齐报告里的 `add_row_top3` 思路。

### 11.4 Gate weight policies

每个 selector 至少跑：

```text
router_logits_restricted_softmax
matched_native_mass
ridge_alpha_pos_norm
marginal_gain_softmax
```

可选：

```text
simplex_ls
nnls_norm
```

### 11.5 Token 范围

先做两种：

1. `all_tokens`：和报告 Task 5 保持一致。
2. `high_risk_tokens`：只干预高风险 token。

高风险 token 定义建议：

```text
high PF global
high PF missing
low PF coverage
low router/PF overlap
high router entropy or low top1 margin
```

可以先用分位数：

```text
PF_global >= Q75
PF_missing >= Q75
PF_coverage <= Q50
router_entropy >= Q75 or top1_margin <= Q25
```

### 11.6 Candidate 范围

必须比较：

```text
all64
router_top12
router_top16
router_top24
```

解释：

- `all64` 测试“完全丢弃 router，用 prototype reconstruction 直接路由”。
- `router_topm` 测试“保留 router 的可执行候选集合，用 reconstruction 做 coverage rerank”。

如果 all64 失败但 router_topm 成功，说明 PF/RV reconstruction 有用，但不能完全脱离训练好的 router 分布。

---

## 12. 指标与日志

### 12.1 Forward 效果指标

必须记录：

```text
mean_delta_nll
median_delta_nll
frac_delta_nll_lt_0
accuracy_before_after
delta_true_token_logit
delta_margin = logit_true - max_wrong_logit
delta_entropy
KL(base_distribution || intervened_distribution)
```

### 12.2 几何指标

每个 selector 记录：

```text
selected_energy
coverage = selected / global
missing = global - selected
coverage_gain_vs_router
missing_reduction_vs_router
overlap_with_router_topk
overlap_with_pf_row_topk
overlap_with_greedy_recon_topk
```

### 12.3 权重指标

每个 weight policy 记录：

```text
gate_entropy
gate_max
gate_min
sum_negative_alpha_before_clipping
num_negative_alpha
alpha_l2_norm
```

这些指标用于判断 LS alpha 是否数值异常。

### 12.4 分组报告

至少按以下组切分：

```text
all tokens
correct vs incorrect
loss quartile Q1/Q2/Q3/Q4
low-overlap vs high-overlap
high PF missing vs low PF missing
high-risk trigger vs non-trigger
```

重点看：

- high-risk 子集是否改善；
- all token 均值是否被 non-risk token 稀释；
- 改善是否集中在 L23；
- PF reconstruction 是否优于 RV reconstruction。

---

## 13. 可能结果与解释

### 13.1 PF reconstruction replacement 改善 loss

说明：

- row alignment top-k 失败可能是因为它没有考虑专家冗余；
- set-level coverage 更接近真实可用 routing signal；
- PF missing 可能具有更强 causal 含义。

下一步：

- 做训练期 PF reconstruction router / PF-tied router；
- 做 router top-m constrained 版本减少分布漂移；
- 检查改善是否来自 high-missing token。

### 13.2 PF reconstruction 提高 coverage，但不改善 loss

说明：

- 几何 coverage 不等于 expert utility；
- PF 可能只是 demand / difficulty marker；
- 真正瓶颈可能在 expert output、后续层适配、attention context 或 hidden state 本身。

下一步：

- 做 hidden-state uncovered component ablation / boost；
- 做 utility-aware prototype；
- 用 true-token logit gradient 构造 expert utility score。

### 13.3 all64 失败，router_topm 成功

说明：

- reconstruction objective 有用，但需要原 router 提供可执行候选约束；
- 完全丢弃 router 会产生分布外 expert mixture；
- 最有希望的算法是 router candidate + reconstruction rerank。

### 13.4 RV reconstruction 优于 PF reconstruction

说明：

- router-visible geometry 虽然不完全等于 PF demand，但更接近训练好的 routing policy / gate calibration；
- PF 更像 diagnostic，RV 更像 executable control interface。

### 13.5 PF/RV reconstruction 都不优于 row alignment 或 router

说明：

- selected span coverage 不是当前模型中可直接修复的 bottleneck；
- missing energy 更可能是相关 marker；
- 后续应从 hidden-state intervention 或训练期 regularization 验证。

---

## 14. 实现说明给写代码 AI

### 14.1 目标

在当前 MoE 分析/反事实脚本中新增 `reconstruction_router_intervention`，比较原始 router、row alignment top-k、PF/RV reconstruction top-k 的前向效果。

核心需求：

1. 读取或构造每层专家 prototype：`P_pf[layer]` 与 `P_rv[layer]`。
2. 对每个 token hidden state `x` 计算 reconstruction top-k expert set。
3. 用该 expert set 替换或部分替换原 router top-k。
4. 支持多种 gate weight policy。
5. 输出 forward delta loss、几何 coverage、overlap 和分组统计。

### 14.2 函数接口建议

```python
def compute_reconstruction_topk(
    x: torch.Tensor,          # [B, D]
    P: torch.Tensor,          # [E, D] or [D, E], normalized prototypes
    k: int = 6,
    candidate_ids: torch.Tensor | None = None,  # [B, M] or None for all experts
    method: str = "greedy",   # "greedy" | "exact"
    ridge: float = 1e-4,
) -> dict:
    """
    Return:
      selected_ids: [B, k]
      selected_scores: [B]
      marginal_gains: [B, k]
      alpha_ridge: [B, k]
      coverage_score: [B]
    """
```

```python
def compute_gate_weights_for_selected(
    selected_ids: torch.Tensor,       # [B, k]
    router_logits: torch.Tensor,      # [B, E]
    base_topk_ids: torch.Tensor,      # [B, k]
    base_topk_weights: torch.Tensor,  # [B, k]
    alpha: torch.Tensor | None,
    marginal_gains: torch.Tensor | None,
    policy: str,
    temperature: float = 1.0,
) -> torch.Tensor:
    """
    policy:
      - router_logits_restricted_softmax
      - matched_native_mass
      - ridge_alpha_pos_norm
      - abs_alpha_softmax
      - marginal_gain_softmax
      - simplex_ls
    Return:
      new_weights: [B, k]
    """
```

```python
def apply_moe_routing_intervention(
    layer_id: int,
    intervention_type: str,
    selected_ids: torch.Tensor,
    selected_weights: torch.Tensor,
    trigger_mask: torch.Tensor | None = None,
):
    """
    intervention_type:
      - replace_selected_experts
      - keep_router_top3_plus_recon_tail
      - swap1
      - swap2
      - add_recon_top3_native_mass
      - token_local_patch
    """
```

### 14.3 Greedy reconstruction pseudo-code

```python
def greedy_recon_topk_from_gram(c, G, k, candidate_ids=None, ridge=1e-4):
    # c: [E]
    # G: [E, E]
    # candidate_ids: optional list/tensor of candidates
    S = []
    gains = []

    if candidate_ids is None:
        candidates = list(range(E))
    else:
        candidates = list(candidate_ids)

    for t in range(k):
        best_e = None
        best_gain = -float("inf")

        for e in candidates:
            if e in S:
                continue

            if len(S) == 0:
                denom = G[e, e] + ridge
                gain = (c[e] ** 2) / denom
            else:
                G_SS = G[S][:, S] + ridge * torch.eye(len(S), device=G.device)
                G_eS = G[e, S]
                c_S = c[S]

                # solve G_SS^{-1} c_S and G_SS^{-1} G_Se
                inv_c = torch.linalg.solve(G_SS, c_S)
                inv_g = torch.linalg.solve(G_SS, G_eS[:, None]).squeeze(-1)

                numerator = c[e] - G_eS @ inv_c
                denom = G[e, e] + ridge - G_eS @ inv_g
                gain = numerator.pow(2) / denom.clamp_min(1e-8)

            if gain > best_gain:
                best_gain = gain
                best_e = e

        S.append(best_e)
        gains.append(best_gain)

    # final alpha
    G_SS = G[S][:, S] + ridge * torch.eye(k, device=G.device)
    c_S = c[S]
    alpha = torch.linalg.solve(G_SS, c_S)
    score = c_S @ alpha

    return S, gains, alpha, score
```

### 14.4 Exact constrained search pseudo-code for router top12

```python
def exact_recon_topk_candidate(c, G, candidate_ids, k=6, ridge=1e-4):
    best_S = None
    best_score = -float("inf")
    for S in itertools.combinations(candidate_ids.tolist(), k):
        S = list(S)
        G_SS = G[S][:, S] + ridge * torch.eye(k, device=G.device)
        c_S = c[S]
        alpha = torch.linalg.solve(G_SS, c_S)
        score = c_S @ alpha
        if score > best_score:
            best_score = score
            best_S = S
            best_alpha = alpha
    return best_S, best_alpha, best_score
```

### 14.5 注意事项

1. 对所有 prototypes 先 normalize。
2. 对 hidden state 可测试 raw `x` 和 normalized `x / ||x||` 两种版本；主实验建议使用与报告一致的投影能量定义。
3. `G` 每层每种 prototype 只需预计算一次。
4. `G_SS` 可能病态，必须加 ridge，例如 `1e-4`、`1e-3` 做 sweep。
5. 如果使用 LS alpha 作为 gate，需要记录负 alpha 比例；不能直接把 signed alpha 当 MoE gate。
6. 所有 intervention 必须保存 baseline logits / loss，用相同 batch 对比 delta。
7. 对 L19/L23 先做小样本 debug，再跑完整 40437 tokens。
8. 必须实现负对照：random same-count、random same-router-mass、PF bottom-k、shuffled same coverage gain。

---

## 15. 第一阶段最小可行实验

第一版只需要实现以下配置：

```yaml
layers: [19, 23]
top_k: 6
prototype_types: [pf, rv]
selectors:
  - baseline_router_topk
  - row_alignment_topk
  - greedy_reconstruction_all64
  - greedy_reconstruction_router_top16
interventions:
  - replace_selected_experts
  - keep_router_top3_plus_recon_tail
weight_policies:
  - router_logits_restricted_softmax
  - matched_native_mass
  - ridge_alpha_pos_norm
metrics:
  - mean_delta_nll
  - median_delta_nll
  - frac_delta_nll_lt_0
  - accuracy_before_after
  - delta_true_token_logit
  - delta_margin
  - delta_entropy
  - kl_base_to_intervened
  - coverage_gain_vs_router
  - missing_reduction_vs_router
  - overlap_with_router_topk
subgroups:
  - all_tokens
  - high_pf_missing
  - low_overlap
  - high_risk_tokens
```

成功标准不是“平均 loss 一定下降”，而是回答：

1. reconstruction top-k 是否比 row alignment top-k 有更高 selected coverage？
2. reconstruction top-k 是否比 row alignment top-k 更少破坏 loss？
3. router top-m constrained reconstruction 是否优于 all64 reconstruction？
4. PF reconstruction 与 RV reconstruction 哪个更接近可执行 routing？
5. LS alpha / marginal gain gate 是否比 router-logit 或 native-mass gate 更好？

---

## 16. 给 Cursor / 写代码 AI 的直接 Prompt

请在当前 MoE 分析仓库中实现一个新的实验：`reconstruction_router_intervention`，用于验证“用 PF/RV expert prototypes 的 span reconstruction objective 选择 top-k experts，是否比简单 PF alignment top-k 更适合作为 counterfactual router”。

背景：已有 Task 5 比较了原 router top-k 与 PF row-alignment top-k，并做了 `replace_row_topk` / `add_row_top3` 反事实；结果显示 PF row-alignment top-k 离线 coverage 更高，但直接替换 router 会升高 loss。现在需要补充一个更合理的 set-level selector：不是按单专家 alignment 排序，而是选择一组专家，使其 prototype span 对 token hidden state 的 projection/reconstruction energy 最大。

实现要求：

1. 对每个目标 MoE layer 构造两类 prototype matrix：
   - `P_pf`: parameter-flow prototypes；
   - `P_rv`: router-visible prototypes。
   所有 prototype 先 L2 normalize，并预计算 `G = P @ P.T` 或 `P.T @ P`，保持维度一致即可。

2. 实现三类 selector：
   - `row_alignment_topk`: 选 `topk((p_i^T x)^2)`；
   - `greedy_reconstruction_topk`: 贪心最大化 `c_S^T (G_SS + ridge I)^(-1) c_S`；
   - `exact_reconstruction_topk_candidate`: 只在 router top12 候选内枚举所有 `C(12,6)`，用于 sanity check。

3. `greedy_reconstruction_topk` 支持两种候选范围：
   - `all64`：全部 experts；
   - `router_topm`：只在原 router top12/top16/top24 内选择。

4. 实现多种 gate weight policy：
   - `router_logits_restricted_softmax`；
   - `matched_native_mass`；
   - `ridge_alpha_pos_norm`，其中 `alpha=(G_SS+ridge I)^(-1)c_S`，负值 ReLU 后归一化；
   - `marginal_gain_softmax`。
   可选实现 `simplex_ls` 或 `nnls_norm`。

5. 实现 intervention：
   - `replace_selected_experts`：完全替换该层 top-k experts；
   - `keep_router_top3_plus_recon_tail`：保留原 router top3，只替换剩余 3 个；
   - `swap1/swap2`：替换原 top6 中 gate weight 最低的 1/2 个；
   - `add_recon_top3_native_mass`：保留原 top6 并加入 reconstruction top3 未选专家，用于对齐已有 `add_row_top3`。

6. 第一阶段只跑 L19/L23，比较：
   - baseline router；
   - PF row alignment；
   - PF greedy reconstruction all64；
   - PF greedy reconstruction router_top16；
   - RV greedy reconstruction all64；
   - RV greedy reconstruction router_top16。

7. 输出指标：
   - mean/median delta NLL；
   - frac(delta NLL < 0)；
   - accuracy before/after；
   - delta true-token logit；
   - delta margin；
   - delta entropy；
   - KL(base || intervened)；
   - selected coverage、missing、coverage gain、missing reduction；
   - overlap with router top-k、overlap with row alignment top-k；
   - alpha negative ratio、gate entropy。

8. 分组报告：
   - all tokens；
   - loss quartiles；
   - high PF missing；
   - low router/PF overlap；
   - high-risk tokens = high PF global + high PF missing + low PF coverage + high router entropy / low top1 margin。

9. 需要包含负对照：
   - random same-count experts；
   - random same-router-mass experts；
   - PF bottom-k；
   - shuffled expert ids with same selected count。

10. 最终生成 csv/json 汇总表，并画出 L19/L23 上不同 selector/intervention/weight_policy 的 delta NLL、coverage gain、overlap 分组图。

判断逻辑：

- 如果 PF greedy reconstruction 比 PF row alignment 更少增加 loss或改善 high-risk token，说明 row alignment 失败可能来自没有考虑 span-level redundancy。
- 如果 all64 reconstruction 失败但 router_top16 reconstruction 成功，说明 PF/RV coverage 有用，但必须保留原 router 的可执行候选约束。
- 如果 reconstruction coverage 显著提高但 loss 仍不改善，说明 PF missing 更像 diagnostic marker，而不是可通过 expert-id replacement 直接修复的 causal bottleneck。

