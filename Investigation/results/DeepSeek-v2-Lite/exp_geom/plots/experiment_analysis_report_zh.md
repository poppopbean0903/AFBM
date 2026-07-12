# MoE 子空间几何实验分析报告

## 1. 执行摘要

本实验分析 DeepSeek-V2-Lite MoE 层中，token hidden state `h_L` 与专家原型子空间之间的几何关系是否携带 token 难度信息。实验覆盖 26 个 MoE layer、两类专家原型定义、三种几何参照，并用 token NLL loss 与 next-token correctness 作为行为指标。

最重要的结论是：专家子空间对 token 难度有稳定但高度分层的相关信号；其中 `parameter_flow` 在中后层，尤其 L19-L23，明显比 `router_visible` 更能刻画困难 token。困难 token 并不是简单地“更接近实际选中的 top-6 专家”，而是更强地落在全体 parameter-flow 专家子空间中，同时有更多能量没有被实际 top-6 选中专家覆盖。这个未覆盖量 `missing_energy = global - selected` 在 L23 与 loss 的 Spearman 达到 `0.3049`，是本实验最强单层相关信号之一。

另一个关键发现是：`router_visible` 与 `parameter_flow` 的含义不同，甚至在深度方向上呈现不同符号。`router_visible` 的全局/缺失信号在早层与高 loss 正相关，但到 L19/L23 转为负相关；相反，`parameter_flow` 在 L19-L23 对高 loss、错误 token 保持强正相关。这说明路由器“能看见的几何”和专家参数流“真正可执行的几何”不是同一个难度信号。

联合建模显示两者存在互补信息。L19 上 `rv+pf+interaction` 的 group-CV loss `R2=0.0607`，比最好的单变量 `pf` 高 `+0.0196`；correctness AUROC 达到 `0.6234`。象限分析进一步显示，L19/L23 中 `low RV + high PF` 是最困难区域，而 `high RV + low PF` 往往更容易，说明困难 token 的核心模式不是单纯高/低对齐，而是两类几何之间的错配。

新增 Task 5 进一步把 span-level coverage 推到 expert-id 层面。实际 router top-6 与 PF alignment top-6 在深层重合很低：L19 row-alignment 平均 overlap `1.133/6`，L23 只有 `0.811/6`；L23 中 overlap 与 loss 的 Spearman 为 `-0.1737`，Q4 high-loss token 的 row-overlap 分布主要集中在 overlap=0（`56.9%`）和 overlap=1（`28.7%`）。这支持“高 loss token 的实际路由专家与 PF 对齐专家错位”的诊断。但整层反事实显示，直接用 PF alignment top-k 替换 router top-k 会升高 loss；只有保留原路由再加入 PF row-top3 的 native-mass 干预几乎持平。也就是说，PF alignment top-k 是很强的错配诊断信号，但不能简单当作替代路由策略。

新增 Task 6 把 PF/RV prototype 的 span reconstruction（greedy OMP / exact）显式用于 counterfactual router。离线几何上，`pf_greedy_all64` 在 L19/L23 coverage 最高（`0.751/0.712`），但在线前向最稳健的并非“coverage 最大”方案，而是受 router 候选约束的 `rv_greedy_router16`：L19 最优 mean `ΔNLL=0.0271`，L23 也在最优簇（`0.0633`）。总体上 `keep_router_top3_plus_recon_tail` 显著优于 `replace_selected_experts`，且 L23 对干预更敏感（大多数设置损伤显著放大），说明重构信号更适合作为“路由尾部重排/补充”而非“整集合硬替换”。

Haar 随机基线排除了“同秩投影天然相关”的简单解释。`parameter_flow` 真实子空间平均投影为 `0.1402-0.2661`，而同秩随机子空间为 `0.0292-0.0348`，接近理论期望 `64/2048=0.03125`。真实专家几何不仅能量显著更高，而且 loss 相关性具有明确层结构，随机子空间相关性则弱且不稳定。

## 2. 实验目的

本实验是 MoE subspace alignment 分析的 follow-up，目标不是评价语言模型整体性能，而是回答以下问题：

1. Hidden state 是否系统性地落在专家原型张成的子空间中。
2. 实际 top-6 路由专家张成的 selected subspace 是否覆盖了全专家 global subspace 中与 token 难度相关的部分。
3. `router_visible` 和 `parameter_flow` 两种专家几何是否提供不同的 token 难度信号。
4. 这些信号是否强于同秩 Haar 随机子空间，避免只是维度/秩造成的投影假象。
5. 沿 layer depth 的几何轨迹是否能区分 correct/incorrect 或不同 loss quartile 的 token。

从机制解释角度，本实验最关心 selected top-k expert span 与 full expert span 之间的差异。如果困难 token 的 loss 与 `missing_energy` 强相关，说明实际路由选中的专家没有覆盖全专家参数几何中与该 token 有关的方向；这比单纯看路由概率或 top-k id 更接近“几何错配”的诊断。

## 3. 实验设置与指标定义

### 3.1 数据与模型

- 模型：`/home/ma-user/work/cxw/model_ckpt/DeepSeek-V2-Lite`
- 数据集：`wikitext-2-raw-v1/test`
- 使用样本：`max_samples=500`，过滤空文本后 `321` 个 sequence
- token 数：`40437`
- next-token accuracy：`0.4839`
- token NLL：mean `2.4746`，median `1.5384`
- loss quartile 边界：Q1 `0.3264`，Q2 `1.5384`，Q3 `3.6580`
- hidden dim：`D=2048`
- MoE layers：`L=1..26`
- top-k：`6`
- global subspace effective rank：所有 layer、两种定义均为 `64`
- selected subspace rank：所有 token 均为 `6`

### 3.2 专家原型定义

本实验使用两类专家原型：

- `router_visible`：MoE gate weight rows，即路由器实际读取 hidden state 时使用的几何方向。这代表“路由器可见的专家区分几何”。
- `parameter_flow`：基于 calibration corpus 统计每个专家的平均中间激活 `mean_act_e`，再与该专家 `gate_proj.weight` 相乘得到 `row_e = normalize(mean_act_e @ W_gate_e)`。这代表 token 进入专家参数后更接近实际参数流动的输入侧方向。

两者都形成 row matrix `A_l`，再通过 SVD 正交化得到 row space 的正交基 `Q_l`。

### 3.3 核心几何指标

对每个 token、每个 MoE layer、每类专家定义，计算正交投影能量比例：

```text
subspace_score(h, Q) = ||Q^T h||^2 / ||h||^2
```

三种几何对象：

- `global`：所有 64 个专家原型的 span。
- `selected`：该 token 实际 top-6 路由专家原型的 span。
- `random`：与 global effective rank 相同的固定 Haar 随机正交子空间。

派生指标：

- `coverage = selected / (global + eps)`：selected top-6 span 覆盖 global energy 的比例。
- `missing_energy = global - selected`：global expert-subspace component 中没有被 selected top-6 覆盖的部分。
- `d = real - random`：真实 expert geometry 相对同秩随机子空间的 excess alignment。
- `z_l = zscore_tokens(d_l)`：每层内部跨 token 标准化后的 excess alignment，用于深度轨迹分析。

注意：`missing_energy` 不是“路由错误率”，只能解释为“未被选中专家 span 覆盖的全专家子空间能量”。`z_l` 是每层内的相对量，不表示能量跨层流动。

## 4. Task 1: global vs selected coverage

Task 1 回答的问题是：selected top-6 专家是否覆盖了 global expert subspace 中与 loss/correctness 相关的几何能量？

### 4.1 Sanity check

所有 layer 和两种定义中：

- `selected <= global` 的比例为 `1.0`
- violation 数量为 `0`
- global rank 恒为 `64`
- selected rank 恒为 `6`

因此后续比较不是由数值错误或 rank 不稳定造成的。

### 4.2 四个指标的正/负相关诊断语义

下面这张表给出更新后的八宫格判定。这里不直接按原始 Spearman 是否非零来填表，而是先对每个 definition、每层和每个 metric 与同层 random 做比较：

```text
delta = Spearman(metric, loss) - Spearman(random, loss)
```

只有 `|delta| > 0.1` 的层才认为该 metric 相对 random 有有效相关性；`delta > 0` 填入“有效正相关”，`delta < 0` 填入“有效负相关”。没有填入的层即使原始 Spearman 不为 0，也视为没有可靠超过 random baseline 的相关性。表中层号均为 MoE layer，每个格子都写成具体信号名，例如 `RV global` 或 `PF selected`。

|  | `global` | `selected` | `coverage` | `missing_energy` |
|---|---|---|---|---|
| **有效正相关** | **语义**：高 loss token 更靠近全专家子空间。若 `missing_energy` 同时正向，更像“全体专家中有相关方向，但实际路由没覆盖”。<br>**RV global**：L3-L11, L13<br>**PF global**：L2-L3, L10, L12-L24, L26 | **语义**：高 loss token 更靠近实际 top-6 selected 子空间，说明 selected 捕获的是困难方向但预测仍未解决。<br>**RV selected**：L4, L7, L26<br>**PF selected**：L2-L3, L10, L12-L17, L19-L20, L26 | **语义**：selected 覆盖 global 的比例越高，loss 越高；覆盖多不一定是有用覆盖，可能覆盖的是困难或无效方向。<br>**RV coverage**：L26<br>**PF coverage**：L10, L14 | **语义**：global 中未被 selected 覆盖的能量越多，loss 越高，这是最直接的覆盖不足/专家错配信号。<br>**RV missing_energy**：L2-L13, L15<br>**PF missing_energy**：L2-L5, L8, L14-L26 |
| **有效负相关** | **语义**：越靠近全专家子空间，loss 越低，说明该专家几何更像可专家化/可预测状态。<br>**RV global**：L16, L18-L25<br>**PF global**：无 | **语义**：越靠近实际 selected 子空间，loss 越低，通常表示路由和选中专家几何更匹配。<br>**RV selected**：L12, L14, L16-L18, L20-L22, L24<br>**PF selected**：L23, L25 | **语义**：coverage 越高，loss 越低，支持 selected 覆盖了 global 中对预测有用的部分。<br>**RV coverage**：L3, L8-L12, L14-L18, L21<br>**PF coverage**：L8, L22-L25 | **语义**：未覆盖 global 能量越多，loss 越低，说明未覆盖部分更像冗余、替代或与预测无关的专家几何。<br>**RV missing_energy**：L19-L25<br>**PF missing_energy**：无 |

按 `|delta| <= 0.1` 过滤后，没有可靠/显著超过 random 的层如下：

| definition | `global` | `selected` | `coverage` | `missing_energy` |
|---|---|---|---|---|
| `router_visible` | L1-L2, L12, L14-L15, L17, L26 | L1-L3, L5-L6, L8-L11, L13, L15, L19, L23, L25 | L1-L2, L4-L7, L13, L19-L20, L22-L25 | L1, L14, L16-L18, L26 |
| `parameter_flow` | L1, L4-L9, L11, L25 | L1, L4-L9, L11, L18, L21-L22, L24 | L1-L7, L9, L11-L13, L15-L21, L26 | L1, L6-L7, L9-L13 |

### 4.3 rv/pf 各层相关曲线

下图直接展示每层四个指标与 loss 的 Spearman 相关系数。横坐标是 MoE layer，纵坐标是相关系数，灰色区间标出 L19-L23，因为这个区间在后续分析中最关键。图中叠加 `X` 的点表示该层该 metric 与 random 的相关系数差值满足 `|delta| <= 0.1`，即按本报告口径不视为可靠超过 random baseline；`X` 的颜色仍与对应 metric 保持一致。

| definition | 每层相关曲线 |
|---|---|
| `router_visible` | ![router_visible metric-loss correlations](task1/task1_metric_loss_correlation_rv.png) |
| `parameter_flow` | ![parameter_flow metric-loss correlations](task1/task1_metric_loss_correlation_pf.png) |

### 4.4 对应到 rv 的逐层解读

`router_visible` 代表路由器可见的专家区分几何。按 `|delta| > 0.1` 过滤后，它仍然呈现清楚的早晚层翻转，但部分原始 Spearman 不再被视为可靠。

- `global`：有效正相关为 L3-L11、L13；有效负相关为 L16、L18-L25。L1-L2、L12、L14-L15、L17、L26 与 random 差别不足。早中层高 RV global 对应高 loss，像是路由器较早感知 token 难度；后层高 RV global 对应低 loss，更像可路由/可专家化状态。
- `selected`：有效正相关只出现在 L4、L7、L26；有效负相关为 L12、L14、L16-L18、L20-L22、L24。L19、L23 的原始负相关没有超过 random 门槛，因此不能把这两层的 RV selected 当作可靠结论。
- `coverage`：有效负相关为 L3、L8-L12、L14-L18、L21；有效正相关只有 L26。L19、L23、L25 的原始正向趋势没有超过 random 门槛。早中层 coverage 负相关说明 selected 覆盖 RV global 更像有益覆盖；L26 的正相关则提示最后一层 RV coverage 可能覆盖的是困难/无效方向。
- `missing_energy`：有效正相关为 L2-L13、L15；有效负相关为 L19-L25。L16-L18 和 L26 不可靠。这个指标最清楚地保留了 RV 的 depth-dependent 反转：早层未覆盖 RV 能量越多越难，后层未覆盖 RV 能量越多反而越容易。

把四个量合起来看，RV 早层的模式更像“困难被路由器看见，但实际 selected 覆盖还不充分”。L3-L12 一带 `global` 和 `missing_energy` 多数为有效正相关，同时 `coverage` 多数为有效负相关；这表示高 loss token 在全体 RV 专家方向上有更强信号，且其中相当一部分没有被 selected top-6 的 span 相对覆盖。`selected` 早层只有 L4、L7 是有效正相关，所以不能说“选中的专家本身稳定导致高 loss”；更稳妥的说法是：早层 selected energy 可能也跟随 token 难度上升，但 coverage ratio 越高时 loss 反而越低，说明 coverage 的质量/比例比 selected energy 的绝对大小更关键。

这也是为什么“早层 RV 是否可以看作 difficulty detector”需要谨慎表述。当前证据支持它是一个相关性的 difficulty signal：RV global/missing 在早层随 loss 增大，且 Task 4 的 RV depth trajectory 对 correctness 有预测力。但 detector 的严格含义应要求它在控制 token 类型、position、frequency、router entropy、hidden norm 和后层 PF 指标后仍能预测后续 loss/correctness，并且最好能跨 split 或跨语料泛化。因此这里应写成待验证假设，而不是因果结论。

深层 RV 的含义相反。L19-L25 中 `global` 和 `missing_energy` 多为有效负相关，`coverage` 只有部分层可靠负相关。这说明后层 RV 几何更像“representation 已经进入可路由/可专家化状态”：高 RV global 对应更低 loss，未覆盖的 RV energy 也不再是坏信号，可能只是冗余、替代方向，或与最终预测无关的可见专家方向。这个反转同时提醒：`missing_energy` 不能机械解释为 misrouting；它的语义取决于对应子空间是在表示“困难需求”还是“可路由状态”。

### 4.5 对应到 pf 的逐层解读

`parameter_flow` 更接近专家参数实际处理 hidden state 的方向。相对 random 过滤后，PF 的 `global` 和 `missing_energy` 仍是最稳定的困难度信号，但早层和部分中层不再算可靠。

- `global`：有效正相关为 L2-L3、L10、L12-L24、L26；没有有效负相关。L1、L4-L9、L11、L25 与 random 差别不足。高 loss token 更靠近 PF global 的结论主要由 L12-L24 这段支撑，其中 L19 原始 Spearman 最高 `0.2860`。
- `selected`：有效正相关为 L2-L3、L10、L12-L17、L19-L20、L26；有效负相关只有 L23、L25。L18、L21-L22、L24 不可靠。因此，PF selected 在中层更像“捕获困难方向但未解决”，而深层 selected 变成好信号的证据主要集中在 L23 和 L25。
- `coverage`：有效正相关只有 L10、L14；有效负相关为 L8、L22-L25。L15-L21 和 L26 均未超过 random 门槛。深层 L22-L25 的负相关是可靠的，支持 selected top-6 是否覆盖 PF global 是后层关键；但中层 coverage 的正向证据很稀疏。
- `missing_energy`：有效正相关为 L2-L5、L8、L14-L26；没有有效负相关。L1、L6-L7、L9-L13 不可靠。这个指标仍是最干净的 PF 信号：未被 selected 覆盖的 PF global 能量越多，token 越难，且 L14-L26 连续有效。

PF 的深层模式比 RV 更像“专家参数流需求与实际路由覆盖之间的错配”。L12-L24 的 `global` 持续正相关说明高 loss token 不是没有专家几何，而是更强地落在全体专家参数流 span 内。关键是 `selected` 并没有在深层同步保持正向：L22-L25 的 selected 原始相关接近 0 或转负，其中 L23、L25 达到有效负相关；与此同时 L22-L25 的 `coverage` 有效负相关、L14-L26 的 `missing_energy` 连续有效正相关。四者组合起来更接近下面的解释：深层 selected top-6 如果真正覆盖 PF global，token 往往更容易；困难 token 的问题在于 PF global 中存在更多未被 selected 覆盖的方向。

这可以被理解为“路由选得不够匹配”的候选证据，但还不能直接等同于路由错误。因为 `missing_energy = global - selected` 只说明几何未覆盖，不知道未覆盖方向是否一定需要被执行，也不知道当前 selected experts 是否已用其他非线性路径补偿。更精确的机制假设是：深层高 loss token 同时具有高 PF global demand 和高 PF missing_energy；selected PF energy 在 L19-L20 仍可随困难上升，但到 L23/L25 变成低 loss 信号，说明后层 selected 对齐更像“有效处理能力”，而未覆盖 PF energy 更像“未满足需求”。

因此，PF 的主要 insight 应改写为：困难 token 的核心不是“专家方向弱”，而是“全专家参数流方向强，但 selected top-6 对这些方向的覆盖不足”。L19 更像 PF global demand 的形成或放大层，L23 更像未覆盖需求最清楚转化为 loss/correctness 差异的层。L23 上错误 token 的 PF global 更高、PF missing_energy 更高、PF selected 略低、coverage 明显更低，是这个解释最集中的单层证据。

### 4.6 四指标联合判读框架

单独看 `global`、`selected`、`coverage`、`missing_energy` 容易得到互相冲突的直觉。更稳定的读法是把它们当作一个四元诊断：

| 模式 | 更合理的语义 | 本实验中的主要位置 |
|---|---|---|
| `global +`, `missing_energy +`, `coverage -` | 全体专家中有与困难相关的方向，但 selected 覆盖比例越高越能缓解 loss；这是“需求存在但覆盖不足”的模式。 | RV 浅层 L3-L12；PF 深层 L22-L25 |
| `global +`, `selected +`, `missing_energy +` | selected 也看到了困难方向，但 selected energy 的绝对大小不等于有用覆盖；需要结合 coverage 判断是否真正覆盖 global demand。 | RV L4/L7；PF L12-L20 |
| `global +`, `selected <= 0`, `coverage -`, `missing_energy +` | 最像路由/专家覆盖错配：全专家 PF demand 高，但实际 selected 对齐不高，未覆盖部分随 loss 增大。 | PF L22-L25，尤其 L23 |
| `global -`, `missing_energy -` | 该子空间更像易预测或可路由状态；未覆盖能量不是坏信号，不能解释成路由失败。 | RV 深层 L19-L25 |

这个框架也解释了 RV 与 PF 的差异。RV 早层像“看到困难但未必解决困难”的 detector，PF 深层像“专家参数流是否真正覆盖需求”的 mismatch 诊断。两者不是同一个信号：RV 的 missing 在深层转为好信号，而 PF 的 missing 在深层持续是坏信号。后续分析应优先验证两个命题：第一，早层 RV global/missing 是否在控制混杂后仍能预测后续 loss；第二，深层 PF missing 是否能通过改变 selected experts 或 top-k coverage 被因果性地降低 loss。

### 4.7 更直观的条件分组证据

为了把热力图里的相关方向转成更直观的结果，这里对关键层做 median split 二维分组。每张图左侧是每组 token 的 mean NLL，右侧是 accuracy；具体数值同时保存到 `task1/task1_intuitive_quadrants.csv` 和 `task1/task1_intuitive_contrasts.csv`。

| 问题 | 条件分组图 | 直观结论 |
|---|---|---|
| RV 早层是否“看到困难但覆盖不足”？ | ![RV L7 global coverage quadrants](task1/task1_intuitive_rv_L7_global_coverage.png) | L7 high RV global 已经明显更难；在 high global 内，low coverage 比 high coverage 的 mean NLL 高 `+0.173`、accuracy 低 `2.8%`。这支持“早层 RV global 是困难信号，coverage 能缓解但不能完全消除困难”。 |
| RV 深层 missing 是否还能当 routing failure？ | ![RV L23 global missing quadrants](task1/task1_intuitive_rv_L23_global_missing.png) | L23 high RV missing 的两组 mean NLL 都约 `2.2`，accuracy 约 `0.52`；low missing 反而更差。这说明深层 RV missing 更像冗余/可路由状态，而不是路由失败。 |
| PF 深层 global demand 高时，coverage 是否决定风险？ | ![PF L23 global coverage quadrants](task1/task1_intuitive_pf_L23_global_coverage.png) | 在 high PF global 内，low coverage 的 mean NLL 为 `3.40`、accuracy `0.327`；high coverage 的 mean NLL 为 `2.35`、accuracy `0.489`。同样有强 PF global demand 时，selected coverage 高能显著降低风险。 |
| PF selected 变负和 missing 极正如何共存？ | ![PF L23 selected missing quadrants](task1/task1_intuitive_pf_L23_selected_missing.png) | high missing 总体都难，但 high missing 内 high selected 比 low selected 仍好一些：mean NLL 低 `0.343`、accuracy 高 `3.9%`。这说明 selected 不是坏东西；问题是 selected 没有覆盖足够多的 global demand。 |
| selected 绝对能量是否会误导？ | ![PF L23 selected coverage quadrants](task1/task1_intuitive_pf_L23_selected_coverage.png) | 最差组是 high selected + low coverage：mean NLL `3.41`、accuracy `0.334`；最好组是 low selected + high coverage：mean NLL `1.46`、accuracy `0.676`。这直接说明 selected energy 的绝对值不等于“选对了专家”，coverage 才更接近“选中的专家是否占住了 global 分量”。 |

这组图让 PF L23 的现象更容易解释：后层专家本身可能是有用的，所以 selected 对齐到后面会变成低 loss 信号；但当 token 有很强 PF global demand，而 selected top-6 没有占住这些 global 分量时，missing_energy 会极强正相关。换句话说，深层 PF 的问题不是“专家都不好”，而是“全体专家中有可用方向，但当前 selected 集合没有覆盖到足够多的关键方向”。这比单独看 selected 或 missing 任一个指标都更清楚。

### 4.8 相对 random 的有效差值峰值

下表报告的是 `delta = Spearman(metric, loss) - Spearman(random, loss)` 的峰值，而不是原始 Spearman 峰值。这样能直接对应 4.2 的有效性门槛。

| definition | metric | 最大有效正向差值 | 最大有效负向差值 |
|---|---|---:|---:|
| router_visible | global | L4 `delta=+0.2855` (`rho=+0.2393`, random `-0.0462`) | L24 `delta=-0.2225` (`rho=-0.1602`, random `+0.0623`) |
| router_visible | selected | L26 `delta=+0.2358` (`rho=+0.1564`, random `-0.0794`) | L16 `delta=-0.2081` (`rho=-0.1813`, random `+0.0268`) |
| router_visible | coverage | L26 `delta=+0.3270` (`rho=+0.2476`, random `-0.0794`) | L12 `delta=-0.2646` (`rho=-0.1849`, random `+0.0797`) |
| router_visible | missing_energy | L4 `delta=+0.2814` (`rho=+0.2351`, random `-0.0462`) | L24 `delta=-0.2287` (`rho=-0.1664`, random `+0.0623`) |
| parameter_flow | global | L26 `delta=+0.3039` (`rho=+0.1476`, random `-0.1563`) | 无 |
| parameter_flow | selected | L14 `delta=+0.2174` (`rho=+0.1254`, random `-0.0920`) | L25 `delta=-0.1086` (`rho=-0.0103`, random `+0.0983`) |
| parameter_flow | coverage | L14 `delta=+0.1623` (`rho=+0.0703`, random `-0.0920`) | L23 `delta=-0.2123` (`rho=-0.1776`, random `+0.0348`) |
| parameter_flow | missing_energy | L26 `delta=+0.4008` (`rho=+0.2445`, random `-0.1563`) | 无 |

### 4.9 L19/L23 正确与错误 token 差异

| layer | definition | metric | Spearman(loss) | correct mean | incorrect mean | incorrect - correct |
|---:|---|---|---:|---:|---:|---:|
| 19 | router_visible | global | `-0.1872` | `0.07296` | `0.06833` | `-0.00463` |
| 19 | router_visible | missing_energy | `-0.1802` | `0.05623` | `0.05247` | `-0.00377` |
| 19 | parameter_flow | global | `0.2860` | `0.19335` | `0.22085` | `+0.02750` |
| 19 | parameter_flow | selected | `0.1456` | `0.09310` | `0.10520` | `+0.01210` |
| 19 | parameter_flow | missing_energy | `0.2786` | `0.10024` | `0.11565` | `+0.01540` |
| 23 | router_visible | global | `-0.1443` | `0.08170` | `0.07667` | `-0.00503` |
| 23 | router_visible | missing_energy | `-0.1675` | `0.06255` | `0.05810` | `-0.00445` |
| 23 | parameter_flow | global | `0.1858` | `0.20657` | `0.22242` | `+0.01585` |
| 23 | parameter_flow | selected | `-0.0727` | `0.09115` | `0.08929` | `-0.00187` |
| 23 | parameter_flow | coverage | `-0.1776` | `0.41642` | `0.37516` | `-0.04126` |
| 23 | parameter_flow | missing_energy | `0.3049` | `0.11542` | `0.13314` | `+0.01772` |

L23 的结果尤其有诊断价值：错误 token 的 PF global 更高、PF missing_energy 更高，但 selected PF 不高，coverage 显著更低。这说明高 loss token 不是简单缺少专家几何对齐，而是全专家参数流里有更多相关方向未被实际 top-6 专家覆盖。

## 5. Task 2: router_visible x parameter_flow joint

Task 2 检验 `router_visible` 与 `parameter_flow` 是否提供互补信息，而不是彼此重复。

### 5.1 Group-CV 预测结果

所有 CV 都按 `seq_id` 分组，避免同一 sequence 内 token 泄漏到训练和测试折中。

| layer | 最佳 loss R2 模型 | CV R2 | CV MAE | 最佳 correctness AUROC 模型 | AUROC |
|---:|---|---:|---:|---|---:|
| 7 | `rv+pf+interaction` | `0.0415` | `2.0578` | `rv` | `0.6077` |
| 14 | `rv+pf+interaction` | `0.0036` | `2.1052` | `rv+pf` | `0.5626` |
| 19 | `rv+pf+interaction` | `0.0607` | `2.0326` | `rv+pf+interaction` | `0.6234` |
| 23 | `rv+pf` | `0.0233` | `2.0808` | `rv+pf` | `0.6047` |

相对最佳单变量，加入 interaction 的增益：

| layer | R2 gain vs best single | AUROC gain vs best single |
|---:|---:|---:|
| 7 | `+0.0203` | `-0.0011` |
| 14 | `+0.0002` | `-0.0004` |
| 19 | `+0.0196` | `+0.0096` |
| 23 | `+0.0046` | `+0.0294` |

解读：

- L19 是最清晰的 joint geometry layer。PF 单变量已经很强，但 interaction 进一步提升 loss R2 和 correctness AUROC。
- L23 的 loss R2 增益较小，但 correctness AUROC 增益明显，说明 joint geometry 对“是否预测正确”的判别有额外贡献。
- L14 几乎没有有效 loss 预测能力，说明不是所有中层都携带同等强度几何信号。
- L7 的 loss R2 主要来自 RV 及其 interaction，和深层 PF-dominant 模式不同。

### 5.2 象限分析

按每层 median 将 token 划分为 `lo/hi RV` 与 `lo/hi PF` 四个象限：

| layer | 最容易象限 | mean loss | accuracy | 最困难象限 | mean loss | accuracy |
|---:|---|---:|---:|---|---:|---:|
| 7 | `loRV_hiPF` | `1.926` | `0.551` | `hiRV_hiPF` | `2.854` | `0.393` |
| 14 | `loRV_loPF` | `2.255` | `0.537` | `hiRV_hiPF` | `2.616` | `0.440` |
| 19 | `loRV_loPF` | `2.005` | `0.548` | `loRV_hiPF` | `3.208` | `0.363` |
| 23 | `hiRV_loPF` | `2.189` | `0.572` | `loRV_hiPF` | `2.873` | `0.389` |

L19 和 L23 的模式最有解释力：

- `loRV_hiPF` 是最困难区域，说明 PF 高但 RV 低是一种几何错配模式。
- 在 high PF 条件下，提高 RV 往往能降低 loss。例如 L19 `loRV_hiPF` loss 为 `3.208`，而 `hiRV_hiPF` 为 `2.504`。
- 在 low PF 条件下，high RV 不一定有害；L23 `hiRV_loPF` 反而是最高 accuracy 象限。

这支持一个更细的假设：深层 PF 表示 token 对专家参数流方向的需求强度，而 RV 表示路由器可见的可分性/可寻址性。困难 token 发生在“参数流需求强，但路由可见几何不足”的区域。

## 6. Task 3: real parameter_flow vs Haar random baseline

Task 3 检验真实专家几何是否只是同秩随机子空间也会出现的投影现象。

### 6.1 平均投影能量

- 同秩 Haar 随机子空间 rank 为 `64`，hidden dim 为 `2048`，理论期望投影为 `64/2048=0.03125`。
- 实验中 random mean 范围：L26 `0.0292` 到 L25 `0.0348`，与理论期望一致。
- 真实 PF global mean 范围：L12 `0.1402` 到 L26 `0.2661`。
- real minus random mean 范围：L12 `0.1086` 到 L26 `0.2369`。

这说明 hidden state 并不是随机地落到一个 64 维子空间里，而是大幅偏向真实专家 parameter-flow 子空间。

### 6.2 与 loss 的相关结构

- 真实 PF Spearman(loss) 最大为 L19 `0.2860`，最小为 L11 `-0.0122`。
- Haar random Spearman(loss) 最大为 L25 `0.0983`，最小为 L26 `-0.1563`。

随机子空间也可能因为固定方向与数据某些主成分偶然相关而出现非零 Spearman，但它缺少真实 PF 的稳定层结构，也没有 L19-L23 的一致解释。当前 Task 3 是 sanity-check，不是完整 null distribution；若要做显著性检验，需要多随机种子重复 Haar baseline。

## 7. Task 4: depth-wise alignment trajectory

Task 4 分析 `d = real - random` 的 per-layer z-score 轨迹。因为每层 z-score 在全体 token 上均值为 0，所以报告中的正负值表示“相对同层其他 token 的 excess alignment 高/低”，不是绝对能量。

这个任务比单层相关更接近“几何状态如何随深度演化”。下面新增的 group-separation 图直接画出 `Q4-high-loss minus Q1-low-loss` 和 `incorrect minus correct` 的 z 差值；对应数值保存为 `task4/task4_group_trajectory_values.csv`、`task4/task4_transition_delta_values.csv`、`task4/task4_phase_peak_summary.csv` 和 `task4/task4_group_contrasts.csv`。

### 7.1 router_visible 轨迹

`router_visible` 的轨迹呈现明显早晚层反转：

| group | 关键早层值 | 关键后层值 | peak | trough |
|---|---|---|---|---|
| correct | L7 `-0.186` | L19 `+0.107`, L23 `+0.118` | L24 `+0.130` | L4 `-0.190` |
| incorrect | L7 `+0.175` | L19 `-0.100`, L23 `-0.110` | L4 `+0.178` | L24 `-0.122` |
| Q1 low loss | L7 `-0.382` | L19 `+0.334`, L23 `+0.389` | L24 `+0.425` | L4 `-0.389` |
| Q4 high loss | L7 `+0.286` | L19 `-0.102`, L23 `-0.078`, L26 `+0.254` | L7 `+0.286` | L24 `-0.105` |

incorrect-minus-correct 最大分离在 L4，为 `+0.368`；到 L19/L23 变为 `-0.207` 和 `-0.228`。这说明 RV excess alignment 的符号随深度改变：早层高 RV excess 是困难信号，后层高 RV excess 更像正确/低 loss 信号。

聚合指标也支持这一点：

- `early_z` Spearman(loss) 为 `0.2382`，CV AUROC(correct) 为 `0.6037`。
- `late_z` Spearman(loss) 为 `-0.1439`，方向反转。
- `late_minus_early` Spearman(loss) 为 `-0.3023`，CV AUROC(correct) 为 `0.6255`。

因此，RV 最有价值的不是单层绝对值，而是从 early 到 late 的迁移方向。低 loss/correct token 更倾向于从“早层低 RV excess”转向“后层高 RV excess”。

更直观地看 group separation：

![Task4 RV group separation](task4/task4_group_separation_rv.png)

RV 的 `Q4-minus-Q1` 在早层强正、后层强负：early L1-L8 平均为 `+0.514`，late L18-L26 平均为 `-0.221`，late-minus-early 为 `-0.734`。单层最大正分离在 L7，为 `+0.668`；最大负分离在 L24，为 `-0.529`。correctness 的方向也一致但幅度更小：`incorrect-minus-correct` early 平均为 `+0.287`，late 平均为 `-0.102`。

这给出一个比 4.4 更清楚的动态解释：RV 早层高表示“路由器可见几何已经感知到困难”，而后层高表示“token 已经进入更可路由/可预测的专家几何状态”。换言之，困难 token 不是一直 RV 高；真正危险的是早层 RV 高之后没有完成向后层高 RV 的迁移。L25-L26 中 Q4 又回到正值，是一个需要单独检查的尾层现象，可能与最后预测前的 late repair、输出分布尖锐化或最后 MoE 层特殊路由有关；当前不应把它和 L19-L23 的主模式混为一谈。

### 7.2 parameter_flow 轨迹

`parameter_flow` 的轨迹更稳定地指向 token difficulty，尤其在 L19：

| group | L1 | L7 | L14 | L19 | L23 | L26 | peak | trough |
|---|---:|---:|---:|---:|---:|---:|---|---|
| correct | `-0.081` | `-0.042` | `-0.125` | `-0.205` | `-0.133` | `-0.129` | L11 `-0.007` | L19 `-0.205` |
| incorrect | `+0.076` | `+0.040` | `+0.118` | `+0.193` | `+0.124` | `+0.121` | L19 `+0.193` | L11 `+0.007` |
| Q1 low loss | `-0.152` | `-0.138` | `-0.320` | `-0.503` | `-0.351` | `-0.379` | L11 `+0.016` | L19 `-0.503` |
| Q4 high loss | `+0.096` | `-0.010` | `+0.148` | `+0.299` | `+0.168` | `+0.074` | L19 `+0.299` | L7 `-0.010` |

incorrect-minus-correct 最大分离在 L19，为 `+0.398`；L23、L26 仍分别为 `+0.257`、`+0.251`。这与 Task 1 中 PF global/missing_energy 的 L19/L23 峰值相互印证。

聚合指标：

- `early_z` Spearman(loss)：`0.0922`
- `mid_z` Spearman(loss)：`0.1345`
- `late_z` Spearman(loss)：`0.2213`
- `late_z` CV AUROC(correct)：`0.5897`

PF 的 difficulty signal 随深度增强，且 L19 是分离 correct/incorrect 与 low/high loss 的中心层。

更直观地看 group separation：

![Task4 PF group separation](task4/task4_group_separation_pf.png)

PF 的分离不像 RV 那样反转，而是中后层增强。`Q4-minus-Q1` early L1-L8 平均为 `+0.250`，mid L9-L17 为 `+0.365`，late L18-L26 为 `+0.550`；最大分离在 L19，为 `+0.802`。`incorrect-minus-correct` 也在 L19 达到最大，为 `+0.398`。这说明 PF excess alignment 更像“专家参数流需求/负载强度”：高 loss token 到 L12 之后越来越落入真实 PF expert geometry，而低 loss token 反而在 L12-L24 变成明显低于同层平均。

delta heatmap 提示 PF 的关键转折在 L11->L12 和 L18->L19 附近。Q1 在 L11->L12 有最大下降 `-0.218`，随后在 L19 达到最深 trough `-0.503`；Q4 在 L11->L12 有最大上升 `+0.127`，并在 L19 达到 peak `+0.299`。这像是一个“困难需求被中后层放大”的过程：L11-L12 附近开始形成 PF difficulty axis，L18-L19 附近达到最大分离，L23 附近则与 Task 1 的 missing_energy/coverage 结果共同表现为覆盖不足的后果。

### 7.3 关于 L19_mean_z 的说明

`task4/task4_summary.csv` 中 `L19_mean_z` 对两种定义都接近 0，且 CI 跨 0。这不是没有信号，而是因为 z-score 按每层全体 token 标准化，全体 token 均值理论上就是 0。真正有意义的是分组均值和组间分离，例如 PF L19 的 Q1 `-0.503` vs Q4 `+0.299`，以及 incorrect-minus-correct `+0.398`。

### 7.4 Task 4 给出的阶段性机制假设

把 RV 和 PF 的轨迹放在一起，可以得到一个三阶段解释：

1. 早层 L3-L8：RV 对困难最敏感。高 loss token 的 RV excess 高，Q4-Q1 在 L7 达到 `+0.668`；这更像 difficulty detector 或路由压力信号，而不是最终专家处理是否成功。
2. 中层 L11-L19：PF difficulty axis 形成并放大。Q1 在 L11->L12 快速下降，Q4 在同一转移快速上升，最终 PF Q4-Q1 在 L19 达到 `+0.802`；这对应“困难 token 对专家参数流方向的需求形成/放大”。
3. 深层 L19-L24：RV 与 PF 的含义分离。低 loss token 的 RV 变高、PF 变低；高 loss token 的 RV 变低、PF 仍高。结合 Task 1，最危险的状态是 deep PF demand 高，但 selected coverage 低、missing_energy 高。

因此，Task 4 支持一个时间顺序：早层 RV 先发现困难，中层/深层 PF 表达困难需求，最后是否出错取决于 selected experts 有没有覆盖这些 PF global demand。这个顺序比单层相关更有启发，因为它指出了 L11-L12、L18-L19、L19-L23 三个应优先干预或诊断的层段。

## 8. Task 5: router top-k vs PF alignment top-k

Task 5 直接回答“实际路由选中的 top-k experts 与专家子空间对齐程度 top-k experts 有多一致，以及这种一致性和 loss 的关系”。实验沿用同一模型和数据设置：DeepSeek-V2-Lite、WikiText-2 test、`max_samples=500`、过滤后 `321` 个 sequence、`40437` 个 token、`top_k=6`。输出保存到 `task5/`，实验计划保存为 `task5_plan.md`。

### 8.1 Task 5 指标定义与计算方式

本任务定义两类 PF alignment top-k：

- `row`：按每个专家 PF prototype 与 token hidden state 的 squared-cosine alignment 选 top-6。
- `greedy`：贪心选择能最大增加 PF selected-span coverage 的专家集合。由于开销更大，只在 L19/L23 计算。

对每个 token、layer 和 selector，Task 5 先计算同一个 PF global 子空间上的三类量：

```text
pf_global = score(h, PF_global_span)
router_selected_pf = score(h, span(PF rows of RouterTopK))
align_selected_pf = score(h, span(PF rows of AlignTopK))

router_coverage = router_selected_pf / (pf_global + eps)
align_coverage = align_selected_pf / (pf_global + eps)
router_missing = pf_global - router_selected_pf
align_missing = pf_global - align_selected_pf
```

因此：

- `coverage_gain = align_coverage - router_coverage`。它表示如果只从离线几何角度把 selected experts 换成 PF alignment top-k，PF global 能量覆盖比例会增加多少。正值说明 alignment top-k 比实际 router top-k 更覆盖 PF global；负值说明反过来。
- `missing_reduction = router_missing - align_missing`。代入上式可得 `missing_reduction = align_selected_pf - router_selected_pf`，也就是 alignment top-k 相比 router top-k 多覆盖了多少绝对 PF 投影能量。它和 `coverage_gain` 方向相同，但量纲不同：`coverage_gain` 是相对 `pf_global` 的比例差，`missing_reduction` 是原始投影能量差。
- `spearman_missing_reduction_loss` 是在同一个 `(selector, layer)` 内，把每个 token 的 `missing_reduction` 与该 token 的 NLL `loss` 做 Spearman rank correlation。它不是一个 loss 差值，也不是反事实干预效果；它只回答“哪些 token 的 PF missing 可被 alignment top-k 离线减少得更多，这些 token 是否更高 loss”。正相关表示高 loss token 往往有更大的可减少 missing，负相关表示低 loss token 的可减少 missing 更大。

这个定义很重要：`coverage_gain`/`missing_reduction` 衡量的是 alignment oracle 的离线覆盖优势，不等于直接替换路由后的真实性能收益。后面的 counterfactual 正是用来检验这个离线优势能否转成因果改进。

### 8.2 Expert-id overlap 与 coverage gain 诊断

关键结果：

| layer | selector | mean overlap | router cov. | align cov. | mean coverage gain | mean missing reduction | Spearman(overlap, loss) | Spearman(coverage_gain, loss) | Spearman(missing_reduction, loss) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 19 | row | `1.133/6` | `0.4564` | `0.6253` | `+0.1688` | `+0.0331` | `-0.0742` | `+0.0681` | `+0.1663` |
| 19 | greedy | `2.005/6` | `0.4564` | `0.7507` | `+0.2942` | `+0.0595` | `+0.0368` | `+0.0716` | `+0.2285` |
| 23 | row | `0.811/6` | `0.3951` | `0.5439` | `+0.1488` | `+0.0279` | `-0.1737` | `+0.1478` | `+0.2076` |
| 23 | greedy | `1.854/6` | `0.3951` | `0.7120` | `+0.3169` | `+0.0643` | `-0.0083` | `+0.1760` | `+0.2720` |

这说明 deep layer 的实际 router top-6 与 PF alignment top-6 只少量重合，同时 alignment top-k 在离线 PF coverage 上确实明显强于 router top-k。L23 row 的 router coverage 只有 `0.3951`，row alignment top-k 可提高到 `0.5439`；greedy selector 更高，达到 `0.7120`。但这个离线 coverage gain 和 expert-id overlap 是两个不同信号：greedy 的 coverage gain 最大，却因为它按 span coverage 直接优化，expert-id overlap 与 loss 的相关性反而接近 0。

按全层 row selector 看，前层实际 router 与 PF row alignment 仍有较高重合：L2 mean overlap `4.344/6`，L1-L9 基本在 `3.0/6` 以上。进入中后层后 overlap 快速下降，L19 为 `1.133/6`，L22 最低 `0.679/6`，L23 为 `0.811/6`。与此同时，row `coverage_gain` 从早层很小的 `+0.0059`/`+0.0120` 增大到中后层约 `+0.13` 到 `+0.22`，说明“alignment top-k 比 router top-k 更覆盖 PF global”的离线空间主要出现在中后层。

L23 是 expert-id 错配最清楚转化为 loss 的层。row selector 中 overlap 与 loss 的 Spearman 为 `-0.1737`，是所有 row 层里最强负相关；Q4 high-loss token 中 overlap=0 的比例为 `56.9%`，overlap=1 的比例为 `28.7%`，平均 overlap 只有 `0.6355/6`。相比之下 Q1 low-loss token 的 overlap=0 比例为 `36.1%`，平均 overlap `1.0761/6`。对应的 overlap 分组也很直观：L23 row overlap=0 的 mean loss 为 `2.8396`、accuracy `0.4339`，而 overlap=5 的 mean loss 为 `1.3465`、accuracy `0.7368`；虽然 overlap=5 只有 19 个 token，方向仍与 quartile 分布一致。

L19 更复杂。row overlap 与 loss 是弱负相关，Q1 平均 overlap `1.2561/6`，Q4 为 `1.0820/6`，差异远小于 L23；而 overlap=4/5 的样本很少且 mean loss 不稳定。greedy selector 在 L19/L23 都显著提高 coverage gain，但 greedy overlap 与 loss 几乎无关。这说明 L19 更像 PF demand 形成层，expert-id overlap 本身尚未稳定转化为 loss；L23 更像 selected coverage 后果最清楚显现的层。

`spearman_missing_reduction_loss` 的读法进一步支持这个判断。它在 L19/L23 都为正，且 greedy 高于 row：L19 row `+0.1663`、greedy `+0.2285`；L23 row `+0.2076`、greedy `+0.2720`。也就是说，越高 loss 的 token，越存在“如果用 alignment top-k，PF missing 能被更多减少”的离线空间。这正好连接了 Task 1 的 PF `missing_energy` 结论：困难 token 的问题不是没有 PF expert direction，而是实际 router top-k 没有覆盖足够多的 PF direction；Task 5 把这个未覆盖量具体落到了 expert-id top-k 错位上。

但要强调，`coverage_gain` 和 `missing_reduction` 的正相关不等价于“替换成 alignment experts 就会降低 loss”。它们只是说明高 loss token 的离线 oracle 覆盖提升空间更大；是否能转成模型输出改善，还取决于专家权重、MLP 非线性、residual stream 分布和后续层适配。

### 8.3 Counterfactual routing 结果

Task 5 做了 L19/L23 的整层反事实路由：

- `replace_row_topk`：把该层所有 token 的 routed experts 替换成 PF row-alignment top-6。
- `add_row_top3`：保留原 router top-6，再加入 PF row-alignment 最高的 3 个未选 experts。
- 每个干预都跑 `native_mass` 与 `renormalized` 两种权重策略。

| layer | intervention | policy | mean delta loss | frac(delta<0) | accuracy |
|---:|---|---|---:|---:|---|
| 19 | add_row_top3 | native_mass | `-0.0008` | `0.5129` | `0.4839 -> 0.4842` |
| 19 | add_row_top3 | renormalized | `+0.0241` | `0.4548` | `0.4839 -> 0.4813` |
| 19 | replace_row_topk | native_mass | `+0.0356` | `0.4491` | `0.4839 -> 0.4792` |
| 19 | replace_row_topk | renormalized | `+0.1297` | `0.3963` | `0.4839 -> 0.4630` |
| 23 | add_row_top3 | native_mass | `-0.0002` | `0.4613` | `0.4839 -> 0.4843` |
| 23 | add_row_top3 | renormalized | `+0.0564` | `0.4455` | `0.4839 -> 0.4748` |
| 23 | replace_row_topk | native_mass | `+0.0413` | `0.4464` | `0.4839 -> 0.4801` |
| 23 | replace_row_topk | renormalized | `+0.0973` | `0.4318` | `0.4839 -> 0.4724` |

反事实结论很明确：PF alignment top-k 不能直接替代 router top-k。替换式干预在 L19/L23 都提高 loss，renormalized 更差；这说明 router top-k 包含 PF row alignment 没捕获的功能信息，或者整层替换破坏了已训练好的 expert mixture 与后续层分布。保留原路由并额外加入 PF row-top3 的 native-mass 干预几乎不改变平均 loss，L19 略降 `-0.0008`，L23 略降 `-0.0002`，但效果极小，不能视为稳定改进。

在 low-overlap + high-missing 子集上，`add_row_top3/native_mass` 也只是几乎持平：L19 mean delta loss `-0.0003`，L23 mean delta loss `-0.0003`。这削弱了“只要补上 alignment experts 就能修复 high-loss token”的强因果版本。

### 8.4 Task 5 对机制假设的修正

Task 5 支持弱版本的错配诊断：高 loss token，尤其 L23，实际 router top-k 与 PF row-alignment top-k 的 expert-id overlap 很低；alignment oracle 能显著提高离线 PF coverage，说明报告前面观察到的 `missing_energy` 确实对应具体未选专家方向。

但 Task 5 不支持强版本的替代路由假设：直接根据 PF alignment 选高层专家不会降低 loss，反而整体变差。更合理的结论是：PF alignment top-k 是“需求/错配诊断”，不是“可直接替换 router 的选择规则”。后续若要做可用干预，应优先考虑条件触发、保留 router high-score 候选、matched-mass 权重、局部 token-only patch 或训练时 regularization，而不是全层硬替换。

### 8.5 为什么反事实替换没有体现出 alignment 高的好处

Task 5 的结果需要把“相关性诊断”和“可执行干预”分开理解。L23 中 overlap 与 loss 的负相关、Q4 high-loss token 更集中在 overlap=0/1、以及 `missing_reduction` 与 loss 的正相关，都支持 PF alignment top-k 是有效的错配诊断信号。但整层反事实替换没有降低 loss，说明“PF 对齐程度高”不能直接等同于“这个专家组合可以替代 router 的专家组合”。

更具体地说，反事实失败可能来自以下机制。

1. PF alignment top-k 是离线几何 oracle，不是训练出来的 router。它只衡量 hidden state 与专家 PF row/subspace 的几何关系，没有同时考虑专家 FFN 的非线性输出、expert output 之间的互补性、router 权重标定、后续层对该 mixture 分布的适配。
2. `replace_row_topk` 同时改变了 expert id 和 mixture 结构。原 router top-6 可能包含一些 PF row alignment 不高、但对当前 token 预测必要的功能专家；直接替换会丢掉这些信息。
3. `renormalized` 比 `native_mass` 更差，说明权重分布本身是关键变量。PF alignment 能指出“哪些未选专家方向与 hidden state 有关”，但不能直接给出这些专家应该拿多少 gate mass。
4. 整层 routing intervention 会改变该层所有 token 的 residual stream 分布，并把扰动传给后续所有层。它适合评估“PF top-k 能否全局替代 router”，但不等同于“只修复 high-missing token 的局部因果效果”。
5. 高 PF global/alignment 更像“专家需求强”或“位于专家功能边界附近”，而不是“当前 token 已经被这些专家正确处理”。因此 alignment 高可能先表现为 high loss marker，只有当 selected experts 以正确权重覆盖这些方向时才可能变成性能收益。

因此，当前反事实不应解释为“PF mismatch 不重要”，而应解释为：PF mismatch 是稳定的 diagnostic，但硬替换路由不是合适的 causal intervention。要验证“与专家子空间对齐程度高是否有好处”，需要更受约束、更局部、更保留原 router 信息的干预。

### 8.6 Task 5b: 更受约束的后续验证方案

下一步建议把 Task 5 扩展为 `Task 5b: conditional constrained PF routing intervention`。核心目标不是再证明 PF alignment top-k 离线 coverage 更高，而是检验这种 coverage 是否能在不破坏原 router 分布的条件下转成局部 loss 改善。

推荐实验设置如下：

```text
Layers: L19, L23
Trigger tokens:
  low overlap
  high PF global
  high PF missing
  low PF coverage
  high router entropy 或 low top-1 margin

Candidate experts:
  router top12 / top16 / top24，而不是全部 64 experts

Interventions:
  keep_top3_plus_pf_tail:
    固定 router top3，只在剩余位置用 PF alignment rerank
  swap1 / swap2:
    只替换 router top6 中 gate score 最低的 1-2 个专家
  alpha_blend:
    final_score = (1 - alpha) * router_logit + alpha * PF_score
    alpha 扫 0.05, 0.1, 0.2, 0.4
  token_local_patch:
    只 patch 目标 token 在该层的 MoE output，其他 token 保持 baseline

Controls:
  random same-count experts
  random same-router-mass experts
  RV alignment top-k
  PF alignment bottom-k
  same coverage gain but shuffled expert ids

Metrics:
  mean/median delta NLL
  frac(delta NLL < 0)
  delta true-token logit
  delta margin = logit_true - max_wrong_logit
  delta entropy
  top-k accuracy change
  KL(base next-token distribution || counterfactual distribution)
```

这个设计有三个关键点。第一，条件触发避免把大量没有 mismatch 的 token 纳入平均值，降低整体均值掩盖局部收益的风险。第二，router top-m 候选内 rerank 保留 router 的可执行候选集合，避免 PF oracle 从全 64 experts 中选出后续层未适配的组合。第三，token-local patch 可以区分“局部修复确实无效”和“整层分布扰动掩盖了局部收益”。

如果 Task 5b 在 `low overlap + high missing + high entropy` 子集上仍然没有显著改善，并且不优于随机/同质量负对照，那么结论应收紧为：PF overlap/missing 是 difficulty 或 mismatch marker，但不是当前模型中可直接修复的 causal bottleneck。如果小 `alpha`、少量 swap 或 token-local patch 能在特定子集改善 true-token logit 或 NLL，则说明 Task 5 的硬替换失败主要来自干预过粗，而不是机制假设错误。

### 8.7 直接检验 missing_energy 因果性的 hidden-state 干预

除了 expert-id 级别干预，还应补一个 hidden-state 方向干预，因为它更直接对应 Task 1 的 `missing_energy = global - selected` 定义。可在 L19-L23 的 high PF missing token 上做三类 patch：

```text
uncovered_ablation:
  h' = h - beta * Proj_uncoveredPF(h)

selected_only_or_selected_boost:
  h' = h + beta * Proj_selectedPF(h)

uncovered_to_selected:
  把 uncovered PF component 投影或旋转到 selected PF span，再继续前向
```

三种结果的解释不同。如果消融 uncovered PF component 降低 loss，说明 uncovered 方向更像干扰或错误需求；如果消融后 loss 上升，说明 uncovered 方向包含有用信息，只是当前 selected experts 没有处理。若增强 selected-covered component 降低 loss，则支持 selected coverage 是有效处理方向。这个实验比替换 expert id 更直接检验 PF missing 是否有因果含义。

## 9. 重要 insight 与机制解释

### Insight 1: 困难 token 的核心信号在 deep parameter_flow 覆盖错配

L23 `parameter_flow/missing_energy` 与 loss 的 Spearman 为 `0.3049`，incorrect token 的 mean missing_energy 比 correct 高 `+0.01772`。与此同时，L23 selected PF 与 loss 是负相关 `-0.0727`，coverage 与 loss 是强负相关 `-0.1776`。这说明高 loss token 并非 selected experts 更强对齐，而是有更多 PF global energy 没被 selected top-6 experts 覆盖。

更清楚的四指标解释是：深层 PF global 表示“全体专家参数流中存在需求”，selected PF 到 L23/L25 转为低 loss 信号，coverage 越高 loss 越低，而 missing_energy 越高 loss 越高。因此困难 token 更像“需求强但 selected top-6 覆盖不足”，不是简单的“选中专家能量越高越难”。

机制假设：实际 top-k routing 只选了部分专家，但 hidden state 同时含有对未选专家参数流方向的需求；这些需求未被 selected experts 覆盖，导致预测不确定性或错误增加。这个假设需要通过 top-k/专家替换/未覆盖方向干预验证，不能仅由相关性直接推出。

### Insight 2: `router_visible` 和 `parameter_flow` 是互补几何，而不是同一信号的两种写法

L19 上 RV global 与 loss 负相关 `-0.1872`，PF global 与 loss 正相关 `0.2860`。同一层、同一 token 行为指标下，两个几何方向相反，说明：

- RV 更像路由器可分性/可寻址性。
- PF 更像专家参数流需求/负载方向。

困难区域常出现在 `low RV + high PF`，意味着 token 需要强 PF 表达，但路由器可见几何不足以清晰寻址。

这也解释了为什么不能把 RV missing_energy 和 PF missing_energy 统一解释为“未覆盖越多越糟”。RV missing 在浅层是困难信号，但在深层转为低 loss 信号；PF missing 在 L14-L26 持续是困难信号。二者的共同价值在于构造 mismatch：早层 RV 可能提示困难被看见，深层 PF 则提示困难是否被 selected experts 真正覆盖。

### Insight 3: L19 是几何错配的核心层，L23 是 missing-energy 后果最强层

L19 的 PF global Spearman(loss) 最高 `0.2860`，joint interaction CV R2 最高 `0.0607`，PF z 组间分离也最大。L23 的 PF missing_energy Spearman(loss) 最高 `0.3049`，coverage 与 loss 负相关最强 `-0.1776`。

一个合理解释是：L19 更像“困难几何需求形成/被放大”的层，L23 更像“selected experts 覆盖不足的后果显现”的层。后续干预实验可以优先围绕 L19-L23 设计，而不是平均处理所有 MoE 层。

### Insight 4: RV depth trajectory 本身比单层 RV 更有信息

RV 的 `late_minus_early` Spearman(loss) 为 `-0.3023`，CV AUROC(correct) 为 `0.6255`。这比许多单层 RV 指标更有解释力。低 loss token 的 RV excess alignment 从早层负值转向后层正值；高 loss token 则呈现相反或更复杂轨迹。

这说明路由可见几何可能承担阶段性角色：早层高 RV excess 暗示输入难、路由压力大；后层高 RV excess 则可能代表 representation 已经进入更可路由、更可预测的状态。若要把早层 RV 称为 difficulty detector，还需要证明它在不使用后层 PF 的情况下能跨 split 预测后续 loss/correctness，并且在控制 token 频率、position、router entropy、top-1 margin、hidden norm 等混杂后仍有独立解释力。

### Insight 5: Task 4 暗示 MoE 几何有阶段性，而不是静态难度指标

Task 4 的新发现是：RV 和 PF 不只是“两个指标”，而像两个阶段信号。RV 的 Q4-Q1 分离从 early `+0.514` 反转到 late `-0.221`，说明同一个 RV excess 在不同深度语义相反；PF 的 Q4-Q1 分离则从 early `+0.250` 增强到 late `+0.550`，并在 L19 达到 `+0.802`。

一个更完整的机制图景是：早层 RV 先检测到 token 难度或路由压力；L11-L19 期间 PF expert-demand 被放大；L19-L23 期间 selected coverage 决定这些需求是否被实际 top-6 experts 覆盖。这个阶段性解释把 Task 1 的 PF missing_energy、Task 2 的 RV-PF mismatch 和 Task 4 的 trajectory 串在了一起。

### Insight 6: 真实 expert geometry 是学习到的结构，不是随机低维投影

PF real mean 明显高于 Haar random mean，且层结构与 loss/correctness 对齐。这个结果支持专家原型子空间确实承载模型内部组织结构。随机同秩子空间只能解释平均投影的维度效应，不能解释真实 PF 在 L19-L23 的稳定困难度模式。

## 10. 文献调研与机制解释：为什么 PF 投影越高反而 loss 越大

### 10.1 这不是“专家越匹配越差”，而是“需求越强越难”

从直觉上看，`parameter_flow` score 越高似乎应该表示 hidden state 更接近专家参数流方向，因此预测应该更好。但本实验里的 PF score 不是“最终输出是否被正确处理”的度量，而是 token hidden state 在专家参数流子空间中的投影能量，尤其 `global` 是相对于所有 routed experts 的全局子空间。它更像“这个 token 对专家参数流方向的需求/负载强度”，不等价于 selected top-6 experts 已经成功处理了该 token。

本实验的数字支持这个解释：

- PF `global` 与 loss 在 25/26 层为正相关；L19 达到 `0.2860`，且与 correctness 为负相关 `-0.1975`。
- PF `missing_energy` 与 loss 在 26/26 层为正相关；L23 达到 `0.3049`，且与 correctness 为负相关 `-0.2052`。
- 到 L23，PF `coverage` 与 loss 为 `-0.1776`，而 PF `selected` 与 loss 已转为 `-0.0727`。这说明真正有益的不是“全专家 PF 能量高”，而是 selected top-6 是否覆盖了这些 PF global demand。
- Task 2 的象限结果也一致：L19/L23 中最困难区域是 `loRV_hiPF`，即 PF demand 高但 router-visible 几何不足。

因此，PF 投影高且 loss 高并不反常。它更像一个“困难 token 正在强烈调用专家参数流方向，但这些方向没有被 selected experts 充分覆盖”的信号。低 loss token 反而可能不需要强 PF global demand，或者只需要 selected experts 覆盖的少数方向，因此 PF global/excess alignment 可以低于同层平均。

### 10.2 与 MoE 文献中的已知现象的对应

当前 MoE 文献没有直接报告本文定义的 `parameter_flow` subspace score，但已有几个现象与本实验结果高度一致。

首先，MoE 的基本目标就是让不同 token 激活不同专家。DeepSeek-V2 明确采用 DeepSeekMoE，模型总参数远大于每 token 激活参数；其报告中写到 DeepSeek-V2 是 MoE 模型，每 token 只激活一部分参数，并用 DeepSeekMoE 通过 sparse computation 降低成本（[DeepSeek-V2, 2024](https://arxiv.org/html/2405.04434v5)）。这意味着“接近全专家参数流子空间”本身不是成功条件，因为实际前向只会使用 selected top-k routed experts。

其次，DeepSeekMoE 的动机本身就是传统 top-k MoE 专家专门化不足。DeepSeekMoE 论文指出，GShard 这类 conventional MoE top-k 激活架构在保证 expert specialization 上有挑战，因此提出 fine-grained expert segmentation 和 shared expert isolation 来让 routed experts 学到更非冗余、更聚焦的知识（[DeepSeekMoE, 2024](https://arxiv.org/html/2401.06066v1)）。这与本实验的 PF missing_energy 解释相符：如果专家方向确实专门化，那么困难 token 可能同时靠近多个未选专家方向；top-6 selected 覆盖不足时，global PF 高会表现为高 loss。

第三，load balancing 与 expert specialization 存在张力。近期关于 expert specialization 的研究观察到，常用 auxiliary load balancing loss 会让 routing 过于均匀、专家 token 分布重叠，从而阻碍专家专门化，并在 post-training/downstream 场景造成性能问题（[Advancing Expert Specialization for Better MoE, 2025](https://arxiv.org/html/2505.22323v3)）。这给本实验提供了一个解释：PF global 高可能表示 token 位于多个专家功能边界或重叠区域；如果 router 仍被 load balancing、capacity 或 top-k 限制牵引，selected 专家不一定是最能覆盖 PF demand 的组合。

第四，固定 top-k 本身可能不适合所有 token。Google 的 Expert Choice Routing 文章明确指出，传统 token-choice routing 通常给每个 token 固定数量的专家，而不同 token 应该根据 importance 或 difficulty 接收可变数量的专家；Expert Choice 允许每个 token 被可变数量专家接收（[Expert Choice Routing, 2022](https://research.google/blog/mixture-of-experts-with-expert-choice-routing/)）。这与这里的 Q4 high-loss 现象非常贴近：高 loss token 可能需要超过固定 top-6 的专家覆盖，表现为 PF global/excess 高、PF missing_energy 高、coverage 低。

第五，sparse MoE routing 本身是 hard-switching decision，会引入训练和路由稳定性问题。Switch Transformer 论文指出，sparse expert model 相比 vanilla Transformer 有额外训练困难，其中不稳定性可来自每层 hard-switching routing decisions（[Switch Transformer, JMLR 2022](https://jmlr.org/papers/volume23/21-0998/21-0998.pdf)）。这不等同于本实验的推理期相关性，但说明“路由选择是否把 token 送到正确专家组合”不是平凡问题。PF 高更可能是路由压力或专家边界 ambiguity，而不是模型已经 confident。

第六，近期工作也把 expert overlap、routing ambiguity 和跨层 expert pathway 稳定性作为问题来处理。2026 年的 cross-layer specialization regularization 工作把 sparse MoE 的痛点描述为 expert overlap、redundant representations 和 routing ambiguity，并提出通过跨层 coupling 建立更稳定 expert pathways（[Synergistic Intra- and Cross-Layer Regularization Losses, 2026](https://arxiv.org/html/2602.14159)）。这与 Task 4 的 trajectory 结果吻合：PF difficulty signal 在 L11-L19 形成和放大，而不是单层静态出现；L18-L19 的 PF peak 和 L19-L23 的 coverage/missing 后果可能对应跨层 expert pathway 是否稳定。

### 10.3 一个更合理的机制假设

结合实验和文献，一个可检验的解释是：

1. `parameter_flow/global` 高表示 token hidden state 强烈落入全体专家参数流方向，代表专家需求强、计算负载高或位于专家功能边界附近。
2. 困难 token 往往不是“没有专家方向”，而是“可用专家方向太分散或不在 selected top-6 span 里”。所以 PF `missing_energy = global - selected` 成为最强 difficulty signal。
3. `router_visible` 是路由器可见的寻址几何；`parameter_flow` 是专家参数实际处理方向。`loRV_hiPF` 困难，说明 token 有强专家需求，但路由器可见方向不足以清晰寻址。
4. 固定 top-k routing 对简单 token 可能足够，但对 high PF demand token 可能容量不足；这解释了为什么 Expert Choice 等方法强调按 token difficulty/importance 分配可变专家数。
5. Task 5 显示 oracle expert addition/替换的强版本没有带来稳定 loss 改善，因此 PF 高更像 uncertainty/hardness marker 与覆盖错配诊断；若要把它转成可用干预，需要更受约束的候选集、权重匹配或训练时 regularization。

### 10.4 对当前结论的影响

因此，报告中应避免把 PF high alignment 写成“专家匹配好”。更准确的表述是：

- PF `global` 高：全专家参数流需求强。
- PF `selected` 高且 `coverage` 高：selected experts 覆盖了需求，可能是好信号；这在 L22-L25 开始出现。
- PF `global` 高但 `coverage` 低、`missing_energy` 高：需求强但 selected 覆盖不足，是当前最稳定的 high-loss 模式。
- RV 高/低要看层深；深层 `low RV + high PF` 更像 routing-visible 几何不足与 parameter-flow demand 之间的 mismatch。

这个解释把“PF 投影越高 loss 越大”的反常直觉改写为一个 MoE-specific 诊断：高 PF 不是信心，而是专家需求；真正决定 loss 的是这些需求是否被 sparse selected experts 覆盖。

## 11. 局限性

1. 本实验是相关分析，不能直接推出因果结论。高 missing_energy 与高 loss 相关，不等于 missing_energy 导致错误。
2. Haar baseline 只使用单个固定随机子空间，适合作 sanity check，但不能给出严格 null distribution 或 p-value。
3. token 之间不独立；脚本已使用 `seq_id` cluster bootstrap 和 group CV，但分布层面的结论仍应以 sequence 为采样单位理解。
4. `parameter_flow` calibration 与分析使用同一数据域，且当前元信息显示同为 WikiText-2 test。它是无监督几何校准，但若要检验跨域泛化，应在 train/heldout calibration 与独立 test 上复验。
5. 所有结果基于 `top_k=6`。不同 top-k、不同路由策略或不同专家数可能改变 selected coverage 与 missing_energy。
6. 当前 report 主要基于 subspace score，未同时比较 raw affinity、activation_centroid 或 token frequency/position 等潜在混杂因素。
7. Task 5 的反事实是整层 routing intervention，会同时改变该层所有 token 的后续 residual stream；它适合评估“直接替换路由策略”的整体效果，但不能完全等同于只修复单个 high-missing token 的局部因果干预。

## 12. 建议的下一步实验

1. 四指标联合回归：逐层拟合 `loss ~ global + selected + coverage + missing_energy`，并比较只用单指标、四指标、四指标交互项的 group-CV R2/AUROC。重点看 RV 浅层和 PF L19-L25 中，`missing_energy` 是否在控制 `global/selected/coverage` 后仍有独立贡献。
2. 早层 RV difficulty-detector 验证：只使用 L2-L12 RV 指标预测最终 token loss/correctness，并加入 token frequency、position、是否标点/数字、hidden norm、router entropy、top-1 margin、top-k probability mass 等控制变量。如果早层 RV global/missing 仍稳定有效，才可以更有把握称为 detector。
3. 覆盖质量分层分析：在固定 `global` 分位数内比较 high/low `coverage`，以及在固定 `coverage` 分位数内比较 high/low `selected`。这能区分“selected energy 大是因为 token 本身难”与“selected 真正覆盖了有用方向”。
4. 深层 PF selected 负相关机制检查：聚焦 L22-L25，分析 selected PF 转负是否来自少数 token 类型、低 coverage token、特定专家组合或 router confidence。若 selected 负相关只在 high-global/high-missing 子集出现，说明它更像有效覆盖信号；若跨子集都成立，则可能表示 selected PF 本身是易预测状态。
5. Task 5b 条件触发干预：只对 `low overlap + high PF missing + high router entropy/low margin` token 干预；在 router top12/top16/top24 候选内做 PF rerank，而不是从全 64 experts 直接选；测试 `keep_top3_plus_pf_tail`、`swap1/swap2`、`alpha_blend` 和 `token-local patch`。评价时同时报告 delta NLL、true-token logit、margin、entropy、KL 和负对照结果，区分“诊断信号强”与“可执行干预有效”。
6. 未覆盖方向干预：对 L19-L23 的 high PF missing token 做 hidden-state 投影干预，例如消融 `uncovered PF component`、增强 `selected PF component`、或把 uncovered component 映射到 selected PF span，观察 loss 和 true-token logit 变化方向。这个实验最直接检验 missing_energy 是干扰方向、未处理的有用需求，还是纯 difficulty marker。
7. Router-PF mismatch metric：显式构造 `PF_missing - RV_missing`、`PF_global - RV_global`、`high PF global + low RV global`、`high PF missing + low PF coverage` 等组合特征，比较它们对 loss/correctness 的预测是否优于单独 PF missing_energy。
8. Trajectory classifier：把 `early_z/mid_z/late_z/late_minus_early`、L11->L12 delta、L18->L19 delta、L19-L23 slope 等轨迹特征加入 group-CV，比较它们与单层 Task 1 指标的互补性。重点验证 RV `late_minus_early` 是否稳定优于单层 RV，PF L19 peak 是否补充 PF missing_energy。
9. 阶段性因果干预：围绕三个层段分别设计干预。L3-L8 测 early RV 是否真是 difficulty detector；L11-L12 测 PF difficulty axis 是否形成；L18-L19 测 PF demand 峰值是否可被抑制；L19-L23 测提高 selected coverage 是否降低 loss。
10. 轨迹聚类与失败类型分析：按 RV/PF trajectory 聚类 token，例如 `early high RV -> late high RV`、`early high RV -> late low RV`、`high PF L19 -> high missing L23` 等，检查不同簇对应的 token 类型、专家组合、router entropy、top-k margin 和错误模式。
11. 稳健性复验：多随机种子 Haar baseline、cross-split PF calibration、跨语料和跨模型复验。尤其要检查 L11-L12 作为 PF axis 形成点、L19 作为 PF demand 峰值层、L23 作为 missing-energy 后果层的划分是否稳定。

## 13. Task 6: PF/RV span reconstruction 路由干预

Task 6 的目标是验证：用 PF/RV prototype 做 span reconstruction（greedy OMP / exact）选出的 top-k experts，能否比 router top-k / row alignment top-k 更少破坏 loss，并在离线几何上保持更高覆盖。

### 13.1 离线几何现象

L19/L23 的离线覆盖结果显示三个稳定现象：

1. `pf_greedy_all64` 的 coverage 最高：L19 `0.751`、L23 `0.712`；对应 `coverage_gain_vs_router` 也最大（L19 `+0.294`，L23 `+0.317`）。
2. `pf_greedy_router16` 次之：L19/L23 coverage `0.665/0.614`，说明“先保留 router 候选集再做重构”虽然牺牲部分覆盖，但仍有明显几何收益。
3. `rv_greedy_router16` 与 router overlap 很高（L19/L23 为 `4.28/6`、`4.39/6`），但 coverage 几乎不涨（`+0.018/+0.020`），说明它更像“贴近原路由”的保守重排，而不是“补齐缺失方向”的方案。

结论：离线 coverage 与“接近原 router”是两种不同属性；前者以 PF-all64 最强，后者以 RV-router16 最强。

### 13.1.1 Task 6 每种 setting 的具体实现与效果对照

为便于直接判断效果，Task 6 实际落地的 setting 可拆成 3 个维度：

- `selector`（选哪些 experts）：
  - `pf_row_alignment` / `rv_row_alignment`：直接按 PF/RV row-alignment 取 top6（非重构）。
  - `pf_greedy_all64` / `rv_greedy_all64`：在 all64 专家范围做 greedy reconstruction，再取重构 top6。
  - `pf_greedy_router16` / `rv_greedy_router16`：先限制在 router top16 候选，再做 greedy reconstruction 取 top6。
- `intervention`（怎么改路由）：
  - `replace_selected_experts`：用 selector 产生的 top6 直接替换原 selected experts。
  - `keep_router_top3_plus_recon_tail`：保留原 router top3，仅重排/替换尾部 3 个专家（更保守）。
- `weight_policy`（新 mixture 权重）：
  - `router_logits_restricted_softmax`：在干预后的专家集合上，用原 router logits 做受限 softmax。
  - `ridge_alpha_pos_norm`：用 ridge 回归估计 alpha，负值截断后归一化。

六个 selector 的离线-在线对照（`task6_offline_summary.csv` + `task6_counterfactual_summary.csv`）：

| selector | 具体实现方式 | 离线 coverage (L19/L23) | 在线最优 mean `ΔNLL` (L19/L23) | 干预结果与结论 |
|---|---|---:|---:|---|
| `pf_greedy_all64` | PF 重构，候选 all64，诊断最强 | `0.751 / 0.712` | `0.0511 / 0.0671` | coverage 最高，但在线并非最稳；L23 对激进替换非常敏感（`replace + router_softmax = 0.2359`）。 |
| `pf_greedy_router16` | PF 重构，但限制在 router16 候选 | `0.665 / 0.614` | `0.0427 / 0.0612` | 在“保留可执行约束”下明显更稳健，是 PF 路线的最好折中。 |
| `pf_row_alignment` | PF row-alignment top6（非重构） | `0.625 / 0.544` | `0.0535 / 0.0595` | L23 最优 setting（`keep + ridge`），说明轻量对齐在深层更稳。 |
| `rv_greedy_all64` | RV 重构，候选 all64 | `0.529 / 0.513` | `0.0752 / 0.1799` | 在线风险显著偏高，尤其 L23；`replace + ridge` 达 `0.4987`，不适合部署。 |
| `rv_greedy_router16` | RV 重构，限制在 router16 | `0.250 / 0.261` | `0.0271 / 0.0633` | 虽然 coverage 增益小，但在线最稳（L19 全局最优），属于“最小扰动”首选。 |
| `rv_row_alignment` | RV row-alignment top6（非重构） | `0.449 / 0.438` | `0.0777 / 0.1808` | 比 RV-router16 明显更脆弱，特别是 L23；更像分析对照而非干预首选。 |

横向总结合论（用于快速决策）：

- 要“看机制/找错配”：优先 `pf_greedy_all64`（coverage 与 missing-reduction 信号最强）。
- 要“做稳健干预”：优先 `rv_greedy_router16` 或 `pf_greedy_router16/pf_row_alignment`，并采用 `keep_router_top3_plus_recon_tail`。
- 避免 `all64 + replace_selected_experts`，尤其在 L23；这是损伤放大最明显的组合簇。

### 13.2 Counterfactual forward 现象

整体（全 token）结果：

- L19 最优是 `rv_greedy_router16 + keep_router_top3_plus_recon_tail + ridge_alpha_pos_norm`，mean `ΔNLL=0.0271`，`frac(Δ<0)=0.450`。
- L23 最优簇集中在 PF/RV 的 router16 或 PF-row 方案，最小 mean `ΔNLL` 为 `0.0595`（`pf_row_alignment + keep + ridge`），其次 `0.0612/0.0633`（`pf_greedy_router16/rv_greedy_router16 + keep + ridge`）。
- 同一 selector 下，`keep_router_top3_plus_recon_tail` 普遍优于 `replace_selected_experts`；后者在 L23 常显著恶化（例如 `rv_greedy_all64 + replace + ridge` 达 `0.4987`）。
- L23 比 L19 对同类干预更脆弱：多数组合 mean `ΔNLL` 从 L19 的 `0.02-0.09` 扩大到 L23 的 `0.06-0.23`，极端可到 `0.49`。

结论：重构信号可用于“在原路由上加约束修正”，但不支持“重构 top-k 直接替换原路由”。

### 13.3 子组与风险分层现象

`task6_counterfactual_by_subgroup.csv` 的主要结论：

- `high_risk` 子集上，PF 的 keep+ridge 仍是相对稳健（如 L23 `pf_row_alignment` mean `ΔNLL=0.0592`），而 RV-all64/row 的替换式干预损伤极大（L23 约 `0.48-0.66`）。
- 按 loss quartile 分层，Q1 low-loss token 在保守方案下扰动很小（如 L19 `rv_greedy_router16 + keep + ridge` 约 `0.011`）；Q4 high-loss token 在激进替换下恶化最明显（如 L23 `rv_greedy_all64 + replace + ridge` 约 `0.660`）。
- 多数组合 `frac(Δ<0)` 仍低于 `0.5`（约 `0.39-0.47`），说明当前干预更多是“降低平均破坏”，而非产生净收益。

结论：Task 6 的最佳策略是“稳健性最小破坏”，不是“平均性能提升”。

### 13.4 Task 6 机制解释与总结合论

Task 6 与 Task 1/5 的关系可以统一为：

1. PF reconstruction 的高 coverage 继续证明了“高 loss token 确有未覆盖的专家方向”。
2. 但把这些方向硬替换进路由会破坏已训练的 mixture 与后续层分布，尤其在 L23。
3. 因而 reconstruction 更适合做 constrained reranking / tail augmentation（保留 router top3，再修正尾部），而不是 full replacement。
4. `rv_greedy_router16` 的优势在于“改动小、稳定性好”；`pf_greedy_all64` 的优势在于“诊断强、覆盖高”。两者对应“部署稳健性”与“机制诊断性”的不同目标。

后续建议沿两个方向推进：一是继续用 PF-all64 作为 mismatch 诊断信号；二是在推理干预中优先使用 router-anchored 的小步重排（top-m 候选内重排序、低 alpha blending、token-local patch），避免全集合替换。

### 13.5 学术写作导向的精选图与核心结论

为避免“全指标全作图”的信息噪声，Task 6 建议只保留下列 5 张关键图（已生成在 `task6/figures_key_findings/`），对应 5 个可直接写入论文主线的结论：

1. `keyfig1_tradeoff_offline_vs_online.png`（离线覆盖 vs 在线扰动）
   - 结论：离线 coverage 高并不等价于在线更稳健。`pf_greedy_all64` 在 L19/L23 coverage 最高（`0.751/0.712`），但在线 mean `ΔNLL` 并非最优。
   - 含义：必须把“几何可解释性”与“可执行稳定性”分开报告。

2. `keyfig2_keep_vs_replace.png`（keep vs replace）
   - 结论：`keep_router_top3_plus_recon_tail` 在两层都显著优于 `replace_selected_experts`。  
     L19 平均 mean `ΔNLL`: `0.0617` vs `0.1111`；L23: `0.1269` vs `0.2123`。
   - 含义：重构信号最适合做路由尾部修正，不适合整集合硬替换。

3. `keyfig3_candidate_range_effect.png`（router16 vs all64）
   - 结论：候选受限（`router16`）显著更安全。  
     L19 平均 mean `ΔNLL`: `0.0499`（router16）vs `0.1046`（all64）；L23: `0.0874` vs `0.2107`。
   - 含义：保留 router 可执行约束是稳定性的关键。

4. `keyfig4_top8_configs_each_layer.png`（每层最稳健配置）
   - 结论：最优配置都集中在“受限候选 + keep”簇。  
     L19 最优：`rv_greedy_router16 + keep + ridge`，mean `ΔNLL=0.0271`；  
     L23 最优：`pf_row_alignment + keep + ridge`，mean `ΔNLL=0.0595`。
   - 含义：L23 依然更脆弱，但可通过保守策略将损伤控制在低区间。

5. `keyfig5_subgroup_amplification_q4_minus_q1.png`（分层放大效应）
   - 结论：高 loss 子组的干预损伤放大在 L23 更明显；`high_risk/overall` 的 mean 比率 L19 为 `1.065`，L23 为 `1.337`。
   - 含义：L23 是更强的风险放大层，应该作为干预评估的主报告层。

可写入正文的精炼总结（建议直接采用）：

- Task 6 的主结论不是“重构提升平均性能”，而是“在不破坏模型的前提下最小化干预代价”。  
- 最稳定的策略始终是 **router-anchored**：受限候选（router16）+ keep-top3-tail 修正。  
- `all64` 与替换式干预虽然在离线几何上更“强”，但在线前向风险显著更高，尤其在 L23。  
- 因此，PF-all64 适合作为诊断信号；部署时应优先保守重排，而非全量替换。

### 13.6 选择性干预 Gate：三段规则 -> 可学习 Gate -> Conformal 风险控制

针对“只在更可能受益 token 上触发干预”的问题，补充了一组 token-level selective gate 实验。核心目标是最大化 `improved_frac = P(delta_loss < 0 | gate=1)`，同时监控副作用（`mean_delta_loss`、`flip_to_wrong_rate`、`trigger_rate`）。

实验输入与实现文件：

- 数据：`task6_counterfactual_samplewise.csv` + `task6/offline/shard_*.parquet`。
- 固定配置（每层 best config）：
  - L19：`rv_greedy_router16 + keep_router_top3_plus_recon_tail + ridge_alpha_pos_norm`
  - L23：`pf_row_alignment + keep_router_top3_plus_recon_tail + ridge_alpha_pos_norm`
- 切分：按 `seq_id` 做 `train/val/test = 60/20/20`。
- 结果文件：
  - `task6_gate_rule_grid_results.csv`
  - `task6_gate_rule_best_thresholds.csv`
  - `task6_gate_rule_test_eval.csv`
  - `task6_gate_learned_metrics.csv`
  - `task6_gate_learned_calibration.csv`
  - `task6_gate_conformal_thresholds.csv`
  - `task6_gate_conformal_test_eval.csv`
  - `task6_gate_summary.txt`
- 图：
  - `figures_selective_gate/rule_risk_coverage_L19.png`
  - `figures_selective_gate/rule_risk_coverage_L23.png`
  - `figures_selective_gate/learned_gate_pr_curve_L19.png`
  - `figures_selective_gate/learned_gate_pr_curve_L23.png`
  - `figures_selective_gate/learned_gate_risk_coverage_L19.png`
  - `figures_selective_gate/learned_gate_risk_coverage_L23.png`

#### 13.6.1 三段规则（可解释硬规则）

规则骨架（每层独立阈值网格搜索）：

- `overlap_with_router_topk >= t_overlap`（安全门）
- `loss_base >= t_loss`（收益门）
- `t_cov_low <= coverage <= t_cov_high`（去掉几何极端）

Test 结果（按 `improved_frac` 最优阈值）：

- L19：`trigger_rate=6.28%`，`improved_frac=0.451`，`mean_delta_loss=+0.0597`，`flip_to_wrong_rate=0.0`
- L23：`trigger_rate=0.16%`，`improved_frac=0.538`，`mean_delta_loss=-0.1060`，`flip_to_wrong_rate=0.0`

解读：三段规则可解释性强，但容易出现“极低触发率下的偶然最优”（L23 仅 13 个 token 被触发）；需要引入最小覆盖约束（如 `trigger_rate >= 5%`）避免阈值退化。

#### 13.6.2 可学习 Gate（Logistic + Isotonic）

特征：`loss_base, coverage, overlap_with_router_topk, missing, coverage_gain_vs_router, gate_entropy`。  
流程：在 train 训练 logistic，在 val 做 isotonic 校准与阈值选择，再在 test 一次性评估。

Test 结果：

- L19：`trigger_rate=27.79%`，`improved_frac=0.484`，`mean_delta_loss=+0.0202`，`flip_to_wrong_rate=0.00445`
- L23：`trigger_rate=8.96%`，`improved_frac=0.513`，`mean_delta_loss=-0.0218`，`flip_to_wrong_rate=0.00552`

解读：相比三段规则，learned gate 在覆盖率-收益权衡上更稳健：L23 能在接近 9% 触发率下保持负 `mean_delta_loss`；L19 虽仍为正，但损伤显著低于“全量触发”的 `+0.0271`。

#### 13.6.3 Conformal 风险控制（选择性风险上界）

使用 calibration split 上的经验 harm rate（`P(delta_loss>0 | gate=1)`）及 Hoeffding 上界选阈值，并在 test 验证。

Test 结果：

- L19：`trigger_rate=2.66%`，`improved_frac=0.665`，`mean_delta_loss=-0.0547`，`harm_rate_test=0.335`
- L23：`trigger_rate=12.06%`，`improved_frac=0.501`，`mean_delta_loss=-0.0114`，`harm_rate_test=0.499`

解读：conformal 版本给出了更“保守可信”的负 `mean_delta_loss` 工作点，尤其适合高风险部署场景；代价是 L19 触发率下降明显。

#### 13.6.4 综合结论（选择性干预视角）

1. “全量干预”不是最优策略；通过 token-level selective gate 可以把均值损伤从正区间拉回接近 0 或负区间。  
2. 纯规则法可解释但脆弱；若不加最小覆盖约束，容易过拟合到极低触发率。  
3. 轻量 learned gate 在覆盖率与收益间更平衡，是当前最推荐的第一阶段上线方案。  
4. conformal 风险控制适合作为第二阶段保障层：为“何时干预”提供显式风险边界，而不是只凭经验阈值。  

## 14. 结论

本实验最有价值的发现是：MoE token 难度与专家参数流子空间的未覆盖能量强相关，而且这个信号有清楚的深度动态。深层 `parameter_flow` global alignment 越强、selected top-6 coverage 越低、missing_energy 越高，token 越可能 loss 高或预测错误。Task 5 进一步说明，这种覆盖不足对应具体 expert-id 错位：L23 实际 router top-6 与 PF row-alignment top-6 平均只重合 `0.811/6`，高 loss token 明显集中在 overlap=0/1。但反事实也说明 PF alignment top-k 不能直接替代 router top-k，替换式干预会提高 loss；它更适合作为错配诊断信号，而不是直接路由规则。与此同时，`router_visible` 提供的是阶段性不同的信息：早层高 RV 像困难/路由压力信号，后层高 RV 像可路由/正确信号；RV 的 early-to-late 迁移方向本身比许多单层 RV 指标更有预测力。新增的选择性 gate 实验进一步表明：即使单次干预平均收益有限，也可以通过“只在部分 token 上触发”显著改善收益-风险权衡。

Task 6 进一步收紧了干预结论：即便 reconstruction 在离线几何上显著提高 coverage，在线前向的最优策略依然是“保留 router 主体 + 重排尾部”，而非硬替换 selected experts。L19 可以做到较小扰动（最优 mean `ΔNLL=0.0271`），L23 则对替换更敏感，显示深层路由-表示耦合更强。因此，后续如果要设计 MoE 路由诊断或干预，不应只看 router score 或 selected expert id，而应同时监控三类信号：早层 RV difficulty/routing-pressure、L19 附近 PF demand peak、L23 附近 PF coverage/missing_energy，并采用 router-anchored 的小步约束干预而非全量替换。
