# Reconstruction Router：训练期重建路由（可插拔）实现与使用

把主流 MoE 路由的「点积 top-k 对齐」`softmax(R·x) → top-k` 换成**重建路由**：选一组专家使其 prototype span 对 token hidden state 的重建能量最大，并用 ridge 重建系数作为可微门控权重。作为**与损失算法正交的插件**，可与 AuxLoss / LossFree 等组合。

实现文件：
- `Model/ds_v2_lite/recon_router.py`：路由核心（选择 + 门控）。
- `Scripts/Train/batch_train.py`：`_auxloss_moe_forward` / `_lossfree_moe_forward` 按 `_router_mode` 分支；`apply_custom_routing` 挂插件；LoRA 后解冻路由 prototype。
- `config/DeepSeekV2Lite_AuxLoss_Recon.yaml`、`config/DeepSeekV2Lite_LossFree_Recon.yaml`。
- `Scripts/train_common.sh`：`AuxLoss_Recon` / `LossFree_Recon` 的 config 与 tag 映射。

---

## 1. 算法

记某 MoE 层有 E 个 routed expert，hidden dim D，top_k=k。prototype 矩阵 `P∈R^{E×D}`（行 L2 归一化），`c = P x∈R^E`，`G = P Pᵀ∈R^{E×E}`。

- **选择（硬、不可微，`no_grad`）**：贪心 OMP 近似
  `S* = argmax_{|S|=k} c_Sᵀ (G_SS+λI)⁻¹ c_S`
  每步选对当前 selected-span 残差新增解释量最大的专家（去冗余，区别于逐专家 `top-k(c_i²)` 对齐）。
- **门控权重（可微）**：`α = (G_SS+λI)⁻¹ c_S`，`ReLU` 后归一化为 gate 权重。梯度经 `α` 回传到 `P`（rv_trained 变体）与 `x`。选择本身不可微，与标准 MoE 一致。

对齐 baseline（`topk_alignment`）：`α_i ∝ c_i²` 的逐专家排序，即原点积门控。

两种 prototype 变体：
- `rv_trained`：`P = normalize(gate.weight)`，即被训练的路由矩阵 R。梯度训练路由。
- `batch_pf`：`P = normalize(EMA buffer)`，用激活 token 在线 EMA 更新（无梯度到 P，仅 `x` 得梯度）。见 §4 定义说明。

---

## 2. 插件设计（与损失正交）

损失 forward 统一按 `moe._router_mode` 分支：
- `topk_alignment`：原路径不变。
- `reconstruction`：调用 `route_reconstruction(moe, h_flat)`，返回 `(topk_idx, topk_weight, scores, router_logits)`，与既有 forward 消费的元组一致 → 直接接入 `_run_experts_train` 与损失项。

损失项仍取 `scores = softmax(R·x)`：
- AuxLoss：`_switch_aux_loss` 用**重建选中的** `topk_idx` 计数 + `scores`，因此负载均衡损失约束的是重建路由。
- LossFree：bias 更新用重建选中的计数。

启用方式（二选一）：
- `model_type` 以 `_Recon` 结尾（如 `DeepSeekV2_AuxLoss_Recon`），或
- `model_config.router_mode: reconstruction`。

`rv_trained` 变体：PEFT/LoRA 会冻结非 LoRA 参数，`_unfreeze_recon_router_params` 在 `get_peft_model` 后重新解冻 `gate.weight`，否则「训练路由」是空操作。

配置字段（`model_config`）：`router_mode`、`recon_prototype`(rv_trained|batch_pf)、`recon_candidate`(all|router_topm)、`recon_topm`、`recon_ridge`、`recon_pf_ema`。

---

## 3. LossFree + Recon：为何用 `recon_candidate=router_topm`

标准 LossFree 的均衡机制：每专家维护 `expert_bias`，在 top-k **选择**前把 bias 加到 router score 上（把 token 往欠载专家推），门控权重用原始 score，bias 不进梯度，训练后按负载计数更新。**bias 的唯一作用点是「逐专家 score 排序的选择」**。

重建路由的选择不是逐专家 score 排序，而是集合级 span 优化（greedy OMP）。若在全 64 专家上直接做重建，**bias 没有作用点，LossFree 的均衡机制失效**。

解决：`recon_candidate=router_topm`。候选池由 `top-m(router_logits + bias)` 决定，重建只在这 m 个候选内选最终 k 个。于是 bias 通过**候选集成员资格**生效——欠载专家被 bias 抬进候选池，重建再在偏置后的池内选集。bias 更新仍来自重建选中计数。这就是「loss-free bias 在候选阶段生效」。

### LossFree（+Recon）的限制
- **bias 只影响候选成员资格，不影响池内排序**：比原版（bias 直接重排全部专家）更粗。`m` 越大越弱；`m=E` 时 bias 几乎无效，故必须 `m<E`（默认 16）。
- 池内由重建决定，若重建强烈偏好某些专家，均衡可能不足，可能需要更大 `lfb_update_rate`。
- 无 aux loss，均衡完全依赖 bias 动力学，训练早期可能不均衡；`sign` 更新规则是启发式。
- `expert_bias` 为 buffer、按 rank 本地计数更新（与原版 LossFree 一致），多卡下各 rank 独立、不做 all-reduce。

对照：AuxLoss+Recon 用 `recon_candidate=all` 即可，因为 aux loss 基于梯度、用重建选中计数计算，与候选范围无关，全 64 专家上仍能均衡。

---

## 4. batch_pf 当前实现 ≠ parameter_flow（重要）

参考 `Docs/2026-07-01-parameter-flow-expert-prototype.md`：真正的 **parameter_flow (PF)** 定义为
`row_e = normalize( mean_{t∈T_e} silu(gate_proj(h_t)) @ W_gate_e )`
——经专家 `gate_proj` 权重、含 silu 非线性、再映回 hidden 空间。

**当前 `recon_router.py` 的 `batch_pf` 不是 PF**：`_update_pf` 直接对「路由到该专家的 token 的 hidden state h」做 EMA：
`pf_e ← ema·pf_e + (1-ema)·mean(h | routed to e)`
（bootstrap 用 `normalize(gate.weight)` 初始化）。

即当前实现是 **activation_centroid 的 EMA**（「专家实际收到的输入均值方向」），对应参考文档的**方案 B**，**不是**方案 A 的 PF。区别：
- 不含 silu 非线性；
- 不经 `gate_proj` 权重映射（线性部分 PF 是 `mean(h)·(WᵀW)`，非恒等）；
- 聚合上用硬命中等权（这点与 PF 的 top-k 硬计数一致）。

若要与 Investigation 几何实验的 PF 严格一致，应改为方案 A：EMA 累积 `mean(silu(gate_proj(h)))`，每 N 步用**当前** `W_gate` 重算 `row_e = normalize(act_ema @ W_gate)`。当前变体命名为 `batch_pf` 但语义是 centroid，后续如需真 PF 需扩展。

注：本次提交的两个作业均为 `rv_trained`，不涉及该 centroid/PF 差异。

---

## 5. 计算开销（D=2048,E=64,k=6,L=26 MoE 层，每 micro-batch T token）

- 路由 `c=Pᵀx`：`T·E·D`（两法都要）。
- 专家 FFN（主导）：`k·3·D·D_moe·T`（≈路由 matmul 的百倍）。
- 贪心 OMP（候选 M，k 步，`no_grad`）：`≈15·T·M·D`；M=64 约占专家 FFN 的 ~3.8%，M=16 约 ~1%。
- ridge α 求解（进图）：batched T 个 k×k，FLOPs 可忽略。
- batch_pf EMA：`O(T·k·D)`，可忽略。

真正瓶颈是 k 步串行选择的小算子与 OMP 中间量显存（`q_basis [T,k,D]`）。缓解：选择 `no_grad`、只对选中集重算可微 α、候选限 `router_topm`。NPU 上 `torch.linalg.solve` 在 α 求解处有 CPU fallback（`recon_router._solve`）。

---

## 6. 使用

本地训练（train_dist 全链路：SFT→LoRA merge→benchmark）：
```bash
# AuxLoss + Recon
ALGO=DeepSeekV2_AuxLoss_Recon bash Scripts/train_dist.sh --datasets numina --aspect math
# LossFree + Recon
ALGO=DeepSeekV2_LossFree_Recon bash Scripts/train_dist.sh --datasets numina --aspect math
```

ModelArts 提交：
```bash
cd submit_training
ALGO=DeepSeekV2_AuxLoss_Recon  bash run_training_train_dist.sh --datasets numina --algo DeepSeekV2_AuxLoss_Recon  --aspect math
ALGO=DeepSeekV2_LossFree_Recon bash run_training_train_dist.sh --datasets numina --algo DeepSeekV2_LossFree_Recon --aspect math --no-upload --no-upload-model
```

已提交作业：
- `AFBM-v2l-d-numina-a-deepseekv2_auxloss_recon-e-math-c`  ID `03f93dba-5a70-4d4a-914d-42aa612de42f`
- `AFBM-v2l-d-numina-a-deepseekv2_lossfree_recon-e-math`   ID `5128d5c8-c1cc-47da-b314-ab2daea87326`

对照 baseline：`ALGO=DeepSeekV2_AuxLoss` / `DeepSeekV2_LossFree`（即 `topk_alignment`，路由冻结）。

消融（`--set`）：`model_config.recon_candidate=router_topm`、`model_config.recon_topm=12`、`model_config.recon_ridge=1e-3`、`model_config.recon_prototype=batch_pf`。
