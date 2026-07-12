# InternVL3_5-8B 模型架构说明

本文档整理了 `/home/ma-user/work/cxw/model_ckpt/InternVL3_5-8B` 的模型结构、attention 分布、以及核心矩阵维度。

## 1. 顶层结构

```text
InternVLChatModel
├── vision_model: InternVisionModel
├── language_model: Qwen3ForCausalLM
└── mlp1: 图像特征投影层
```

这是一个多模态组合模型，不是 cross-attention 结构。图像先经过视觉编码器，再通过投影层对齐到语言模型维度，最后由语言模型完成生成。

---

## 2. 配置摘要

### 视觉分支

- `image_size = 448`
- `patch_size = 14`
- `hidden_size = 1024`
- `num_hidden_layers = 24`
- `num_attention_heads = 16`
- `intermediate_size = 4096`
- `use_flash_attn = true`

### 语言分支

- `hidden_size = 4096`
- `num_hidden_layers = 36`
- `num_attention_heads = 32`
- `num_key_value_heads = 8`
- `intermediate_size = 12288`
- `head_dim = 128`
- `vocab_size = 151936`

### 跨模态投影

- `downsample_ratio = 0.5`
- `mlp1` 输入维度：`1024 * (1 / 0.5)^2 = 4096`
- `mlp1` 输出维度：`4096`

---

## 3. 视觉分支逐层结构

### 3.1 Embedding 层

```text
InternVisionEmbeddings
├── patch_embedding: Conv2d(3 -> 1024, kernel_size=14, stride=14)
├── class_embedding: (1, 1, 1024)
└── position_embedding: (1, 1025, 1024)
```

输入 `448 x 448` 图像后：

- patch 数量 = `(448 / 14)^2 = 32^2 = 1024`
- 加上 `class token` 后序列长度 = `1025`

### 3.2 Encoder 层

视觉塔一共 **24 层**，每层都是一个 Transformer encoder block：

```text
InternVisionEncoderLayer
├── layer_norm1
├── attention: InternAttention
│   ├── qkv: Linear(1024 -> 3072)
│   └── proj: Linear(1024 -> 1024)
├── drop_path
├── layer_norm2
├── mlp
│   ├── fc1: Linear(1024 -> 4096)
│   ├── activation: GELU
│   └── fc2: Linear(4096 -> 1024)
└── drop_path
```

### 3.3 视觉分支的 attention

视觉分支里有 **24 个 self-attention 层**，每层一个 attention。

参数与张量形状：

- `hidden_size = 1024`
- `num_heads = 16`
- `head_dim = 1024 / 16 = 64`
- `qkv` 线性层：`1024 -> 3072`
- attention 计算时：
  - `q`: `(B, 16, N, 64)`
  - `k`: `(B, 16, N, 64)`
  - `v`: `(B, 16, N, 64)`
- attention 输出投影：`1024 -> 1024`

### 3.4 视觉分支的 MLP

每层 MLP：

- `fc1: 1024 -> 4096`
- `fc2: 4096 -> 1024`

---

## 4. 语言分支逐层结构

语言模型是 `Qwen3ForCausalLM`，一共 **36 层 decoder block**。

```text
Qwen3ForCausalLM
├── tok_embeddings: Embedding(151936, 4096)
├── 36 × decoder layer
│   ├── input_rmsnorm
│   ├── self_attention
│   │   ├── q_proj: Linear(4096 -> 4096)
│   │   ├── k_proj: Linear(4096 -> 1024)
│   │   ├── v_proj: Linear(4096 -> 1024)
│   │   └── o_proj: Linear(4096 -> 4096)
│   ├── post_attention_rmsnorm
│   ├── mlp
│   │   ├── up_proj: Linear(4096 -> 12288)
│   │   ├── gate_proj: Linear(4096 -> 12288)
│   │   └── down_proj: Linear(12288 -> 4096)
│   └── residual connections
└── final_norm / lm_head
```

### 4.1 语言分支的 attention

语言分支里有 **36 个 causal self-attention 层**。

这是 **GQA** 风格，不是标准全量头数一一对应的 attention：

- `num_attention_heads = 32`
- `num_key_value_heads = 8`
- `head_dim = 128`

所以：

- `q_proj: 4096 -> 4096`
- `k_proj: 4096 -> 1024`
- `v_proj: 4096 -> 1024`
- `o_proj: 4096 -> 4096`

对应的张量形状：

- `q`: `(B, 32, T, 128)`
- `k`: `(B, 8, T, 128)`
- `v`: `(B, 8, T, 128)`

### 4.2 语言分支的 MLP

每层 MLP：

- `up_proj: 4096 -> 12288`
- `gate_proj: 4096 -> 12288`
- `down_proj: 12288 -> 4096`

---

## 5. 跨模态对齐层 `mlp1`

`mlp1` 是视觉特征到语言维度的投影层：

```text
mlp1
├── LayerNorm(4096)
├── Linear(4096 -> 4096)
├── GELU
└── Linear(4096 -> 4096)
```

这里的输入 4096 来自：

- 视觉 hidden size = `1024`
- `downsample_ratio = 0.5`
- pixel shuffle 后通道扩展为 `1024 * 4 = 4096`

所以：

- `mlp1` 输入：`(B, N, 4096)`
- `mlp1` 输出：`(B, N, 4096)`

---

## 6. Attention 层总览

### 视觉分支

- attention 层数：`24`
- 类型：`self-attention`
- 每层矩阵：
  - `qkv: 1024 -> 3072`
  - `proj: 1024 -> 1024`

### 语言分支

- attention 层数：`36`
- 类型：`causal self-attention`
- 每层矩阵：
  - `q_proj: 4096 -> 4096`
  - `k_proj: 4096 -> 1024`
  - `v_proj: 4096 -> 1024`
  - `o_proj: 4096 -> 4096`

### 合计

- 总 attention 层数：`24 + 36 = 60`
- 无 cross-attention 层

---

## 7. 一句话总结

这个 checkpoint 的结构可以概括为：

- 前端：24 层 ViT 视觉编码器，`1024` hidden，`16` heads
- 中间：`mlp1` 将视觉特征映射到 `4096`
- 后端：36 层 Qwen3 decoder，`4096` hidden，`32` query heads，`8` kv heads

如果需要进一步排成“第 0 层到第 23 层 / 第 0 层到第 35 层”的编号表，也可以继续细化。

---

## 8. SVD 验证层的实用性建议

如果目标是验证一个 SVD 分解的快速算法，建议按“推理加速”和“低秩压缩保精度”两条线分别看：

### 8.1 面向推理加速

优先验证这些矩阵：

1. `Qwen3` 的 `q_proj / o_proj / up_proj / down_proj`
2. `InternVisionModel` 的 `qkv / proj / fc1 / fc2`

原因是这些矩阵更大、层数更多，分解后最容易在 FLOPs、显存和端到端速度上看到收益。

### 8.2 面向低秩压缩保精度

优先验证这些矩阵：

1. `Qwen3` 的 `o_proj / up_proj / down_proj`
2. `InternVisionModel` 的 `proj / fc1 / fc2`
3. 最后再看 `q_proj / k_proj / v_proj`

原因是 `q/k/v` 更敏感，尤其 `q_proj` 往往更容易影响注意力分布；而 `o_proj` 和 MLP 层一般更适合先做低秩近似。

### 8.3 推荐的实验顺序

如果只做一轮最小验证，我建议：

1. `Qwen3 up_proj`
2. `Qwen3 down_proj`
3. `Qwen3 o_proj`
4. `InternVisionModel fc1/fc2`

如果你要验证“从浅到深”的稳定性，可以选语言模型的三个层位：

- 浅层：`layer 0`
- 中层：`layer 17`
- 深层：`layer 35`

并对每层的以下四类矩阵做 SVD：

- `q_proj`
- `o_proj`
- `up_proj`
- `down_proj`

这组切分足够覆盖：

- attention 的输入投影
- attention 的输出投影
- MLP 的上投影和下投影
- 浅/中/深层的分布差异
