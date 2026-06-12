# Numina Math Evaluation for MoE Models

基于 AI-MO Numina 竞赛第一名方案的数学推理评估工具，使用 **SC-TIR (Self-Consistency with Tool-Integrated Reasoning)** 算法。

## 评估原理

### SC-TIR 算法流程

```
问题输入
  ├─> 生成 M 个候选推理轨迹 (width)
  │   ├─> 每个轨迹进行 N 轮生成 (depth)
  │   │   ├─> 生成 Python 代码
  │   │   ├─> 执行代码获取输出
  │   │   └─> 将输出追加到上下文
  │   └─> 从 \boxed{} 提取答案
  └─> 多数投票选择最终答案
```

### 关键特性

1. **多候选生成 (num_samples)**: 对同一问题生成多个独立的推理轨迹
2. **多轮迭代 (num_generations)**: 每个轨迹进行多轮代码生成-执行循环
3. **工具集成**: 通过 Python REPL 执行数学计算
4. **失败重启 (restart_on_fail)**: 代码生成失败时重新生成
5. **多数投票**: 对所有候选答案投票，选择最频繁答案

### 评估指标

- **准确率 (Accuracy)**: `正确数 / 总问题数`
- 答案自动模 1000 处理（竞赛要求）
- 提供候选答案统计信息

## 使用方法

### 1. 安装依赖

```bash
pip install -r numina_eval_requirements.txt
```

### 2. 评估 MoE 模型

**基础使用**:

```bash
python run_numina_eval.py \
    --model_id /path/to/your/moe/model \
    --validation_set AI-MO/aimo-validation-amc \
    --output_file results.json
```

**完整参数**:

```bash
python run_numina_eval.py \
    --model_id /path/to/your/moe/model \
    --num_samples 48 \
    --num_generations 4 \
    --temperature 0.8 \
    --max_new_tokens 2048 \
    --validation_set AI-MO/aimo-validation-amc \
    --max_samples 100 \
    --tensor_parallel_size 4 \
    --output_file results.json
```

### 3. 可用验证集

- `AI-MO/aimo-validation-amc`: AMC (American Mathematics Competition)
- `AI-MO/aimo-validation-aime`: AIME (American Invitational Mathematics Examination)
- `AI-MO/aimo-validation-math-level-4`: MATH Level 4
- `AI-MO/aimo-validation-math-level-5`: MATH Level 5

### 4. Python API 使用

```python
from numina_eval import NuminaEvalConfig, NuminaEvaluator
from transformers import set_seed

# 配置
config = NuminaEvalConfig(
    model_id="/path/to/your/moe/model",
    num_samples=48,          # 候选数量（宽度）
    num_generations=4,       # 生成步数（深度）
    restart_on_fail=True,    # 失败时重启
    temperature=0.8,
    max_new_tokens=2048,
    validation_set="AI-MO/aimo-validation-amc",
    max_samples=10,          # None = 全部样本
)

set_seed(42)

# 评估
evaluator = NuminaEvaluator(config)
results = evaluator.evaluate_dataset()

print(f"准确率: {results['accuracy']*100:.2f}%")
print(f"正确数: {results['correct']}/{results['total']}")
```

**评估单个问题**:

```python
result = evaluator.evaluate_problem(
    problem_text="Solve for x: 2x + 3 = 7",
    problem_id="test_1"
)

print(f"答案: {result['answer']}")
print(f"候选答案: {result['candidates']}")
print(f"有效答案: {result['filtered']}")
```

## 参数说明

### SC-TIR 参数

- `num_samples` (default: 48): 候选轨迹数量（宽度）
  - 越大越鲁棒，但计算成本更高
  - 推荐: 16-64
  
- `num_generations` (default: 4): 每个轨迹的生成步数（深度）
  - 越大支持更长推理链，但可能累积错误
  - 推荐: 3-5

- `restart_on_fail` (default: True): 代码生成失败时重启
  - True: 更鲁棒，但可能浪费计算
  - False: 更快，但成功率可能降低

### 采样参数

- `temperature` (default: 0.8): 采样温度
  - 较高值增加多样性，有利于多数投票
  - 推荐: 0.7-0.9

- `max_new_tokens` (default: 2048): 最大生成长度
  - 需要足够长以生成完整推理链
  - 推荐: 1024-2048

### 运行时参数

- `tensor_parallel_size`: GPU 并行数（None = 全部 GPU）
- `quantization`: 量化方法（"gptq", "awq", None）
- `max_samples`: 评估样本数（None = 全部）

## 输出格式

评估结果保存为 JSON:

```json
{
  "config": { ... },
  "accuracy": 0.85,
  "correct": 85,
  "total": 100,
  "results": [
    {
      "problem_id": "problem_0",
      "candidates": ["42", "42", "41", ...],
      "filtered": [42, 42, 41, ...],
      "answer": 42,
      "ground_truth": 42,
      "correct": true,
      "num_candidates": 48,
      "num_valid": 45
    },
    ...
  ]
}
```

## 性能优化建议

1. **使用量化模型**: GPTQ/AWQ 量化可显著降低显存占用
2. **调整 batch size**: `generate_batched` 中的 `batch_size=128`
3. **减少候选数**: 降低 `num_samples` 牺牲少量准确率换取速度
4. **使用多 GPU**: 通过 `tensor_parallel_size` 并行推理

## 与原始 Kaggle 方案的差异

1. **模型独立**: 支持任意 vLLM 兼容的 MoE 模型
2. **简化接口**: 提供命令行和 Python API
3. **结果保存**: 自动保存详细评估结果
4. **灵活配置**: 支持部分数据集评估和参数调优

## 注意事项

1. **模型格式**: 模型需要支持 chat template（`apply_chat_template`）
2. **代码格式**: 模型应生成 ToRA 格式的代码块 (```python ... ```)
3. **答案格式**: 模型应在 `\boxed{}` 中输出最终答案
4. **显存需求**: 7B 模型约需 16GB+，13B 需 32GB+（fp16）

## 相关资源

- Numina 竞赛: https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize
- SC-TIR 论文: https://arxiv.org/abs/2203.11171
- 原始方案: https://github.com/AI-MO/aimo-progress-prize
- Numina 数据集: https://huggingface.co/AI-MO
