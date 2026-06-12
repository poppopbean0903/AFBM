# Numina 评估方法深度分析

## 1. 核心算法：SC-TIR

### 1.1 算法原理

**SC-TIR (Self-Consistency with Tool-Integrated Reasoning)** 是对传统 Self-Consistency 的扩展：

**传统 Self-Consistency**:
```
问题 -> 生成 N 个答案 -> 多数投票 -> 最终答案
```

**SC-TIR**:
```
问题 
  -> 生成 M×N 个推理轨迹（M 宽度 × N 深度）
     每步: 生成代码 -> 执行代码 -> 将输出追加到上下文
  -> 提取答案
  -> 多数投票 
  -> 最终答案
```

### 1.2 关键优势

1. **工具集成**: 通过 Python REPL 执行精确数学计算
2. **多轮推理**: 支持复杂的多步推理链
3. **自我纠错**: 代码执行结果作为反馈，帮助模型自我修正
4. **鲁棒性**: 多数投票减少单次采样的随机性

### 1.3 参数影响

| 参数 | 作用 | 计算成本 | 准确率影响 |
|------|------|----------|-----------|
| `num_samples` (M) | 候选轨迹数量 | 线性增长 | 显著提升 |
| `num_generations` (N) | 推理深度 | 线性增长 | 中等提升 |
| `temperature` | 采样多样性 | 无影响 | 影响投票效果 |

**推荐配置**:
- 快速测试: `M=16, N=3`
- 标准评估: `M=48, N=4`
- 高精度: `M=64, N=6`

## 2. 评估流程详解

### 2.1 输入处理

```python
# 1. 应用 chat template
messages = [{"role": "user", "content": problem_text}]
prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)

# 2. 复制 M 次作为批次
batch = [prompt] * num_samples
```

### 2.2 生成-执行循环

```python
for step in range(num_generations):
    # 生成直到 ```output\n
    completions = vllm.generate(batch, stop=["```output\n"])
    
    # 执行最后一个代码块
    for i, completion in enumerate(completions):
        code = extract_last_code_block(completion)
        result = execute_python(code)
        batch[i] = completion + f"{result}\n```"
```

### 2.3 答案提取

```python
# 从 \boxed{} 提取答案
def extract_answer(text):
    # 1. 找到最后一个 \boxed{...}
    idx = text.rfind("\\boxed")
    # 2. 匹配大括号
    answer = extract_braces(text[idx:])
    # 3. 规范化
    answer = normalize(answer)
    return answer
```

**规范化步骤**:
1. 移除空格、单位、描述性文本
2. 统一 LaTeX 格式
3. 提取数值部分
4. 转换为整数并模 1000

### 2.4 多数投票

```python
def majority_vote(candidates):
    # 1. 过滤无效答案
    valid = [int(c) % 1000 for c in candidates if is_numeric(c)]
    # 2. 计数
    counter = Counter(valid)
    # 3. 返回最频繁答案
    return counter.most_common(1)[0][0]
```

## 3. 代码执行机制

### 3.1 Python REPL

```python
class PythonREPL:
    def __call__(self, code):
        # 1. 添加导入
        code = "import math\nimport numpy as np\nimport sympy as sp\n" + code
        
        # 2. 自动添加 print
        if "print(" not in last_line:
            last_line = "print(" + last_line + ")"
        
        # 3. 执行（带超时）
        with timeout(5):
            result = subprocess.run(["python3", temp_file], 
                                   capture_output=True, timeout=5)
        
        return success, output
```

### 3.2 安全限制

- 禁止 `subprocess`、`venv` 等危险库
- 5 秒超时限制
- 沙箱化执行（临时文件）

### 3.3 错误处理

```python
if not success:
    if restart_on_fail:
        # 重新从原始 prompt 生成
        sample["gen_texts"] = sample["text"]
    else:
        # 标记为失败并剪枝
        sample["should_prune"] = True
```

## 4. 评估指标

### 4.1 主要指标

**准确率 (Accuracy)**:
```
Accuracy = Correct / Total
```

其中答案需满足: `predicted_answer % 1000 == ground_truth % 1000`

### 4.2 辅助指标

1. **候选生成率**: `num_valid_candidates / num_total_candidates`
   - 衡量模型生成有效答案的能力
   
2. **投票一致性**: `majority_count / total_valid_count`
   - 衡量答案的确定性
   
3. **代码执行成功率**: `successful_executions / total_attempts`
   - 衡量代码质量

### 4.3 完整评估输出

```json
{
  "problem_id": "amc_001",
  "candidates": ["42", "42", "41", "42", ...],  // 原始候选
  "filtered": [42, 42, 41, 42, ...],             // 过滤后
  "answer": 42,                                  // 最终答案
  "ground_truth": 42,                            // 真实答案
  "correct": true,                               // 是否正确
  "num_candidates": 48,                          // 总候选数
  "num_valid": 45,                               // 有效候选数
  "vote_ratio": 0.73                            // 投票比例
}
```

## 5. 数据集对比

| 数据集 | 难度 | 问题数 | 推荐配置 | 预期准确率 |
|--------|------|--------|----------|-----------|
| **AMC** | 简单 | ~100 | M=48, N=4 | 70-80% |
| **AIME** | 中等 | ~100 | M=64, N=5 | 40-60% |
| **MATH-4** | 中等 | ~500 | M=48, N=4 | 50-65% |
| **MATH-5** | 困难 | ~500 | M=64, N=6 | 30-50% |

**难度说明**:
- **AMC**: 美国数学竞赛，高中水平
- **AIME**: 美国数学邀请赛，竞赛级别
- **MATH-4/5**: MATH 数据集 level 4/5，大学预科水平

## 6. 模型要求

### 6.1 格式要求

模型需要遵循 **ToRA 格式**:

```
<reasoning text>

```python
<code block>
```

<reasoning text>

```python
<more code>
```

Therefore, the answer is \boxed{42}.
```

### 6.2 训练建议

1. **数据格式**: 使用 ToRA 格式训练数据
2. **代码质量**: 训练时强调代码正确性
3. **答案格式**: 确保模型输出 `\boxed{}` 格式
4. **推理链**: 鼓励多步推理和自我验证

### 6.3 vLLM 兼容性

- 支持 `chat_template`
- 支持 `stop` 参数
- 支持 tensor parallelism
- 支持 GPTQ/AWQ 量化

## 7. 性能优化

### 7.1 显存优化

```python
# 量化
quantization = "gptq"  # 8-bit, 显存减半

# 减少并行度
num_samples = 32  # 降低批次大小

# 截断输出
max_output_length = 200  # 防止过长输出
```

### 7.2 速度优化

```python
# 减少采样数
num_samples = 16  # 牺牲少量准确率

# 减少深度
num_generations = 3  # 适合简单问题

# 增大 batch size
batch_size = 256  # GPU 利用率更高
```

### 7.3 准确率优化

```python
# 增加采样数
num_samples = 64  # 更好的投票效果

# 提高温度
temperature = 0.9  # 更多样化的候选

# 增加深度
num_generations = 6  # 支持更长推理链
```

## 8. 与其他评估方法对比

| 方法 | 计算成本 | 准确率 | 适用场景 |
|------|----------|--------|----------|
| **Greedy Decoding** | 1× | 基线 | 快速测试 |
| **Self-Consistency** | N× | +10-15% | 提高鲁棒性 |
| **SC-TIR** | M×N× | +20-30% | 数学推理 |
| **Beam Search** | K× | +5-10% | 确定性任务 |

**SC-TIR 优势**:
- 工具集成：精确计算
- 多轮推理：复杂问题
- 高鲁棒性：多数投票

**SC-TIR 劣势**:
- 计算成本高
- 需要代码生成能力
- 评估时间长

## 9. 常见问题

### Q1: 为什么答案要模 1000？
A: Kaggle 竞赛规则，防止答案过大，简化评估。

### Q2: 温度 0.8 是否过高？
A: 高温度增加候选多样性，有利于多数投票。对于单次采样，建议 0.6-0.7。

### Q3: 如何选择 num_samples 和 num_generations？
A: 
- 简单问题: M=16-32, N=3-4
- 中等问题: M=32-48, N=4-5
- 困难问题: M=48-64, N=5-6

### Q4: 代码执行失败率高怎么办？
A: 
1. 检查模型训练数据格式
2. 启用 `restart_on_fail=True`
3. 增加超时时间
4. 检查环境依赖

### Q5: 如何加速评估？
A:
1. 使用量化模型 (GPTQ/AWQ)
2. 减少 `num_samples` 和 `num_generations`
3. 使用多 GPU (`tensor_parallel_size`)
4. 在简单数据集上先测试

## 10. 参考资源

- **论文**: [Self-Consistency Improves Chain of Thought Reasoning](https://arxiv.org/abs/2203.11171)
- **竞赛**: [AI-MO Numina Prize](https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize)
- **数据集**: [AI-MO on HuggingFace](https://huggingface.co/AI-MO)
- **模型**: [NuminaMath-7B-TIR](https://huggingface.co/AI-MO/NuminaMath-7B-TIR)
- **原始方案**: [GitHub - aimo-progress-prize](https://github.com/AI-MO/aimo-progress-prize)
