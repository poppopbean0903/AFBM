# Numina 评估快速开始

## 文件清单

```
Eval/
├── numina_eval.py              # 核心评估模块
├── run_numina_eval.py          # 命令行评估脚本
├── example_eval_moe.sh         # 示例 Shell 脚本
├── numina_eval_requirements.txt # Python 依赖
├── NUMINA_EVAL_README.md       # 详细使用文档
├── NUMINA_ANALYSIS.md          # 深度技术分析
└── NUMINA_QUICKSTART.md        # 本文件
```

## 5 分钟快速开始

### 1. 安装依赖 (1 分钟)

```bash
cd /home/ma-user/work/cxw/Auxloss-For-Advancing-Expert-Specialization/Eval
pip install -r numina_eval_requirements.txt
```

### 2. 快速测试 (3 分钟)

在 **10 个样本**上快速验证:

```bash
python run_numina_eval.py \
    --model_id /path/to/your/moe/model \
    --validation_set AI-MO/aimo-validation-amc \
    --max_samples 10 \
    --num_samples 16 \
    --num_generations 3 \
    --output_file quick_test.json
```

**预期输出**:
```
Problem problem_0:
  Candidates: 16 -> Valid: 14
  Predicted: 125, Ground Truth: 125, Correct: True
  Running Accuracy: 1/1 = 100.00%
...
==================================================
FINAL ACCURACY: 80.00%
Correct: 8/10
==================================================
```

### 3. 完整评估 (30-60 分钟)

在完整 AMC 验证集上评估:

```bash
python run_numina_eval.py \
    --model_id /path/to/your/moe/model \
    --validation_set AI-MO/aimo-validation-amc \
    --num_samples 48 \
    --num_generations 4 \
    --output_file full_results.json
```

## 常用命令

### 场景 1: 快速原型测试

```bash
# 最快配置，牺牲准确率
python run_numina_eval.py \
    --model_id $MODEL \
    --max_samples 5 \
    --num_samples 8 \
    --num_generations 2 \
    --output_file prototype.json
```

### 场景 2: 标准评估

```bash
# 平衡速度和准确率
python run_numina_eval.py \
    --model_id $MODEL \
    --validation_set AI-MO/aimo-validation-amc \
    --num_samples 48 \
    --num_generations 4 \
    --temperature 0.8 \
    --output_file standard.json
```

### 场景 3: 高精度评估

```bash
# 最大准确率，计算成本高
python run_numina_eval.py \
    --model_id $MODEL \
    --validation_set AI-MO/aimo-validation-aime \
    --num_samples 64 \
    --num_generations 6 \
    --temperature 0.9 \
    --output_file high_precision.json
```

### 场景 4: 多数据集对比

```bash
# 使用 Shell 脚本批量评估
# 编辑 example_eval_moe.sh，设置 MODEL_PATH
bash example_eval_moe.sh
```

## Python API 快速示例

```python
from numina_eval import NuminaEvalConfig, NuminaEvaluator
from transformers import set_seed

# 配置
config = NuminaEvalConfig(
    model_id="your/model/path",
    num_samples=48,
    num_generations=4,
    validation_set="AI-MO/aimo-validation-amc",
    max_samples=10,  # 快速测试
)

# 评估
set_seed(42)
evaluator = NuminaEvaluator(config)
results = evaluator.evaluate_dataset()

print(f"Accuracy: {results['accuracy']*100:.2f}%")
```

## 结果分析

### 查看详细结果

```bash
# 使用 jq 查看 JSON
cat results.json | jq '.results[] | select(.correct == false)'

# 统计候选答案分布
cat results.json | jq '.results[] | .filtered | length' | sort | uniq -c
```

### Python 分析

```python
import json
import pandas as pd

# 加载结果
with open('results.json') as f:
    data = json.load(f)

# 转换为 DataFrame
df = pd.DataFrame(data['results'])

# 分析
print("Accuracy:", df['correct'].mean())
print("\nCandidates distribution:")
print(df['num_candidates'].describe())
print("\nValid rate:")
print((df['num_valid'] / df['num_candidates']).describe())
```

## 性能参考

基于 NVIDIA A100 (40GB) 的性能参考:

| 配置 | 每个问题耗时 | 显存占用 (7B) | 准确率 (AMC) |
|------|-------------|--------------|-------------|
| 快速 (M=8, N=2) | ~10s | 12GB | 60-70% |
| 标准 (M=48, N=4) | ~45s | 16GB | 70-80% |
| 高精度 (M=64, N=6) | ~90s | 20GB | 75-85% |

*量化模型 (GPTQ) 显存减半*

## 常见问题速查

### 显存不足
```bash
# 使用量化
--quantization gptq

# 减少并行度
--num_samples 16
```

### 速度太慢
```bash
# 减少采样
--num_samples 16 --num_generations 3

# 使用多 GPU
--tensor_parallel_size 4
```

### 准确率低
```bash
# 增加采样和温度
--num_samples 64 --temperature 0.9

# 增加推理深度
--num_generations 6
```

### 代码执行失败
```bash
# 检查模型是否支持 ToRA 格式
# 检查是否安装 sympy, numpy
pip install sympy numpy

# 启用失败重启
--restart_on_fail
```

## 下一步

1. **查看详细文档**: `NUMINA_EVAL_README.md`
2. **理解技术细节**: `NUMINA_ANALYSIS.md`
3. **修改配置**: 编辑 `run_numina_eval.py` 或使用 Python API
4. **对比模型**: 在相同配置下评估不同模型

## 技术支持

- **代码实现**: `numina_eval.py`
- **原始方案**: `/Eval/aimo-progress-prize/kaggle-solution.ipynb`
- **Kaggle 竞赛**: https://www.kaggle.com/competitions/ai-mathematical-olympiad-prize
- **Numina 模型**: https://huggingface.co/AI-MO
