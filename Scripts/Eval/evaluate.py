# coding=utf-8
"""
统一评估脚本 - 支持所有 DeepSeek V2 Lite 路由算法

使用方法:
    python evaluate.py --checkpoint_path ./checkpoints/DeepSeekV2Lite-ASAMR/xxx --config config/DeepSeekV2Lite_ASAMR.yaml
"""
import os
import sys
import math
import yaml
import argparse

import torch
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    TrainingArguments,
    DataCollatorForLanguageModeling,
    Trainer,
)

# 添加项目根目录到路径
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.join(SCRIPT_DIR, "../..")
sys.path.insert(0, PROJECT_ROOT)

from Model.ds_v2_lite import get_model_class


def parse_args():
    parser = argparse.ArgumentParser(description="Unified Evaluation Script")
    parser.add_argument("--checkpoint_path", type=str, required=True, help="Path to model checkpoint")
    parser.add_argument("--config", type=str, required=True, help="Path to config YAML file")
    parser.add_argument("--eval_data", type=str, default="data/c4val/*.json.gz", help="Path to evaluation data")
    parser.add_argument("--max_samples", type=int, default=None, help="Max samples to evaluate")
    parser.add_argument("--batch_size", type=int, default=16, help="Evaluation batch size")
    return parser.parse_args()


def main():
    args = parse_args()
    
    # 加载配置
    with open(args.config, 'r') as f:
        cfg = yaml.safe_load(f)
    
    model_name = cfg['model_name']
    model_type = cfg['model_type']
    
    print(f"Evaluating: {model_name} ({model_type})")
    print(f"Checkpoint: {args.checkpoint_path}")
    
    # 加载 tokenizer
    tokenizer = AutoTokenizer.from_pretrained("deepseek-ai/DeepSeek-V2-Lite", trust_remote_code=True)
    tokenizer.pad_token = tokenizer.eos_token
    
    # 加载模型
    ConfigClass, ModelClass = get_model_class(model_type)
    
    # 尝试从 checkpoint 加载配置，否则使用 yaml 配置
    config_path = os.path.join(args.checkpoint_path, "config.json")
    if os.path.exists(config_path):
        config = ConfigClass.from_pretrained(args.checkpoint_path)
    else:
        config = ConfigClass(**cfg["model_config"])
    
    model = ModelClass.from_pretrained(args.checkpoint_path, config=config) if os.path.exists(os.path.join(args.checkpoint_path, "model.safetensors")) or os.path.exists(os.path.join(args.checkpoint_path, "pytorch_model.bin")) else ModelClass(config)
    
    # 设备
    try:
        import transfer_to_npu
        device = "npu:0"
    except ImportError:
        device = "cuda:0" if torch.cuda.is_available() else "cpu"
    
    model = model.to(device)
    model.eval()
    
    # 加载评估数据
    max_length = cfg["training_config"]["max_length"]
    
    def tokenize_fn(examples):
        return tokenizer(examples["text"], truncation=True, max_length=max_length)
    
    eval_dataset = load_dataset("json", data_files={"validation": args.eval_data})
    eval_dataset = eval_dataset["validation"]
    
    if args.max_samples:
        eval_dataset = eval_dataset.select(range(min(args.max_samples, len(eval_dataset))))
    
    eval_dataset = eval_dataset.map(tokenize_fn, batched=True, remove_columns=["text", "url"])
    
    # 评估
    training_args = TrainingArguments(
        output_dir=f"./eval_output/{model_name}",
        per_device_eval_batch_size=args.batch_size,
        do_eval=True,
        fp16=True,
        remove_unused_columns=True,
        dataloader_pin_memory=True,
        dataloader_num_workers=4,
        report_to="none",
        log_level="critical",
    )
    
    collator = DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False, return_tensors="pt")
    
    trainer = Trainer(
        model=model,
        args=training_args,
        eval_dataset=eval_dataset,
        data_collator=collator,
    )
    
    with torch.no_grad():
        metrics = trainer.evaluate()
    
    # 输出结果
    print("\n" + "=" * 60)
    print(f"Evaluation Results for {model_name}")
    print("=" * 60)
    
    for k, v in metrics.items():
        print(f"  {k}: {v:.6f}" if isinstance(v, float) else f"  {k}: {v}")
    
    eval_loss = metrics.get('eval_loss', 0)
    ppl = math.exp(eval_loss) if eval_loss > 0 else float('inf')
    
    print("-" * 60)
    print(f"  Perplexity: {ppl:.2f}")
    print("=" * 60)
    
    # 保存结果
    results = {
        "model_name": model_name,
        "model_type": model_type,
        "checkpoint_path": args.checkpoint_path,
        "metrics": metrics,
        "perplexity": ppl,
    }
    
    import json
    results_path = os.path.join(args.checkpoint_path, "eval_results.json")
    with open(results_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {results_path}")


if __name__ == "__main__":
    main()
