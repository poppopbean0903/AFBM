#!/usr/bin/env python3
"""
Script to evaluate MoE models on Numina math benchmarks
"""

import argparse
import json
from numina_eval import NuminaEvalConfig, NuminaEvaluator
from transformers import set_seed


def main():
    parser = argparse.ArgumentParser(description="Evaluate MoE models on Numina benchmarks")
    
    # Model arguments
    parser.add_argument("--model_id", type=str, required=True,
                        help="Path or HuggingFace ID of the model to evaluate")
    parser.add_argument("--quantization", type=str, default=None, choices=["gptq", "awq", None],
                        help="Quantization method (auto-detected if None)")
    parser.add_argument("--tensor_parallel_size", type=int, default=None,
                        help="Number of GPUs for tensor parallelism (default: all)")
    
    # SC-TIR arguments
    parser.add_argument("--num_samples", type=int, default=48,
                        help="Number of candidate traces (width)")
    parser.add_argument("--num_generations", type=int, default=4,
                        help="Number of generation steps (depth)")
    parser.add_argument("--restart_on_fail", action="store_true", default=True,
                        help="Restart generation on failure")
    
    # Sampling arguments
    parser.add_argument("--temperature", type=float, default=0.8,
                        help="Sampling temperature")
    parser.add_argument("--max_new_tokens", type=int, default=2048,
                        help="Maximum tokens to generate")
    
    # Dataset arguments
    parser.add_argument("--validation_set", type=str, default="AI-MO/aimo-validation-amc",
                        choices=[
                            "AI-MO/aimo-validation-amc",
                            "AI-MO/aimo-validation-aime",
                            "AI-MO/aimo-validation-math-level-4",
                            "AI-MO/aimo-validation-math-level-5",
                        ],
                        help="Validation dataset to use")
    parser.add_argument("--max_samples", type=int, default=None,
                        help="Maximum number of samples to evaluate (default: all)")
    
    # Output arguments
    parser.add_argument("--output_file", type=str, default="numina_results.json",
                        help="Output file for results")
    parser.add_argument("--seed", type=int, default=42,
                        help="Random seed")
    
    args = parser.parse_args()
    
    # Set seed
    set_seed(args.seed)
    
    # Create config
    config = NuminaEvalConfig(
        model_id=args.model_id,
        num_samples=args.num_samples,
        num_generations=args.num_generations,
        restart_on_fail=args.restart_on_fail,
        temperature=args.temperature,
        max_new_tokens=args.max_new_tokens,
        validation_set=args.validation_set,
        max_samples=args.max_samples,
        tensor_parallel_size=args.tensor_parallel_size,
        quantization=args.quantization,
    )
    
    print(f"Config: {config}\n")
    
    # Run evaluation
    evaluator = NuminaEvaluator(config)
    results = evaluator.evaluate_dataset()
    
    # Print summary
    print("\n" + "="*60)
    print(f"FINAL RESULTS")
    print("="*60)
    print(f"Model: {args.model_id}")
    print(f"Dataset: {args.validation_set}")
    print(f"Accuracy: {results['accuracy']*100:.2f}%")
    print(f"Correct: {results['correct']}/{results['total']}")
    print("="*60)
    
    # Save results
    output_data = {
        "config": vars(args),
        "accuracy": results["accuracy"],
        "correct": results["correct"],
        "total": results["total"],
        "results": results["results"],
    }
    
    with open(args.output_file, "w") as f:
        json.dump(output_data, f, indent=2)
    
    print(f"\nResults saved to {args.output_file}")


if __name__ == "__main__":
    main()
