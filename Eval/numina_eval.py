"""
Numina Math Evaluation Script
Based on SC-TIR (Self-Consistency with Tool-Integrated Reasoning)
Extracted from AI-MO 1st place solution
"""

import os

# Detect device BEFORE importing vLLM (vLLM checks platform at import time)
def _detect_and_set_device():
    try:
        import torch
        import torch_npu
        if torch.npu.is_available() and torch.npu.device_count() > 0:
            os.environ["VLLM_TARGET_DEVICE"] = "npu"
            os.environ["VLLM_USE_NPU"] = "1"
            # Respect caller-provided device mask (eval_parallel sets ASCEND_RT_VISIBLE_DEVICES).
            if "ASCEND_RT_VISIBLE_DEVICES" not in os.environ:
                num_devices = torch.npu.device_count()
                os.environ["ASCEND_RT_VISIBLE_DEVICES"] = ",".join(str(i) for i in range(num_devices))
            return
    except (ImportError, AttributeError):
        pass
    # Default to CUDA
    os.environ.setdefault("VLLM_TARGET_DEVICE", "cuda")

_detect_and_set_device()

import re
import signal
import subprocess
import tempfile
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
from typing import List, Optional

import torch
from datasets import Dataset, concatenate_datasets, load_dataset
from tqdm import tqdm
from transformers import set_seed
from vllm import LLM, SamplingParams


@dataclass
class NuminaEvalConfig:
    """Configuration for Numina evaluation"""
    model_id: str
    
    # SC-TIR Parameters
    num_samples: int = 48          # Width: number of candidate traces
    num_generations: int = 4        # Depth: number of generation steps
    restart_on_fail: bool = True    # Restart if code generation fails
    
    # Sampling Parameters
    temperature: float = 0.8
    max_new_tokens: int = 2048
    
    # Dataset Parameters
    validation_set: str = "AI-MO/aimo-validation-amc"  # or aime, math-level-4, math-level-5
    max_samples: Optional[int] = None  # None = all samples
    
    # Runtime Parameters
    tensor_parallel_size: Optional[int] = None  # None = use all GPUs
    quantization: Optional[str] = None  # "gptq", "awq", or None


class PythonREPL:
    """Execute Python code with timeout"""
    def __init__(self, timeout=5):
        self.timeout = timeout

    @contextmanager
    def time_limit(self, seconds):
        def signal_handler(*_):
            raise TimeoutError(f"Timed out after {seconds} seconds.")
        signal.signal(signal.SIGALRM, signal_handler)
        signal.alarm(seconds)
        try:
            yield
        finally:
            signal.alarm(0)

    def __call__(self, query):
        query = "import math\nimport numpy as np\nimport sympy as sp\n" + query
        query = query.strip().split("\n")
        if "print(" not in query[-1]:
            if "#" in query[-1]:
                query[-1] = query[-1].split("#")[0]
            query[-1] = "print(" + query[-1] + ")"
        query = "\n".join(query)
        
        with tempfile.TemporaryDirectory() as temp_dir:
            temp_file_path = os.path.join(temp_dir, "tmp.py")
            with open(temp_file_path, "w", encoding="utf-8") as f:
                f.write(query)
            with self.time_limit(self.timeout):
                result = subprocess.run(
                    ["python3", temp_file_path],
                    capture_output=True,
                    check=False,
                    text=True,
                    timeout=self.timeout,
                )
                if result.returncode == 0:
                    return True, result.stdout.strip()
                
                error_msg = result.stderr.strip()
                msgs = error_msg.split("\n")
                new_msgs = []
                want_next = False
                for m in msgs:
                    if "Traceback" in m:
                        new_msgs.append(m)
                    elif m == msgs[-1]:
                        new_msgs.append(m)
                    elif temp_file_path in m:
                        st = m.index('"/') + 1 if '"/' in m else 0
                        ed = m.index(temp_file_path) + 1 if temp_file_path in m else None
                        clr = m[st:ed] if not ed else m[st:]
                        m = m.replace(clr, "")
                        new_msgs.append(m)
                        want_next = True
                    elif want_next:
                        new_msgs.append(m)
                        want_next = False
                return False, "\n".join(new_msgs).strip()


def execute_completion(executor, completion, return_status, last_code_block):
    """Execute code blocks in completion"""
    executions = re.findall(r"```python(.*?)```", completion, re.DOTALL)
    if len(executions) == 0:
        return completion, False if return_status else completion
    
    if last_code_block:
        executions = [executions[-1]]
    
    outputs = []
    successes = []
    for code in executions:
        success = False
        for lib in ("subprocess", "venv"):
            if lib in code:
                output = f"{lib} is not allowed"
                outputs.append(output)
                successes.append(success)
                continue
        try:
            success, output = executor(code)
        except TimeoutError as e:
            print("Code timed out")
            output = str(e)
        
        if not success and not return_status:
            output = ""
        outputs.append(output)
        successes.append(success)
    
    output = str(outputs[-1]).strip()
    success = successes[-1]
    return (output, success) if return_status else output


def postprocess_completion(text, return_status, last_code_block):
    """Execute code in completion and return output"""
    executor = PythonREPL()
    result = execute_completion(executor, text, return_status=return_status, last_code_block=last_code_block)
    del executor
    return result


def extract_boxed_answer(text):
    """Extract answer from \boxed{} LaTeX command"""
    def last_boxed_only_string(text):
        idx = text.rfind("\\boxed")
        if idx < 0:
            idx = text.rfind("\\fbox")
            if idx < 0:
                return None
        i = idx
        right_brace_idx = None
        num_left_braces_open = 0
        while i < len(text):
            if text[i] == "{":
                num_left_braces_open += 1
            if text[i] == "}":
                num_left_braces_open -= 1
                if num_left_braces_open == 0:
                    right_brace_idx = i
                    break
            i += 1
        if right_brace_idx is None:
            return None
        return text[idx : right_brace_idx + 1]

    def remove_boxed(boxed):
        left = "\\boxed{"
        try:
            assert boxed[: len(left)] == left
            assert boxed[-1] == "}"
            return boxed[len(left):-1]
        except Exception:
            return None

    boxed = last_boxed_only_string(text)
    if boxed is None:
        return None
    return remove_boxed(boxed)


def normalize_answer(answer):
    """Normalize answer string for comparison"""
    match = re.search(r"(.*?)Problem:", answer, flags=re.S)
    if match:
        answer = match.group(1)
    
    subs = [
        ("an ", ""), ("a ", ""), (".$", "$"), ("\\$", ""), (r"\ ", ""),
        (" ", ""), ("mbox", "text"), (",\\text{and}", ","), ("\\text{and}", ","),
        ("\\text{m}", "\\text{}"), ("\\le", "<")
    ]
    remove = [
        "square", "ways", "integers", "dollars", "mph", "inches", "ft", "hours",
        "km", "units", "\\ldots", "sue", "points", "feet", "minutes", "digits",
        "cents", "degrees", "cm", "gm", "pounds", "meters", "meals", "edges",
        "students", "childrentickets", "multiples", "\\text{s}", "\\text{.}",
        "\\text{\ns}", "\\text{}^2", "\\text{}^3", "\\text{\n}", "\\text{}",
        r"\mathrm{th}", r"^\circ", r"^{\circ}", r"\;", r",\!", "{,}", '"',
        "\\dots", "\n", "\r", "\f", "\\%"
    ]
    sub_patterns = [
        r"(\\text\{)(.*?)(\})", r"(\\textbf\{)(.*?)(\})",
        r"(\\overline\{)(.*?)(\})", r"(\\boxed\{)(.*)(\})"
    ]
    split_patterns = [
        r"finalansweris(.*)", r"answer?is:?(.*)",
        r"oxed\{(.*?)\}", r"\$(.*?)\$"
    ]
    
    for before, after in subs:
        answer = answer.replace(before, after)
    for expr in remove:
        answer = answer.replace(expr, "")
    for pattern in sub_patterns:
        answer = re.sub(pattern, "\\2", answer)
    for pattern in split_patterns:
        if len(re.findall(pattern, answer)) > 0:
            answer = re.findall(pattern, answer)[-1]
    
    answer = answer.strip()
    if "rac" in answer and "\\frac" not in answer:
        answer = answer.replace("rac", "\\frac")
    answer = re.sub(r"(frac)([^{])(.)", "frac{\\2}{\\3}", answer)
    answer = re.sub(r"(sqrt)([^{])", "sqrt{\\2}", answer)
    answer = answer.replace("$", "")
    if answer.replace(",", "").isdigit():
        answer = answer.replace(",", "")
    return answer


def _extract_final_answer(gen_text, check_last_n_chars=500):
    """Extract numeric/boxed answer from free-form or TIR completion."""
    region_to_check = gen_text[-check_last_n_chars:]
    if "\\boxed" in gen_text or "\\fbox" in gen_text:
        try:
            boxed = extract_boxed_answer(gen_text)
            if boxed is not None:
                return normalize_answer(boxed)
        except Exception:
            pass
    if "answer is" in region_to_check.lower():
        return normalize_answer(region_to_check)
    # trailing integer fallback (AMC answers are integers)
    m = re.findall(r"-?\d+", region_to_check)
    if m:
        return m[-1]
    return None


def process_code(sample, restart_on_fail, last_step, check_last_n_chars=500):
    """Process code generation result and handle failures"""
    gen_text = sample["gen_texts"]
    num_python_blocks = len(re.findall(r"```python(.*?)```", gen_text, re.DOTALL))
    region_to_check = gen_text[-check_last_n_chars:]
    has_answer_marker = (
        "answer is" in region_to_check.lower()
        or "\\boxed" in gen_text
        or "\\fbox" in gen_text
    )

    # Final-answer path: extract even without prior ```output (base / CoT models).
    if not gen_text.endswith("```output\n") and has_answer_marker:
        answer = _extract_final_answer(gen_text, check_last_n_chars)
        if answer is not None:
            sample["model_answers"] = answer
            sample["should_prune"] = True
            return sample
        if num_python_blocks == 0:
            sample["should_prune"] = True
            return sample

    if num_python_blocks == 0:
        if last_step:
            answer = _extract_final_answer(gen_text, check_last_n_chars)
            if answer is not None:
                sample["model_answers"] = answer
            sample["should_prune"] = True
            sample["has_code"] = False
            return sample
        if restart_on_fail:
            sample["gen_texts"] = sample["text"]
        else:
            sample["should_prune"] = True
            sample["has_code"] = False
        return sample

    if last_step:
        answer = _extract_final_answer(gen_text, check_last_n_chars)
        if answer is not None:
            sample["model_answers"] = answer
            sample["should_prune"] = True
        return sample

    if not gen_text.endswith("```output\n"):
        if restart_on_fail:
            sample["gen_texts"] = sample["text"]
        else:
            sample["should_prune"] = True
        return sample

    code_result, _ = postprocess_completion(gen_text, return_status=True, last_code_block=True)
    truncation_limit = 200
    if len(code_result) > truncation_limit:
        code_result = code_result[:truncation_limit] + " ... (output truncated)"
    sample["gen_texts"] = gen_text + f"{code_result}\n```"
    return sample


def filter_answers(answers):
    """Filter and validate numeric answers"""
    def validate_answer_is_numeric(x, tolerance=0.2):
        try:
            x = round(float(x))
            f = float(x)
            if abs(x - f) > tolerance:
                x = -1
        except Exception:
            x = -1
        return x

    formatted = [validate_answer_is_numeric(a) for a in answers]
    filtered = [a % 1000 for a in formatted if a >= 0]
    return filtered


def get_majority_vote(answers):
    """Get most common answer via majority voting"""
    if not len(answers):
        return 0
    c = Counter(answers)
    value, _ = c.most_common()[0]
    return value


def generate_batched(samples, vllm, sampling_params):
    """Generate completions in batches"""
    outputs = vllm.generate(samples["gen_texts"], sampling_params, use_tqdm=False)
    samples["gen_texts"] = [o.prompt + o.outputs[0].text for o in outputs]
    return samples


def apply_template(problem_text, tokenizer):
    """Apply chat template to problem.

    Encourage TIR (```python) when the model supports it; always ask for \\boxed{}.
    """
    user = (
        f"{problem_text.strip()}\n\n"
        "Solve step by step. You may use Python code in ```python ... ``` blocks "
        "for calculations. Put the final integer answer in \\boxed{}."
    )
    messages = [{"role": "user", "content": user}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return text


class NuminaEvaluator:
    """Numina Math Evaluator"""
    
    def __init__(self, config: NuminaEvalConfig):
        self.config = config
        self.vllm = self._build_vllm()
        self.sampling_params = SamplingParams(
            temperature=config.temperature,
            max_tokens=config.max_new_tokens,
            stop=["```output\n"],
            include_stop_str_in_output=True,
        )
        self.tokenizer = self.vllm.get_tokenizer()
    
    def _build_vllm(self):
        """Build vLLM model"""
        # Device detection already done at module import time
        device_type = os.environ.get("VLLM_TARGET_DEVICE", "cuda")
        
        # Get device count
        if device_type == "npu":
            num_devices = torch.npu.device_count()
            print(f"Using {num_devices} NPU device(s)")
        elif torch.cuda.is_available():
            num_devices = torch.cuda.device_count()
            print(f"Using {num_devices} CUDA device(s)")
        else:
            raise RuntimeError("No NPU or CUDA devices available")
        
        num_gpus = self.config.tensor_parallel_size or num_devices
        
        # Auto-detect quantization
        quantization = self.config.quantization
        if quantization is None:
            if "awq" in self.config.model_id.lower():
                quantization = "AWQ"
            elif "gptq" in self.config.model_id.lower():
                quantization = "gptq"
        
        # Respect model context limit (DeepSeek-MoE-16B max_position_embeddings=4096).
        max_model_len = 8192
        try:
            from transformers import AutoConfig
            cfg = AutoConfig.from_pretrained(self.config.model_id, trust_remote_code=True)
            pos = getattr(cfg, "max_position_embeddings", None) or getattr(cfg, "model_max_length", None)
            if pos:
                max_model_len = min(max_model_len, int(pos))
        except Exception:
            pass

        vllm_kwargs = {
            "model": self.config.model_id,
            "tensor_parallel_size": num_gpus,
            "swap_space": 0,
            "max_model_len": max_model_len,
            "gpu_memory_utilization": 0.92,
            "trust_remote_code": True,
            "enforce_eager": True,
        }
        
        if quantization:
            vllm_kwargs["quantization"] = quantization
        
        print(f"Initializing vLLM with {device_type}, tensor_parallel_size={num_gpus}")
        return LLM(**vllm_kwargs)
    
    def evaluate_problem(self, problem_text: str, problem_id: str = "unknown"):
        """Evaluate a single problem using SC-TIR"""
        prompt = apply_template(problem_text, self.tokenizer)
        
        # Initialize candidate samples
        samples = Dataset.from_list([
            {
                "text": prompt,
                "gen_texts": prompt,
                "should_prune": False,
                "model_answers": "-1",
                "has_code": True,
            }
            for _ in range(self.config.num_samples)
        ])
        
        completed = []
        num_procs = os.cpu_count()
        
        # SC-TIR loop
        for step in range(self.config.num_generations):
            # Generate
            samples = samples.map(
                generate_batched,
                batch_size=128,
                batched=True,
                fn_kwargs={"vllm": self.vllm, "sampling_params": self.sampling_params},
                load_from_cache_file=False,
            )
            
            # Process code
            samples = samples.map(
                process_code,
                num_proc=num_procs,
                load_from_cache_file=False,
                fn_kwargs={
                    "restart_on_fail": self.config.restart_on_fail,
                    "last_step": step == (self.config.num_generations - 1)
                },
            )
            
            # Separate completed and active samples
            done = samples.filter(lambda x: x["should_prune"] is True, load_from_cache_file=False)
            if len(done):
                completed.append(done)
            samples = samples.filter(lambda x: x["should_prune"] is False, load_from_cache_file=False)
        
        completed.append(samples)
        samples = concatenate_datasets(completed)
        
        # Extract and vote on answers
        candidates = samples["model_answers"]
        filtered = filter_answers(candidates)
        majority = get_majority_vote(filtered)
        
        return {
            "problem_id": problem_id,
            "candidates": candidates,
            "filtered": filtered,
            "answer": majority,
            "num_candidates": len(candidates),
            "num_valid": len(filtered),
        }
    
    def evaluate_dataset(self, dataset_name: str = None):
        """Evaluate on a validation dataset"""
        dataset_name = dataset_name or self.config.validation_set
        
        # Load dataset
        if self.config.max_samples:
            dataset = load_dataset(dataset_name, split=f"train[:{self.config.max_samples}]")
        else:
            dataset = load_dataset(dataset_name, split="train")
        
        # Normalize answers
        dataset = dataset.map(lambda x: {'answer': str(int(x['answer']) % 1000)})
        
        results = []
        correct = 0
        total = 0
        
        # Evaluate each problem
        for sample in tqdm(dataset, desc="Evaluating"):
            problem_id = sample.get("id", f"problem_{total}")
            problem_text = sample["problem"]
            ground_truth = int(sample["answer"])
            
            result = self.evaluate_problem(problem_text, problem_id)
            predicted = result["answer"]
            is_correct = (predicted == ground_truth)
            
            if is_correct:
                correct += 1
            total += 1
            
            result["ground_truth"] = ground_truth
            result["correct"] = is_correct
            results.append(result)
            
            print(f"\nProblem {problem_id}:")
            print(f"  Candidates: {result['num_candidates']} -> Valid: {result['num_valid']}")
            print(f"  Predicted: {predicted}, Ground Truth: {ground_truth}, Correct: {is_correct}")
            print(f"  Running Accuracy: {correct}/{total} = {100*correct/total:.2f}%\n")
        
        accuracy = correct / total if total > 0 else 0
        
        return {
            "accuracy": accuracy,
            "correct": correct,
            "total": total,
            "results": results,
        }


def main():
    """Example usage"""
    config = NuminaEvalConfig(
        model_id="AI-MO/NuminaMath-7B-TIR",  # Replace with your MoE model path
        num_samples=48,
        num_generations=4,
        restart_on_fail=True,
        temperature=0.8,
        max_new_tokens=2048,
        validation_set="AI-MO/aimo-validation-amc",
        max_samples=10,  # Set to None to evaluate full dataset
    )
    
    set_seed(42)
    evaluator = NuminaEvaluator(config)
    results = evaluator.evaluate_dataset()
    
    print("\n" + "="*50)
    print(f"FINAL ACCURACY: {results['accuracy']*100:.2f}%")
    print(f"Correct: {results['correct']}/{results['total']}")
    print("="*50)


if __name__ == "__main__":
    main()
