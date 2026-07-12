import os
try:
    import torch_npu  # noqa: F401
    from torch_npu.contrib import transfer_to_npu  # noqa: F401
except ImportError:
    pass
import sys
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel, PeftConfig

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from chat_template import set_train_chat_template, _patch_dir


def compare_model_weights(model1, model2):
    """
    Compare the weights of two models and return True as soon as any layer's weights are different (early exit).
    Return False if all weights are the same.
    """
    for name1, param1 in model1.named_parameters():
        if name1 in model2.state_dict():
            param2 = model2.state_dict()[name1]
            # Early exit if any weights are different
            if not torch.allclose(param1, param2):
                print(f"Layer '{name1}': Weights are DIFFERENT.")
                return True
        else:
            print(f"Layer '{name1}' not found in the second model.")
            return True

    # Return False if no differences were found
    return False

            
            
# Define the paths to your base model and LoRA directories
base_model_dir = os.environ.get("BASE_MODEL_DIR", None)
lora_model_dir = os.environ.get("LORA_MODEL_DIR", None)
merged_model_dir = os.environ.get("MERGED_MODEL_DIR", None)

if base_model_dir is None or lora_model_dir is None or merged_model_dir is None:
    print("Please set BASE_MODEL_DIR, LORA_MODEL_DIR and MERGED_MODEL_DIR environment variables.")
    exit(1)

# 合并设备: npu 加速 (权重加法在 NPU 上完成) / cpu (默认, 省显存)。
MERGE_DEVICE = os.environ.get("MERGE_DEVICE", "cpu").lower()

print(f"Loading base model and tokenizer... (merge_device={MERGE_DEVICE})")
try:
    model_base = AutoModelForCausalLM.from_pretrained(
        base_model_dir, torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True, trust_remote_code=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(base_model_dir, trust_remote_code=True)
except Exception as e:
    print(f"Error loading base model: {e}")
    exit(1)

# NPU 合并: 把基座搬到 NPU, adapter 会在同设备创建, merge 仅做权重加法不跑 forward。
# 不再 deepcopy 整模型 (16B 会令显存翻倍 OOM)。
if MERGE_DEVICE == "npu":
    try:
        model_base = model_base.npu()
    except Exception as e:
        print(f"[warn] move base model to NPU failed ({e}); fallback to CPU merge.")
        MERGE_DEVICE = "cpu"

print("Loading LoRA configuration...")
try:
    peft_config = PeftConfig.from_pretrained(lora_model_dir)
except Exception as e:
    print(f"Error loading LoRA configuration: {e}")
    exit(1)

print("Loading LoRA model and applying weights...")
try:
    model_lora = PeftModel.from_pretrained(
        model_base,
        lora_model_dir,
        repo_type="local", trust_remote_code=True
    )
except Exception as e:
    print(f"Error loading LoRA model: {e}")
    exit(1)

print("Merging LoRA weights into base model...")
try:
    model_merged = model_lora.merge_and_unload()
    # Now `merged_model` contains the base model with LoRA weights merged
except Exception as e:
    print(f"Error merging LoRA weights: {e}")
    exit(1)

print(f"Saving merged model to {merged_model_dir}...")
try:
    if MERGE_DEVICE == "npu":
        model_merged = model_merged.cpu()
    model_merged.save_pretrained(merged_model_dir, max_shard_size="1GB")
    set_train_chat_template(tokenizer)
    tokenizer.save_pretrained(merged_model_dir)
    _patch_dir(merged_model_dir)
except Exception as e:
    print(f"Error saving merged model: {e}")
    exit(1)

print("Model merging complete.")