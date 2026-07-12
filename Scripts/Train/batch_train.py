# coding=utf-8
"""
统一训练脚本 - 支持通过 config 指定算法和超参数

使用方法:
    # 使用 YAML 配置文件
    python batch_train.py --config ../../config/DeepSeekV2Lite_ASAMR.yaml
    
    # 覆盖配置参数
    python batch_train.py --config ../../config/DeepSeekV2Lite_AWR.yaml --set training_config.lr=0.0005
    
    # 使用原有命令行参数（向后兼容）
    python batch_train.py --model_name DeepSeek-V2-Lite --ref debug
"""
import torch_npu
from torch_npu.contrib import transfer_to_npu

import datetime
import argparse
import os
import sys
import json
import re
import importlib
import yaml
import torch
import torch.nn.functional as F
import torch.distributed as dist
# import torch.distributed.distributed_c10d as _c10d 
import deepspeed
from datasets import load_dataset, concatenate_datasets

# NPU device 没有 .index 属性，PyTorch 2.5 的 _new_process_group_helper 会触发 AttributeError
# _orig_new_pg_helper = _c10d._new_process_group_helper
# def _npu_safe_new_pg_helper(*args, **kwargs):
#     dev = kwargs.get('device_id')
#     if dev is not None and not hasattr(dev, 'index'):
#         kwargs['device_id'] = None
#     return _orig_new_pg_helper(*args, **kwargs)
# _c10d._new_process_group_helper = _npu_safe_new_pg_helper

# 添加项目根目录到路径
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.join(SCRIPT_DIR, "../..")
sys.path.insert(0, PROJECT_ROOT)

# ---------- 分布式初始化 (必须在 TrainingArguments 之前; 仅 main 调用) ----------
def _init_dist_npu():
    """NPU distributed init: hccl backend, no device_id (avoids PyTorch cuda-only check)."""
    rank = int(os.environ.get('RANK', 0))
    local_rank = int(os.environ.get('LOCAL_RANK', 0))
    world_size = int(os.environ.get('WORLD_SIZE', 1))

    if not dist.is_initialized():
        dist.init_process_group(
            backend='hccl',
            init_method='env://',
            rank=rank,
            world_size=world_size,
            timeout=datetime.timedelta(seconds=1800),
        )
    # With ASCEND_RT_VISIBLE_DEVICES set, use remapped local_rank (0..N-1).
    torch.npu.set_device(local_rank)

from transformers import (
    AutoTokenizer,
    AutoModelForCausalLM,
    TrainingArguments,
    DataCollatorForSeq2Seq,
    Trainer
)

def is_rank0() -> bool:
    # torchrun 会设置 RANK / LOCAL_RANK
    rank = int(os.environ.get("RANK", "0"))
    return rank == 0

def rprint(*args, **kwargs):
    if is_rank0():
        print(*args, **kwargs)
# 相对于脚本位置的数据目录 (Scripts/Train -> Dataset)
JSON_DATA_DIR = os.path.join(SCRIPT_DIR, "../../Dataset/json_dataset")
HF_DATA_DIR = os.path.join(SCRIPT_DIR, "../../Dataset/hf_dataset")

# GLUE 全部任务
ALL_GLUE_TASKS = ["cola", "sst2", "mrpc", "stsb", "mnli", "qnli", "rte", "wnli"]


def parse_args():
    parser = argparse.ArgumentParser()
    # 新增: 配置文件参数
    parser.add_argument("--config", type=str, default=None, 
                        help="Path to YAML config file (优先于命令行参数)")
    parser.add_argument("--set", dest="overrides", action="append", default=[],
                        help="Override config values, e.g. --set training_config.lr=0.0005")
    
    # 原有参数（向后兼容）
    parser.add_argument("--model_name", type=str, default="DeepSeek-V2-Lite")
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--ref", type=str, default="debug")
    parser.add_argument("--max_length", type=int, default=512)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=18)
    parser.add_argument("--data_source", type=str, choices=["json", "hf", "mixed"], default="json",
                        help="json: exported JSONL; hf: local HF cache; mixed: mixed_dataset mixtures")
    parser.add_argument("--datasets", type=str, default="flan,numina,glue",
                        help="Comma-separated: flan,numina,glue (or subset)")
    
    # 新增: 架构选择（决定从哪个 Model/<arch> 包加载 base 与算法模块）
    parser.add_argument("--architecture", type=str, default=None,
                        help="Architecture package under Model/: ds_v2_lite|ds|kimi (default: ds_v2_lite)")
    # 新增: 算法相关参数（可通过 config 或命令行指定）
    parser.add_argument("--model_type", type=str, default=None,
                        help="Algorithm type: DeepSeekV2_AFBM, DeepSeekV2_ASAMR, DeepSeekV2_AWR, DeepSeekV2_ASAMWR")
    parser.add_argument("--use_custom_model", action="store_true",
                        help="Use custom model from Model/ds_v2_lite instead of AutoModelForCausalLM")
    parser.add_argument("--deepspeed", type=str, default=None,
                        help="Path to DeepSpeed config JSON file")
    return parser.parse_args()


def apply_overrides(cfg, overrides):
    """Apply --set overrides to config dict"""
    for override in overrides:
        if '=' not in override:
            continue
        key_path, value = override.split('=', 1)
        keys = key_path.split('.')
        
        d = cfg
        for k in keys[:-1]:
            d = d.setdefault(k, {})
        
        # 尝试转换类型
        if value.lower() in ('null', 'none', ''):
            d.pop(keys[-1], None)
            continue
        if value.lower() == 'true':
            value = True
        elif value.lower() == 'false':
            value = False
        else:
            try:
                value = int(value)
            except ValueError:
                try:
                    value = float(value)  # 处理 1e-4 等科学计数法
                except ValueError:
                    pass
        
        d[keys[-1]] = value
    return cfg


def load_config(args):
    """加载配置：优先使用 config 文件，否则从命令行参数构建"""
    if args.config:
        with open(args.config, 'r') as f:
            cfg = yaml.safe_load(f)
        cfg = apply_overrides(cfg, args.overrides)
        return cfg
    
    # 向后兼容：从命令行参数构建配置
    return {
        "model_name": args.model_name,
        "architecture": args.architecture,  # 可能为 None -> 默认 ds_v2_lite
        "model_type": args.model_type,  # 可能为 None
        "model_path": args.model_path,
        "ref": args.ref,
        "use_custom_model": args.use_custom_model,
        "training_config": {
            "max_length": args.max_length,
            "epochs": args.epochs,
            "batch_size": args.batch_size,
        },
        "data_config": {
            "data_source": args.data_source,
            "datasets": args.datasets,
        }
    }


# ---------- 架构选择: 决定从哪个 Model/<arch> 包加载 base 与算法模块 ----------
# 切换架构只需改 config 的 `architecture` 字段, 无需改代码。
ARCH_BASE_CAUSAL_LM = {
    "ds_v2_lite": ("Model.ds_v2_lite.modeling_deepseek", "DeepseekV2ForCausalLM"),
    "ds":         ("Model.ds.modeling_deepseek",         "DeepseekForCausalLM"),
    "kimi":       ("Model.kimi.modeling_deepseek",       "DeepseekV3ForCausalLM"),
}
MODEL_CKPT_ROOT = os.environ.get(
    "MODEL_CKPT_DIR", "/home/ma-user/work/cxw/model_ckpt"
)
ARCH_DEFAULT_CKPT = {
    "ds_v2_lite": "DeepSeek-V2-Lite",
    "ds": "DeepSeek-MoE-16B",
    "kimi": "Moonlight-16B-A3B",
}


def _resolve_architecture(cfg):
    return cfg.get("architecture") or "ds_v2_lite"


def _import_base_causal_lm(architecture):
    if architecture not in ARCH_BASE_CAUSAL_LM:
        raise ValueError(
            f"Unknown architecture: {architecture}. Available: {list(ARCH_BASE_CAUSAL_LM)}")
    mod_path, cls_name = ARCH_BASE_CAUSAL_LM[architecture]
    return getattr(importlib.import_module(mod_path), cls_name)


def _import_algo_attr(architecture, module_name, attr):
    """从 Model.<arch>.<module_name> 导入算法类; 架构未实现该算法时给出清晰报错。"""
    full = f"Model.{architecture}.{module_name}"
    try:
        mod = importlib.import_module(full)
    except ModuleNotFoundError as e:
        raise NotImplementedError(
            f"Algorithm module '{module_name}' is not implemented for architecture "
            f"'{architecture}' ({full}). Only 'ds_v2_lite' currently ships algorithm "
            f"adapters; add Model/{architecture}/{module_name}.py to enable it."
        ) from e
    return getattr(mod, attr)


def _resolve_model_path(cfg):
    if cfg.get("model_path"):
        return os.path.abspath(cfg["model_path"])
    architecture = _resolve_architecture(cfg)
    ckpt_name = ARCH_DEFAULT_CKPT.get(architecture, "DeepSeek-V2-Lite")
    return os.path.join(MODEL_CKPT_ROOT, ckpt_name)


def _load_legacy_gate_weights(model, model_path: str) -> int:
    """Copy checkpoint `mlp.gate.weight` -> `gate.router_proj.weight` when remap hook was skipped."""
    import glob
    from safetensors import safe_open

    fixed = 0
    shard_paths = sorted(glob.glob(os.path.join(model_path, "*.safetensors")))
    if not shard_paths:
        return 0
    # build map of needed keys
    needed = {}
    for layer_idx, moe in enumerate(getattr(getattr(model, "model", model), "layers", [])):
        mlp = getattr(moe, "mlp", None)
        if mlp is None or not hasattr(mlp, "gate"):
            continue
        gate = mlp.gate
        if not hasattr(gate, "router_proj"):
            continue
        key = f"model.layers.{layer_idx}.mlp.gate.weight"
        needed[key] = gate.router_proj.weight

    if not needed:
        return 0

    for sp in shard_paths:
        with safe_open(sp, framework="pt", device="cpu") as f:
            for key in list(needed.keys()):
                if key in f.keys():
                    tensor = f.get_tensor(key)
                    with torch.no_grad():
                        needed[key].copy_(tensor.to(dtype=needed[key].dtype))
                    del needed[key]
                    fixed += 1
        if not needed:
            break
    return fixed


def get_model_and_tokenizer(cfg):
    """
    根据配置加载模型和 tokenizer
    
    所有算法都从预训练权重加载，区别在于：
    - model_type=None: 使用原始 DeepSeek 模型结构
    - model_type=DeepSeekV2_AFBM/ASAMR/AWR/ASAMWR: 使用自定义路由/损失
    架构由 cfg["architecture"] 决定 (默认 ds_v2_lite)。
    """
    model_type = cfg.get("model_type")
    model_path = _resolve_model_path(cfg)
    use_custom_model = cfg.get("use_custom_model", False)
    architecture = _resolve_architecture(cfg)
    
    # 加载 tokenizer (LlamaTokenizerFast 是标准类，无需 trust_remote_code)
    tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=False)
    
    # 用项目本地的模型类加载，绕过模型目录 auto_map 中有 NPU 兼容问题的远程代码
    BaseCausalLM = _import_base_causal_lm(architecture)
    # _init_dist_npu() 已 set_device, 若直接 from_pretrained 会把权重落到 NPU 导致后续
    # Trainer/DeepSpeed 再次 .to(device) 时 OOM; 强制在 CPU 加载, 由 Trainer/DS 负责上卡。
    model = BaseCausalLM.from_pretrained(
        model_path,
        torch_dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
    )
    n_fixed = _load_legacy_gate_weights(model, model_path)
    if n_fixed:
        rprint(f"[Model] remapped {n_fixed} legacy gate.weight -> router_proj.weight")
    if not _ZERO3_INIT_ACTIVE:
        model = model.cpu()
    if hasattr(torch, "npu") and torch.npu.is_available():
        torch.npu.empty_cache()
    rprint(f"[Model] architecture={architecture}, loaded pretrained from: {model_path}")
    
    # 如果指定了自定义模型类型，替换 MoE 相关组件
    if model_type :
        model = apply_custom_routing(model, model_type, cfg.get("model_config", {}), architecture)
        rprint(f"[Model] Applied custom routing: {model_type}")
    
    return model, tokenizer


def _add_afbm_to_model(model, architecture="ds_v2_lite", model_config=None):
    apply_afbm_to_model = _import_algo_attr(architecture, "AFBM", "apply_afbm_to_model")
    model_config = model_config or {}
    variance_target = model_config.get("variance_loss_weight", 0.001)
    ortho_target = model_config.get("ortho_loss_weight", 0.001)
    apply_afbm_to_model(model, variance_target, ortho_target)


def apply_custom_routing(model, model_type, model_config, architecture="ds_v2_lite"):
    """
    将自定义路由逻辑应用到已加载的模型
    通过 monkey-patch MoE 层的 forward/gate 来实现不同路由算法

    重建路由 (reconstruction router) 作为与损失算法正交的插件:
    - model_type 以 `_Recon` 结尾 (如 DeepSeekV2_AuxLoss_Recon), 或
    - model_config.router_mode == "reconstruction"
    先按 base 损失算法打补丁, 再叠加重建路由。
    """
    recon_on = False
    if model_type and model_type.endswith("_Recon"):
        recon_on = True
        model_type = model_type[: -len("_Recon")]
    if model_config.get("router_mode") == "reconstruction":
        recon_on = True

    if model_type == "DeepSeekV2_AFBM":
        _add_afbm_to_model(model, architecture, model_config)
        rprint(f"  - variance_loss_weight: {model.config.variance_loss_weight}")
        rprint(f"  - ortho_loss_weight: {model.config.ortho_loss_weight}")
        
    elif model_type == "DeepSeekV2_ASAMR":
        model.config.asamr_enabled = model_config.get("asamr_enabled", True)
        model.config.asamr_rho = model_config.get("asamr_rho", 0.01)
        model.config.asamr_tau = model_config.get("asamr_tau", 1e-6)
        model.config.asamr_weak_center_mode = model_config.get("asamr_weak_center_mode", "batch_accum_top2k")
        model.config.asamr_activation_n = model_config.get("asamr_activation_n", None)
        model.config.asamr_activation_m = model_config.get("asamr_activation_m", None)
        rprint(f"  - asamr_enabled: {model.config.asamr_enabled}")
        rprint(f"  - asamr_rho: {model.config.asamr_rho}")
        rprint(f"  - asamr_weak_center_mode: {model.config.asamr_weak_center_mode}")
        _add_asamr_to_model(model, architecture)
        
    elif model_type == "DeepSeekV2_AWR":
        _set_awr_config_defaults(model.config, model_config)
        rprint(f"  - router_temperature: {model.config.router_temperature}")
        rprint(f"  - use_cosine_similarity: {model.config.use_cosine_similarity}")
        _add_awr_to_model(model, architecture)
        
    elif model_type == "DeepSeekV2_ASAMWR":
        model.config.asamr_enabled = model_config.get("asamr_enabled", True)
        model.config.asamr_rho = model_config.get("asamr_rho", 0.01)
        model.config.asamr_tau = model_config.get("asamr_tau", 1e-6)
        model.config.asamr_weak_center_mode = model_config.get("asamr_weak_center_mode", "batch_accum_top2k")
        model.config.asamr_activation_n = model_config.get("asamr_activation_n", None)
        model.config.asamr_activation_m = model_config.get("asamr_activation_m", None)
        _set_awr_config_defaults(model.config, model_config)
        rprint(f"  - asamr_rho: {model.config.asamr_rho}")
        rprint(f"  - router_temperature: {model.config.router_temperature}")
        _add_asamwr_to_model(model, architecture)

    elif model_type == "DeepSeekV2_AuxLoss":
        model.config.aux_loss_alpha = model_config.get("aux_loss_alpha", 0.001)
        model.config.seq_aux = model_config.get("seq_aux", True)
        rprint(f"  - aux_loss_alpha: {model.config.aux_loss_alpha}")
        rprint(f"  - seq_aux: {model.config.seq_aux}")
        _add_auxloss_to_model(model)

    elif model_type == "DeepSeekV2_GShard":
        model.config.aux_loss_alpha = model_config.get("aux_loss_alpha", 0.001)
        model.config.capacity_factor = model_config.get("capacity_factor", 1.25)
        model.config.second_expert_policy = model_config.get("second_expert_policy", "sampling")
        model.config.drop_tokens = model_config.get("drop_tokens", True)
        rprint(f"  - capacity_factor: {model.config.capacity_factor}")
        rprint(f"  - second_expert_policy: {model.config.second_expert_policy}")
        _add_gshard_to_model(model)

    elif model_type == "DeepSeekV2_STMoE":
        model.config.aux_loss_alpha = model_config.get("aux_loss_alpha", 0.01)
        model.config.seq_aux = model_config.get("seq_aux", True)
        model.config.router_z_loss_coef = model_config.get("router_z_loss_coef", 1e-3)
        model.config.router_dropout = model_config.get("router_dropout", 0.0)
        rprint(f"  - router_z_loss_coef: {model.config.router_z_loss_coef}")
        rprint(f"  - router_dropout: {model.config.router_dropout}")
        _add_stmoe_to_model(model)

    elif model_type == "DeepSeekV2_LossFree":
        model.config.lfb_update_rate = model_config.get("lfb_update_rate", 1e-3)
        model.config.lfb_update_rule = model_config.get("lfb_update_rule", "sign")
        model.config.aux_loss_alpha = model_config.get("aux_loss_alpha", 0.0)
        rprint(f"  - lfb_update_rate: {model.config.lfb_update_rate}")
        rprint(f"  - lfb_update_rule: {model.config.lfb_update_rule}")
        _add_lossfree_to_model(model)

    if recon_on:
        _set_recon_config_defaults(model.config, model_config)
        _add_recon_router_to_model(model, architecture)
        rprint(f"  - router_mode: reconstruction "
               f"(prototype={model.config.recon_prototype}, candidate={model.config.recon_candidate}, "
               f"topm={model.config.recon_topm}, ridge={model.config.recon_ridge})")

    return model


def _set_awr_config_defaults(config, model_config):
    """AWR 所需的 config 属性"""
    config.router_temperature = model_config.get("router_temperature", 1.0)
    config.use_cosine_similarity = model_config.get("use_cosine_similarity", False)
    config.normalize_routing_vectors = model_config.get("normalize_routing_vectors", False)
    config.use_lossfree_balancing = model_config.get("use_lossfree_balancing", False)
    config.lfb_update_rate = model_config.get("lfb_update_rate", 1e-3)
    config.lfb_update_rule = model_config.get("lfb_update_rule", "sign")
    config.lfb_use_multiplicative_bias = model_config.get("lfb_use_multiplicative_bias", False)


def _asamr_moe_forward(self, hidden_states):
    """ASAMR-patched MoE forward: 在 expert 计算前应用扰动"""
    if self.training and self.asamr_enabled:
        h_flat = hidden_states.view(-1, hidden_states.shape[-1])
        with torch.no_grad():
            router_logits = F.linear(h_flat.float(), self.gate.weight.float())
            scores = router_logits.softmax(dim=-1)
            _, topk_idx = torch.topk(scores, k=self.num_experts_per_tok, dim=-1, sorted=False)
        perturbations = self.compute_expert_perturbations(
            router_logits.detach(), topk_idx.detach(), self.num_experts_per_tok
        )
        if perturbations:
            self.apply_perturbations(perturbations)
    return self._original_forward(hidden_states)


def _awr_moe_forward(self, hidden_states):
    """AWR-patched MoE forward: 用权重派生路由替代学习的 gate"""
    identity = hidden_states
    orig_shape = hidden_states.shape
    h_flat = hidden_states.view(-1, hidden_states.shape[-1])

    routing_weights, selected_experts, _ = self.gate(h_flat, self.experts)
    routing_weights = routing_weights.to(hidden_states.dtype)

    flat_topk_idx = selected_experts.view(-1)
    if self.training:
        h = h_flat.repeat_interleave(self.num_experts_per_tok, dim=0)
        y = torch.empty_like(h)
        for i, expert in enumerate(self.experts):
            mask = flat_topk_idx == i
            if mask.any():
                y[mask] = expert(h[mask])
        y = (y.view(*routing_weights.shape, -1) * routing_weights.unsqueeze(-1)).sum(dim=1)
        y = y.to(hidden_states.dtype).view(*orig_shape)
    else:
        y = self.moe_infer(h_flat, selected_experts, routing_weights).view(*orig_shape)

    if self.config.n_shared_experts is not None:
        y = y + self.shared_experts(identity)
    return y


def _asamwr_moe_forward(self, hidden_states):
    """ASAMWR-patched MoE forward: AWR 路由 + ASAMR 扰动"""
    identity = hidden_states
    orig_shape = hidden_states.shape
    h_flat = hidden_states.view(-1, hidden_states.shape[-1])

    routing_weights, selected_experts, router_logits = self.gate(h_flat, self.experts)
    routing_weights = routing_weights.to(hidden_states.dtype)

    if self.training and self.asamr_enabled:
        perturbations = self.compute_expert_perturbations(
            router_logits.detach(), selected_experts.detach(), self.num_experts_per_tok
        )
        if perturbations:
            self.apply_perturbations(perturbations)

    flat_topk_idx = selected_experts.view(-1)
    if self.training:
        h = h_flat.repeat_interleave(self.num_experts_per_tok, dim=0)
        y = torch.empty_like(h)
        for i, expert in enumerate(self.experts):
            mask = flat_topk_idx == i
            if mask.any():
                y[mask] = expert(h[mask])
        y = (y.view(*routing_weights.shape, -1) * routing_weights.unsqueeze(-1)).sum(dim=1)
        y = y.to(hidden_states.dtype).view(*orig_shape)
    else:
        y = self.moe_infer(h_flat, selected_experts, routing_weights).view(*orig_shape)

    if self.config.n_shared_experts is not None:
        y = y + self.shared_experts(identity)
    return y


# ===================== 负载均衡算法 (训练路径, 复用预训练 gate.weight) =====================

def _switch_aux_loss(scores, topk_idx, bsz, seq_len, alpha, seq_aux, n_experts, top_k):
    """Switch Transformer 负载均衡损失 (与 base.BaseMoEGate.compute_aux_loss 一致)。"""
    device = scores.device
    topk_idx_for_aux = topk_idx.view(bsz, -1)
    if seq_aux:
        scores_for_seq = scores.view(bsz, seq_len, -1)
        ce = torch.zeros(bsz, n_experts, device=device)
        ce.scatter_add_(1, topk_idx_for_aux,
                        torch.ones(bsz, seq_len * top_k, device=device)).div_(seq_len * top_k / n_experts)
        aux_loss = (ce * scores_for_seq.mean(dim=1)).sum(dim=1).mean() * alpha
    else:
        mask_ce = F.one_hot(topk_idx_for_aux.view(-1), num_classes=n_experts)
        ce = mask_ce.float().mean(0)
        Pi = scores.mean(0)
        fi = ce * n_experts
        aux_loss = (Pi * fi).sum() * alpha
    return aux_loss


def _run_experts_train(moe, h_flat, topk_idx, topk_weight, orig_shape, top_k):
    """训练期密集专家前向 (与 base.forward_experts 等价, 显式 top_k)。"""
    flat_topk_idx = topk_idx.view(-1)
    hs = h_flat.repeat_interleave(top_k, dim=0)
    y = torch.empty_like(hs)
    for i, expert in enumerate(moe.experts):
        mask = flat_topk_idx == i
        if mask.any():
            y[mask] = expert(hs[mask])
    y = (y.view(*topk_weight.shape, -1) * topk_weight.unsqueeze(-1)).sum(dim=1)
    return y.view(*orig_shape)


def _auxloss_moe_forward(self, hidden_states):
    from Model.ds_v2_lite.base import AddAuxiliaryLoss
    identity = hidden_states
    orig_shape = hidden_states.shape
    bsz, seq_len, h = hidden_states.shape
    h_flat = hidden_states.view(-1, h)

    if getattr(self, "_router_mode", "topk_alignment") == "reconstruction":
        from Model.ds_v2_lite.recon_router import route_reconstruction
        topk_idx, topk_weight, scores, logits = route_reconstruction(self, h_flat)
    else:
        logits = F.linear(h_flat, self.gate.weight, None)
        scores = logits.softmax(dim=-1)
        topk_weight, topk_idx = torch.topk(scores, k=self._lb_top_k, dim=-1, sorted=False)
        if self._lb_top_k > 1 and self.gate.norm_topk_prob:
            topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)

    if self.training and self._lb_alpha > 0.0:
        aux_loss = _switch_aux_loss(scores, topk_idx, bsz, seq_len, self._lb_alpha,
                                    self._lb_seq_aux, self._lb_n_experts, self._lb_top_k)
    else:
        aux_loss = torch.tensor(0.0, device=h_flat.device)

    topk_weight = topk_weight.to(hidden_states.dtype)
    if self.training:
        y = _run_experts_train(self, h_flat, topk_idx, topk_weight, orig_shape, self._lb_top_k)
        y = AddAuxiliaryLoss.apply(y, aux_loss)
    else:
        y = self.moe_infer(h_flat, topk_idx, topk_weight).view(*orig_shape)

    if self.config.n_shared_experts is not None:
        y = y + self.shared_experts(identity)
    return y


def _stmoe_moe_forward(self, hidden_states):
    from Model.ds_v2_lite.base import AddAuxiliaryLoss
    identity = hidden_states
    orig_shape = hidden_states.shape
    bsz, seq_len, h = hidden_states.shape
    h_flat = hidden_states.view(-1, h)

    logits = F.linear(h_flat, self.gate.weight, None)
    if self._stmoe_dropout > 0.0 and self.training:
        logits = F.dropout(logits, p=self._stmoe_dropout, training=True)
    scores = logits.softmax(dim=-1)
    topk_weight, topk_idx = torch.topk(scores, k=self._lb_top_k, dim=-1, sorted=False)
    if self._lb_top_k > 1 and self.gate.norm_topk_prob:
        topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)

    if self.training and self._lb_alpha > 0.0:
        aux_loss = _switch_aux_loss(scores, topk_idx, bsz, seq_len, self._lb_alpha,
                                    self._lb_seq_aux, self._lb_n_experts, self._lb_top_k)
    else:
        aux_loss = torch.tensor(0.0, device=h_flat.device)
    if self.training and self._stmoe_z_coef > 0.0:
        z = torch.logsumexp(logits, dim=-1)
        aux_loss = aux_loss + (z ** 2).mean() * self._stmoe_z_coef

    topk_weight = topk_weight.to(hidden_states.dtype)
    if self.training:
        y = _run_experts_train(self, h_flat, topk_idx, topk_weight, orig_shape, self._lb_top_k)
        y = AddAuxiliaryLoss.apply(y, aux_loss)
    else:
        y = self.moe_infer(h_flat, topk_idx, topk_weight).view(*orig_shape)

    if self.config.n_shared_experts is not None:
        y = y + self.shared_experts(identity)
    return y


def _lossfree_moe_forward(self, hidden_states):
    identity = hidden_states
    orig_shape = hidden_states.shape
    h = hidden_states.shape[-1]
    h_flat = hidden_states.view(-1, h)

    if getattr(self, "_router_mode", "topk_alignment") == "reconstruction":
        from Model.ds_v2_lite.recon_router import route_reconstruction
        topk_idx, topk_weight, scores, logits = route_reconstruction(self, h_flat)
    else:
        logits = F.linear(h_flat, self.gate.weight, None)
        scores = logits.softmax(dim=-1)
        biased_scores = scores + self._lfb_bias.unsqueeze(0).to(scores.dtype)
        _, topk_idx = torch.topk(biased_scores, k=self._lb_top_k, dim=-1, sorted=False)
        topk_weight = torch.gather(scores, dim=-1, index=topk_idx)
        if self._lb_top_k > 1 and self.gate.norm_topk_prob:
            topk_weight = topk_weight / (topk_weight.sum(dim=-1, keepdim=True) + 1e-20)

    if self.training and self._lfb_rate > 0.0:
        with torch.no_grad():
            counts = torch.bincount(topk_idx.reshape(-1), minlength=self._lb_n_experts).to(self._lfb_bias.dtype)
            error = counts.mean() - counts
            delta = torch.sign(error) if self._lfb_rule == "sign" else error
            self._lfb_bias.add_(self._lfb_rate * delta)

    topk_weight = topk_weight.to(hidden_states.dtype)
    if self.training:
        y = _run_experts_train(self, h_flat, topk_idx, topk_weight, orig_shape, self._lb_top_k)
    else:
        y = self.moe_infer(h_flat, topk_idx, topk_weight).view(*orig_shape)

    if self.config.n_shared_experts is not None:
        y = y + self.shared_experts(identity)
    return y


def _gshard_moe_forward(self, hidden_states):
    from Model.ds_v2_lite.base import AddAuxiliaryLoss
    from Model.ds_v2_lite.GShard import gshard_top2_gating
    identity = hidden_states
    orig_shape = hidden_states.shape
    h_flat = hidden_states.view(-1, hidden_states.shape[-1])

    logits = F.linear(h_flat, self.gate.weight, None)
    topk_idx, topk_weight, aux_loss = gshard_top2_gating(
        logits, self._gshard_alpha, self._gshard_capacity_factor,
        self._gshard_policy, self._gshard_drop, self.training,
    )
    topk_weight = topk_weight.to(hidden_states.dtype)

    if self.training:
        y = _run_experts_train(self, h_flat, topk_idx, topk_weight, orig_shape, topk_idx.shape[1])
        y = AddAuxiliaryLoss.apply(y, aux_loss)
    else:
        y = self.moe_infer(h_flat, topk_idx, topk_weight).view(*orig_shape)

    if self.config.n_shared_experts is not None:
        y = y + self.shared_experts(identity)
    return y


def _iter_moe_layers(model):
    for layer_idx, layer in enumerate(model.model.layers):
        if hasattr(layer, 'mlp') and hasattr(layer.mlp, 'experts') and hasattr(layer.mlp, 'gate'):
            yield layer_idx, layer.mlp


def _set_lb_common(moe, config):
    moe._lb_top_k = config.num_experts_per_tok
    moe._lb_n_experts = config.n_routed_experts
    moe._lb_alpha = getattr(config, 'aux_loss_alpha', 0.0)
    moe._lb_seq_aux = getattr(config, 'seq_aux', True)
    moe._router_mode = getattr(config, 'router_mode', 'topk_alignment')


def _add_auxloss_to_model(model):
    import types
    for _, moe in _iter_moe_layers(model):
        _set_lb_common(moe, model.config)
        moe.forward = types.MethodType(_auxloss_moe_forward, moe)


def _add_stmoe_to_model(model):
    import types
    for _, moe in _iter_moe_layers(model):
        _set_lb_common(moe, model.config)
        moe._stmoe_z_coef = model.config.router_z_loss_coef
        moe._stmoe_dropout = model.config.router_dropout
        moe.forward = types.MethodType(_stmoe_moe_forward, moe)


def _add_lossfree_to_model(model):
    import types
    for _, moe in _iter_moe_layers(model):
        _set_lb_common(moe, model.config)
        moe._lfb_rate = model.config.lfb_update_rate
        moe._lfb_rule = model.config.lfb_update_rule
        device = next(moe.parameters()).device
        moe.register_buffer("_lfb_bias", torch.zeros(model.config.n_routed_experts, device=device))
        moe.forward = types.MethodType(_lossfree_moe_forward, moe)


def _add_gshard_to_model(model):
    import types
    for _, moe in _iter_moe_layers(model):
        moe._gshard_alpha = getattr(model.config, 'aux_loss_alpha', 0.01)
        moe._gshard_capacity_factor = model.config.capacity_factor
        moe._gshard_policy = model.config.second_expert_policy
        moe._gshard_drop = model.config.drop_tokens
        moe.forward = types.MethodType(_gshard_moe_forward, moe)


def _set_recon_config_defaults(config, model_config):
    """重建路由所需的 config 属性 (可插拔, 与损失算法正交)。"""
    config.router_mode = "reconstruction"
    config.recon_prototype = model_config.get("recon_prototype", "rv_trained")  # rv_trained | batch_pf
    config.recon_candidate = model_config.get("recon_candidate", "all")          # all | router_topm
    config.recon_topm = model_config.get("recon_topm", 16)
    config.recon_ridge = model_config.get("recon_ridge", 1e-4)
    config.recon_pf_ema = model_config.get("recon_pf_ema", 0.99)


def _add_recon_router_to_model(model, architecture="ds_v2_lite"):
    """把重建路由挂到已应用损失算法的 MoE 层上; 损失 forward 按 _router_mode 分支。"""
    cfg = model.config
    E = cfg.n_routed_experts
    D = cfg.hidden_size
    for _, moe in _iter_moe_layers(model):
        moe._router_mode = "reconstruction"
        moe._recon_prototype = getattr(cfg, "recon_prototype", "rv_trained")
        moe._recon_candidate = getattr(cfg, "recon_candidate", "all")
        moe._recon_topm = getattr(cfg, "recon_topm", 16)
        moe._recon_ridge = getattr(cfg, "recon_ridge", 1e-4)
        moe._recon_ema = getattr(cfg, "recon_pf_ema", 0.99)
        if moe._recon_prototype == "batch_pf" and not hasattr(moe, "_pf"):
            device = next(moe.parameters()).device
            moe.register_buffer("_pf", torch.zeros(E, D, device=device))
            moe.register_buffer("_pf_inited", torch.zeros(1, dtype=torch.bool, device=device))


def _unfreeze_recon_router_params(model):
    """LoRA (PEFT) 会冻结非 LoRA 参数; rv_trained 变体需重新解冻路由 prototype。"""
    n = 0
    for m in model.modules():
        if getattr(m, "_router_mode", None) == "reconstruction" \
                and getattr(m, "_recon_prototype", "rv_trained") == "rv_trained" \
                and hasattr(m, "gate"):
            w = getattr(m.gate, "weight", None)
            if w is None and hasattr(m.gate, "router_proj"):
                w = m.gate.router_proj.weight
            if w is not None:
                w.requires_grad_(True)
                n += 1
    if n:
        rprint(f"[Recon] unfroze {n} router prototype matrices (rv_trained)")
    return n


def _add_asamr_to_model(model, architecture="ds_v2_lite"):
    """为模型的 MoE 层添加 ASAMR 扰动功能，包括 forward 补丁"""
    import types
    DeepseekV2MoE_ASAMR = _import_algo_attr(architecture, "ASAMR", "DeepseekV2MoE_ASAMR")

    for layer_idx, layer in enumerate(model.model.layers):
        if hasattr(layer, 'mlp') and hasattr(layer.mlp, 'experts'):
            moe = layer.mlp
            moe.n_routed_experts = model.config.n_routed_experts
            moe.asamr_rho = model.config.asamr_rho
            moe.asamr_tau = model.config.asamr_tau
            moe.asamr_enabled = model.config.asamr_enabled
            moe.asamr_weak_center_mode = model.config.asamr_weak_center_mode
            moe.asamr_activation_n = getattr(model.config, 'asamr_activation_n', None)
            moe.asamr_activation_m = getattr(model.config, 'asamr_activation_m', None)
            moe._asamr_active_perturbations = None
            moe._asamr_is_perturbed = False
            moe._asamr_hook_handles = []

            moe.compute_expert_perturbations = types.MethodType(
                DeepseekV2MoE_ASAMR.compute_expert_perturbations, moe)
            moe._compute_weak_center_tokenwise = types.MethodType(
                DeepseekV2MoE_ASAMR._compute_weak_center_tokenwise, moe)
            moe._compute_weak_center_batch_accum = types.MethodType(
                DeepseekV2MoE_ASAMR._compute_weak_center_batch_accum, moe)
            if hasattr(DeepseekV2MoE_ASAMR, '_compute_weak_center_by_activation_count'):
                moe._compute_weak_center_by_activation_count = types.MethodType(
                    DeepseekV2MoE_ASAMR._compute_weak_center_by_activation_count, moe)
            moe.apply_perturbations = types.MethodType(
                DeepseekV2MoE_ASAMR.apply_perturbations, moe)
            moe.restore_params = types.MethodType(
                DeepseekV2MoE_ASAMR.restore_params, moe)

            moe._original_forward = moe.forward
            moe.forward = types.MethodType(_asamr_moe_forward, moe)

    def restore_asamr_params(self):
        for layer in self.model.layers:
            if hasattr(layer.mlp, 'restore_params'):
                layer.mlp.restore_params()

    model.restore_asamr_params = types.MethodType(restore_asamr_params, model)


def _add_awr_to_model(model, architecture="ds_v2_lite"):
    """为模型的 MoE 层替换 gate 并补丁 forward 以使用 AWR 权重派生路由"""
    import types
    AdaptiveWeightRouter = _import_algo_attr(architecture, "AWR", "AdaptiveWeightRouter")

    for layer_idx, layer in enumerate(model.model.layers):
        if hasattr(layer, 'mlp') and hasattr(layer.mlp, 'gate'):
            moe = layer.mlp
            device = next(moe.parameters()).device
            moe.gate = AdaptiveWeightRouter(model.config, layer_idx).to(device)
            moe._original_forward = moe.forward
            moe.forward = types.MethodType(_awr_moe_forward, moe)


def _add_asamwr_to_model(model, architecture="ds_v2_lite"):
    """为模型的 MoE 层添加 ASAMWR（AWR 路由 + ASAMR 扰动）"""
    import types
    AdaptiveWeightRouter = _import_algo_attr(architecture, "AWR", "AdaptiveWeightRouter")
    DeepseekV2MoE_ASAMR = _import_algo_attr(architecture, "ASAMR", "DeepseekV2MoE_ASAMR")

    for layer_idx, layer in enumerate(model.model.layers):
        if hasattr(layer, 'mlp') and hasattr(layer.mlp, 'experts'):
            moe = layer.mlp
            device = next(moe.parameters()).device

            # AWR gate
            moe.gate = AdaptiveWeightRouter(model.config, layer_idx).to(device)

            # ASAMR state & methods
            moe.n_routed_experts = model.config.n_routed_experts
            moe.asamr_rho = model.config.asamr_rho
            moe.asamr_tau = model.config.asamr_tau
            moe.asamr_enabled = model.config.asamr_enabled
            moe.asamr_weak_center_mode = model.config.asamr_weak_center_mode
            moe.asamr_activation_n = getattr(model.config, 'asamr_activation_n', None)
            moe.asamr_activation_m = getattr(model.config, 'asamr_activation_m', None)
            moe._asamr_active_perturbations = None
            moe._asamr_is_perturbed = False
            moe._asamr_hook_handles = []

            moe.compute_expert_perturbations = types.MethodType(
                DeepseekV2MoE_ASAMR.compute_expert_perturbations, moe)
            moe._compute_weak_center_tokenwise = types.MethodType(
                DeepseekV2MoE_ASAMR._compute_weak_center_tokenwise, moe)
            moe._compute_weak_center_batch_accum = types.MethodType(
                DeepseekV2MoE_ASAMR._compute_weak_center_batch_accum, moe)
            if hasattr(DeepseekV2MoE_ASAMR, '_compute_weak_center_by_activation_count'):
                moe._compute_weak_center_by_activation_count = types.MethodType(
                    DeepseekV2MoE_ASAMR._compute_weak_center_by_activation_count, moe)
            moe.apply_perturbations = types.MethodType(
                DeepseekV2MoE_ASAMR.apply_perturbations, moe)
            moe.restore_params = types.MethodType(
                DeepseekV2MoE_ASAMR.restore_params, moe)

            moe.forward = types.MethodType(_asamwr_moe_forward, moe)

    def restore_asamr_params(self):
        for layer in self.model.layers:
            if hasattr(layer.mlp, 'restore_params'):
                layer.mlp.restore_params()

    model.restore_asamr_params = types.MethodType(restore_asamr_params, model)


def _maybe_register_moe_zero3_leaf(model, deepspeed_config):
    """ZeRO-3 下把 MoE block 注册为 leaf module。
    稀疏 MoE 各 rank 激活专家不同, 若按专家动态 gather/reduce 会触发集合通信死锁;
    leaf 化使整个 MoE block 的参数整体 gather/reduce, 保证跨 rank 一致。
    仅在 world_size>1 且 ZeRO-3 时生效, 对单卡/ZeRO-2 无副作用。"""
    if int(os.environ.get("WORLD_SIZE", "1")) <= 1 or not deepspeed_config:
        return
    stage = None
    try:
        if isinstance(deepspeed_config, str):
            with open(deepspeed_config) as f:
                stage = json.load(f).get("zero_optimization", {}).get("stage")
        elif isinstance(deepspeed_config, dict):
            stage = deepspeed_config.get("zero_optimization", {}).get("stage")
    except Exception:
        return
    if stage != 3:
        return
    try:
        from deepspeed.utils import set_z3_leaf_modules
    except Exception:
        return
    moe_classes = {type(m) for m in model.modules()
                   if hasattr(m, "experts") and hasattr(m, "gate")}
    if moe_classes:
        set_z3_leaf_modules(model, list(moe_classes))
        rprint(f"[MoE] ZeRO-3 leaf modules: {sorted(c.__name__ for c in moe_classes)}")


# zero.Init 需保持 HfDeepSpeedConfig 强引用存活, 否则 from_pretrained 不会分片
_HF_DS_CONFIG = None
_ZERO3_INIT_ACTIVE = False


def _load_ds_config_dict(deepspeed_config):
    if isinstance(deepspeed_config, str):
        with open(deepspeed_config) as f:
            return json.load(f)
    if isinstance(deepspeed_config, dict):
        return dict(deepspeed_config)
    return None


def _maybe_enable_zero3_init(deepspeed_config, micro_batch=1, grad_acc=1):
    """ZeRO-3 下用 zero.Init 在 from_pretrained 时即按 rank 分片参数, 避免 DeepSpeed
    initialize 时整模 .to(device) 触发单卡 OOM。仅 world_size>1 且 stage3 生效。
    zero.Init 内部会用原始 DeepSpeedConfig 校验配置, 不识别 "auto", 故在此填入具体值。"""
    global _HF_DS_CONFIG, _ZERO3_INIT_ACTIVE
    world = int(os.environ.get("WORLD_SIZE", "1"))
    if world <= 1 or not deepspeed_config:
        return
    ds_dict = _load_ds_config_dict(deepspeed_config)
    if not ds_dict or ds_dict.get("zero_optimization", {}).get("stage") != 3:
        return
    try:
        from transformers.integrations import HfDeepSpeedConfig
    except Exception:
        try:
            from transformers.deepspeed import HfDeepSpeedConfig
        except Exception:
            return
    # zero.Init 仅需参数分片相关配置; 去掉 optimizer 并把 "auto" 替换为具体值
    micro_batch = int(micro_batch) or 1
    grad_acc = int(grad_acc) or 1
    ds_dict.pop("optimizer", None)
    # 不设 train_batch_size, 交由 DeepSpeed 按自身 world_size 推导, 避免断言不一致
    ds_dict.pop("train_batch_size", None)
    ds_dict["train_micro_batch_size_per_gpu"] = micro_batch
    ds_dict["gradient_accumulation_steps"] = grad_acc
    ds_dict["gradient_clipping"] = 1.0
    ds_dict["bf16"] = {"enabled": True}
    ds_dict["fp16"] = {"enabled": False}
    _HF_DS_CONFIG = HfDeepSpeedConfig(ds_dict)
    _ZERO3_INIT_ACTIVE = True
    rprint("[DeepSpeed] zero.Init enabled for ZeRO-3 partitioned model load")


def make_process_func(tokenizer, max_length):
    """返回用于 tokenize 的处理函数"""
    def normalize_fields(example):
        # export_json.py 输出格式: instruction/input/output
        if "instruction" in example and "output" in example:
            return {"instruction": example["instruction"], "input": example.get("input", ""), "output": example["output"]}
        # FLAN 原始格式
        if "inputs" in example and ("targets" in example or "target" in example):
            return {"instruction": example["inputs"], "input": "", "output": example.get("targets", example.get("target", ""))}
        # Numina 原始格式
        if ("problem" in example or "question" in example) and ("solution" in example or "answer" in example or "final_answer" in example):
            prob = example.get("problem", example.get("question"))
            sol = example.get("solution", example.get("answer", example.get("final_answer")))
            return {"instruction": prob, "input": "", "output": sol}
        # GLUE 原始格式
        if "label" in example:
            lab = example["label"]
            if lab is None or (isinstance(lab, (int, float)) and lab == -1):
                return None  # 无标签样本跳过
            if "sentence" in example and example.get("sentence") is not None:
                return {"instruction": example["sentence"], "input": "", "output": str(lab)}
            if "sentence1" in example and "sentence2" in example:
                s1, s2 = example.get("sentence1"), example.get("sentence2")
                if s1 is not None and s2 is not None:
                    return {"instruction": f"Sentence 1: {s1}\nSentence 2: {s2}", "input": "", "output": str(lab)}
                return None
            if "premise" in example and "hypothesis" in example:
                p, h = example.get("premise"), example.get("hypothesis")
                if p is not None and h is not None:
                    return {"instruction": f"Premise: {p}\nHypothesis: {h}", "input": "", "output": str(lab)}
                return None
            if "question" in example and "sentence" in example:
                q, s = example.get("question"), example.get("sentence")
                if q is not None and s is not None:
                    return {"instruction": f"Question: {q}\nSentence: {s}", "input": "", "output": str(lab)}
                return None
        raise KeyError(f"Unrecognized keys={list(example.keys())[:20]}")

    def process_func(example):
        ex = normalize_fields(example)
        if ex is None:
            return {"input_ids": [], "attention_mask": [], "labels": []}  # 将被 filter 掉

        user_text = ex["instruction"]
        if ex["input"]:
            user_text = f"{user_text}\n\n{ex['input']}"

        prompt = f"<|start_header_id|>user<|end_header_id|>\n\n{user_text}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
        answer = f"{ex['output']}<|eot_id|>"

        p = tokenizer(prompt, add_special_tokens=False)
        a = tokenizer(answer, add_special_tokens=False)

        input_ids = p["input_ids"] + a["input_ids"]
        attention_mask = p["attention_mask"] + a["attention_mask"]
        labels = [-100] * len(p["input_ids"]) + a["input_ids"]

        if len(input_ids) > max_length:
            input_ids = input_ids[:max_length]
            attention_mask = attention_mask[:max_length]
            labels = labels[:max_length]

        return {"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels}

    return process_func


def load_data_from_json(datasets_list, tokenizer, max_length):
    """从导出的 JSONL 文件加载数据 (Dataset/json_dataset/)"""
    json_files = []
    for name in datasets_list:
        if name == "flan":
            path = os.path.join(JSON_DATA_DIR, "flan/flan_train.jsonl")
            if os.path.exists(path):
                json_files.append(path)
        elif name == "numina":
            path = os.path.join(JSON_DATA_DIR, "numina/numina_train.jsonl")
            if os.path.exists(path):
                json_files.append(path)
        elif name == "glue":
            for task in ALL_GLUE_TASKS:
                path = os.path.join(JSON_DATA_DIR, f"glue/glue_{task}_train.jsonl")
                if os.path.exists(path):
                    json_files.append(path)
        elif name == "gsm8k":
            for path in (
                os.path.join(JSON_DATA_DIR, "gsm8k/gsm8k_train.jsonl"),
                os.path.join(SCRIPT_DIR, "../../Dataset/gsm8k_train.json"),
            ):
                if os.path.exists(path):
                    json_files.append(path)
                    break

    if not json_files:
        raise ValueError(f"No JSON files found for datasets={datasets_list} in {JSON_DATA_DIR}")

    rprint(f"[JSON] Loading files: {json_files}")
    process_func = make_process_func(tokenizer, max_length)
    
    # 分别加载每个文件，tokenize后合并
    tokenized_datasets = []
    for json_file in json_files:
        ds = load_dataset("json", data_files=json_file, split="train")
        tokenized = ds.map(process_func, remove_columns=ds.column_names, num_proc=4, desc=f"tokenize {os.path.basename(json_file)}")
        tokenized = tokenized.filter(lambda x: len(x["input_ids"]) > 0)
        if len(tokenized) > 0:
            tokenized_datasets.append(tokenized)
        else:
            rprint(f"[WARNING] {os.path.basename(json_file)} is empty after filtering, skipping")
    
    if not tokenized_datasets:
        raise ValueError(f"All datasets are empty after filtering")
    return concatenate_datasets(tokenized_datasets)


def load_data_from_hf(datasets_list, tokenizer, max_length):
    """从本地 HF cache 加载数据 (Dataset/hf_dataset/)"""
    process_func = make_process_func(tokenizer, max_length)
    cache_dir = os.path.join(HF_DATA_DIR, "datasets")
    datasets_to_merge = []

    if "flan" in datasets_list:
        flan_dir = os.path.join(HF_DATA_DIR, "datasets/Flan-2021")
        if os.path.isdir(flan_dir):
            rprint(f"[HF] Loading FLAN from {flan_dir}")
            flan = load_dataset(flan_dir, split="train", cache_dir=cache_dir)
            flan_tok = flan.map(process_func, remove_columns=flan.column_names, num_proc=4, desc="tokenize flan")
            flan_tok = flan_tok.filter(lambda x: len(x["input_ids"]) > 0)
            datasets_to_merge.append(flan_tok)

    if "numina" in datasets_list:
        rprint("[HF] Loading NuminaMath-CoT")
        numina = load_dataset("AI-MO/NuminaMath-CoT", split="train", cache_dir=cache_dir)
        numina_tok = numina.map(process_func, remove_columns=numina.column_names, num_proc=4, desc="tokenize numina")
        numina_tok = numina_tok.filter(lambda x: len(x["input_ids"]) > 0)
        datasets_to_merge.append(numina_tok)

    if "glue" in datasets_list:
        rprint(f"[HF] Loading GLUE tasks: {ALL_GLUE_TASKS}")
        for task in ALL_GLUE_TASKS:
            ds = load_dataset("nyu-mll/glue", task, split="train", cache_dir=cache_dir)
            ds_tok = ds.map(process_func, remove_columns=ds.column_names, num_proc=4, desc=f"tokenize glue/{task}")
            ds_tok = ds_tok.filter(lambda x: len(x["input_ids"]) > 0)
            if len(ds_tok) > 0:
                datasets_to_merge.append(ds_tok)
            else:
                rprint(f"[WARNING] glue/{task} is empty after filtering, skipping")

    if not datasets_to_merge:
        raise ValueError(f"No datasets loaded for {datasets_list}")

    return concatenate_datasets(datasets_to_merge)


def load_data_from_mixed(dc, tokenizer, max_length):
    """从 mixed_dataset mixtures 加载 canonical JSONL"""
    from load_mixed_dataset import load_mixed_dataset

    mixture = dc.get("mixture") or dc.get("mixture_path")
    if not mixture:
        raise ValueError("data_config.mixture is required when data_source=mixed")
    max_samples = dc.get("max_samples")
    num_proc = int(dc.get("num_proc", 4))
    return load_mixed_dataset(
        mixture,
        tokenizer,
        max_length=max_length,
        num_proc=num_proc,
        max_samples=max_samples,
    )


class TrainerWithASAMR(Trainer):
    """ASAMR restore + MoE metrics logging."""

    def __init__(self, model_type=None, moe_logger=None, **kwargs):
        super().__init__(**kwargs)
        self.model_type = model_type
        self._needs_restore = model_type in ["DeepSeekV2_ASAMR", "DeepSeekV2_ASAMWR"]
        self.moe_logger = moe_logger

    def training_step(self, model, inputs, num_items_in_batch=None):
        loss = super().training_step(model, inputs, num_items_in_batch)

        if self._needs_restore:
            self._restore_asamr_params(model)

        if self.moe_logger is not None and self.is_world_process_zero:
            step = int(self.state.global_step)
            # AFBM loss scalars if present
            loss_scalars = {}
            try:
                from Model._algorithms.moe_metrics import iter_moe_layers, collect_router_stats

                for _, moe in iter_moe_layers(model):
                    gate = getattr(moe, "gate", None)
                    sc = getattr(gate, "_last_loss_scalars", None) if gate is not None else None
                    if sc:
                        for k, v in sc.items():
                            loss_scalars[k] = v
                        break
                self.moe_logger.update_from_model(model)
                if loss_scalars:
                    self.moe_logger.log_losses(step, loss_scalars)
                self.moe_logger.maybe_log_light(step)
            except Exception as e:
                if step <= 1 or step % 200 == 0:
                    rprint(f"[MoEMetrics] skip step={step}: {e}")

        return loss

    def _restore_asamr_params(self, model):
        """恢复 ASAMR 扰动的参数"""
        base_model = model

        if hasattr(base_model, 'module'):
            base_model = base_model.module

        if hasattr(base_model, 'base_model'):
            base_model = base_model.base_model
        if hasattr(base_model, 'model') and hasattr(base_model.model, 'model'):
            base_model = base_model.model

        if hasattr(base_model, 'restore_asamr_params'):
            base_model.restore_asamr_params()
        else:
            model_core = base_model.model if hasattr(base_model, 'model') else base_model
            if hasattr(model_core, 'layers'):
                for layer in model_core.layers:
                    if hasattr(layer, 'mlp') and hasattr(layer.mlp, 'restore_params'):
                        layer.mlp.restore_params()


def _sanitize_run_name(name: str) -> str:
    name = str(name).strip().replace(" ", "_")
    name = re.sub(r"[^\w.\-]+", "_", name)
    name = re.sub(r"_+", "_", name).strip("_")
    return name or "run"


def _fmt_lr(lr) -> str:
    lr = float(lr)
    if abs(lr) >= 0.01 or lr == int(lr):
        return f"{lr:g}"
    return f"{lr:.0e}".replace("e-0", "e-").replace("e+0", "e+")


def _build_run_name(cfg) -> str:
    if cfg.get("run_name"):
        return _sanitize_run_name(cfg["run_name"])

    tc = cfg.get("training_config", {})
    lc = cfg.get("lora_config", {})
    dc = cfg.get("data_config", {})
    parts = []

    datasets = dc.get("datasets", "")
    if datasets:
        parts.append("d" + _sanitize_run_name(str(datasets).replace(",", "_")))

    lr = tc.get("lr")
    if lr is not None:
        parts.append(f"lr{_fmt_lr(lr)}")

    bs = tc.get("batch_size", tc.get("per_device_train_batch_size"))
    if bs is not None:
        parts.append(f"bs{bs}")

    ga = tc.get("gradient_accumulate_steps")
    if ga is not None:
        parts.append(f"ga{ga}")

    max_steps = tc.get("max_steps")
    epochs = tc.get("epochs")
    if max_steps is not None and int(max_steps) > 0:
        parts.append(f"ms{max_steps}")
    elif epochs is not None:
        parts.append(f"ep{epochs}")

    max_len = tc.get("max_length")
    if max_len is not None:
        parts.append(f"len{max_len}")

    r = lc.get("r")
    if r is not None:
        parts.append(f"r{r}")

    alpha = lc.get("lora_alpha")
    if alpha is not None:
        parts.append(f"a{alpha}")

    return "_".join(parts) if parts else "run"


_ALGO_TAGS = {
    "deepseekv2_asamwr": "asamwr",
    "deepseekv2_asamr": "asamr",
    "deepseekv2_awr": "awr",
    "deepseekv2_afbm": "afbm",
    "deepseekv2_auxloss": "auxloss",
    "deepseekv2_gshard": "gshard",
    "deepseekv2_stmoe": "stmoe",
    "deepseekv2_lossfree": "lossfree",
    "deepseekv2_auxloss_recon": "auxloss_recon",
    "deepseekv2_lossfree_recon": "lossfree_recon",
}


def _algo_tag(model_type) -> str:
    if not model_type:
        return "sft"
    return _ALGO_TAGS.get(str(model_type).lower(), _sanitize_run_name(model_type))


def _short_model_tag(architecture: str) -> str:
    mapping = {
        "ds_v2_lite": "dsv2lite",
        "ds": "ds16b",
        "kimi": "moon16b",
        "DeepSeek-V2-Lite": "dsv2lite",
        "DeepSeek-MoE-16B": "ds16b",
        "Moonlight-16B-A3B": "moon16b",
    }
    return mapping.get(architecture, _sanitize_run_name(architecture)[:12])


def _build_hparams_tag(cfg) -> str:
    tc = cfg.get("training_config", {})
    lc = cfg.get("lora_config", {})
    lr = tc.get("lr", 5e-5)
    # prefer env GLOBAL_BATCH if set (train_dist), else per-device * ga approx
    gbs = os.environ.get("GLOBAL_BATCH")
    if gbs is None:
        bs = int(tc.get("batch_size", tc.get("per_device_train_batch_size", 1)))
        ga = int(tc.get("gradient_accumulate_steps", 1))
        world = int(os.environ.get("WORLD_SIZE", "1"))
        gbs = str(bs * ga * world)
    ga = tc.get("gradient_accumulate_steps", 1)
    epochs = tc.get("epochs", 1)
    max_steps = tc.get("max_steps", -1)
    max_len = tc.get("max_length", 512)
    lora_r = lc.get("r", 8)
    lora_alpha = lc.get("lora_alpha", 32)
    if max_steps is None or int(max_steps) < 0:
        return f"lr{_fmt_lr(lr)}_gbs{gbs}_ga{ga}_ep{epochs}_len{max_len}_r{lora_r}_a{lora_alpha}"
    return f"lr{_fmt_lr(lr)}_gbs{gbs}_ga{ga}_ms{max_steps}_len{max_len}_r{lora_r}_a{lora_alpha}"


def _resolve_tb_logging_dir(cfg, architecture, algo_tag) -> str:
    env_dir = os.environ.get("TB_LOGGING_DIR", "").strip()
    if env_dir:
        return env_dir
    dc = cfg.get("data_config", {})
    data_tag = _sanitize_run_name(str(dc.get("datasets", dc.get("mixture", "data"))).replace(",", "_"))
    model_tag = _short_model_tag(architecture)
    hparams = os.environ.get("HPARAMS") or _build_hparams_tag(cfg)
    return f"./Output/Tensorboard/{model_tag}/{data_tag}/{algo_tag}/{hparams}"


def _resolve_output_dir(saved_models_root, architecture, algo_tag, ref, run_name):
    base = os.path.join(saved_models_root, architecture, algo_tag, ref, run_name)
    if not os.path.exists(base):
        return base
    for i in range(2, 100):
        candidate = f"{base}_v{i}"
        if not os.path.exists(candidate):
            return candidate
    return f"{base}_{datetime.datetime.now().strftime('%Y%m%d%H%M%S')}"


def main():
    _init_dist_npu()
    args = parse_args()
    cfg = load_config(args)
    
    # 获取配置值
    model_name = cfg.get("model_name", "DeepSeek-V2-Lite")
    model_type = cfg.get("model_type")
    ref = cfg.get("ref", "debug")
    use_custom_model = cfg.get("use_custom_model", False)
    
    # 训练配置
    tc = cfg.get("training_config", {})
    max_length = tc.get("max_length", 512)
    epochs = tc.get("epochs", 3)
    batch_size = tc.get("batch_size", tc.get("per_device_train_batch_size", 18))
    
    # 数据配置
    dc = cfg.get("data_config", {})
    data_source = dc.get("data_source", "json")
    datasets_str = dc.get("datasets", "flan,numina,glue")
    
    architecture = _resolve_architecture(cfg)
    algo_tag = _algo_tag(model_type)
    run_name = _build_run_name(cfg)

    saved_models_root = os.environ.get("SAVED_MODELS_ROOT", "/cache/SavedModels")
    os.makedirs(saved_models_root, exist_ok=True)
    logging_dir = _resolve_tb_logging_dir(cfg, architecture, algo_tag)
    os.makedirs(logging_dir, exist_ok=True)
    output_dir = _resolve_output_dir(saved_models_root, architecture, algo_tag, ref, run_name)
    # persist for upload scripts
    os.environ["TB_LOGGING_DIR"] = logging_dir
    with open(os.path.join(logging_dir, "hparams.json"), "w", encoding="utf-8") as f:
        json.dump(
            {
                "architecture": architecture,
                "algo_tag": algo_tag,
                "run_name": run_name,
                "training_config": tc,
                "data_config": dc,
                "lora_config": cfg.get("lora_config", {}),
            },
            f,
            indent=2,
            ensure_ascii=False,
            default=str,
        )

    rprint(f"=" * 60)
    rprint(f"[Config] model_name: {model_name}")
    rprint(f"[Config] architecture: {architecture}")
    rprint(f"[Config] algo_tag: {algo_tag}")
    rprint(f"[Config] model_type: {model_type}")
    rprint(f"[Config] use_custom_model: {use_custom_model}")
    rprint(f"[Config] ref: {ref}")
    rprint(f"[Config] run_name: {run_name}")
    rprint(f"[Config] logging_dir: {logging_dir}")
    rprint(f"[Config] output_dir: {output_dir}")
    rprint(f"=" * 60)

    # ZeRO-3: 必须在加载模型前启用 zero.Init, 使 from_pretrained 直接按 rank 分片参数
    deepspeed_config = args.deepspeed or cfg.get("deepspeed", None)
    _maybe_enable_zero3_init(
        deepspeed_config,
        micro_batch=batch_size,
        grad_acc=int(tc.get("gradient_accumulate_steps", 16)),
    )

    # 加载模型和 tokenizer
    model, tokenizer = get_model_and_tokenizer(cfg)

    # 解析数据集列表
    datasets_list = [d.strip().lower() for d in datasets_str.split(",") if d.strip()]
    rprint(f"[DATA] source={data_source}, datasets={datasets_list}")

    # 加载数据
    if data_source == "json":
        tokenized_ds = load_data_from_json(datasets_list, tokenizer, max_length)
    elif data_source == "mixed":
        tokenized_ds = load_data_from_mixed(dc, tokenizer, max_length)
    else:
        tokenized_ds = load_data_from_hf(datasets_list, tokenizer, max_length)
    rprint(f"[DATA] Total samples: {len(tokenized_ds)}")

    # LoRA
    # use_lora = cfg.get("use_lora", not use_custom_model)
    use_lora = True
    if use_lora:
        from peft import LoraConfig, TaskType, get_peft_model
        lora_cfg = cfg.get("lora_config", {})
        target_modules = list(lora_cfg.get("target_modules",
            ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
        # MoE router LoRA: MoEGate.router_proj (nn.Linear); base gate weights stay frozen
        train_router = lora_cfg.get("train_router", True)
        if isinstance(train_router, str):
            train_router = train_router.lower() in ("1", "true", "yes")
        if train_router and "router_proj" not in target_modules:
            target_modules.append("router_proj")
            rprint("[LoRA] train_router=1: adding target_modules+=router_proj")
        lora_config = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            target_modules=target_modules,
            inference_mode=False,
            r=lora_cfg.get("r", 8),
            lora_alpha=lora_cfg.get("lora_alpha", 32),
            lora_dropout=lora_cfg.get("lora_dropout", 0.1)
        )
        model = get_peft_model(model, lora_config)
        model.enable_input_require_grads()
        # 重建路由 rv_trained: PEFT 冻结了非 LoRA 参数, 重新解冻路由 prototype 使其可训练
        _unfreeze_recon_router_params(model)
        rprint("[LoRA] Applied LoRA configuration")
        rprint(model)

    # ZeRO-3 + 稀疏 MoE: 注册 leaf module 以避免集合通信死锁
    _maybe_register_moe_zero3_leaf(model, deepspeed_config)

    # LoRA/leaf 注册后确保权重在 CPU, 避免 DeepSpeed init 时整模 duplicate 到 NPU OOM
    # zero.Init 已分片参数时不要再 .cpu() (会破坏 ds 分片元数据)
    if not _ZERO3_INIT_ACTIVE:
        model = model.cpu()
    torch.npu.empty_cache()
    
    # 训练参数
    max_steps = int(tc.get("max_steps", -1))
    logging_steps = int(tc.get("logging_steps", 1))
    moe_metrics_steps = int(tc.get("moe_metrics_steps", os.environ.get("MOE_METRICS_STEPS", 50)))
    moe_eval_max_samples = int(tc.get("moe_eval_max_samples", os.environ.get("MOE_EVAL_MAX_SAMPLES", 1024)))
    training_args = TrainingArguments(
        output_dir=output_dir,
        num_train_epochs=epochs,
        max_steps=max_steps,
        per_device_train_batch_size=batch_size,
        warmup_steps=tc.get("warmup_steps", 500),
        weight_decay=tc.get("weight_decay", 0.01),
        logging_dir=logging_dir,
        logging_steps=logging_steps,
        save_steps=tc.get("save_steps", 1000),
        save_total_limit=tc.get("save_total_limit", 2),
        report_to="tensorboard",
        gradient_accumulation_steps=tc.get("gradient_accumulate_steps", 16),
        fp16=False, 
        bf16=True, 
        gradient_checkpointing=tc.get("gradient_checkpointing", True),
        gradient_checkpointing_kwargs={"use_reentrant": True},
        max_grad_norm=tc.get("gradient_clip_norm", 1.0),
        learning_rate=tc.get("lr", 5e-5),
        group_by_length=tc.get("group_by_length", False),
        dataloader_num_workers=tc.get("dataloader_num_workers", 4),
        dataloader_pin_memory=True,
        deepspeed=deepspeed_config,
    )
    
    if deepspeed_config:
        rprint(f"[DeepSpeed] Using config: {deepspeed_config}")

    # MoE metrics logger (rank0)
    moe_logger = None
    try:
        from Model._algorithms.moe_metrics import MoEMetricsLogger, install_router_stats_hooks

        num_experts = int(getattr(model.config, "n_routed_experts", getattr(model.config, "num_experts", 64)))
        top_k = int(getattr(model.config, "num_experts_per_tok", 6))
        moe_logger = MoEMetricsLogger(
            logging_dir=logging_dir,
            num_experts=num_experts,
            top_k=top_k,
            moe_metrics_steps=moe_metrics_steps,
            enabled=is_rank0(),
        )
        install_router_stats_hooks(model)
        rprint(f"[MoEMetrics] enabled={is_rank0()} steps={moe_metrics_steps} dir={logging_dir}")
    except Exception as e:
        rprint(f"[MoEMetrics] init failed: {e}")

    # 创建 Trainer
    trainer = TrainerWithASAMR(
        model_type=model_type,
        moe_logger=moe_logger,
        model=model,
        args=training_args,
        train_dataset=tokenized_ds,
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),
    )
    
    # 开始训练
    trainer.train()
    
    # 保存模型
    trainer.save_model(output_dir)
    
    # 保存配置
    if args.config:
        import shutil
        config_save_path = os.path.join(output_dir, "config.yaml")
        shutil.copy(args.config, config_save_path)
        rprint(f"[Save] Config saved to: {config_save_path}")
    
    rprint(f"[Save] Model saved to: {output_dir}")

    # End-of-train full MoE metrics (rank0)
    if is_rank0() and moe_logger is not None:
        try:
            from torch.utils.data import DataLoader, Subset
            from Model._algorithms.moe_metrics import save_metrics_json

            n = min(len(tokenized_ds), moe_eval_max_samples)
            subset = Subset(tokenized_ds, list(range(n)))
            loader = DataLoader(
                subset,
                batch_size=min(batch_size, 4),
                collate_fn=DataCollatorForSeq2Seq(tokenizer=tokenizer, padding=True),
                shuffle=False,
            )
            device = None
            try:
                device = trainer.model.device
            except Exception:
                device = None
            rprint(f"[MoEMetrics] full eval on n={n} samples...")
            result = moe_logger.compute_full(trainer.model, loader, max_samples=n, device=device)
            moe_logger.write_full_to_tb(result, step=int(trainer.state.global_step))
            metrics_path = os.path.join(logging_dir, "moe_metrics_final.json")
            # also under output_dir for upload convenience
            payload = {
                "source_tag": os.environ.get("TRAIN_TAG", ""),
                "logging_dir": logging_dir,
                **result,
            }
            save_metrics_json(metrics_path, payload)
            save_metrics_json(os.path.join(output_dir, "moe_metrics_final.json"), payload)
            os.environ["MOE_METRICS_JSON"] = metrics_path
            rprint(f"[MoEMetrics] saved {metrics_path}")
            rprint(f"[MoEMetrics] aggregate={result.get('aggregate')}")
        except Exception as e:
            rprint(f"[MoEMetrics] full eval failed: {e}")
        finally:
            moe_logger.close()


if __name__ == "__main__":
    main()