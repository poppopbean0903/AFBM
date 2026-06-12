# coding=utf-8
"""DeepSeek V2 Lite Configuration with Algorithm-specific Extensions"""
from transformers.configuration_utils import PretrainedConfig
from transformers.utils import logging

logger = logging.get_logger(__name__)


class DeepseekV2Config(PretrainedConfig):
    """Base configuration for DeepSeek V2 models."""
    
    model_type = "deepseek_v2"
    keys_to_ignore_at_inference = ["past_key_values"]

    def __init__(
        self,
        vocab_size=102400,
        hidden_size=4096,
        intermediate_size=11008,
        moe_intermediate_size=1407,
        num_hidden_layers=30,
        num_attention_heads=32,
        num_key_value_heads=32,
        n_shared_experts=None,
        n_routed_experts=None,
        ep_size=1,
        routed_scaling_factor=1.0,
        kv_lora_rank=512,
        q_lora_rank=1536,
        qk_rope_head_dim=64,
        v_head_dim=128,
        qk_nope_head_dim=128,
        topk_method='gready',
        n_group=None,
        topk_group=None,
        num_experts_per_tok=None,
        moe_layer_freq=1,
        first_k_dense_replace=0,
        norm_topk_prob=False,
        scoring_func='softmax',
        aux_loss_alpha=0.001,
        seq_aux=True,
        hidden_act="silu",
        max_position_embeddings=2048,
        initializer_range=0.02,
        rms_norm_eps=1e-6,
        use_cache=True,
        pad_token_id=None,
        bos_token_id=100000,
        eos_token_id=100001,
        pretraining_tp=1,
        tie_word_embeddings=False,
        rope_theta=10000.0,
        rope_scaling=None,
        attention_bias=False,
        attention_dropout=0.0,
        # AFBM specific
        variance_loss_weight=0.01,
        ortho_loss_weight=0.0001,
        **kwargs,
    ):
        self.vocab_size = vocab_size
        self.max_position_embeddings = max_position_embeddings
        self.hidden_size = hidden_size
        self.intermediate_size = intermediate_size
        self.moe_intermediate_size = moe_intermediate_size
        self.num_hidden_layers = num_hidden_layers
        self.num_attention_heads = num_attention_heads
        self.n_shared_experts = n_shared_experts
        self.n_routed_experts = n_routed_experts
        self.ep_size = ep_size
        self.routed_scaling_factor = routed_scaling_factor
        self.kv_lora_rank = kv_lora_rank
        self.q_lora_rank = q_lora_rank
        self.qk_rope_head_dim = qk_rope_head_dim
        self.v_head_dim = v_head_dim
        self.qk_nope_head_dim = qk_nope_head_dim
        self.topk_method = topk_method
        self.n_group = n_group
        self.topk_group = topk_group
        self.num_experts_per_tok = num_experts_per_tok
        self.moe_layer_freq = moe_layer_freq
        self.first_k_dense_replace = first_k_dense_replace
        self.norm_topk_prob = norm_topk_prob
        self.scoring_func = scoring_func
        self.aux_loss_alpha = aux_loss_alpha
        self.seq_aux = seq_aux
        self.variance_loss_weight = variance_loss_weight
        self.ortho_loss_weight = ortho_loss_weight
        
        if num_key_value_heads is None:
            num_key_value_heads = num_attention_heads
        self.num_key_value_heads = num_key_value_heads
        self.hidden_act = hidden_act
        self.initializer_range = initializer_range
        self.rms_norm_eps = rms_norm_eps
        self.pretraining_tp = pretraining_tp
        self.use_cache = use_cache
        self.rope_theta = rope_theta
        self.rope_scaling = rope_scaling
        self.attention_bias = attention_bias
        self.attention_dropout = attention_dropout

        super().__init__(
            pad_token_id=pad_token_id,
            bos_token_id=bos_token_id,
            eos_token_id=eos_token_id,
            tie_word_embeddings=tie_word_embeddings,
            **kwargs,
        )


class DeepseekV2Config_AFBM(DeepseekV2Config):
    """AFBM: Aux-loss Free Balance MoE (原始算法)"""
    model_type = "deepseek_v2_afbm"
    
    def __init__(
        self,
        variance_loss_weight=0.01,
        ortho_loss_weight=0.0001,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.variance_loss_weight = variance_loss_weight
        self.ortho_loss_weight = ortho_loss_weight


class DeepseekV2Config_ASAMR(DeepseekV2Config):
    """ASAMR: Adaptive Sharpness-Aware Minimization for MoE Routing"""
    model_type = "deepseek_v2_asamr"
    
    def __init__(
        self,
        asamr_rho=0.01,
        asamr_tau=1e-6,
        asamr_enabled=True,
        asamr_weak_center_mode="tokenwise_top2k",
        asamr_activation_n=None,
        asamr_activation_m=None,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.asamr_rho = asamr_rho
        self.asamr_tau = asamr_tau
        self.asamr_enabled = asamr_enabled
        self.asamr_weak_center_mode = asamr_weak_center_mode
        self.asamr_activation_n = asamr_activation_n
        self.asamr_activation_m = asamr_activation_m


class DeepseekV2Config_AWR(DeepseekV2Config):
    """AWR: Adaptive Weight Router - 使用专家权重行均值作为路由向量"""
    model_type = "deepseek_v2_awr"
    
    def __init__(
        self,
        router_temperature=1.0,
        use_cosine_similarity=False,
        normalize_routing_vectors=False,
        use_lossfree_balancing=False,
        lfb_update_rate=1e-3,
        lfb_update_rule="sign",
        lfb_use_multiplicative_bias=False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.router_temperature = router_temperature
        self.use_cosine_similarity = use_cosine_similarity
        self.normalize_routing_vectors = normalize_routing_vectors
        self.use_lossfree_balancing = use_lossfree_balancing
        self.lfb_update_rate = lfb_update_rate
        self.lfb_update_rule = lfb_update_rule
        self.lfb_use_multiplicative_bias = lfb_use_multiplicative_bias


class DeepseekV2Config_ASAMWR(DeepseekV2Config):
    """ASAMWR: Adaptive Sharpness-Aware Minimization with Weight-derived Router
    结合 ASAMR 专家扰动和 AWR 权重派生路由
    """
    model_type = "deepseek_v2_asamwr"
    
    def __init__(
        self,
        # ASAMR parameters
        asamr_rho=0.01,
        asamr_tau=1e-6,
        asamr_enabled=True,
        asamr_weak_center_mode="tokenwise_top2k",
        # AWR parameters
        router_temperature=1.0,
        use_cosine_similarity=False,
        normalize_routing_vectors=False,
        use_lossfree_balancing=False,
        lfb_update_rate=1e-3,
        lfb_update_rule="sign",
        lfb_use_multiplicative_bias=False,
        **kwargs,
    ):
        super().__init__(**kwargs)
        # ASAMR
        self.asamr_rho = asamr_rho
        self.asamr_tau = asamr_tau
        self.asamr_enabled = asamr_enabled
        self.asamr_weak_center_mode = asamr_weak_center_mode
        # AWR
        self.router_temperature = router_temperature
        self.use_cosine_similarity = use_cosine_similarity
        self.normalize_routing_vectors = normalize_routing_vectors
        self.use_lossfree_balancing = use_lossfree_balancing
        self.lfb_update_rate = lfb_update_rate
        self.lfb_update_rule = lfb_update_rule
        self.lfb_use_multiplicative_bias = lfb_use_multiplicative_bias


class DeepseekV2Config_AuxLoss(DeepseekV2Config):
    """Aux Loss: 标准学习型 router + Switch Transformer 负载均衡辅助损失
    aux = alpha * N * sum_i (f_i * P_i)
    """
    model_type = "deepseek_v2_auxloss"

    def __init__(
        self,
        aux_loss_alpha=0.01,
        seq_aux=True,
        **kwargs,
    ):
        kwargs["aux_loss_alpha"] = aux_loss_alpha
        kwargs["seq_aux"] = seq_aux
        super().__init__(**kwargs)


class DeepseekV2Config_GShard(DeepseekV2Config):
    """GShard: top-2 门控 + 专家容量(溢出丢弃) + GShard 负载均衡损失
    aux = alpha * E * sum_i (me_i * ce_i)
    """
    model_type = "deepseek_v2_gshard"

    def __init__(
        self,
        aux_loss_alpha=0.01,
        capacity_factor=1.25,
        second_expert_policy="sampling",  # all | sampling | random
        drop_tokens=True,
        **kwargs,
    ):
        kwargs["aux_loss_alpha"] = aux_loss_alpha
        super().__init__(**kwargs)
        self.capacity_factor = capacity_factor
        self.second_expert_policy = second_expert_policy
        self.drop_tokens = drop_tokens


class DeepseekV2Config_STMoE(DeepseekV2Config):
    """ST-MoE: router z-loss + 负载均衡 aux loss + router dropout (训练稳定化)"""
    model_type = "deepseek_v2_stmoe"

    def __init__(
        self,
        aux_loss_alpha=0.01,
        seq_aux=True,
        router_z_loss_coef=1e-3,
        router_dropout=0.0,
        **kwargs,
    ):
        kwargs["aux_loss_alpha"] = aux_loss_alpha
        kwargs["seq_aux"] = seq_aux
        super().__init__(**kwargs)
        self.router_z_loss_coef = router_z_loss_coef
        self.router_dropout = router_dropout


class DeepseekV2Config_LossFree(DeepseekV2Config):
    """Loss-Free Balancing: 标准学习型 router + 每专家偏置(仅影响选择)，无辅助损失
    bias_i += u * sign(avg_count - count_i)
    """
    model_type = "deepseek_v2_lossfree"

    def __init__(
        self,
        lfb_update_rate=1e-3,
        lfb_update_rule="sign",  # sign | linear
        aux_loss_alpha=0.0,
        **kwargs,
    ):
        kwargs["aux_loss_alpha"] = aux_loss_alpha
        super().__init__(**kwargs)
        self.lfb_update_rate = lfb_update_rate
        self.lfb_update_rule = lfb_update_rule
