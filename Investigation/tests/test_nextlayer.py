import math
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Investigation.nextlayer import NextLayerScorer


def apply_rotary_pos_emb(q, k, cos, sin, position_ids):
    return q, k


class IdentityRotary:
    def __call__(self, value_states, seq_len=None):
        return None, None


class StandardAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.num_heads = 2
        self.num_key_value_heads = 1
        self.num_key_value_groups = 2
        self.head_dim = 2
        self.q_proj = nn.Linear(4, 4, bias=False)
        self.k_proj = nn.Linear(4, 2, bias=False)
        self.v_proj = nn.Linear(4, 2, bias=False)
        self.o_proj = nn.Identity()
        self.rotary_emb = IdentityRotary()
        nn.init.eye_(self.q_proj.weight)
        self.k_proj.weight.data.copy_(torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]]))
        self.v_proj.weight.data.copy_(torch.tensor([[0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]]))


class StandardLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.self_attn = StandardAttention()
        self.input_layernorm = nn.Identity()
        self.post_attention_layernorm = nn.Identity()


def test_next_layer_scorer_supports_standard_attention_without_softmax_scale():
    layer = StandardLayer()
    scorer = NextLayerScorer(layer, attention_mask=None, position_ids=torch.tensor([[0, 1]]))

    x = torch.tensor([[[1.0, 0.0, 2.0, 0.0], [0.0, 1.0, 0.0, 2.0]]])
    scorer.set_baseline_context(x)
    out = scorer.next_router_input_prefill(x)

    assert scorer.softmax_scale == pytest.approx(1 / math.sqrt(2))
    assert out.shape == x.shape
    assert torch.isfinite(out).all()
