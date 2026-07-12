import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Investigation.intervention import weighted_expert_sum


class ScaleExpert(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, x):
        return x * self.scale


def test_weighted_expert_sum_uses_matrix_topk_without_model_specific_moe_infer():
    experts = nn.ModuleList([ScaleExpert(1.0), ScaleExpert(2.0), ScaleExpert(3.0)])
    h = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    topk_idx = torch.tensor([[0, 2], [1, 2]])
    topk_weight = torch.tensor([[0.25, 0.5], [0.75, 0.25]])

    out = weighted_expert_sum(h, experts, topk_idx, topk_weight)

    expected = torch.stack([
        h[0] * 1.0 * 0.25 + h[0] * 3.0 * 0.5,
        h[1] * 2.0 * 0.75 + h[1] * 3.0 * 0.25,
    ])
    assert torch.allclose(out, expected)
