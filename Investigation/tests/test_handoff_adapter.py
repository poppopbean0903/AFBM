import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Investigation.handoff_adapters import MoEHandoffAdapter


class ToyGate(nn.Module):
    top_k = 1
    routed_scaling_factor = 1.0

    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.tensor([[1.0, 0.0], [0.0, 1.0]]))

    def forward(self, hidden_states):
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        scores = torch.softmax(flat @ self.weight.T, dim=-1)
        topk_weight, topk_idx = torch.topk(scores, k=1, dim=-1)
        return topk_idx, topk_weight, None


class TwoValueGate(ToyGate):
    def forward(self, hidden_states):
        topk_idx, topk_weight, _ = super().forward(hidden_states)
        return topk_idx, topk_weight


class ScaleExpert(nn.Module):
    def __init__(self, scale):
        super().__init__()
        self.scale = scale

    def forward(self, x):
        return x * self.scale


class ToyMoE(nn.Module):
    def __init__(self, gate=None):
        super().__init__()
        self.gate = gate or ToyGate()
        self.experts = nn.ModuleList([ScaleExpert(1.0), ScaleExpert(2.0)])

    def forward(self, hidden_states):
        topk_idx, topk_weight, _ = self.gate(hidden_states)
        flat = hidden_states.reshape(-1, hidden_states.shape[-1])
        y = self.moe_infer(flat, topk_idx, topk_weight)
        return y.reshape_as(hidden_states)

    def moe_infer(self, x, topk_ids, topk_weight):
        out = torch.zeros_like(x)
        for row in range(x.shape[0]):
            for col in range(topk_ids.shape[1]):
                eid = int(topk_ids[row, col])
                out[row] += self.experts[eid](x[row : row + 1])[0] * topk_weight[row, col]
        return out


class FlatOnlyMoE(ToyMoE):
    def moe_infer(self, x, flat_expert_indices, flat_expert_weights):
        if flat_expert_indices.dim() != 1:
            raise RuntimeError("expected flat expert indices")
        return super().moe_infer(x, flat_expert_indices.view(x.shape[0], -1), flat_expert_weights.view(x.shape[0], -1))


class ToyAttention(nn.Module):
    def forward(self, hidden_states, **_kwargs):
        return torch.zeros_like(hidden_states), None, None


class ToyLayer(nn.Module):
    def __init__(self, mlp=None):
        super().__init__()
        self.input_layernorm = nn.Identity()
        self.self_attn = ToyAttention()
        self.post_attention_layernorm = nn.Identity()
        self.mlp = mlp or ToyMoE()

    def forward(self, hidden_states, **kwargs):
        residual = hidden_states
        attn_out, attn_weights, present = self.self_attn(hidden_states=self.input_layernorm(hidden_states), **kwargs)
        hidden_states = residual + attn_out
        residual = hidden_states
        hidden_states = self.mlp(self.post_attention_layernorm(hidden_states))
        return (residual + hidden_states,)


class ToyModel(nn.Module):
    def __init__(self, mlp=None):
        super().__init__()
        self.model = nn.Module()
        self.model.layers = nn.ModuleList([ToyLayer(mlp=mlp)])


def test_patch_token_routed_output_only_changes_target_token():
    model = ToyModel()
    adapter = MoEHandoffAdapter(model)
    x = torch.tensor([[[2.0, 0.0], [0.0, 3.0]]])

    baseline = model.model.layers[0](x)[0]
    with adapter.patch_token_routed_output(0, token_pos=1, experts=[1], weights=torch.tensor([1.0])):
        patched = model.model.layers[0](x)[0]

    assert torch.allclose(patched[0, 0], baseline[0, 0])
    assert torch.allclose(patched[0, 1], x[0, 1] + 2.0 * x[0, 1])


def test_routed_aggregate_does_not_depend_on_model_specific_moe_infer_shape():
    model = ToyModel(mlp=FlatOnlyMoE())
    adapter = MoEHandoffAdapter(model)

    out = adapter.routed_aggregate(0, torch.tensor([2.0, 0.0]), [1], torch.tensor([0.25]))

    assert torch.allclose(out, torch.tensor([[1.0, 0.0]]))


def test_router_state_accepts_gates_without_aux_loss_output():
    model = ToyModel(mlp=ToyMoE(gate=TwoValueGate()))
    adapter = MoEHandoffAdapter(model)

    state = adapter.router_state(0, torch.tensor([2.0, 0.0]))

    assert state.topk_idx.tolist() == [0]
    assert state.topk_weight.shape == torch.Size([1])
