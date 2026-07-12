import json
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Investigation.handoff_core import (
    InterventionInputs,
    ShardedInterventionWriter,
    build_intervention,
    compute_control_metrics,
    prepare_weights,
)


def test_native_mass_remove_and_add_keep_router_contributions_unscaled():
    inputs = InterventionInputs(
        original_experts=[1, 3],
        ranked_experts=[1, 3, 2, 0, 4],
        bottom_experts=[4, 0, 2, 3, 1],
        router_scores=torch.tensor([0.05, 0.40, 0.10, 0.30, 0.15]),
        original_weights=torch.tensor([0.8, 0.6]),
        top_k=2,
        seed=123,
    )

    removed = build_intervention("remove_top1", inputs)
    assert removed.experts == [3]
    removed_w = prepare_weights(removed.experts, inputs, "native_mass", routed_scaling_factor=2.0)
    assert torch.allclose(removed_w, torch.tensor([0.6]))

    added = build_intervention("add_bottom1", inputs)
    assert added.experts == [1, 3, 4]
    added_w = prepare_weights(added.experts, inputs, "native_mass", routed_scaling_factor=2.0)
    assert torch.allclose(added_w, torch.tensor([0.8, 0.6, 0.30]))


def test_renormalized_weights_softmax_over_new_set_with_scaling():
    inputs = InterventionInputs(
        original_experts=[1, 3],
        ranked_experts=[1, 3, 2, 0],
        bottom_experts=[0, 2, 3, 1],
        router_scores=torch.tensor([0.05, 0.40, 0.10, 0.30]),
        router_logits=torch.tensor([-3.0, 2.0, 0.0, 1.0]),
        original_weights=torch.tensor([0.8, 0.6]),
        top_k=2,
        seed=0,
    )

    replaced = build_intervention("replace_top1_bottom1", inputs)
    assert replaced.experts == [3, 0]
    weights = prepare_weights(replaced.experts, inputs, "renormalized", routed_scaling_factor=2.0)
    expected = torch.softmax(torch.tensor([1.0, -3.0]), dim=0) * 2.0
    assert torch.allclose(weights, expected)


def test_control_metrics_project_into_router_row_space_without_normalizing_input():
    W = torch.tensor([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
    x_star = torch.tensor([3.0, 4.0, 10.0])
    x_i = torch.tensor([0.0, 4.0, 10.0])
    x_zero = torch.tensor([0.0, 0.0, 10.0])

    metrics = compute_control_metrics(x_i=x_i, x_star=x_star, x_zero=x_zero, router_weight=W, top_k=1)

    assert torch.allclose(metrics["c_star"], torch.tensor([3.0, 4.0, 0.0]), atol=1e-5)
    assert torch.allclose(metrics["c_i"], torch.tensor([0.0, 4.0, 0.0]), atol=1e-5)
    assert metrics["control_norm_ratio"] == pytest.approx(torch.linalg.norm(torch.tensor([0.0, 4.0])).item() / 5.0)
    assert metrics["next_layer_topk_overlap"] == 1.0
    assert metrics["next_layer_router_entropy"] >= 0.0


def test_writer_partitions_by_intervention_and_weight_policy(tmp_path):
    writer = ShardedInterventionWriter(tmp_path, shard_size=2)
    row = {
        "intervention": "add_bottom1",
        "weight_policy": "native_mass",
        "sample_id": 0,
        "pos": 3,
        "original_experts": json.dumps([1, 3]),
        "new_experts": json.dumps([1, 3, 4]),
    }
    writer.add(row)
    writer.flush_all()

    out_dir = tmp_path / "interventions" / "add_bottom1" / "native_mass"
    files = list(out_dir.glob("shard_*.csv")) + list(out_dir.glob("shard_*.parquet"))
    assert len(files) == 1
