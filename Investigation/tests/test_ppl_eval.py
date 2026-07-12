import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Investigation.eval.ppl_eval import forward_for_loss


class RecordingModel:
    def __init__(self):
        self.kwargs = None

    def __call__(self, **kwargs):
        self.kwargs = kwargs
        return SimpleNamespace(loss=torch.tensor(1.0))


def test_forward_for_loss_disables_cache_for_remote_code_compatibility():
    model = RecordingModel()
    batch = {"input_ids": torch.tensor([[1, 2]]), "labels": torch.tensor([[1, 2]])}

    forward_for_loss(model, batch)

    assert model.kwargs["use_cache"] is False
