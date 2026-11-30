from __future__ import annotations

import torch
from torch import nn

from gear_vla.models.gear_vla_config import GearVLAConfig
from gear_vla.training.trainer import _select_parameters


class _Backbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.semantic_dim = 4
        self.mlp1 = nn.Sequential(nn.Identity(), nn.Linear(6, 3), nn.GELU())
        self.geometry_norm = nn.LayerNorm(2)
        self.vision_model = nn.Linear(2, 2)


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = _Backbone()


def test_geometry_connector_trains_the_complete_projection() -> None:
    model = _Model()

    selection = _select_parameters(
        model,
        GearVLAConfig(architecture="debug"),
        ("backbone.geometry_connector",),
    )
    model.backbone.mlp1[1].weight.sum().backward()

    gradient = model.backbone.mlp1[1].weight.grad
    assert selection.trainable_parameters > 0
    assert not model.backbone.vision_model.weight.requires_grad
    torch.testing.assert_close(gradient, torch.ones_like(gradient))
    assert model.backbone.mlp1[1].bias.requires_grad
