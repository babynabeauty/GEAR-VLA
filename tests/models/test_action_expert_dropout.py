from __future__ import annotations

from types import SimpleNamespace

import pytest
from torch import nn

from gear_vla.models import gear_vla
from gear_vla.models.gear_vla_config import GearVLAConfig


class _BackboneAdapter:
    def __init__(self, **kwargs) -> None:
        del kwargs

    def load_model(self) -> nn.Module:
        return nn.Identity()

    def get_num_layers(self) -> int:
        return 2

    def get_kv_projection_dim(self) -> int:
        return 6

    def get_tokenizer(self) -> SimpleNamespace:
        return SimpleNamespace()


def test_action_expert_dropout_defaults_to_reference_value() -> None:
    config = GearVLAConfig(architecture="debug")

    assert config.action_expert_dropout == 0.0
    assert config.to_dict()["action_expert_dropout"] == 0.0


def test_create_iflybot_model_threads_action_expert_dropout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(gear_vla, "InternVLVGGTBackboneAdapter", _BackboneAdapter)
    config = GearVLAConfig(
        architecture="iflybot_vlm",
        base_model_path="unused",
        state_projector_enabled=False,
        action_expert_hidden_size=8,
        action_expert_num_heads=2,
        action_expert_dropout=0.25,
    )

    model = gear_vla.create_iflybot_model(config)

    assert [block.dropout.p for block in model.action_expert.blocks] == [0.25, 0.25]


@pytest.mark.parametrize("dropout", [-0.1, 1.1, float("nan")])
def test_action_expert_dropout_rejects_invalid_probability(dropout: float) -> None:
    config = GearVLAConfig(
        architecture="debug",
        action_expert_dropout=dropout,
    )

    with pytest.raises(ValueError, match="action_expert_dropout"):
        config.validate()
