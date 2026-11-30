from .gear_vla_config import GearVLAConfig
from .model import (
    ActionPrediction,
    GearVLAModel,
    create_model,
    create_model_transform,
    create_observation,
)


def __getattr__(name: str):
    if name == "GearVLA":
        from .gear_vla import GearVLA

        return GearVLA
    raise AttributeError(name)

__all__ = [
    "ActionPrediction",
    "GearVLA",
    "GearVLAConfig",
    "GearVLAModel",
    "create_model",
    "create_model_transform",
    "create_observation",
]
