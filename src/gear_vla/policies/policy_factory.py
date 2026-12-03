from __future__ import annotations

from pathlib import Path

import torch

from gear_vla.models.checkpoint import VlaCheckpoint
from gear_vla.models.model import create_model, create_model_transform
from gear_vla.shared.assets import load_norm_stats

from .policy import GearVLAPolicy
from .policy_config import (
    PolicyConfig,
    policy_normalization_path,
    resolve_policy_checkpoint_path,
)
from .robot_adapters import create_robot_inputs, create_robot_outputs


def _policy_dtype(name: str) -> torch.dtype:
    normalized = name.lower()
    if normalized in {"float32", "fp32"}:
        return torch.float32
    if normalized in {"bfloat16", "bf16"}:
        return torch.bfloat16
    if normalized in {"float16", "fp16"}:
        return torch.float16
    raise ValueError(f"Unsupported policy precision: {name!r}.")


def _policy_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


def create_trained_policy(
    *,
    config: PolicyConfig,
    checkpoint_path: str | Path | None = None,
) -> GearVLAPolicy:
    resolved_checkpoint = resolve_policy_checkpoint_path(config, checkpoint_path)
    norm_stats = load_norm_stats(policy_normalization_path(config, resolved_checkpoint))
    checkpoint = VlaCheckpoint.open(resolved_checkpoint)
    model = create_model(config.model, torch_dtype=_policy_dtype(config.precision))
    checkpoint.load_into(model)
    inputs = create_robot_inputs(config.robot, norm_stats)
    outputs = create_robot_outputs(config.robot, norm_stats)
    return GearVLAPolicy(
        model=model,
        inputs=inputs,
        outputs=outputs,
        model_transform=create_model_transform(config.model),
        device=_policy_device(config.device),
        dtype=_policy_dtype(config.precision),
        num_steps=config.num_steps,
        execute_steps=config.execute_steps,
        replan_interval=config.replan_interval,
        timeout_s=config.timeout_s,
    )


__all__ = ["create_trained_policy"]
