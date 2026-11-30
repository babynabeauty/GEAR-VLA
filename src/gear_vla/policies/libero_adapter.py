"""LIBERO example implementation of the registered robot seam."""

from __future__ import annotations

from typing import Any, Mapping

from .libero_policy import LiberoInputs, LiberoOutputs, LiberoPolicyConfig
from .robot_adapter import (
    RobotAdapter,
    RobotInputs,
    RobotOutputs,
    RobotPolicyConfig,
    register_robot_adapter,
)


def _config(values: Mapping[str, Any]) -> RobotPolicyConfig:
    return LiberoPolicyConfig(**values)


def _inputs(
    config: RobotPolicyConfig,
    norm_stats: Mapping[str, Any],
) -> RobotInputs:
    if not isinstance(config, LiberoPolicyConfig):
        raise TypeError("LIBERO adapter requires LiberoPolicyConfig.")
    return LiberoInputs(config=config, norm_stats=norm_stats)


def _outputs(
    config: RobotPolicyConfig,
    norm_stats: Mapping[str, Any],
) -> RobotOutputs:
    if not isinstance(config, LiberoPolicyConfig):
        raise TypeError("LIBERO adapter requires LiberoPolicyConfig.")
    return LiberoOutputs(config=config, norm_stats=norm_stats)


register_robot_adapter(
    RobotAdapter(
        kind="libero",
        config_type=LiberoPolicyConfig,
        config_factory=_config,
        inputs_factory=_inputs,
        outputs_factory=_outputs,
    )
)
