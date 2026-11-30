"""SPPRO implementation of the registered robot seam."""

from __future__ import annotations

from typing import Any, Mapping

from .robot_adapter import (
    RobotAdapter,
    RobotInputs,
    RobotOutputs,
    RobotPolicyConfig,
    register_robot_adapter,
)
from .sppro_policy import SPPROInputs, SPPROOutputs, SPPROPolicyConfig


def _config(values: Mapping[str, Any]) -> RobotPolicyConfig:
    return SPPROPolicyConfig(**values)


def _inputs(
    config: RobotPolicyConfig,
    norm_stats: Mapping[str, Any],
) -> RobotInputs:
    if not isinstance(config, SPPROPolicyConfig):
        raise TypeError("SPPRO adapter requires SPPROPolicyConfig.")
    return SPPROInputs(config=config, norm_stats=norm_stats)


def _outputs(
    config: RobotPolicyConfig,
    norm_stats: Mapping[str, Any],
) -> RobotOutputs:
    if not isinstance(config, SPPROPolicyConfig):
        raise TypeError("SPPRO adapter requires SPPROPolicyConfig.")
    return SPPROOutputs(config=config, norm_stats=norm_stats)


register_robot_adapter(
    RobotAdapter(
        kind="sppro",
        config_type=SPPROPolicyConfig,
        config_factory=_config,
        inputs_factory=_inputs,
        outputs_factory=_outputs,
    )
)
