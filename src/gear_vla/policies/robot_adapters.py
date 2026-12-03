"""Built-in robot adapters and the public robot registry."""

from . import libero_adapter as _libero_adapter  # noqa: F401
from . import sppro_adapter as _sppro_adapter  # noqa: F401
from .robot_adapter import (
    RobotAdapter,
    RobotInputs,
    RobotOutputs,
    RobotPolicyConfig,
    create_robot_inputs,
    create_robot_outputs,
    get_robot_adapter,
    parse_robot_config,
    register_robot_adapter,
)

__all__ = [
    "RobotAdapter",
    "RobotInputs",
    "RobotOutputs",
    "RobotPolicyConfig",
    "create_robot_inputs",
    "create_robot_outputs",
    "get_robot_adapter",
    "parse_robot_config",
    "register_robot_adapter",
]
