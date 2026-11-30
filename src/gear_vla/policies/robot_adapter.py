"""Registered robot configuration and transform adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Protocol, runtime_checkable

from gear_vla.shared.registry import NamedRegistry


@runtime_checkable
class RobotPolicyConfig(Protocol):
    @property
    def kind(self) -> str: ...

    @property
    def state_projector_name(self) -> str: ...

    @property
    def state_projector_input_dim(self) -> int: ...

    @property
    def action_horizon(self) -> int: ...

    @property
    def model_action_frequency_hz(self) -> float: ...

    @property
    def effective_action_duration_seconds(self) -> float: ...

    @property
    def has_rmat6d_action_layout(self) -> bool: ...

    def validate(self) -> None: ...


class RobotInputs(Protocol):
    def __call__(self, data: Mapping[str, Any]) -> Mapping[str, Any]: ...

    def transform_training_targets(
        self,
        data: Mapping[str, Any],
        *,
        observation: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]: ...


class RobotOutputs(Protocol):
    def __call__(self, data: Mapping[str, Any]) -> Mapping[str, Any]: ...


ConfigFactory = Callable[[Mapping[str, Any]], RobotPolicyConfig]
InputsFactory = Callable[
    [RobotPolicyConfig, Mapping[str, Any]],
    RobotInputs,
]
OutputsFactory = Callable[
    [RobotPolicyConfig, Mapping[str, Any]],
    RobotOutputs,
]


@dataclass(frozen=True)
class RobotAdapter:
    """Own one robot's config parsing and bidirectional transforms."""

    kind: str
    config_type: type
    config_factory: ConfigFactory
    inputs_factory: InputsFactory
    outputs_factory: OutputsFactory


_ADAPTERS_BY_KIND = NamedRegistry[RobotAdapter](
    item_name="Robot adapter",
    key_name="kind",
    selection_name="policy robot kind",
)
_ADAPTERS_BY_TYPE: dict[type, RobotAdapter] = {}


def register_robot_adapter(adapter: RobotAdapter) -> None:
    """Register one robot without changing config, training, or inference."""

    if adapter.config_type in _ADAPTERS_BY_TYPE:
        raise ValueError(
            f"Robot config type {adapter.config_type.__name__!r} is already registered."
        )
    _ADAPTERS_BY_KIND.register(adapter.kind, adapter)
    _ADAPTERS_BY_TYPE[adapter.config_type] = adapter


def get_robot_adapter(config_or_kind: RobotPolicyConfig | str) -> RobotAdapter:
    if isinstance(config_or_kind, str):
        return _ADAPTERS_BY_KIND.get(config_or_kind)
    for config_type, adapter in _ADAPTERS_BY_TYPE.items():
        if isinstance(config_or_kind, config_type):
            return adapter
    raise TypeError(
        f"No robot adapter is registered for {type(config_or_kind).__name__}."
    )


def parse_robot_config(payload: Any) -> RobotPolicyConfig:
    if not isinstance(payload, Mapping):
        get_robot_adapter(payload)
        return payload
    values = dict(payload)
    kind = str(values.pop("kind", "sppro"))
    config = get_robot_adapter(kind).config_factory(values)
    config.validate()
    return config


def create_robot_inputs(
    config: RobotPolicyConfig,
    norm_stats: Mapping[str, Any],
) -> RobotInputs:
    config.validate()
    return get_robot_adapter(config).inputs_factory(config, norm_stats)


def create_robot_outputs(
    config: RobotPolicyConfig,
    norm_stats: Mapping[str, Any],
) -> RobotOutputs:
    config.validate()
    return get_robot_adapter(config).outputs_factory(config, norm_stats)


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
