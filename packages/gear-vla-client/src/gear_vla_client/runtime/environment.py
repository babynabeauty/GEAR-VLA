from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol


@dataclass(frozen=True)
class EnvironmentState:
    """Observation and episode status after reset or one action."""

    observation: Mapping[str, Any]
    terminated: bool = False
    truncated: bool = False
    success: bool | None = None
    info: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.terminated and self.truncated:
            raise ValueError(
                "EnvironmentState cannot be both terminated and truncated."
            )
        if self.success is True and not self.terminated:
            raise ValueError("A successful EnvironmentState must be terminated.")

class Environment(Protocol):
    """Reset and advance episodes; callers retain resource ownership."""

    def reset(self) -> EnvironmentState: ...

    def step(self, action: Mapping[str, Any]) -> EnvironmentState: ...


__all__ = ["Environment", "EnvironmentState"]
