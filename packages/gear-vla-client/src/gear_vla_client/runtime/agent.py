from __future__ import annotations

from typing import Any, Mapping, Protocol


class Agent(Protocol):
    """Select one action for each runtime observation."""

    def act(self, observation: Mapping[str, Any]) -> Mapping[str, Any]: ...

    def reset(self) -> None: ...


__all__ = ["Agent"]
