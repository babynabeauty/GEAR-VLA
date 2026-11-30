from __future__ import annotations

from typing import Any, Mapping, Protocol


class Policy(Protocol):
    """A local or remote policy that predicts an action chunk."""

    def infer(self, observation: Mapping[str, Any]) -> Mapping[str, Any]: ...

    def reset(self) -> None: ...


__all__ = ["Policy"]
