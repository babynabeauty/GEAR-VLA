from __future__ import annotations

from typing import Protocol

from .events import RuntimeEvent


class RuntimeObserver(Protocol):
    """Observe runtime events without participating in control flow."""

    def on_event(self, event: RuntimeEvent) -> None: ...


__all__ = ["RuntimeObserver"]
