"""Small typed registry shared by pluggable GearVLA interfaces."""

from __future__ import annotations

from typing import Generic, Iterator, TypeVar


ValueT = TypeVar("ValueT")


class NamedRegistry(Generic[ValueT]):
    """Own name validation, duplicate rejection, lookup, and enumeration."""

    def __init__(
        self,
        *,
        item_name: str,
        key_name: str,
        selection_name: str,
    ) -> None:
        self._item_name = item_name
        self._key_name = key_name
        self._selection_name = selection_name
        self._values: dict[str, ValueT] = {}

    def register(self, name: str, value: ValueT) -> None:
        if not name:
            raise ValueError(
                f"{self._item_name} {self._key_name} must be non-empty."
            )
        if name in self._values:
            raise ValueError(
                f"{self._item_name} {name!r} is already registered."
            )
        self._values[name] = value

    def get(self, name: str) -> ValueT:
        try:
            return self._values[name]
        except KeyError as exc:
            raise ValueError(
                f"Unsupported {self._selection_name}: {name!r}; "
                f"registered={self.names()}."
            ) from exc

    def names(self) -> tuple[str, ...]:
        return tuple(sorted(self._values))

    def items(self) -> Iterator[tuple[str, ValueT]]:
        return iter(self._values.items())


__all__ = ["NamedRegistry"]
