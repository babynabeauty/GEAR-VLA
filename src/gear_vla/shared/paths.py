"""Path resolution shared by training and serving configuration loaders."""

from __future__ import annotations

import os
import re
from pathlib import Path


_UNEXPANDED_VARIABLE = re.compile(r"\$(?:\{[^}]+\}|[A-Za-z_][A-Za-z0-9_]*)")


def resolve_path(value: str | Path, *, root: Path) -> Path:
    """Resolve a config path relative to ``root`` after environment expansion.

    Release recipes can use values such as ``${GEAR_VLA_PRETRAINED_270K}``
    for artifacts that cannot be distributed with the source repository. An
    unset variable fails at config load time with a useful error instead of
    producing a path containing a literal ``$``.
    """

    raw = str(value)
    for match in _UNEXPANDED_VARIABLE.finditer(raw):
        variable = match.group(0)[1:].removeprefix("{").removesuffix("}")
        if os.environ.get(variable) == "":
            raise ValueError(f"Environment variable {variable!r} must not be empty.")
    expanded = os.path.expandvars(raw)
    if not expanded:
        raise ValueError("Configuration path must not be empty after environment expansion.")
    unresolved = _UNEXPANDED_VARIABLE.search(expanded)
    if unresolved is not None:
        raise ValueError(
            f"Configuration path {value!r} references unset environment variable "
            f"{unresolved.group(0)}."
        )
    path = Path(expanded).expanduser()
    return path if path.is_absolute() else root / path


__all__ = ["resolve_path"]
