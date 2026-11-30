from __future__ import annotations

from dataclasses import fields, is_dataclass
from typing import Any

import torch


def move_to_device(
    value: Any,
    device: torch.device | str,
    *,
    dtype: torch.dtype | None = None,
) -> Any:
    """Move tensor-bearing public contracts without changing integer dtypes."""

    if torch.is_tensor(value):
        target_dtype = dtype if dtype is not None and value.is_floating_point() else None
        return value.to(device=device, dtype=target_dtype)
    if is_dataclass(value) and not isinstance(value, type):
        return type(value)(
            **{
                field.name: move_to_device(
                    getattr(value, field.name),
                    device,
                    dtype=dtype,
                )
                for field in fields(value)
            }
        )
    if isinstance(value, dict):
        return {
            key: move_to_device(item, device, dtype=dtype)
            for key, item in value.items()
        }
    if isinstance(value, tuple):
        return tuple(move_to_device(item, device, dtype=dtype) for item in value)
    if isinstance(value, list):
        return [move_to_device(item, device, dtype=dtype) for item in value]
    return value


__all__ = ["move_to_device"]
