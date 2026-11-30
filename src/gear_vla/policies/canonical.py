"""Robot-neutral policy transforms for canonical observations and actions."""

from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from PIL import Image


CAMERA_ORDER = ("head", "left_wrist", "right_wrist")
ARM_NAMES = ("left", "right")
IDENTITY_RMAT6D = np.array(
    [1.0, 0.0, 0.0, 0.0, 1.0, 0.0],
    dtype=np.float32,
)


def parse_policy_image(value: Any, image_size: int) -> np.ndarray:
    image = np.asarray(value)
    if np.issubdtype(image.dtype, np.floating):
        image = np.clip(image * 255.0, 0.0, 255.0).astype(np.uint8)
    if image.ndim == 3 and image.shape[0] == 3:
        image = image.transpose(1, 2, 0)
    if image.ndim != 3 or image.shape[-1] != 3:
        raise ValueError(f"Policy images must be RGB arrays, got {image.shape}.")
    resized = Image.fromarray(image.astype(np.uint8)).resize(
        (image_size, image_size),
        resample=Image.Resampling.LANCZOS,
    )
    return np.asarray(resized, dtype=np.uint8)


def rotation_to_rmat6d(rotation: np.ndarray) -> np.ndarray:
    return rotation[..., :, :2].swapaxes(-1, -2).reshape(
        *rotation.shape[:-2],
        6,
    )


def select_feature_stats(
    norm_stats: Mapping[str, Any],
    *,
    field_name: str,
    feature_dim: int,
    feature_start: int = 0,
) -> dict[str, Any]:
    if feature_start < 0:
        raise ValueError("feature_start must be non-negative.")
    selected = dict(norm_stats[field_name])
    for key in ("q01", "q99"):
        values = np.asarray(selected[key], dtype=float)
        end = feature_start + feature_dim
        if values.shape[-1] < end:
            raise ValueError(
                f"{field_name} statistics have {values.shape[-1]} features, "
                f"cannot select [{feature_start}:{end}]."
            )
        selected[key] = values[..., feature_start:end]
    return {**norm_stats, field_name: selected}


def normalize_values(
    values: np.ndarray,
    statistics: Mapping[str, Any],
    *,
    coordinate_mask: np.ndarray | None = None,
) -> np.ndarray:
    high = np.asarray(statistics["q99"], dtype=np.float32)
    low = np.asarray(statistics["q01"], dtype=np.float32)
    valid = np.asarray(statistics.get("mask", np.ones_like(high)), dtype=bool)
    if values.shape[-len(high.shape) :] != high.shape:
        raise ValueError(
            "Normalization shape mismatch: "
            f"values={values.shape}, statistics={high.shape}."
        )
    if coordinate_mask is not None:
        valid &= coordinate_mask
    normalized = np.asarray(values, dtype=np.float32).copy()
    varying = valid & (high != low)
    constant = valid & ~varying
    scaled = np.clip(
        2 * (normalized - low) / (high - low + 1e-8) - 1,
        -1.5,
        1.5,
    )
    normalized = np.where(varying, scaled, normalized)
    normalized = np.where(constant, 0.0, normalized)
    return normalized


def denormalize_actions(
    actions: np.ndarray,
    norm_stats: Mapping[str, Any],
    *,
    rotation_indices: list[int] | None,
) -> np.ndarray:
    high = np.asarray(norm_stats["action"]["q99"], dtype=float)
    low = np.asarray(norm_stats["action"]["q01"], dtype=float)
    result = (actions + 1) / 2 * (high - low + 1e-8) + low
    if rotation_indices:
        result[:, rotation_indices] = actions[:, rotation_indices]
    return result


def rmat6d_to_matrix(value: np.ndarray) -> np.ndarray:
    vectors = np.asarray(value)
    col0 = vectors[:, :3]
    col1 = vectors[:, 3:6]
    col0 = col0 / np.linalg.norm(col0, axis=1, keepdims=True).clip(min=1e-8)
    col1 = col1 - np.sum(col1 * col0, axis=1, keepdims=True) * col0
    col1 = col1 / np.linalg.norm(col1, axis=1, keepdims=True).clip(min=1e-8)
    col2 = np.cross(col0, col1, axis=1)
    return np.stack((col0, col1, col2), axis=2)


__all__ = [
    "ARM_NAMES",
    "CAMERA_ORDER",
    "IDENTITY_RMAT6D",
    "denormalize_actions",
    "normalize_values",
    "parse_policy_image",
    "rmat6d_to_matrix",
    "rotation_to_rmat6d",
    "select_feature_stats",
]
