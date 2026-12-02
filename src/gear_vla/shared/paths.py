"""Path resolution shared by training and serving configuration loaders."""

from __future__ import annotations

import os
import re
from pathlib import Path


_UNEXPANDED_VARIABLE = re.compile(r"\$(?:\{[^}]+\}|[A-Za-z_][A-Za-z0-9_]*)")

WEIGHT_FILES = ("model.safetensors.index.json", "model.safetensors", "model.pt")


def _directory_weights(directory: Path) -> Path:
    for name in WEIGHT_FILES:
        if (directory / name).is_file():
            return directory / name
    return directory / WEIGHT_FILES[0]


def checkpoint_file(value: str | Path) -> Path:
    """Select the weights in a release folder, preserving Hub snapshot symlinks."""
    path = Path(value).expanduser()
    if path.is_dir():
        weights = _directory_weights(path)
        if weights.is_file():
            path = weights
    return path.parent.resolve() / path.name


def is_weight_path(value: str | Path) -> bool:
    path = checkpoint_file(value)
    return not path.is_dir() and path.name.endswith((".pt", ".safetensors", ".safetensors.index.json"))


_LEGACY_ARTIFACTS = {
    "checkpoints/gear_vla_9b": "checkpoints/iflybot_vlm_vggt",
    "checkpoints/gear_vla_base/model.pt": "checkpoints/pretrained-vla.pt",
    "artifacts/lapa/tokenizer.ckpt": "artifacts/dual.ckpt",
    "artifacts/sppro/norm_stats.json": "artifacts/sppro_norm/norm.json",
    "artifacts/libero/norm_stats.json": "artifacts/libero_30hz_norm_v5_reference_tail/norm.json",
    "checkpoints/gear_vla_libero/norm_stats.json": "checkpoints/libero_stage2_joint_latent_flow_270k/norm_stats.json",
}


def resolve_path(value: str | Path, *, root: Path, allow_legacy: bool = True) -> Path:
    """Resolve a config path relative to ``root`` after environment expansion.

    Set allow_legacy=False when choosing a destination for a new artifact.
    """

    raw = str(value)
    if raw == "${GEAR_VLA_WARM_START}" and "GEAR_VLA_WARM_START" not in os.environ:
        if "GEAR_VLA_PRETRAINED_270K" in os.environ:
            raw = "${GEAR_VLA_PRETRAINED_270K}"
        else:
            public = _directory_weights(root / "checkpoints/libero-warm-start")
            previous = _directory_weights(root / "checkpoints/libero_warm_start")
            return previous if allow_legacy and not public.exists() and previous.is_file() else public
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
    if path.is_absolute():
        return path
    target = root / path
    previous = _LEGACY_ARTIFACTS.get(path.as_posix())
    if allow_legacy and previous and not target.exists() and (root / previous).exists():
        return root / previous
    return target


__all__ = ["checkpoint_file", "is_weight_path", "resolve_path"]
