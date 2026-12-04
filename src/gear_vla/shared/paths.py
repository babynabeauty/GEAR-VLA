"""Path resolution shared by training and serving configuration loaders."""

from __future__ import annotations

import os
import re
from pathlib import Path, PureWindowsPath

_UNEXPANDED_VARIABLE = re.compile(r"\$(?:\{[^}]+\}|[A-Za-z_][A-Za-z0-9_]*)")

WEIGHT_FILES = ("model.safetensors", "model.safetensors.index.json", "model.pt")
BASE_MODEL = "checkpoints/gear_vla_base/model.safetensors"


def experiment_directory(run: Path, name: str) -> Path:
    if (not re.fullmatch(r"[A-Za-z0-9_-][A-Za-z0-9._-]*", name) or name.isdigit()
            or name.endswith(".") or name.lower() == "checkpoints" or PureWindowsPath(name).is_reserved()):
        raise ValueError("--exp-name must be a portable, nonnumeric experiment name using letters, numbers, dots, underscores or hyphens.")
    return run / name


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


def run_checkpoint(run: Path, step: int | None = None) -> Path:
    """Find a published step, including checkpoints from earlier training runs."""
    legacy = run / "checkpoints"
    numbered = {
        int(directory.name): directory / WEIGHT_FILES[0]
        for directory in run.glob("[0-9]*")
        if directory.name.isascii() and directory.name.isdigit() and (directory / WEIGHT_FILES[0]).is_file()
    }
    previous: dict[int, Path] = {}
    for path in sorted(legacy.glob("step-*")):
        match = re.fullmatch(r"step-(\d+)(?:-epoch-\d+-loss=.+)?\.(?:pt|safetensors(?:\.index\.json)?)", path.name)
        if match and path.is_file():
            previous.setdefault(int(match[1]), path)
    if step is None:
        if not numbered:
            for name in ("latest-checkpoint.pt", "latest-checkpoint.safetensors", "latest-checkpoint.safetensors.index.json"):
                if (legacy / name).is_file():
                    return legacy / name
        steps = numbered.keys() | previous.keys()
        if not steps:
            raise FileNotFoundError(f"No saved checkpoints in {run}")
        step = max(steps)
    return numbered.get(step) or previous.get(step) or run / str(step) / WEIGHT_FILES[0]


_LEGACY_ARTIFACTS = {
    "checkpoints/gear_vla_9b": ("checkpoints/iflybot_vlm_vggt",),
    "checkpoints/gear_vla_base/model.pt": ("checkpoints/pretrained-vla.pt",),
    "artifacts/lapa/tokenizer.safetensors": ("artifacts/lapa/tokenizer.ckpt", "artifacts/dual.ckpt"),
    "artifacts/lapa/tokenizer.ckpt": ("artifacts/dual.ckpt", "artifacts/lapa/tokenizer.safetensors"),
    "artifacts/dual.ckpt": ("artifacts/lapa/tokenizer.ckpt", "artifacts/lapa/tokenizer.safetensors"),
    "artifacts/sppro/norm_stats.json": ("artifacts/sppro_norm/norm.json",),
    "artifacts/libero/norm_stats.json": ("artifacts/libero_30hz_norm_v5_reference_tail/norm.json",),
    "checkpoints/gear_vla_libero/norm_stats.json": ("checkpoints/libero_stage2_joint_latent_flow_270k/norm_stats.json",),
    "checkpoints/gear_vla_libero/assets/libero/norm_stats.json": (
        "checkpoints/gear_vla_libero/norm_stats.json", "checkpoints/libero_stage2_joint_latent_flow_270k/norm_stats.json",
    ),
}


def resolve_path(value: str | Path, *, root: Path, allow_legacy: bool = True) -> Path:
    """Resolve a config path relative to ``root`` after environment expansion.

    Set allow_legacy=False when choosing a destination for a new artifact.
    """

    raw = str(value)
    if raw in (BASE_MODEL, "${GEAR_VLA_BASE}", "${GEAR_VLA_WARM_START}"):
        for variable in ("GEAR_VLA_BASE", "GEAR_VLA_WARM_START", "GEAR_VLA_PRETRAINED_270K"):
            if variable in os.environ:
                raw = "${" + variable + "}"
                break
        else:
            target = root / BASE_MODEL
            if allow_legacy and not target.exists():
                for folder in ("libero-warm-start", "libero_warm_start"):
                    previous = _directory_weights(root / "checkpoints" / folder)
                    if previous.is_file():
                        return previous
            return target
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
    if allow_legacy and not target.exists():
        if target.name == "latest-checkpoint.pt" and target.parent.name == "checkpoints":
            try:
                return run_checkpoint(target.parent.parent)
            except FileNotFoundError:
                pass
        for previous in _LEGACY_ARTIFACTS.get(path.as_posix(), ()):
            if (root / previous).exists():
                return root / previous
    return target


__all__ = ["checkpoint_file", "is_weight_path", "resolve_path", "run_checkpoint"]
