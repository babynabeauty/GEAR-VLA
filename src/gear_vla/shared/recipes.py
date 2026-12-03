"""Find shipped recipes by public name or load a user-supplied YAML file."""

from __future__ import annotations

import sysconfig
from pathlib import Path

import yaml

_LEGACY_NAMES = {
    "libero_stage1": "gear_vla_libero_align",
    "libero_stage2": "gear_vla_libero",
    "gear_vla_libero_finetune": "gear_vla_libero",
    "libero_stage2_flow_only": "gear_vla_libero_joint",
    "libero_stage2_flow_only_libero90": "gear_vla_libero_90",
    "libero_stage2_flow_only_libero_spatial_drop40": "gear_vla_libero_spatial",
    "libero_stage2_flow_only_libero_object_drop40": "gear_vla_libero_object",
    "libero_stage2_flow_only_libero_goal_drop40": "gear_vla_libero_goal",
    "libero_stage2_flow_only_libero_10_drop40": "gear_vla_libero_long",
    "libero_policy": "gear_vla_libero_finetune",
    "libero_policy_joint270k": "gear_vla_libero",
    "sppro_policy": "gear_vla_sppro",
}

_CUSTOM_ROBOT_CONFIG = {"stage2": "train.yaml", "policy": "policy.yaml"}
LIBERO_SUITE_PRESETS = {f"gear_vla_libero_{suite}" for suite in ("spatial", "object", "goal", "long", "90")}


def _installed_configs() -> Path:
    return Path(sysconfig.get_path("data")) / "share" / "gear-vla" / "configs"


def resolve_recipe(value: str | Path, *, groups: tuple[str, ...]) -> Path:
    path = Path(value).expanduser()
    if path.is_file():
        return path.resolve()
    if path.suffix or path.parent != Path("."):
        if path.suffix == ".yaml" and path.parent.name in groups:
            replacement = _LEGACY_NAMES.get(path.stem)
            if replacement and path.parent.parent.name == "configs":
                renamed = path.with_name(replacement + ".yaml")
                if renamed.is_file():
                    return renamed.resolve()
        raise FileNotFoundError(f"Recipe file does not exist: {path}")

    checkout = Path(__file__).resolve().parents[3] / "configs"
    for root in (checkout, _installed_configs()):
        for group in groups:
            candidate = root / group / (path.name + ".yaml")
            if candidate.is_file():
                return candidate.resolve()
            if path.name in _LEGACY_NAMES:
                renamed = root / group / (_LEGACY_NAMES[path.name] + ".yaml")
                if renamed.is_file():
                    return renamed.resolve()
            if group == "policy" and _LEGACY_NAMES.get(path.name, path.name) in LIBERO_SUITE_PRESETS:
                shared = root / "policy/gear_vla_libero.yaml"
                if shared.is_file():
                    return shared.resolve()
            if path.name == "my_robot" and group in _CUSTOM_ROBOT_CONFIG:
                template = root.parent / "examples" / "custom_robot" / _CUSTOM_ROBOT_CONFIG[group]
                if template.is_file():
                    return template.resolve()
    raise FileNotFoundError(f"Unknown {'/'.join(groups)} recipe: {value}")


def _merge_recipe(base: dict, overrides: dict) -> dict:
    merged = base.copy()
    for key, value in overrides.items():
        if isinstance(merged.get(key), dict) and isinstance(value, dict):
            value = _merge_recipe(merged[key], value)
        merged[key] = value
    return merged


def read_recipe(path: Path, *, _parents: tuple[Path, ...] = ()) -> dict:
    """Read a YAML recipe. Mappings extend the base and lists replace it."""
    path = path.resolve()
    if path in _parents:
        raise ValueError(f"Circular recipe inheritance at {path}")
    values = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(values, dict):
        raise TypeError(f"Expected a YAML mapping in {path}.")
    base = values.pop("extends", None)
    if base is None:
        return values
    if not isinstance(base, str) or not base.strip():
        raise ValueError(f"Expected a base recipe filename in {path}.")
    return _merge_recipe(read_recipe(path.parent / base, _parents=(*_parents, path)), values)


def recipe_root(path: Path) -> Path:
    if path.is_relative_to(_installed_configs().parent):
        return Path.cwd()
    return next(
        (parent for parent in path.parents if (parent / "pyproject.toml").is_file()),
        Path.cwd(),
    )
