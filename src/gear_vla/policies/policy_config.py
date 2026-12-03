from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from gear_vla.models.gear_vla_config import GearVLAConfig, resolve_model_config
from gear_vla.shared.assets import NORM_STATS_NAME, validate_asset_id
from gear_vla.shared.paths import checkpoint_file, is_weight_path, resolve_path
from gear_vla.shared.recipes import read_recipe, recipe_root, resolve_recipe

from .robot_adapters import RobotPolicyConfig, get_robot_adapter, parse_robot_config


@dataclass(frozen=True)
class PolicyConfig:
    model: GearVLAConfig
    robot: RobotPolicyConfig
    checkpoint_path: str | None = None
    normalization_path: str | None = None
    device: str = "cpu"
    precision: str = "float32"
    num_steps: int = 5
    execute_steps: int | None = None
    replan_interval: int | None = None
    timeout_s: float = 10.0
    asset_id: str | None = None
    allow_legacy_stats: bool = False

    def validate(self) -> None:
        self.model.validate()
        self.robot.validate()
        if self.asset_id is not None:
            validate_asset_id(self.asset_id)
        self.model.state_projector_index(self.robot.state_projector_name)
        if self.robot.action_horizon != self.model.action_horizon:
            raise ValueError("Policy robot and model action horizons must match.")
        if self.num_steps <= 0:
            raise ValueError("Policy num_steps must be positive.")
        if self.execute_steps is not None and self.execute_steps <= 0:
            raise ValueError("execute_steps must be positive.")
        if self.replan_interval is not None and self.replan_interval <= 0:
            raise ValueError("replan_interval must be positive.")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be positive.")
        if not self.normalization_path:
            raise ValueError("PolicyConfig requires normalization_path.")
        if Path(self.normalization_path).suffix.lower() != ".json":
            raise ValueError(
                "PolicyConfig normalization_path must point to an explicit JSON file."
            )
        if self.checkpoint_path and not is_weight_path(self.checkpoint_path):
            raise ValueError("PolicyConfig checkpoint_path must point to a .pt file or Safetensors weights.")

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> PolicyConfig:
        values = dict(payload)
        if not isinstance(values["model"], GearVLAConfig):
            values["model"] = GearVLAConfig.from_mapping(values["model"])
        values["robot"] = parse_robot_config(values["robot"])
        config = cls(**values)
        config.validate()
        return config


def get_policy_config(path: str | Path) -> PolicyConfig:
    config_path = resolve_recipe(path, groups=("policy",))
    payload = read_recipe(config_path)
    if not isinstance(payload, dict):
        raise TypeError("Policy config must contain a YAML mapping.")
    payload = dict(payload)
    root = recipe_root(config_path)
    payload["model"] = resolve_model_config(
        payload["model"],
        root=root,
    )
    payload["robot"] = parse_robot_config(payload["robot"])
    for field_name in (
        "checkpoint_path",
        "normalization_path",
    ):
        if not payload.get(field_name):
            continue
        path = resolve_path(payload[field_name], root=root)
        resolved = checkpoint_file(path) if field_name == "checkpoint_path" else path.resolve()
        payload[field_name] = str(resolved)
    config = PolicyConfig(**payload)
    config.validate()
    return config


def resolve_policy_checkpoint_path(
    config: PolicyConfig,
    checkpoint_path: str | Path | None = None,
) -> Path:
    """Resolve one explicit policy checkpoint without allowing hidden overrides."""

    config.validate()
    configured = (
        checkpoint_file(config.checkpoint_path)
        if config.checkpoint_path
        else None
    )
    requested = (
        checkpoint_file(checkpoint_path)
        if checkpoint_path is not None
        else None
    )
    if configured is not None and requested is not None and configured != requested:
        raise ValueError(
            "checkpoint_path cannot override the checkpoint pinned by PolicyConfig."
        )
    resolved = requested or configured
    if resolved is None:
        raise ValueError(
            "Policy checkpoint_path is required in the config or via --checkpoint or --run-dir."
        )
    if not is_weight_path(resolved):
        raise ValueError(f"Policy checkpoint_path must point to a .pt file or Safetensors weights: {resolved}")
    return resolved


def policy_normalization_path(config: PolicyConfig, checkpoint: Path) -> Path:
    directory = checkpoint.parent
    assets = directory / "assets"
    robot_kind = get_robot_adapter(config.robot).kind
    asset_id = config.asset_id or robot_kind
    validate_asset_id(asset_id)
    if config.asset_id is not None and not config.allow_legacy_stats:
        return assets / asset_id / NORM_STATS_NAME
    # Earlier training runs used the robot adapter name or the generic export directory.
    for candidate_id in dict.fromkeys((asset_id, robot_kind, "default")):
        candidate = assets / candidate_id / NORM_STATS_NAME
        if candidate.is_file():
            return candidate
    if assets.is_dir() or (
        directory.name.isdigit() and checkpoint.name == "model.safetensors"
    ):
        return assets / asset_id / NORM_STATS_NAME
    assert config.normalization_path is not None
    return Path(config.normalization_path)


__all__ = [
    "PolicyConfig",
    "get_policy_config",
    "parse_robot_config",
    "policy_normalization_path",
    "resolve_policy_checkpoint_path",
]
