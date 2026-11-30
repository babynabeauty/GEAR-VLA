from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

from gear_vla.shared.paths import resolve_path

from .action_tokenizer.latent_action_tokenizer import LatentActionTokenConfig

GEAR_VLA_STATE_PROJECTOR_NAMES = (
    "sppro",
    "genrobot",
    "robomind",
    "visuo",
    "gm100",
    "agibot",
    "libero_abs_union",
    "bridge_dataset",
    "fractal20220817_data",
    "berkeley_autolab_ur5",
    "bc_z",
    "furniture_bench_dataset_converted_externally_to_rlds",
    "stanford_hydra_dataset_converted_externally_to_rlds",
)

# Public import used by pre-release recipes. Both banks have the same indices.
IFLYBOT_STATE_PROJECTOR_NAMES = ("sppro_fold_v7", *GEAR_VLA_STATE_PROJECTOR_NAMES[1:])


def canonical_projector_name(name: str, bank: tuple[str, ...]) -> str:
    if name == "sppro_fold_v7" and name not in bank:
        return "sppro"
    return name


def canonical_projector_bank(names: tuple[str, ...]) -> tuple[str, ...]:
    # Custom banks may already have two independently trained branches with these names.
    if "sppro" in names or "sppro_fold_v7" not in names:
        return names
    return tuple("sppro" if name == "sppro_fold_v7" else name for name in names)


_ACTION_TOKEN_ADAPTER = "backbone.action_token_adapters"
_GEOMETRY_CONNECTOR = "backbone.geometry_connector"
_STATE_PROJECTOR = "embodiment.state_projector"


@dataclass(frozen=True)
class ExecutionPlan:
    run_vlm: bool = True
    run_action_expert: bool = False
    return_latent_kv: bool = False
    detach_action_condition: bool = True

    def validate(self) -> None:
        if self.run_action_expert and not self.run_vlm:
            raise ValueError("run_action_expert=true requires run_vlm=true.")


@dataclass(frozen=True)
class ObjectiveConfig:
    text_ce_weight: float = 1.0
    fast_ce_weight: float = 0.0
    latent_action_ce_weight: float = 0.0
    flow_matching_weight: float = 0.0

    def validate(self) -> None:
        for name, value in asdict(self).items():
            if float(value) < 0.0:
                raise ValueError(f"{name} must be non-negative.")
        if not any(float(value) > 0.0 for value in asdict(self).values()):
            raise ValueError("At least one training objective must be enabled.")


@dataclass(frozen=True)
class GearVLAConfig:
    architecture: str
    action_horizon: int = 30
    action_dim: int = 20
    state_dim: int = 20
    base_model_path: str | None = None
    execution: ExecutionPlan = field(default_factory=ExecutionPlan)
    objective: ObjectiveConfig = field(default_factory=ObjectiveConfig)
    enable_fast_action_tokens: bool = False
    teacher_force_fast_action_tokens: bool = False
    enable_latent_action_tokens: bool = False
    latent_action_tokens: LatentActionTokenConfig = field(default_factory=LatentActionTokenConfig)
    gradient_checkpointing: bool = True
    image_augmentation: Literal["none", "pretrain"] = "none"
    state_projector_enabled: bool = True
    state_projector_input_dim: int = 20
    state_projector_hidden_dim: int = 128
    state_projector_names: tuple[str, ...] = ("default",)
    action_expert_hidden_size: int = 1024
    action_expert_num_heads: int = 8
    action_expert_num_layers: int | None = None
    action_expert_gated: bool = True
    action_expert_dropout: float = 0.0
    domain_aware: bool = False
    latent_action_kv_only: bool = False
    full_prompt_kv: bool = True
    full_kv_for_inference: bool = False
    skew_timesteps: bool = False
    multi_noise_samples: int = 1
    rotation_aux_loss_weight: float = 0.0
    action_mask_indices: tuple[int, ...] | None = None
    modality_dropout_enabled: bool = False
    modality_dropout_wrist_probability: float = 0.2
    modality_dropout_state_probability: float = 0.2
    modality_dropout_both_probability: float = 0.2
    modality_dropout_keep_probability: float = 0.4

    def __post_init__(self) -> None:
        if self.architecture == "iflybot_vlm":
            object.__setattr__(self, "architecture", "gear_vla_vlm")
        object.__setattr__(self, "state_projector_names", canonical_projector_bank(self.state_projector_names))

    def get_trainable_module(
        self,
        parameter_name: str,
        module_names: tuple[str, ...],
        *,
        state_projector_names: tuple[str, ...] = (),
    ) -> str | None:
        """Return the configured module selecting a model parameter."""

        if parameter_name.startswith("backbone.vision_model."):
            return None
        for module_name in module_names:
            if module_name == _ACTION_TOKEN_ADAPTER:
                if ".delta_embedding." in parameter_name or parameter_name.endswith((".delta_weight", ".delta_bias")):
                    return module_name
                continue
            if module_name == _GEOMETRY_CONNECTOR:
                if parameter_name.startswith(("backbone.mlp1.", "backbone.geometry_norm.")):
                    return module_name
                continue
            if module_name == _STATE_PROJECTOR and state_projector_names:
                prefixes = tuple(
                    f"{_STATE_PROJECTOR}.projectors.{self.state_projector_index(name)}."
                    for name in state_projector_names
                )
                if parameter_name.startswith(prefixes):
                    return module_name
                continue
            if parameter_name == module_name or parameter_name.startswith(module_name + "."):
                return module_name
        return None

    def validate(self) -> None:
        if self.architecture not in {"debug", "gear_vla_vlm"}:
            raise ValueError(f"Unsupported GearVLA architecture: {self.architecture!r}.")
        for name in ("action_horizon", "action_dim", "state_dim"):
            if int(getattr(self, name)) <= 0:
                raise ValueError(f"{name} must be positive.")
        self.execution.validate()
        self.objective.validate()
        self.latent_action_tokens.validate()
        if self.architecture == "gear_vla_vlm" and not self.base_model_path:
            raise ValueError("gear_vla_vlm requires base_model_path.")
        if (
            self.architecture == "gear_vla_vlm"
            and self.enable_latent_action_tokens
            and self.latent_action_tokens.codec != "lapa_dual"
        ):
            raise ValueError("gear_vla_vlm requires the fixed lapa_dual token vocabulary.")
        if self.execution.run_action_expert and self.objective.flow_matching_weight <= 0:
            raise ValueError("An enabled action expert requires a positive flow_matching_weight.")
        if self.objective.flow_matching_weight > 0 and not self.execution.run_action_expert:
            raise ValueError("flow_matching_weight requires execution.run_action_expert=true.")
        if self.latent_action_kv_only and not self.enable_latent_action_tokens:
            raise ValueError("latent_action_kv_only requires enable_latent_action_tokens=true.")
        if self.teacher_force_fast_action_tokens and not self.enable_fast_action_tokens:
            raise ValueError(
                "teacher_force_fast_action_tokens requires "
                "enable_fast_action_tokens=true."
            )
        if self.action_expert_hidden_size % self.action_expert_num_heads:
            raise ValueError("Action expert hidden size must divide evenly across heads.")
        if not 0.0 <= self.action_expert_dropout <= 1.0:
            raise ValueError("action_expert_dropout must be between 0 and 1.")
        if self.multi_noise_samples <= 0:
            raise ValueError("multi_noise_samples must be positive.")
        if not self.state_projector_names:
            raise ValueError("state_projector_names must contain at least one name.")
        if len(set(self.state_projector_names)) != len(self.state_projector_names):
            raise ValueError("state_projector_names must be unique.")
        if (
            self.architecture == "gear_vla_vlm"
            and self.state_projector_enabled
            and self.state_projector_names != GEAR_VLA_STATE_PROJECTOR_NAMES
        ):
            raise ValueError("gear_vla_vlm requires the fixed 13-branch state projector bank.")
        invalid_projectors = [
            name for name in self.state_projector_names if re.fullmatch(r"[a-z][a-z0-9_]*", name) is None
        ]
        if invalid_projectors:
            raise ValueError(f"state_projector_names must use lowercase snake_case: {invalid_projectors}.")
        if self.rotation_aux_loss_weight < 0.0:
            raise ValueError("rotation_aux_loss_weight must be non-negative.")
        if self.image_augmentation not in {"none", "pretrain"}:
            raise ValueError("image_augmentation must be none or pretrain.")
        dropout_total = sum(
            (
                self.modality_dropout_wrist_probability,
                self.modality_dropout_state_probability,
                self.modality_dropout_both_probability,
                self.modality_dropout_keep_probability,
            )
        )
        if (
            any(
                probability < 0.0
                for probability in (
                    self.modality_dropout_wrist_probability,
                    self.modality_dropout_state_probability,
                    self.modality_dropout_both_probability,
                    self.modality_dropout_keep_probability,
                )
            )
            or abs(dropout_total - 1.0) > 1e-6
        ):
            raise ValueError("Modality dropout probabilities must be non-negative and sum to 1.")

    def to_dict(self) -> dict[str, Any]:
        self.validate()
        return asdict(self)

    def state_projector_index(self, name: str) -> int:
        try:
            return self.state_projector_names.index(canonical_projector_name(name, self.state_projector_names))
        except ValueError as exc:
            raise ValueError(
                f"Unknown state projector {name!r}; configured names are {self.state_projector_names}."
            ) from exc

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> GearVLAConfig:
        values = dict(payload)
        if isinstance(values.get("execution"), Mapping):
            values["execution"] = ExecutionPlan(**dict(values["execution"]))
        if isinstance(values.get("objective"), Mapping):
            values["objective"] = ObjectiveConfig(**dict(values["objective"]))
        if isinstance(values.get("latent_action_tokens"), Mapping):
            values["latent_action_tokens"] = LatentActionTokenConfig(**dict(values["latent_action_tokens"]))
        if values.get("action_mask_indices") is not None:
            values["action_mask_indices"] = tuple(values["action_mask_indices"])
        if values.get("state_projector_names") is not None:
            values["state_projector_names"] = tuple(values["state_projector_names"])
        config = cls(**values)
        config.validate()
        return config


def resolve_model_config(
    payload: Mapping[str, Any],
    *,
    root: Path,
) -> GearVLAConfig:
    values = dict(payload)
    base_model_path = values.get("base_model_path")
    if base_model_path is not None:
        values["base_model_path"] = str(resolve_path(base_model_path, root=root))
    return GearVLAConfig.from_mapping(values)


__all__ = [
    "GEAR_VLA_STATE_PROJECTOR_NAMES",
    "IFLYBOT_STATE_PROJECTOR_NAMES",
    "canonical_projector_bank",
    "canonical_projector_name",
    "ExecutionPlan",
    "GearVLAConfig",
    "ObjectiveConfig",
    "resolve_model_config",
]
