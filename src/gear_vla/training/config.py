from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
import json
import math
from pathlib import Path
from typing import Any, Literal

import yaml

from gear_vla.datasets.rlds import (
    RldsSourceConfig,
    load_rlds_adapter_modules,
)
from gear_vla.models.gear_vla_config import GearVLAConfig, canonical_projector_name, resolve_model_config
from gear_vla.policies.policy_config import parse_robot_config
from gear_vla.policies.robot_adapters import RobotPolicyConfig, get_robot_adapter
from gear_vla.shared.assets import load_norm_stats, validate_asset_id
from gear_vla.shared.paths import is_weight_path, resolve_path
from gear_vla.shared.recipes import recipe_root, resolve_recipe


TRAIN_STAGES = {"state_projector_alignment", "full_policy_finetuning"}


@dataclass(frozen=True)
class TrackingConfig:
    enabled: bool = True
    backend: Literal["wandb", "jsonl", "none"] = "wandb"

    project: str = "gear-vla"
    entity: str | None = None
    run_name: str | None = None
    group: str | None = None
    job_type: str | None = None
    tags: tuple[str, ...] = ()
    notes: str | None = None

    mode: Literal["online", "offline", "disabled"] = "online"
    log_dir: str = "./logs"

    log_interval: int = 20
    media_log_interval: int = 1000
    histogram_log_interval: int | None = None

    log_first_batch: bool = True
    log_code: bool = False
    log_checkpoints: Literal["none", "final", "all"] = "none"

    required: bool = False

    @property
    def is_enabled(self) -> bool:
        return self.enabled and self.backend != "none"


def validate_tracking_config(config: TrackingConfig) -> None:
    if config.backend not in {"wandb", "jsonl", "none"}:
        raise ValueError(f"Unsupported tracking backend: {config.backend!r}.")
    if config.mode not in {"online", "offline", "disabled"}:
        raise ValueError(f"Unsupported tracking mode: {config.mode!r}.")
    if config.log_interval <= 0:
        raise ValueError("tracking.log_interval must be positive.")
    if config.media_log_interval <= 0:
        raise ValueError("tracking.media_log_interval must be positive.")
    if (
        config.histogram_log_interval is not None
        and config.histogram_log_interval < config.log_interval
    ):
        raise ValueError(
            "tracking.histogram_log_interval must be at least log_interval."
        )
    if config.required and config.backend == "none":
        raise ValueError("tracking.required=True conflicts with backend='none'.")
    if config.log_checkpoints not in {"none", "final", "all"}:
        raise ValueError(
            "tracking.log_checkpoints must be none, final, or all."
        )
    if not config.project.strip():
        raise ValueError("tracking.project must be non-empty.")
    if not config.log_dir.strip():
        raise ValueError("tracking.log_dir must be non-empty.")


@dataclass(frozen=True)
class DataLoaderConfig:
    shuffle: bool = True
    shuffle_buffer_size: int = 128
    num_workers: int = 0

    def validate(self) -> None:
        if self.num_workers < 0:
            raise ValueError("data.loader.num_workers must be non-negative.")
        if self.shuffle_buffer_size <= 0:
            raise ValueError(
                "data.loader.shuffle_buffer_size must be positive."
            )


@dataclass(frozen=True)
class DataConfig:
    source: RldsSourceConfig
    robot: RobotPolicyConfig
    norm_stats: Mapping[str, Any]
    loader: DataLoaderConfig = field(default_factory=DataLoaderConfig)
    bimanual: bool = True
    single_to_bimanual_random_pad: bool = False
    latent_action_target_source: Literal["offline", "online"] = "offline"
    latent_action_tokenizer_path: Path | None = None
    asset_id: str | None = None

    @property
    def dataset_name(self) -> str:
        return self.asset_id or self.source.resolve_adapter().spec.dataset_name

    def validate(self) -> None:
        self.source.validate()
        self.loader.validate()
        if self.asset_id is not None:
            validate_asset_id(self.asset_id)
        if not isinstance(self.bimanual, bool):
            raise TypeError("data.bimanual must be boolean.")
        if not isinstance(self.single_to_bimanual_random_pad, bool):
            raise TypeError("data.single_to_bimanual_random_pad must be boolean.")
        if self.latent_action_target_source not in {"offline", "online"}:
            raise ValueError(
                "latent_action_target_source must be offline or online."
            )
        if self.latent_action_target_source == "online":
            if self.latent_action_tokenizer_path is None:
                raise ValueError(
                    "Online latent-action targets require latent_action_tokenizer_path."
                )
            if not self.latent_action_tokenizer_path.is_file():
                raise FileNotFoundError(
                    "Latent-action tokenizer checkpoint is missing: "
                    f"{self.latent_action_tokenizer_path}"
                )
        self.robot.validate()
        adapter = self.source.resolve_adapter()
        robot_kind = get_robot_adapter(self.robot).kind
        if robot_kind != adapter.spec.robot_kind:
            raise ValueError(
                f"RLDS adapter {adapter.spec.name!r} requires robot kind "
                f"{adapter.spec.robot_kind!r}, got {robot_kind!r}."
            )


@dataclass(frozen=True)
class WeightLoaderConfig:
    kind: Literal["vla_checkpoint", "none"]
    path: Path | None = None

    def validate(self) -> None:
        if self.kind not in {"vla_checkpoint", "none"}:
            raise ValueError(f"Unsupported weight loader kind: {self.kind!r}.")
        needs_path = self.kind == "vla_checkpoint"
        if needs_path and self.path is None:
            raise ValueError(f"Weight loader {self.kind!r} requires a path.")
        if not needs_path and self.path is not None:
            raise ValueError("Weight loader 'none' cannot define a path.")
        if (
            self.kind == "vla_checkpoint"
            and self.path is not None
            and not is_weight_path(self.path)
        ):
            raise ValueError("A VLA checkpoint weight loader requires a .pt file or Safetensors weights.")


@dataclass(frozen=True)
class TrainableModulesConfig:
    names: tuple[str, ...]

    def validate(self) -> None:
        if not self.names or any(not name.strip() for name in self.names):
            raise ValueError("trainable_modules.names must contain non-empty names.")


@dataclass(frozen=True)
class OptimizerConfig:
    learning_rate: float
    weight_decay: float = 0.0
    beta1: float = 0.9
    beta2: float = 0.999
    warmup_steps: int = 0
    max_grad_norm: float | None = 1.0
    scheduler: str = "constant"
    # ``uniform`` is the public Gear default.  ``pretrain_stage_2`` mirrors
    # borrowed_core's stage-2 contract: VLM parameters use lr / 10 and warm
    # up independently while action-expert parameters stay at base lr.
    mode: Literal["uniform", "pretrain_stage_2"] = "uniform"

    def validate(self) -> None:
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive.")
        if self.weight_decay < 0 or self.warmup_steps < 0:
            raise ValueError("weight_decay and warmup_steps must be non-negative.")
        if self.scheduler not in {"constant", "linear", "cosine"}:
            raise ValueError("optimizer.scheduler must be constant, linear, or cosine.")
        if self.mode not in {"uniform", "pretrain_stage_2"}:
            raise ValueError(
                "optimizer.mode must be uniform or pretrain_stage_2."
            )
        if self.mode == "pretrain_stage_2" and self.scheduler != "constant":
            raise ValueError(
                "optimizer.mode='pretrain_stage_2' requires scheduler=constant."
            )


@dataclass(frozen=True)
class ParallelismConfig:
    strategy: Literal["ddp", "deepspeed"] = "ddp"
    zero_stage: Literal[1, 2, 3] = 2
    reduce_bucket_size: int = 50_000_000
    allgather_bucket_size: int = 50_000_000
    stage3_prefetch_bucket_size: int = 50_000_000
    overlap_communication: bool = True

    def validate(self) -> None:
        if self.strategy not in {"ddp", "deepspeed"}:
            raise ValueError("parallelism.strategy must be ddp or deepspeed.")
        if self.zero_stage not in {1, 2, 3}:
            raise ValueError("DeepSpeed zero_stage must be 1, 2, or 3.")
        if (
            self.reduce_bucket_size <= 0
            or self.allgather_bucket_size <= 0
            or self.stage3_prefetch_bucket_size <= 0
        ):
            raise ValueError("DeepSpeed communication bucket sizes must be positive.")


@dataclass(frozen=True)
class TrainConfig:
    name: str
    stage: str
    model: GearVLAConfig
    data: DataConfig
    weight_loader: WeightLoaderConfig
    trainable_modules: TrainableModulesConfig
    optimizer: OptimizerConfig
    checkpoint_dir: Path
    batch_size: int
    num_train_steps: int
    gradient_accumulation_steps: int
    precision: str
    seed: int
    trainable_state_projectors: tuple[str, ...] = ()
    resume_from_checkpoint: Path | None = None
    checkpoint_interval: int | None = None
    parallelism: ParallelismConfig = field(default_factory=ParallelismConfig)
    tracking: TrackingConfig = field(default_factory=TrackingConfig)

    def __post_init__(self) -> None:
        if "sppro_fold_v7" in self.trainable_state_projectors:
            names = tuple(
                canonical_projector_name(name, self.model.state_projector_names)
                for name in self.trainable_state_projectors
            )
            object.__setattr__(self, "trainable_state_projectors", names)

    def validate(self) -> None:
        if not self.name:
            raise ValueError("TrainConfig.name must be non-empty.")
        if self.stage not in TRAIN_STAGES:
            raise ValueError(f"Unsupported training stage: {self.stage!r}.")
        self.model.validate()
        self.data.validate()
        self.model.state_projector_index(self.data.robot.state_projector_name)
        self.weight_loader.validate()
        self.trainable_modules.validate()
        self.optimizer.validate()
        self.parallelism.validate()
        validate_tracking_config(self.tracking)
        if len(set(self.trainable_state_projectors)) != len(
            self.trainable_state_projectors
        ):
            raise ValueError("trainable_state_projectors must be unique.")
        unknown_projectors = set(self.trainable_state_projectors).difference(
            self.model.state_projector_names
        )
        if unknown_projectors:
            raise ValueError(
                "trainable_state_projectors contains unknown names: "
                f"{sorted(unknown_projectors)}."
            )
        if self.trainable_state_projectors and (
            "embodiment.state_projector" not in self.trainable_modules.names
        ):
            raise ValueError(
                "trainable_state_projectors requires the state-projector module."
            )
        if self.batch_size <= 0 or self.num_train_steps <= 0:
            raise ValueError("batch_size and num_train_steps must be positive.")
        if self.gradient_accumulation_steps <= 0:
            raise ValueError("gradient_accumulation_steps must be positive.")
        if self.precision not in {"float32", "float16", "bfloat16"}:
            raise ValueError(f"Unsupported precision: {self.precision!r}.")
        if self.checkpoint_interval is not None and self.checkpoint_interval <= 0:
            raise ValueError("checkpoint_interval must be positive when configured.")
        if self.resume_from_checkpoint is not None and not is_weight_path(self.resume_from_checkpoint):
            raise ValueError("Exact resume requires a checkpoint with its training state.")

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["data"]["source"]["path"] = str(self.data.source.path)
        if self.data.latent_action_tokenizer_path is not None:
            payload["data"]["latent_action_tokenizer_path"] = str(
                self.data.latent_action_tokenizer_path
            )
        payload["checkpoint_dir"] = str(self.checkpoint_dir)
        if self.resume_from_checkpoint is not None:
            payload["resume_from_checkpoint"] = str(self.resume_from_checkpoint)
        if self.weight_loader.path is not None:
            payload["weight_loader"]["path"] = str(self.weight_loader.path)
        return payload

    def to_tracking_dict(self) -> dict[str, Any]:
        """Serialize configuration without local paths or normalization data."""

        payload = self.to_dict()
        payload["data"]["source"]["path"] = self.data.source.path.name
        payload["data"]["norm_stats"] = "<recorded-by-identity>"
        tokenizer = self.data.latent_action_tokenizer_path
        if tokenizer is not None:
            payload["data"]["latent_action_tokenizer_path"] = tokenizer.name
        payload["checkpoint_dir"] = self.checkpoint_dir.name
        payload["tracking"]["log_dir"] = Path(self.tracking.log_dir).name
        if self.resume_from_checkpoint is not None:
            payload["resume_from_checkpoint"] = self.resume_from_checkpoint.name
        if self.weight_loader.path is not None:
            payload["weight_loader"]["path"] = self.weight_loader.path.name
        model = payload["model"]
        if model.get("base_model_path"):
            model["base_model_path"] = Path(str(model["base_model_path"])).name
        return payload


def _get_normalization_metadata(payload: Mapping[str, Any], field_path: tuple[str, ...]) -> Any:
    value: Any = payload
    for field_name in field_path:
        if not isinstance(value, Mapping) or field_name not in value:
            raise ValueError(f"Canonical normalization artifact requires {'.'.join(field_path)}.")
        value = value[field_name]
    return value


def _normalization_values_match(actual: Any, expected: Any) -> bool:
    if isinstance(expected, float):
        try:
            return math.isclose(float(actual), expected, rel_tol=1e-9, abs_tol=1e-6)
        except (TypeError, ValueError):
            return False
    return actual == expected


def _validate_normalization_artifact(
    payload: Mapping[str, Any],
    *,
    source: RldsSourceConfig,
    robot: RobotPolicyConfig,
    model: GearVLAConfig,
    asset_id: str | None,
) -> None:
    if payload.get("format") not in {"gear-vla-canonical-norm-v1", "gear-vla-canonical-norm-v2"}:
        return
    adapter = source.resolve_adapter()
    dataset_name = _get_normalization_metadata(payload, ("dataset_name",))
    expected_name = asset_id or adapter.spec.dataset_name
    aliases = adapter.spec.legacy_dataset_names if expected_name == adapter.spec.dataset_name else ()
    if dataset_name not in (expected_name, *aliases):
        raise ValueError(
            f"Normalization dataset_name {dataset_name!r} does not match {expected_name!r}."
        )
    expected_metadata = (
        (("contract", "action_horizon"), robot.action_horizon),
        (("contract", "action_dim"), model.action_dim),
        (("contract", "projector_state_dim"), robot.state_projector_input_dim),
        (("contract", "control_reference"), "anchored_relative"),
        (("contract", "rotation_representation"), "rmat6d_grouped_column"),
        (("contract", "temporal", "source_action_frequency_hz"), source.action_frequency_hz),
        (("contract", "temporal", "target_action_frequency_hz"), robot.model_action_frequency_hz),
        (("contract", "temporal", "action_duration_seconds"), robot.effective_action_duration_seconds),
        (("contract", "temporal", "tail_policy"), "clamp_last_and_supervise"),
        (("contract", "temporal", "window_alignment"), "source_row_index"),
    )
    if "source_adapter" in payload:
        expected_metadata += (
            (("source_adapter", "name"), adapter.spec.name),
            (("source_adapter", "schema_version"), adapter.spec.schema_version),
        )
    for field_path, expected in expected_metadata:
        actual = _get_normalization_metadata(payload, field_path)
        if not _normalization_values_match(actual, expected):
            raise ValueError(
                f"Canonical normalization {'.'.join(field_path)} does not match training configuration: "
                f"expected={expected!r}, actual={actual!r}."
            )


def parse_data_source_and_robot(
    data: Mapping[str, Any], *, root: Path
) -> tuple[RldsSourceConfig, RobotPolicyConfig]:
    """Read the data selection and robot timebase shared by training and normalization."""
    source = dict(data["source"])
    source["path"] = resolve_path(source["path"], root=root)
    for name in ("adapter_modules", "subsets"):
        if source.get(name) is not None:
            source[name] = tuple(source[name])
    source_config = RldsSourceConfig(**source)
    load_rlds_adapter_modules(source_config.adapter_modules)
    return source_config, parse_robot_config(data["robot"])


def get_config(path: str | Path) -> TrainConfig:
    config_path = resolve_recipe(path, groups=("stage1", "stage2"))
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise TypeError("Training config must contain a YAML mapping.")
    values = dict(payload)
    tracking_values = dict(values.get("tracking", {}))
    secret_keys = {
        str(key).lower()
        for key in tracking_values
        if "api_key" in str(key).lower() or "apikey" in str(key).lower()
    }
    if secret_keys:
        raise ValueError(
            "W&B API keys are not allowed in training YAML; use WANDB_API_KEY "
            "or `wandb login`."
        )
    if tracking_values.get("tags") is not None:
        tracking_values["tags"] = tuple(tracking_values["tags"])
    if not tracking_values.get("run_name"):
        tracking_values["run_name"] = str(values.get("name") or "training-run")
    values["tracking"] = TrackingConfig(**tracking_values)
    root = recipe_root(config_path)
    values["model"] = resolve_model_config(values["model"], root=root)

    data = dict(values["data"])
    # Training consumes the saved statistics. Their sampling subsets apply only when generating them.
    data.pop("norm_stats_subsets", None)
    data["source"], data["robot"] = parse_data_source_and_robot(data, root=root)
    data["loader"] = DataLoaderConfig(**dict(data.get("loader", {})))
    if data.get("latent_action_tokenizer_path") is not None:
        data["latent_action_tokenizer_path"] = resolve_path(
            data["latent_action_tokenizer_path"],
            root=root,
        )
    norm_stats = data["norm_stats"]
    if isinstance(norm_stats, (str, Path)):
        norm_path = resolve_path(norm_stats, root=root)
        norm_payload = json.loads(norm_path.read_text(encoding="utf-8"))
        norm_stats = load_norm_stats(norm_payload)
        _validate_normalization_artifact(
            norm_payload,
            source=data["source"],
            robot=data["robot"],
            model=values["model"],
            asset_id=data.get("asset_id"),
        )
    data["norm_stats"] = norm_stats
    values["data"] = DataConfig(**data)

    weight_loader = dict(values["weight_loader"])
    if weight_loader.get("path") is not None:
        weight_loader["path"] = resolve_path(weight_loader["path"], root=root)
    values["weight_loader"] = WeightLoaderConfig(**weight_loader)
    trainability = dict(values["trainable_modules"])
    trainability["names"] = tuple(trainability["names"])
    values["trainable_modules"] = TrainableModulesConfig(**trainability)
    if values.get("trainable_state_projectors") is not None:
        values["trainable_state_projectors"] = tuple(
            values["trainable_state_projectors"]
        )
    values["optimizer"] = OptimizerConfig(**dict(values["optimizer"]))
    values["parallelism"] = ParallelismConfig(
        **dict(values.get("parallelism", {}))
    )
    values["checkpoint_dir"] = resolve_path(values["checkpoint_dir"], root=root)
    if values.get("resume_from_checkpoint") is not None:
        values["resume_from_checkpoint"] = resolve_path(
            values["resume_from_checkpoint"],
            root=root,
        )
    config = TrainConfig(**values)
    validate_config(config)
    return config


def validate_config(config: TrainConfig) -> None:
    config.validate()
    rotation_weight = config.model.rotation_aux_loss_weight
    if rotation_weight > 0.0:
        if config.model.objective.flow_matching_weight <= 0.0:
            raise ValueError(
                "rotation_aux_loss_weight requires flow matching supervision."
            )
        if not config.model.execution.run_action_expert:
            raise ValueError(
                "rotation_aux_loss_weight requires the action expert."
            )
        if (
            config.model.action_dim != 20
            or not config.data.robot.has_rmat6d_action_layout
        ):
            raise ValueError(
                "rotation_aux_loss_weight requires the canonical 20D "
                "two-arm-slot rmat6d action layout."
            )
    if config.data.latent_action_target_source == "online":
        if not config.model.enable_latent_action_tokens:
            raise ValueError(
                "Online latent-action targets require enable_latent_action_tokens=true."
            )
        if config.model.latent_action_tokens.codec != "lapa_dual":
            raise ValueError(
                "Online latent-action targets currently require codec='lapa_dual'."
            )
    if config.stage == "state_projector_alignment":
        if (
            config.model.architecture != "debug"
            and config.weight_loader.kind != "vla_checkpoint"
        ):
            raise ValueError(
                "state_projector_alignment requires a VLA checkpoint warm start."
            )
        if (
            config.model.architecture != "debug"
            and not config.model.execution.run_action_expert
        ):
            raise ValueError(
                "state_projector_alignment must run the frozen action expert."
            )
        if config.model.objective.flow_matching_weight <= 0:
            raise ValueError(
                "state_projector_alignment requires flow matching supervision."
            )
        if config.model.architecture != "debug" and config.trainable_modules.names != (
            "embodiment.state_projector",
        ):
            raise ValueError(
                "state_projector_alignment must train only the embodiment "
                "state projector."
            )
        if (
            config.model.architecture != "debug"
            and not config.trainable_state_projectors
        ):
            raise ValueError(
                "state_projector_alignment requires trainable_state_projectors."
            )
        projector_name = canonical_projector_name(
            config.data.robot.state_projector_name, config.model.state_projector_names
        )
        if (
            config.model.architecture != "debug"
            and projector_name not in config.trainable_state_projectors
        ):
            raise ValueError(
                "state_projector_alignment must train the projector selected by "
                f"data.robot.state_projector_name={projector_name!r}."
            )
    if config.stage == "full_policy_finetuning":
        if config.weight_loader.kind != "vla_checkpoint":
            raise ValueError(
                "full_policy_finetuning requires a VLA checkpoint warm start."
            )
        if (
            config.model.architecture != "debug"
            and not config.model.execution.run_action_expert
        ):
            raise ValueError("full_policy_finetuning requires the action expert.")
        if (
            config.model.architecture != "debug"
            and config.parallelism.strategy != "deepspeed"
        ):
            raise ValueError(
                "Full Stage 2 training requires the sharded DeepSpeed runtime."
            )
    if (
        config.parallelism.strategy == "deepspeed"
        and config.parallelism.zero_stage == 3
        and config.tracking.histogram_log_interval is not None
    ):
        raise ValueError(
            "ZeRO-3 histogram logging is unsupported because parameters are "
            "partitioned; set tracking.histogram_log_interval=null."
        )


__all__ = [
    "DataConfig",
    "DataLoaderConfig",
    "OptimizerConfig",
    "ParallelismConfig",
    "RldsSourceConfig",
    "TrainConfig",
    "TrackingConfig",
    "TrainableModulesConfig",
    "WeightLoaderConfig",
    "get_config",
    "parse_data_source_and_robot",
    "validate_config",
    "validate_tracking_config",
]
