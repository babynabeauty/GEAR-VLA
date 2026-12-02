"""Weight-only VLA checkpoints and independent trainer resume state."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
import json
import logging
import os
import random
from pathlib import Path
import shutil
from typing import TYPE_CHECKING, Any, Mapping, Sequence, cast
import uuid

import numpy as np
import torch
from torch import nn

from gear_vla.models.checkpoint import (
    CheckpointModel,
    VlaCheckpoint,
    build_checkpoint_header,
)
from gear_vla.models.gear_vla_config import GearVLAConfig
from gear_vla.shared.assets import (
    LATEST_CHECKPOINT_NAME,
    NORM_STATS_NAME,
    checkpoint_stem,
    content_hash,
    file_sha256,
    save_norm_stats,
)

if TYPE_CHECKING:
    from .config import WeightLoaderConfig
    from .parallel import ParallelRuntime


ACCELERATOR_STATE_DIR = "accelerator-state"
TRAINER_STATE_NAME = "trainer_state.pt"
TRACKER_STATE_NAME = "tracker_state.json"
TRAINING_STATE_FORMAT = "gear-vla-training-state-v3"
_LEGACY_TRAINING_STATE_FORMAT = "gear-vla-training-state-v2"


def _backbone_sha256(directory: Path) -> str:
    """Identify local model, tokenizer and processor files independently of their installation root."""
    artifacts = {}
    for parent, directories, filenames in os.walk(directory):
        directories[:] = [name for name in directories if not name.startswith(".")]
        for name in filenames:
            if name.startswith("."):
                continue
            path = Path(parent, name)
            if path.suffix in {".bin", ".safetensors", ".model", ".tiktoken", ".jinja", ".json", ".py"} or (
                name in {"merges.txt", "vocab.txt"}
            ):
                artifacts[path.relative_to(directory).as_posix()] = file_sha256(path)
    if not artifacts:
        raise ValueError(f"No backbone model or tokenizer files found in {directory}.")
    return content_hash(artifacts)


def load_initial_weights(model: nn.Module, config: WeightLoaderConfig) -> None:
    """Load an optional VLA checkpoint before the training stack is prepared."""

    config.validate()
    if config.kind == "none":
        return
    if config.kind != "vla_checkpoint":
        raise AssertionError(f"Unhandled weight loader kind: {config.kind!r}")
    assert config.path is not None
    VlaCheckpoint.open(config.path).load_into(cast(CheckpointModel, model))


@dataclass(frozen=True)
class TrackerCheckpointState:
    backend: str
    run_id: str | None
    project: str | None
    entity: str | None

    def to_dict(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "run_id": self.run_id,
            "project": self.project,
            "entity": self.entity,
        }

    @classmethod
    def from_mapping(cls, payload: Mapping[str, Any]) -> "TrackerCheckpointState":
        backend = payload.get("backend", "none")
        if not isinstance(backend, str):
            raise TypeError("Tracker checkpoint backend must be a string.")

        optional_fields = {}
        for name in ("run_id", "project", "entity"):
            value = payload.get(name)
            if value is not None and not isinstance(value, str):
                raise TypeError(
                    f"Tracker checkpoint {name} must be a string or null."
                )
            optional_fields[name] = value
        return cls(
            backend=backend,
            run_id=optional_fields["run_id"],
            project=optional_fields["project"],
            entity=optional_fields["entity"],
        )


@dataclass(frozen=True)
class RestoredCheckpoint:
    checkpoint: VlaCheckpoint
    global_step: int
    optimizer_step: int
    trainer_state: Mapping[str, Any]
    tracker_state: TrackerCheckpointState


@dataclass(frozen=True)
class _CheckpointPaths:
    root: Path
    checkpoint: Path
    checkpoint_staging: Path
    state: Path
    state_staging: Path


def checkpoint_state_dir(checkpoint_path: str | Path) -> Path:
    return Path(checkpoint_path).with_suffix(".state")


def capture_rng_state() -> dict[str, Any]:
    numpy_state = np.random.get_state()
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": {
            "bit_generator": numpy_state[0],
            "keys": numpy_state[1].tolist(),
            "position": int(numpy_state[2]),
            "has_gauss": int(numpy_state[3]),
            "cached_gaussian": float(numpy_state[4]),
        },
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(rng_state: Mapping[str, Any], *, rank: int) -> None:
    per_rank = rng_state.get("per_rank")
    if isinstance(per_rank, Sequence):
        if rank < 0 or rank >= len(per_rank):
            raise ValueError(
                f"Checkpoint has RNG state for {len(per_rank)} ranks, "
                f"but rank {rank} was requested."
            )
        rng_state = per_rank[rank]
    if not isinstance(rng_state, Mapping):
        raise TypeError("Checkpoint RNG state must be a mapping.")
    missing = {"python", "numpy", "torch"} - rng_state.keys()
    if missing:
        names = ", ".join(sorted(missing))
        raise ValueError(f"Checkpoint RNG state is missing: {names}.")

    numpy_state = rng_state["numpy"]
    if not isinstance(numpy_state, Mapping):
        raise TypeError("Checkpoint NumPy RNG state must be a mapping.")
    random.setstate(rng_state["python"])
    np.random.set_state(
        (
            str(numpy_state["bit_generator"]),
            np.asarray(numpy_state["keys"], dtype=np.uint32),
            int(numpy_state["position"]),
            int(numpy_state["has_gauss"]),
            float(numpy_state["cached_gaussian"]),
        )
    )
    torch.set_rng_state(rng_state["torch"].cpu())
    if torch.cuda.is_available() and "cuda" in rng_state:
        torch.cuda.set_rng_state_all(
            [state.detach().cpu() for state in rng_state["cuda"]]
        )


def _broadcast_primary(value: Any, *, is_primary: bool) -> Any:
    if not torch.distributed.is_available() or not torch.distributed.is_initialized():
        return value
    values = [value if is_primary else None]
    torch.distributed.broadcast_object_list(values, src=0)
    return values[0]


def _load_torch_state(path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if not isinstance(payload, dict):
        raise TypeError(f"Training state must contain a mapping: {path}")
    return payload


def _load_tracker_state(path: Path) -> TrackerCheckpointState:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("tracker_state.json must contain an object.")
    return TrackerCheckpointState.from_mapping(payload)


def _check_step_available(checkpoint: Path) -> None:
    # Old runs used epoch and loss suffixes for the same immutable step.
    if checkpoint.exists() or checkpoint.with_suffix(".state").exists():
        raise FileExistsError(f"Checkpoint already exists: {checkpoint}")
    for previous in checkpoint.parent.glob(f"{checkpoint.stem}-epoch-*-loss=*"):
        if previous.suffix in {".pt", ".state"}:
            raise FileExistsError(f"Checkpoint already exists: {previous}")


def _publish_latest(checkpoint: Path, root: Path) -> None:
    latest = root / LATEST_CHECKPOINT_NAME
    staging = root / f".{LATEST_CHECKPOINT_NAME}.tmp"
    shutil.copyfile(checkpoint, staging)
    staging.replace(latest)


def _bind_resume(
    contract: dict[str, Any],
    training_state: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    checkpoint_id = uuid.uuid4().hex
    bound_contract = {**contract, "checkpoint_id": checkpoint_id}
    bound_state = {**dict(training_state), "checkpoint_id": checkpoint_id}
    return bound_contract, bound_state


def _check_resume_binding(
    checkpoint: VlaCheckpoint,
    state: Mapping[str, Any],
) -> None:
    checkpoint_id = checkpoint.contract.get("checkpoint_id")
    if not isinstance(checkpoint_id, str) or not checkpoint_id:
        raise ValueError("Checkpoint has no exact-resume identifier.")
    if state.get("checkpoint_id") != checkpoint_id:
        raise ValueError("Checkpoint and resume sidecar do not match.")
    if checkpoint.step is None or state.get("global_step") != checkpoint.step:
        raise ValueError("Checkpoint and resume sidecar steps do not match.")


class CheckpointManager:
    """Publish reference model checkpoints plus optional exact-resume state."""

    def __init__(
        self,
        *,
        output_dir: str | Path,
        stage: str,
        model: nn.Module,
        model_config: GearVLAConfig,
        norm_stats: Mapping[str, Any],
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler,
        parallel_runtime: ParallelRuntime,
        optimizer_mode: str = "uniform",
    ) -> None:
        self.output_dir = Path(output_dir)
        self.stage = stage
        self.model = model
        self.model_config = model_config
        self.norm_stats = norm_stats
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.parallel_runtime = parallel_runtime
        self.optimizer_mode = str(optimizer_mode)

    @cached_property
    def _backbone_identity(self) -> str | None:
        if self.model_config.architecture == "debug":
            return None
        if not self.model_config.base_model_path:
            raise ValueError("A backbone directory is required for exact checkpoint resume.")
        return _backbone_sha256(Path(self.model_config.base_model_path))

    def _resume_model_config(self) -> dict[str, Any]:
        config = self.model_config.to_dict()
        del config["base_model_path"]
        return config

    def _check_resume_model(self, state: Mapping[str, Any]) -> None:
        saved = state.get("model_config")
        if not isinstance(saved, Mapping):
            raise ValueError("Exact checkpoint resume requires a saved model configuration.")
        if state["format"] == _LEGACY_TRAINING_STATE_FORMAT:
            # Older sidecars have a local path but no content digest.
            previous = GearVLAConfig.from_mapping(saved).to_dict()
            original_path = previous.pop("base_model_path")
            if previous != self._resume_model_config():
                raise ValueError("Exact checkpoint resume requires the same model configuration.")
            if self.model_config.architecture != "debug" and original_path != self.model_config.base_model_path:
                if original_path and Path(original_path).is_dir():
                    if _backbone_sha256(Path(original_path)) != self._backbone_identity:
                        raise ValueError("Exact checkpoint resume requires the same backbone contents.")
                else:
                    logging.getLogger(__name__).warning(
                        "This v2 trainer state has no backbone digest and its original directory "
                        "is unavailable. Resume will use the configured backbone."
                    )
            return
        if saved != self._resume_model_config():
            raise ValueError("Exact checkpoint resume requires the same model configuration.")
        if "backbone_sha256" not in state or state["backbone_sha256"] != self._backbone_identity:
            raise ValueError("Exact checkpoint resume requires the same backbone contents.")

    def _paths(self, global_step: int) -> _CheckpointPaths:
        name = checkpoint_stem(global_step)
        root = self.output_dir / "checkpoints"
        return _CheckpointPaths(
            root=root,
            checkpoint=root / f"{name}.pt",
            checkpoint_staging=root / f".{name}.tmp.pt",
            state=root / f"{name}.state",
            state_staging=root / f".{name}.tmp.state",
        )

    def _prepare_destination(self, paths: _CheckpointPaths) -> None:
        runtime = self.parallel_runtime
        error = None
        if runtime.distributed.is_primary:
            try:
                paths.root.mkdir(parents=True, exist_ok=True)
                _check_step_available(paths.checkpoint)
                paths.checkpoint_staging.unlink(missing_ok=True)
                shutil.rmtree(paths.state_staging, ignore_errors=True)
                paths.state_staging.mkdir()
            except Exception as caught:
                error = f"{type(caught).__name__}: {caught}"
        error = _broadcast_primary(
            error,
            is_primary=runtime.distributed.is_primary,
        )
        if error is not None:
            raise RuntimeError(f"Checkpoint setup failed: {error}")
        runtime.wait_for_everyone()

    def _training_state(
        self,
        *,
        global_step: int,
        optimizer_step: int,
        trainer_state: Mapping[str, Any],
        rng_states: Sequence[Mapping[str, Any]],
        accelerator_state_dir: str | None,
    ) -> dict[str, Any]:
        state = {
            "format": TRAINING_STATE_FORMAT,
            "stage": self.stage,
            "model_config": self._resume_model_config(),
            "optimizer_mode": self.optimizer_mode,
            "global_step": int(global_step),
            "optimizer_step": int(optimizer_step),
            "rng": {"per_rank": [dict(value) for value in rng_states]},
            "trainer_state": dict(trainer_state),
            "accelerator_state_dir": accelerator_state_dir,
            "parallelism": dict(self.parallel_runtime.resume_contract),
        }
        if accelerator_state_dir is None:
            state["optimizer"] = self.optimizer.state_dict()
            state["scheduler"] = self.scheduler.state_dict()
        return state

    def _publish(
        self,
        *,
        paths: _CheckpointPaths,
        model_state: Mapping[str, torch.Tensor],
        training_state: Mapping[str, Any],
        tracker_state: TrackerCheckpointState,
    ) -> Path:
        runtime = self.parallel_runtime
        raw_model = runtime.unwrap_model(self.model)
        checkpoint_model = cast(CheckpointModel, raw_model)
        if checkpoint_model.config != self.model_config:
            raise ValueError("Checkpoint model config does not match the trainer config.")
        sections = checkpoint_model.get_checkpoint_weights(model_state)
        contract, training_state = _bind_resume(
            build_checkpoint_header(step=training_state["global_step"]),
            training_state,
        )
        error = None
        if runtime.distributed.is_primary:
            try:
                training_state["backbone_sha256"] = self._backbone_identity
                VlaCheckpoint.save(
                    paths.checkpoint_staging,
                    contract=contract,
                    model_state=sections,
                )
                torch.save(training_state, paths.state_staging / TRAINER_STATE_NAME)
                (paths.state_staging / TRACKER_STATE_NAME).write_text(
                    json.dumps(tracker_state.to_dict(), indent=2, sort_keys=True) + "\n",
                    encoding="utf-8",
                )
                paths.state_staging.replace(paths.state)
                paths.checkpoint_staging.replace(paths.checkpoint)
                _publish_latest(paths.checkpoint, paths.root)
                save_norm_stats(self.norm_stats, self.output_dir / NORM_STATS_NAME)
            except Exception as caught:
                error = f"{type(caught).__name__}: {caught}"
        result = _broadcast_primary(
            {"path": str(paths.checkpoint), "error": error},
            is_primary=runtime.distributed.is_primary,
        )
        if result["error"] is not None:
            raise RuntimeError(f"Checkpoint publication failed: {result['error']}")
        runtime.wait_for_everyone()
        return Path(result["path"])

    def save(
        self,
        *,
        global_step: int,
        optimizer_step: int,
        trainer_state: Mapping[str, Any],
        rng_states: Sequence[Mapping[str, Any]],
        tracker_state: TrackerCheckpointState,
    ) -> Path:
        runtime = self.parallel_runtime
        paths = self._paths(global_step)
        self._prepare_destination(paths)

        accelerator_state_dir = None
        if runtime.uses_sharded_optimizer:
            accelerator_state_dir = ACCELERATOR_STATE_DIR
            runtime.save_sharded_state(
                str(paths.state_staging / accelerator_state_dir)
            )
        model_state = runtime.get_model_state_dict(self.model)
        training_state = self._training_state(
            global_step=global_step,
            optimizer_step=optimizer_step,
            trainer_state=trainer_state,
            rng_states=rng_states,
            accelerator_state_dir=accelerator_state_dir,
        )
        runtime.wait_for_everyone()
        return self._publish(
            paths=paths,
            model_state=model_state,
            training_state=training_state,
            tracker_state=tracker_state,
        )

    def restore(
        self,
        checkpoint_path: str | Path,
        *,
        rank: int,
    ) -> RestoredCheckpoint:
        runtime = self.parallel_runtime
        checkpoint = VlaCheckpoint.open(checkpoint_path)
        raw_model = runtime.unwrap_model(self.model)
        checkpoint_model = cast(CheckpointModel, raw_model)
        if checkpoint_model.config != self.model_config:
            raise ValueError("Checkpoint model config does not match the trainer config.")
        state_dir = checkpoint_state_dir(checkpoint.path)
        if not state_dir.is_dir():
            raise FileNotFoundError(
                f"Exact resume sidecar does not exist: {state_dir}"
            )
        state = _load_torch_state(state_dir / TRAINER_STATE_NAME)
        if state.get("format") not in (TRAINING_STATE_FORMAT, _LEGACY_TRAINING_STATE_FORMAT):
            raise ValueError("Checkpoint has no compatible trainer resume state.")
        _check_resume_binding(checkpoint, state)
        if state.get("stage") != self.stage:
            raise ValueError(
                "Checkpoint stage does not match the requested training stage: "
                f"expected {self.stage!r}, got {state.get('stage')!r}."
            )
        # A worker with a different local backbone must fail before peers enter a sharded restore.
        from .parallel import all_gather_object

        model_error = None
        try:
            self._check_resume_model(state)
        except (OSError, TypeError, ValueError) as error:
            model_error = str(error)
        for error_message in all_gather_object(model_error):
            if error_message is not None:
                raise ValueError(error_message)
        if state.get("optimizer_mode") != self.optimizer_mode:
            raise ValueError(
                "Exact checkpoint resume requires the same optimizer mode: "
                f"checkpoint={state.get('optimizer_mode')!r}, "
                f"runtime={self.optimizer_mode!r}."
            )

        trainer_state = state.get("trainer_state")
        if not isinstance(trainer_state, Mapping):
            raise TypeError("Training checkpoint trainer_state must be a mapping.")
        saved_parallelism = state.get("parallelism")
        current_parallelism = dict(runtime.resume_contract)
        if saved_parallelism != current_parallelism:
            raise ValueError(
                "Exact checkpoint resume requires the same parallel runtime: "
                f"checkpoint={saved_parallelism}, runtime={current_parallelism}. "
                "Use the .pt file as a model-only warm start instead."
            )

        accelerator_state_dir = state.get("accelerator_state_dir")
        if runtime.uses_sharded_optimizer:
            if accelerator_state_dir != ACCELERATOR_STATE_DIR:
                raise ValueError("Checkpoint has no resumable sharded optimizer state.")
            runtime.load_sharded_state(str(state_dir / ACCELERATOR_STATE_DIR))
            checkpoint_model.checkpoint_contract = dict(checkpoint.contract)
            checkpoint_model.checkpoint_path = checkpoint.path
            checkpoint_model.checkpoint_step = checkpoint.step
            checkpoint_model.checkpoint_sha256 = checkpoint.sha256
            runtime.wait_for_everyone()
        else:
            checkpoint.load_into(checkpoint_model)
            self.optimizer.load_state_dict(state["optimizer"])
            self.scheduler.load_state_dict(state["scheduler"])
        restore_rng_state(state["rng"], rank=rank)
        tracker_state = _load_tracker_state(state_dir / TRACKER_STATE_NAME)
        return RestoredCheckpoint(
            checkpoint=checkpoint,
            global_step=int(state["global_step"]),
            optimizer_step=int(state["optimizer_step"]),
            trainer_state=dict(trainer_state),
            tracker_state=tracker_state,
        )


def save_model_checkpoint(
    *,
    checkpoint_dir: str | Path,
    step: int,
    model: CheckpointModel,
    model_config: GearVLAConfig,
    norm_stats: Mapping[str, Any],
) -> Path:
    """Publish one model-only checkpoint and a separate normalization file."""

    if model.config != model_config:
        raise ValueError("Checkpoint model config does not match model.config.")
    root = Path(checkpoint_dir)
    checkpoint_root = root / "checkpoints"
    checkpoint_root.mkdir(parents=True, exist_ok=True)
    name = checkpoint_stem(step)
    target = checkpoint_root / f"{name}.pt"
    staging = checkpoint_root / f".{name}.tmp.pt"
    _check_step_available(target)
    staging.unlink(missing_ok=True)
    VlaCheckpoint.save(
        staging,
        contract=build_checkpoint_header(step=step),
        model_state=model.get_checkpoint_weights(),
    )
    staging.replace(target)
    _publish_latest(target, checkpoint_root)
    save_norm_stats(norm_stats, root / NORM_STATS_NAME)
    return target


__all__ = [
    "ACCELERATOR_STATE_DIR",
    "LATEST_CHECKPOINT_NAME",
    "RestoredCheckpoint",
    "TRACKER_STATE_NAME",
    "TRAINER_STATE_NAME",
    "TrackerCheckpointState",
    "CheckpointManager",
    "capture_rng_state",
    "checkpoint_state_dir",
    "restore_rng_state",
    "save_model_checkpoint",
]
