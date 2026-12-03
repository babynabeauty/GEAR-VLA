from __future__ import annotations

import json
import logging
import math
import re
import shutil
from collections.abc import Mapping, Sequence
from dataclasses import replace
from datetime import datetime
from pathlib import Path, PurePath, PurePosixPath, PureWindowsPath
from typing import IO, Any, Protocol, runtime_checkable

import torch

from gear_vla.training.config import TrackingConfig, validate_tracking_config


@runtime_checkable
class ExperimentTracker(Protocol):
    @property
    def run_id(self) -> str | None: ...

    def start(
        self,
        *,
        config: Mapping[str, Any],
        resume_run_id: str | None = None,
    ) -> None: ...

    def log_metrics(
        self,
        metrics: Mapping[str, float | int],
        *,
        step: int,
    ) -> None: ...

    def log_media(self, media: Mapping[str, Any], *, step: int) -> None: ...

    def log_artifact(
        self,
        path: str,
        *,
        name: str,
        artifact_type: str,
        aliases: tuple[str, ...] = (),
    ) -> None: ...

    def set_summary(self, values: Mapping[str, float | int | str]) -> None: ...

    def finish(self, *, status: str) -> None: ...


class NoOpTracker:
    @property
    def run_id(self) -> str | None:
        return None

    def start(
        self,
        *,
        config: Mapping[str, Any],
        resume_run_id: str | None = None,
    ) -> None:
        del config, resume_run_id

    def log_metrics(
        self,
        metrics: Mapping[str, float | int],
        *,
        step: int,
    ) -> None:
        del metrics, step

    def log_media(self, media: Mapping[str, Any], *, step: int) -> None:
        del media, step

    def log_artifact(
        self,
        path: str,
        *,
        name: str,
        artifact_type: str,
        aliases: tuple[str, ...] = (),
    ) -> None:
        del path, name, artifact_type, aliases

    def set_summary(self, values: Mapping[str, float | int | str]) -> None:
        del values

    def finish(self, *, status: str) -> None:
        del status


class CompositeTracker:
    def __init__(self, trackers: tuple[ExperimentTracker, ...]) -> None:
        self._trackers = trackers

    @property
    def run_id(self) -> str | None:
        return next(
            (run_id for tracker in self._trackers if (run_id := tracker.run_id)),
            None,
        )

    def start(
        self,
        *,
        config: Mapping[str, Any],
        resume_run_id: str | None = None,
    ) -> None:
        for tracker in self._trackers:
            tracker.start(config=config, resume_run_id=resume_run_id)

    def log_metrics(
        self,
        metrics: Mapping[str, float | int],
        *,
        step: int,
    ) -> None:
        for tracker in self._trackers:
            tracker.log_metrics(metrics, step=step)

    def log_media(self, media: Mapping[str, Any], *, step: int) -> None:
        for tracker in self._trackers:
            tracker.log_media(media, step=step)

    def log_artifact(
        self,
        path: str,
        *,
        name: str,
        artifact_type: str,
        aliases: tuple[str, ...] = (),
    ) -> None:
        for tracker in self._trackers:
            tracker.log_artifact(
                path,
                name=name,
                artifact_type=artifact_type,
                aliases=aliases,
            )

    def set_summary(self, values: Mapping[str, float | int | str]) -> None:
        for tracker in self._trackers:
            tracker.set_summary(values)

    def finish(self, *, status: str) -> None:
        for tracker in reversed(self._trackers):
            tracker.finish(status=status)


def _safe_experiment_name(value: str | None) -> str:
    normalized = re.sub(r"[^A-Za-z0-9_.-]+", "-", value or "training-run")
    return normalized.strip(".-") or "training-run"


def _serialize_config(value: Any, *, key: str = "") -> Any:
    lowered = key.lower()
    if "api_key" in lowered or "apikey" in lowered:
        return "<redacted>"
    if isinstance(value, Mapping):
        return {str(item_key): _serialize_config(item, key=str(item_key)) for item_key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_serialize_config(item, key=key) for item in value]
    if isinstance(value, PurePath):
        value = str(value)
    if isinstance(value, str):
        if PurePosixPath(value).is_absolute() or PureWindowsPath(value).is_absolute():
            return PureWindowsPath(value).name or "."
        return value
    if torch.is_tensor(value):
        return value.detach().to(device="cpu").tolist()
    if hasattr(value, "tolist") and not isinstance(value, (str, bytes)):
        try:
            return value.tolist()
        except (AttributeError, TypeError, ValueError):
            pass
    if value is None or isinstance(value, (bool, int, float)):
        return value
    return str(value)


def tracking_run_directory(config: TrackingConfig) -> Path:
    return Path(config.log_dir) / _safe_experiment_name(config.run_name)


class JsonlTracker:
    def __init__(self, config: TrackingConfig) -> None:
        self.config = config
        self.log_path = tracking_run_directory(config)
        self.metrics_path = self.log_path / "metrics.jsonl"
        self._stream: IO[str] | None = None

    @property
    def run_id(self) -> str | None:
        return None

    def start(
        self,
        *,
        config: Mapping[str, Any],
        resume_run_id: str | None = None,
    ) -> None:
        self.log_path.mkdir(parents=True, exist_ok=True)
        resuming = bool(resume_run_id or config.get("resume_from_checkpoint"))
        self._stream = self.metrics_path.open("a" if resuming else "x", encoding="utf-8")
        (self.log_path / "media").mkdir(exist_ok=True)
        run_config_path = self.log_path / "run_config.json"
        if not run_config_path.exists():
            run_config_path.write_text(
                json.dumps(
                    _serialize_config(config),
                    indent=2,
                    sort_keys=True,
                    allow_nan=False,
                )
                + "\n",
                encoding="utf-8",
            )

    def log_metrics(
        self,
        metrics: Mapping[str, float | int],
        *,
        step: int,
    ) -> None:
        if self._stream is None:
            raise RuntimeError("JsonlTracker.start() must be called before logging.")
        payload: dict[str, float | int | str] = {
            "timestamp": datetime.now().astimezone().isoformat(),
            "global_step": int(step),
        }
        non_finite = 0
        for name, value in metrics.items():
            if isinstance(value, bool) or not isinstance(value, (float, int)):
                raise TypeError(f"JSONL metric {name!r} must be a float or integer, got {type(value).__name__}.")
            if not math.isfinite(float(value)):
                non_finite += 1
                continue
            payload[name] = value
        if non_finite:
            payload["trainer/non_finite_metrics"] = non_finite
        self._stream.write(json.dumps(payload, sort_keys=True, allow_nan=False) + "\n")
        self._stream.flush()

    def log_media(self, media: Mapping[str, Any], *, step: int) -> None:
        if not media:
            return
        manifest = self.log_path / "media" / f"step-{step:08d}.json"
        manifest.write_text(
            json.dumps(_serialize_config(media), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    def log_artifact(
        self,
        path: str,
        *,
        name: str,
        artifact_type: str,
        aliases: tuple[str, ...] = (),
    ) -> None:
        del artifact_type, aliases
        source = Path(path)
        target = self.log_path / "artifacts" / _safe_experiment_name(name)
        target.parent.mkdir(exist_ok=True)
        if source.is_file():
            shutil.copy2(source, target)

    def set_summary(self, values: Mapping[str, float | int | str]) -> None:
        self.log_path.mkdir(parents=True, exist_ok=True)
        (self.log_path / "summary.json").write_text(
            json.dumps(dict(values), indent=2, sort_keys=True, allow_nan=False) + "\n",
            encoding="utf-8",
        )

    def finish(self, *, status: str) -> None:
        del status
        if self._stream is not None:
            self._stream.flush()
            self._stream.close()
            self._stream = None


LOGGER = logging.getLogger(__name__)


class WandbTracker:
    """The only module allowed to call the W&B SDK."""

    def __init__(self, config: TrackingConfig) -> None:
        self.config = config
        self._run: Any = None
        self._run_id: str | None = None
        self._disabled = not config.is_enabled or config.mode == "disabled"
        self._wandb: Any = None
        if not self._disabled:
            try:
                import wandb
            except ImportError as error:
                raise ImportError(
                    "W&B tracking requires the optional dependency; install with `pip install -e '.[tracking]'`."
                ) from error
            self._wandb = wandb

    @property
    def run_id(self) -> str | None:
        return self._run_id

    @staticmethod
    def _path(config: TrackingConfig) -> str:
        return str(Path(config.log_dir).expanduser().resolve())

    def _handle_error(self, operation: str, error: Exception) -> None:
        if self.config.required:
            raise error
        LOGGER.warning(
            "W&B %s failed; continuing with local tracking: %s",
            operation,
            error,
        )
        self._disabled = True
        self._run = None

    def start(
        self,
        *,
        config: Mapping[str, Any],
        resume_run_id: str | None = None,
    ) -> None:
        if self._disabled:
            return
        if resume_run_id is not None:
            self._run_id = resume_run_id
        serialized_config = _serialize_config(config)
        try:
            if resume_run_id is None:
                self._run = self._wandb.init(
                    project=self.config.project,
                    entity=self.config.entity,
                    name=self.config.run_name,
                    group=self.config.group,
                    job_type=self.config.job_type,
                    tags=list(self.config.tags),
                    notes=self.config.notes,
                    config=serialized_config,
                    mode=self.config.mode,
                    dir=self._path(self.config),
                    save_code=self.config.log_code,
                )
            else:
                self._run = self._wandb.init(
                    project=self.config.project,
                    entity=self.config.entity,
                    id=resume_run_id,
                    resume="must",
                    mode=self.config.mode,
                    dir=self._path(self.config),
                )
            self._run_id = str(getattr(self._run, "id", "")) or self._run_id
            self._run.define_metric("trainer/global_step")
            self._run.define_metric("*", step_metric="trainer/global_step")
        except Exception as error:  # noqa: BLE001
            self._handle_error("initialization", error)

    def log_metrics(
        self,
        metrics: Mapping[str, float | int],
        *,
        step: int,
    ) -> None:
        if self._disabled or self._run is None:
            return
        try:
            self._run.log({"trainer/global_step": int(step), **dict(metrics)})
        except Exception as error:  # noqa: BLE001
            self._handle_error("metric logging", error)

    def _image_value(self, value: Any, *, caption: str | None = None) -> Any:
        if torch.is_tensor(value):
            tensor = value.detach().to(device="cpu")
            if tensor.ndim == 4:
                tensor = tensor[0]
            if tensor.ndim == 3:
                if tensor.shape[0] in {1, 3, 4}:
                    tensor = tensor.permute(1, 2, 0)
                elif tensor.shape[-1] not in {1, 3, 4}:
                    raise ValueError(f"Image tensor must be CHW or HWC, got {tuple(tensor.shape)}.")
            value = tensor.numpy()
        return self._wandb.Image(value, caption=caption)

    @staticmethod
    def _serializable_media(value: Any) -> Any:
        if torch.is_tensor(value):
            return value.detach().to(device="cpu").tolist()
        if isinstance(value, Mapping):
            return {str(key): WandbTracker._serializable_media(item) for key, item in value.items()}
        if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
            return [WandbTracker._serializable_media(item) for item in value]
        return value

    @staticmethod
    def _is_image(value: Any) -> bool:
        if not torch.is_tensor(value):
            return False
        if value.ndim == 4:
            return (value.shape[1] in {1, 3, 4} and value.shape[2] >= 4 and value.shape[3] >= 4) or (
                value.shape[-1] in {1, 3, 4} and value.shape[1] >= 4 and value.shape[2] >= 4
            )
        return value.ndim == 3 and (
            (value.shape[0] in {1, 3, 4} and value.shape[1] >= 4 and value.shape[2] >= 4)
            or (value.shape[-1] in {1, 3, 4} and value.shape[0] >= 4 and value.shape[1] >= 4)
        )

    def log_media(self, media: Mapping[str, Any], *, step: int) -> None:
        if self._disabled or self._run is None:
            return
        try:
            payload: dict[str, Any] = {}
            for name, value in media.items():
                if name.startswith("histograms/") and torch.is_tensor(value):
                    payload[name] = self._wandb.Histogram(value.detach().to(device="cpu").float().numpy())
                elif self._is_image(value):
                    payload[name] = self._image_value(value, caption=name)
                elif isinstance(value, (list, tuple)) and value and all(self._is_image(item) for item in value):
                    payload[name] = [self._image_value(item, caption=name) for item in value[:8]]
                else:
                    payload[name] = self._serializable_media(value)
            self._run.log({"trainer/global_step": int(step), **payload})
        except Exception as error:  # noqa: BLE001
            LOGGER.warning("W&B media logging failed; continuing: %s", error)

    def log_artifact(
        self,
        path: str,
        *,
        name: str,
        artifact_type: str,
        aliases: tuple[str, ...] = (),
    ) -> None:
        if self._disabled or self._run is None:
            return
        try:
            artifact_name = re.sub(r"[^A-Za-z0-9_-]+", "-", name).strip("-")
            artifact = self._wandb.Artifact(
                name=artifact_name or "training-artifact",
                type=artifact_type,
            )
            source = Path(path)
            if source.is_dir():
                artifact.add_dir(str(source))
            else:
                artifact.add_file(str(source))
            self._run.log_artifact(artifact, aliases=list(aliases) or None)
        except Exception as error:  # noqa: BLE001
            self._handle_error("artifact logging", error)

    def set_summary(self, values: Mapping[str, float | int | str]) -> None:
        if self._disabled or self._run is None:
            return
        try:
            for name, value in values.items():
                self._run.summary[name] = value
        except Exception as error:  # noqa: BLE001
            self._handle_error("summary logging", error)

    def finish(self, *, status: str) -> None:
        if self._disabled or self._run is None:
            return
        run = self._run
        self._run = None
        try:
            run.finish(exit_code=0 if status in {"finished", "stopped"} else 1)
        except Exception as error:  # noqa: BLE001
            self._handle_error("finish", error)


def create_experiment_tracker(
    config: TrackingConfig,
    *,
    is_main_process: bool,
    experiment_name: str | None = None,
) -> ExperimentTracker:
    validate_tracking_config(config)
    if not is_main_process:
        return NoOpTracker()
    if experiment_name and not config.run_name:
        config = replace(config, run_name=experiment_name)
    if config.backend == "none":
        return NoOpTracker()

    jsonl = JsonlTracker(config)
    if config.backend == "jsonl" or not config.enabled or config.mode == "disabled":
        return jsonl

    try:
        wandb = WandbTracker(config)
    except ImportError:
        if config.required:
            raise
        logging.getLogger(__name__).warning(
            "W&B tracking is unavailable; continuing with local JSONL metrics. "
            "Install the tracking extra with `pip install -e '.[tracking]'`."
        )
        return jsonl

    return CompositeTracker((jsonl, wandb))


__all__ = [
    "CompositeTracker",
    "ExperimentTracker",
    "JsonlTracker",
    "NoOpTracker",
    "WandbTracker",
    "create_experiment_tracker",
]
