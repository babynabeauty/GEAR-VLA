"""RLDS storage, schema adapters, and online EEF decoding."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
import importlib
import math
from pathlib import Path
from typing import Any, Protocol

from gear_vla.shared.registry import NamedRegistry
from gear_vla.shared.temporal import ActionTimebase

from .eef import AbsoluteEEFSequence


CAMERA_NAMES = ("cam_head", "cam_left", "cam_right")
_CAMERA_NAMES = frozenset(CAMERA_NAMES)


@dataclass(frozen=True)
class RLDSDatasetSpec:
    """Schema metadata required to decode an RLDS source online."""

    name: str
    dataset_name: str
    robot_kind: str
    primary_camera: str
    schema_version: str
    split: str = "train"
    default_subsets: tuple[str, ...] = ()
    legacy_dataset_names: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for field_name in (
            "name",
            "dataset_name",
            "robot_kind",
            "schema_version",
        ):
            value = str(getattr(self, field_name)).strip()
            if not value:
                raise ValueError(f"RLDS {field_name} must be non-empty.")
            object.__setattr__(self, field_name, value)
        primary_camera = str(self.primary_camera).strip()
        if primary_camera not in _CAMERA_NAMES:
            raise ValueError(
                "RLDS primary_camera must be one of "
                f"{sorted(_CAMERA_NAMES)}, got {primary_camera!r}."
            )
        object.__setattr__(self, "primary_camera", primary_camera)
        split = str(self.split).strip()
        if not split:
            raise ValueError("RLDS split must be non-empty.")
        object.__setattr__(self, "split", split)
        subsets = tuple(str(value).strip() for value in self.default_subsets)
        if any(not value for value in subsets) or len(set(subsets)) != len(subsets):
            raise ValueError(
                "RLDS default_subsets must contain unique non-empty names."
            )
        object.__setattr__(self, "default_subsets", subsets)


@dataclass(frozen=True)
class RLDSObservation:
    """One adapter-decoded RLDS frame."""

    images: Mapping[str, Any]
    prompt: str
    target_extras: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        images = dict(self.images)
        unknown = set(images).difference(_CAMERA_NAMES)
        if unknown:
            raise ValueError(
                f"RLDS observation contains unknown cameras: {sorted(unknown)}."
            )
        if not images or not any(value is not None for value in images.values()):
            raise ValueError("RLDS observation requires at least one camera image.")
        object.__setattr__(self, "images", images)
        object.__setattr__(self, "prompt", str(self.prompt).strip())
        object.__setattr__(self, "target_extras", dict(self.target_extras))


@dataclass(frozen=True)
class RldsEpisode:
    """A decoded RLDS episode ready for online canonical conversion."""

    episode_id: str
    observations: tuple[RLDSObservation, ...]
    eef_sequence: AbsoluteEEFSequence

    def __post_init__(self) -> None:
        episode_id = str(self.episode_id).strip()
        if not episode_id:
            raise ValueError("RLDS episode_id must be non-empty.")
        observations = tuple(self.observations)
        if not observations:
            raise ValueError("RLDS episodes must contain at least one observation.")
        if not isinstance(self.eef_sequence, AbsoluteEEFSequence):
            raise TypeError("RLDS eef_sequence must be an AbsoluteEEFSequence.")
        if len(observations) != self.eef_sequence.frame_count:
            raise ValueError(
                "RLDS observation and EEF frame counts must match: "
                f"observations={len(observations)}, "
                f"eef={self.eef_sequence.frame_count}."
            )
        if self.eef_sequence.episode_id != episode_id:
            raise ValueError(
                "RLDS EEF sequence changed the framework-owned episode identity."
            )
        expected_cameras = tuple(self.eef_sequence.camera_valid_mask)
        for observation in observations:
            if not isinstance(observation, RLDSObservation):
                raise TypeError("RLDS observations must be RLDSObservation values.")
            actual_cameras = tuple(
                observation.images.get(name) is not None for name in CAMERA_NAMES
            )
            if actual_cameras != expected_cameras:
                raise ValueError(
                    "RLDS observation cameras do not match the EEF sequence: "
                    f"expected={expected_cameras}, actual={actual_cameras}."
                )
        object.__setattr__(self, "episode_id", episode_id)
        object.__setattr__(self, "observations", observations)


class RLDSDatasetAdapter(Protocol):
    """Robot-owned decoding at the only RLDS schema extension boundary."""

    spec: RLDSDatasetSpec

    def decode_eef_episode(
        self,
        *,
        episode_id: str,
        episode_metadata: Mapping[str, Any],
        steps: Iterable[Mapping[str, Any]],
    ) -> AbsoluteEEFSequence: ...

    def decode_observation(
        self,
        *,
        episode_metadata: Mapping[str, Any],
        step: Mapping[str, Any],
    ) -> RLDSObservation: ...


def _parse_rlds_episode(
    episode: Mapping[str, Any],
) -> tuple[dict[str, Any], tuple[Mapping[str, Any], ...]]:
    if "steps" not in episode:
        raise ValueError("RLDS episodes require a 'steps' field.")
    steps = tuple(episode["steps"])
    if not steps:
        raise ValueError("RLDS episodes must contain at least one step.")
    metadata = {name: value for name, value in episode.items() if name != "steps"}
    return metadata, steps


def _decode_eef_sequence(
    adapter: RLDSDatasetAdapter,
    *,
    episode_id: str,
    metadata: Mapping[str, Any],
    steps: tuple[Mapping[str, Any], ...],
) -> AbsoluteEEFSequence:
    sequence = adapter.decode_eef_episode(
        episode_id=episode_id,
        episode_metadata=metadata,
        steps=steps,
    )
    if not isinstance(sequence, AbsoluteEEFSequence):
        raise TypeError(
            "RLDS decode_eef_episode() must return AbsoluteEEFSequence."
        )
    if sequence.episode_id != episode_id:
        raise ValueError(
            "RLDS adapter changed the framework-owned episode identity: "
            f"expected={episode_id!r}, actual={sequence.episode_id!r}."
        )
    if sequence.frame_count != len(steps):
        raise ValueError(
            "RLDS adapters must produce one EEF frame for every step: "
            f"steps={len(steps)}, decoded={sequence.frame_count}."
        )
    expected_steps = tuple(range(sequence.frame_count))
    if tuple(int(value) for value in sequence.step_ids) != expected_steps:
        raise ValueError(
            "RLDS step identity is framework-owned and must use episode ordinals "
            f"{expected_steps}; got {tuple(sequence.step_ids)}."
        )
    return sequence


def decode_rlds_episode(
    adapter: RLDSDatasetAdapter,
    *,
    episode_id: str,
    episode: Mapping[str, Any],
) -> RldsEpisode:
    """Decode one raw RLDS episode before canonical numerical conversion."""

    metadata, steps = _parse_rlds_episode(episode)
    sequence = _decode_eef_sequence(
        adapter,
        episode_id=episode_id,
        metadata=metadata,
        steps=steps,
    )
    observations = tuple(
        adapter.decode_observation(
            episode_metadata=metadata,
            step=step,
        )
        for step in steps
    )
    decoded_episode = RldsEpisode(
        episode_id=episode_id,
        observations=observations,
        eef_sequence=sequence,
    )
    primary_camera = adapter.spec.primary_camera
    if any(
        observation.images.get(primary_camera) is None
        for observation in decoded_episode.observations
    ):
        raise ValueError(
            "RLDS observations must contain the configured primary camera: "
            f"{primary_camera!r}."
        )
    return decoded_episode


_RLDS_DATASET_ADAPTERS = NamedRegistry[RLDSDatasetAdapter](
    item_name="RLDS dataset adapter",
    key_name="name",
    selection_name="RLDS adapter",
)


def register_rlds_dataset_adapter(
    adapter: RLDSDatasetAdapter,
) -> RLDSDatasetAdapter:
    """Register one robot schema without editing framework dispatch tables."""

    if not isinstance(adapter.spec, RLDSDatasetSpec):
        raise TypeError("RLDS dataset adapters require an RLDSDatasetSpec.")
    for method_name in ("decode_eef_episode", "decode_observation"):
        if not callable(getattr(adapter, method_name, None)):
            raise TypeError(
                f"RLDS dataset adapter must implement {method_name}()."
            )
    _RLDS_DATASET_ADAPTERS.register(adapter.spec.name, adapter)
    return adapter


def get_rlds_dataset_adapter(name: str) -> RLDSDatasetAdapter:
    return _RLDS_DATASET_ADAPTERS.get(str(name))


def registered_rlds_dataset_adapters() -> tuple[str, ...]:
    return _RLDS_DATASET_ADAPTERS.names()


def load_rlds_adapter_modules(
    module_names: str | Sequence[str] | None,
) -> tuple[str, ...]:
    """Import external modules whose import registers RLDS adapters."""

    if module_names is None:
        return ()
    if isinstance(module_names, str):
        module_names = (module_names,)
    loaded = []
    for raw_name in module_names:
        module_name = str(raw_name).strip()
        if not module_name:
            raise ValueError("RLDS adapter module names must be non-empty.")
        importlib.import_module(module_name)
        loaded.append(module_name)
    return tuple(loaded)


@dataclass(frozen=True, kw_only=True)
class RldsSourceConfig:
    """Storage and clock configuration for one RLDS source."""

    path: Path
    adapter: str
    action_frequency_hz: float
    video_frequency_hz: float | None = None
    adapter_modules: tuple[str, ...] = ()
    subsets: tuple[str, ...] = ()
    private_threadpool_size: int = 2

    @property
    def effective_video_frequency_hz(self) -> float:
        return float(
            self.video_frequency_hz
            if self.video_frequency_hz is not None
            else self.action_frequency_hz
        )

    def resolve_adapter(self) -> RLDSDatasetAdapter:
        load_rlds_adapter_modules(self.adapter_modules)
        return get_rlds_dataset_adapter(self.adapter)

    def validate(self) -> None:
        if not self.adapter.strip():
            raise ValueError("RLDS adapter must be non-empty.")
        if not math.isfinite(self.action_frequency_hz) or (
            self.action_frequency_hz <= 0.0
        ):
            raise ValueError("RLDS action_frequency_hz must be positive.")
        if not math.isfinite(self.effective_video_frequency_hz) or (
            self.effective_video_frequency_hz <= 0.0
        ):
            raise ValueError("RLDS video_frequency_hz must be positive.")
        if self.private_threadpool_size <= 0:
            raise ValueError("RLDS private_threadpool_size must be positive.")
        if any(not name.strip() for name in self.adapter_modules):
            raise ValueError("RLDS adapter_modules must contain non-empty names.")
        if any(not name.strip() for name in self.subsets):
            raise ValueError("RLDS subsets must contain non-empty names.")
        self.resolve_adapter()


def create_rlds_episode_id(part_key: str, episode_ordinal: int) -> str:
    """Build a stable ID for one enumerated RLDS episode."""

    if not str(part_key).strip() or episode_ordinal < 0:
        raise ValueError(
            "RLDS episode identity requires a part and non-negative ordinal."
        )
    return f"{part_key}:episode-{episode_ordinal:012d}"


def decode_rlds_episode_ordinal(value: Any) -> int:
    """Decode one enumerated RLDS episode ordinal."""

    return int(value.numpy() if hasattr(value, "numpy") else value)


def create_rlds_part_key(part_key: str, split: str) -> str:
    """Bind an episode identity to the selected TFDS split."""

    part = str(part_key).strip()
    split_name = str(split).strip()
    if not part or not split_name:
        raise ValueError("RLDS part and split must be non-empty.")
    return f"{part}:split={split_name}"


class RldsStorage:
    """Expose deterministic TFDS partitions and episode ordinals."""

    def __init__(
        self,
        source_root: str | Path,
        *,
        subsets: Sequence[str] = (),
        split: str = "train",
        private_threadpool_size: int = 2,
    ) -> None:
        self.source_root = Path(source_root).expanduser().absolute()
        self.subsets = tuple(subsets)
        self.split = str(split).strip()
        self.private_threadpool_size = int(private_threadpool_size)
        if not self.source_root.is_dir():
            raise FileNotFoundError(
                f"RLDS source root is missing: {self.source_root}"
            )
        if self.private_threadpool_size <= 0:
            raise ValueError("private_threadpool_size must be positive.")
        if not self.split:
            raise ValueError("RLDS split must be non-empty.")

    def discover_parts(self) -> tuple[Path, ...]:
        """Return selected TFDS directories in a stable order."""

        requested = set(self.subsets)
        parts = tuple(
            sorted(
                info.parent
                for info in self.source_root.rglob("dataset_info.json")
                if not requested or requested.intersection(info.parts)
            )
        )
        if not parts:
            detail = f" for subsets {sorted(requested)}" if requested else ""
            raise FileNotFoundError(
                f"No TFDS dataset_info.json found below "
                f"{self.source_root}{detail}."
            )
        missing = requested.difference(
            name for part in parts for name in part.parts
        )
        if missing:
            raise ValueError(f"Unknown RLDS subsets: {sorted(missing)}")
        return parts

    def part_key(self, part: str | Path) -> str:
        """Return a partition identity relative to the source root."""

        path = Path(part).expanduser().absolute()
        try:
            return path.relative_to(self.source_root).as_posix()
        except ValueError as exc:
            raise ValueError(
                f"RLDS part {path} is outside source root {self.source_root}."
            ) from exc

    def open_enumerated_part(
        self,
        part: str | Path,
        *,
        shard_index: int = 0,
        shard_count: int = 1,
        shuffle_files: bool = False,
        shuffle_seed: int | None = None,
    ) -> tuple[int, Any]:
        """Open one CPU-only TFDS part with a disjoint distributed split."""

        path = Path(part).expanduser().absolute()
        self.part_key(path)
        try:
            import tensorflow as tf
            import tensorflow_datasets as tfds
        except ImportError as exc:
            raise ImportError(
                "RLDS loading requires `pip install -e '.[rlds]'`."
            ) from exc
        try:
            tf.config.set_visible_devices([], "GPU")
        except RuntimeError as exc:
            if tf.config.get_visible_devices("GPU"):
                raise RuntimeError(
                    "TensorFlow initialized CUDA before the CPU-only RLDS reader."
                ) from exc

        builder = tfds.builder_from_directory(str(path))
        if self.split not in builder.info.splits:
            raise ValueError(
                f"RLDS part {path} has no split {self.split!r}; "
                f"available={tuple(builder.info.splits)}."
            )
        episode_count = int(builder.info.splits[self.split].num_examples)
        split = (
            self.split
            if shard_count == 1
            else tfds.even_splits(self.split, shard_count)[shard_index]
        )
        shard_offsets = []
        offset = 0
        for shard_length in builder.info.splits[self.split].shard_lengths:
            shard_offsets.append(offset)
            offset += int(shard_length)
        shard_offsets_tensor = tf.constant(shard_offsets, dtype=tf.int64)
        episodes = builder.as_dataset(
            split=split,
            shuffle_files=shuffle_files,
            read_config=tfds.ReadConfig(
                add_tfds_id=True,
                skip_prefetch=True,
                shuffle_seed=shuffle_seed,
                shuffle_reshuffle_each_iteration=False,
                num_parallel_calls_for_interleave_files=1,
                interleave_cycle_length=1,
            ),
        )
        options = tf.data.Options()
        options.threading.max_intra_op_parallelism = 1
        options.threading.private_threadpool_size = self.private_threadpool_size
        try:
            options.experimental_warm_start = False
        except AttributeError:
            pass

        # Enumerating after file shuffle would make framework episode IDs
        # change between epochs. Keep the TFDS source identity instead.
        def attach_source_ordinal(episode: Mapping[str, Any]):
            episode = dict(episode)
            source_id = episode.pop("tfds_id")
            source_indices = tf.strings.regex_replace(
                source_id,
                r".*tfrecord-(\d+)-of-\d+__(\d+)$",
                r"\1,\2",
            )
            shard_id, record_id = tf.unstack(
                tf.strings.to_number(
                    tf.strings.split(source_indices, ","),
                    out_type=tf.int64,
                ),
                num=2,
            )
            episode_ordinal = tf.gather(shard_offsets_tensor, shard_id) + record_id
            return episode_ordinal, episode

        episodes = episodes.with_options(options)
        return episode_count, episodes.map(
            attach_source_ordinal,
            num_parallel_calls=1,
            deterministic=True,
        )


class RldsDataSource:
    """Open RLDS storage and decode episodes with a registered adapter."""

    def __init__(
        self,
        source_root: str | Path,
        *,
        adapter: RLDSDatasetAdapter,
        timebase: ActionTimebase,
        subsets: Sequence[str] = (),
        private_threadpool_size: int = 2,
    ) -> None:
        self.source_root = Path(source_root).expanduser().absolute()
        self.adapter = adapter
        self.timebase = timebase
        selected_subsets = tuple(subsets) or adapter.spec.default_subsets
        self.storage = RldsStorage(
            self.source_root,
            subsets=selected_subsets,
            split=adapter.spec.split,
            private_threadpool_size=private_threadpool_size,
        )

    def discover_parts(self) -> tuple[Path, ...]:
        return tuple(self.storage.discover_parts())

    def part_key(self, part: str | Path) -> str:
        return self.storage.part_key(part)

    def open_enumerated_part(
        self,
        part: str | Path,
        *,
        shard_index: int = 0,
        shard_count: int = 1,
        shuffle_files: bool = False,
        shuffle_seed: int | None = None,
    ) -> tuple[int, Any]:
        return self.storage.open_enumerated_part(
            part,
            shard_index=shard_index,
            shard_count=shard_count,
            shuffle_files=shuffle_files,
            shuffle_seed=shuffle_seed,
        )

    def create_episode_id(self, part: str | Path, episode_ordinal: int) -> str:
        """Create the stable ID owned by this source."""

        part_key = create_rlds_part_key(self.part_key(part), self.adapter.spec.split)
        return create_rlds_episode_id(part_key, episode_ordinal)

    def decode_episode(
        self,
        *,
        episode_id: str,
        episode: Mapping[str, Any],
    ) -> RldsEpisode:
        return decode_rlds_episode(
            self.adapter,
            episode_id=episode_id,
            episode=episode,
        )

    def iter_episodes(self, part: Path) -> Iterable[RldsEpisode]:
        """Yield raw episodes decoded through the registered adapter."""

        _, episodes = self.storage.open_enumerated_part(part)
        for raw_episode_index, episode in episodes:
            episode_index = decode_rlds_episode_ordinal(raw_episode_index)
            yield self.decode_episode(
                episode_id=self.create_episode_id(part, episode_index),
                episode=episode,
            )

    def iter_eef_sequences(self, part: Path) -> Iterable[AbsoluteEEFSequence]:
        """Decode EEF fields without materializing images."""

        _, episodes = self.storage.open_enumerated_part(part)
        for raw_episode_index, episode in episodes:
            episode_index = decode_rlds_episode_ordinal(raw_episode_index)
            metadata, steps = _parse_rlds_episode(episode)
            yield _decode_eef_sequence(
                self.adapter,
                episode_id=self.create_episode_id(part, episode_index),
                metadata=metadata,
                steps=steps,
            )


__all__ = [
    "CAMERA_NAMES",
    "RLDSDatasetAdapter",
    "RLDSDatasetSpec",
    "RLDSObservation",
    "RldsDataSource",
    "RldsEpisode",
    "RldsSourceConfig",
    "RldsStorage",
    "create_rlds_episode_id",
    "create_rlds_part_key",
    "decode_rlds_episode",
    "decode_rlds_episode_ordinal",
    "get_rlds_dataset_adapter",
    "load_rlds_adapter_modules",
    "register_rlds_dataset_adapter",
    "registered_rlds_dataset_adapters",
]
