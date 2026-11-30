"""Online RLDS decoding and canonical EEF conversion."""

from __future__ import annotations

import random
from collections.abc import Iterable, Iterator, Mapping, Sequence
from fractions import Fraction
from typing import Any

import numpy as np
from torch.utils.data import IterableDataset, get_worker_info

from gear_vla.datasets.eef import (
    CanonicalEEFTrajectory,
    canonicalize_eef_trajectory,
)
from gear_vla.datasets.rlds import (
    RLDSDatasetAdapter,
    RldsDataSource,
    RldsEpisode,
    decode_rlds_episode_ordinal,
)
from gear_vla.policies.robot_adapters import RobotPolicyConfig
from gear_vla.shared.temporal import ActionTimebase

from .config import DataConfig, RldsSourceConfig
from .parallel import get_distributed_context


def _create_timebase(
    source: RldsSourceConfig,
    robot: RobotPolicyConfig,
) -> ActionTimebase:
    return ActionTimebase(
        source_frequency_hz=float(source.action_frequency_hz),
        target_frequency_hz=float(robot.model_action_frequency_hz),
        duration_seconds=float(robot.effective_action_duration_seconds),
    )


def _assign_union_parts(
    parts: Sequence[Any],
    capacities: Sequence[int],
    *,
    rank: int,
    world_size: int,
) -> list[tuple[Any, int, int, float]]:
    """Assign equal-weight union parts without duplicating episodes."""

    if not parts or len(parts) != len(capacities):
        raise ValueError("Union parts and capacities must be non-empty and aligned.")
    if any(capacity <= 0 for capacity in capacities):
        raise ValueError("Every union part must contain at least one episode.")

    partition_count = len(parts)
    rank_start, rank_stop = Fraction(rank), Fraction(rank + 1)
    assignments = []
    for part_index, (part, capacity) in enumerate(zip(parts, capacities, strict=True)):
        part_start = Fraction(part_index * world_size, partition_count)
        part_stop = Fraction((part_index + 1) * world_size, partition_count)
        overlap = min(rank_stop, part_stop) - max(rank_start, part_start)
        if overlap <= 0:
            continue

        candidate_ranks = range(
            part_start.numerator // part_start.denominator,
            -(-part_stop.numerator // part_stop.denominator),
        )
        rank_overlaps = [
            (
                candidate_rank,
                min(Fraction(candidate_rank + 1), part_stop) - max(Fraction(candidate_rank), part_start),
            )
            for candidate_rank in candidate_ranks
            if 0 <= candidate_rank < world_size
        ]
        selected = sorted(rank_overlaps, key=lambda item: (-item[1], item[0]))[:capacity]
        group_ranks = sorted(selected_rank for selected_rank, _ in selected)
        if rank not in group_ranks:
            continue

        selected_overlap = sum(
            (selected_rank_overlap for _, selected_rank_overlap in selected),
            start=Fraction(),
        )
        local_overlap = next(
            selected_rank_overlap for selected_rank, selected_rank_overlap in selected if selected_rank == rank
        )
        assignments.append(
            (
                part,
                group_ranks.index(rank),
                len(group_ranks),
                float((part_stop - part_start) * local_overlap / selected_overlap),
            )
        )

    if not assignments:
        raise RuntimeError(f"No union part was assigned to rank {rank}.")
    return assignments


class RldsDataset(IterableDataset[Mapping[str, Any]]):
    """Read RLDS episodes and convert canonical EEF targets during iteration."""

    def __init__(
        self,
        config: DataConfig,
        *,
        adapter: RLDSDatasetAdapter,
        latent_action_config: Any | None,
        seed: int,
    ) -> None:
        self.config = config
        self.adapter = adapter
        self.latent_action_config = latent_action_config
        self.seed = int(seed)
        self.epoch = 0
        source = config.source
        self.source = RldsDataSource(
            source.path,
            adapter=adapter,
            timebase=_create_timebase(source, config.robot),
            subsets=source.subsets or adapter.spec.default_subsets,
            private_threadpool_size=source.private_threadpool_size,
        )
        self.parts = self.source.discover_parts()

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _shard(self) -> tuple[int, int]:
        distributed = get_distributed_context()
        worker = get_worker_info()
        workers = worker.num_workers if worker is not None else 1
        worker_id = worker.id if worker is not None else 0
        return (
            distributed.world_size * workers,
            distributed.rank * workers + worker_id,
        )

    def _latent_frame_offsets(self) -> tuple[int, ...]:
        if self.latent_action_config is None:
            return ()
        timebase = ActionTimebase(
            source_frequency_hz=self.config.source.effective_video_frequency_hz,
            target_frequency_hz=float(self.config.robot.model_action_frequency_hz),
            duration_seconds=float(self.config.robot.effective_action_duration_seconds),
        )
        return timebase.span_offsets(self.latent_action_config.frame_count)

    def _create_record(
        self,
        episode: RldsEpisode,
        trajectory: CanonicalEEFTrajectory,
        index: int,
        offsets: tuple[int, ...],
    ) -> Mapping[str, Any]:
        current = episode.observations[index]
        state_mask = np.asarray(trajectory.state_mask[index], dtype=bool)
        active_arm = "right" if state_mask.tolist() == [False, True] else "left"
        observation = {
            "images": current.images,
            "prompt": current.prompt,
            "state": trajectory.state[index],
            "state_valid_mask": state_mask,
            "state_representation": "rmat6d",
            "active_arm": active_arm,
            "state_projector_inputs": trajectory.projector_state[index],
            "state_projector_valid_mask": trajectory.projector_state_mask[index],
            "joint_positions": trajectory.joint_positions[index],
            "joint_valid_mask": trajectory.joint_valid_mask[index],
            "camera_valid_mask": trajectory.camera_valid_mask[index],
        }

        extras = dict(current.target_extras)
        if offsets:
            primary_camera = self.adapter.spec.primary_camera
            frame_count = len(episode.observations)
            frame_indices = [min(index + offset, frame_count - 1) for offset in offsets]
            extras.update(
                {
                    # Keep image arrays shared while records wait in the shuffle buffer.
                    "latent_action_video": tuple(
                        episode.observations[frame_index].images[primary_camera] for frame_index in frame_indices
                    ),
                    # The canonical norm/training contract clamps future
                    # windows to the last episode frame and still supervises
                    # the repeated hold target at the tail.
                    "latent_action_frame_mask": np.asarray(
                        [True for _ in offsets],
                        dtype=bool,
                    ),
                }
            )

        reserved = {
            "actions",
            "action_mask",
            "arm_action_mask",
            "action_reference",
            "rotation_representation",
            "active_arm",
        }
        conflicts = reserved.intersection(extras)
        if conflicts:
            raise ValueError(f"RLDS observation extras cannot replace canonical fields: {sorted(conflicts)}")
        return {
            "observation": observation,
            "targets": {
                "actions": trajectory.actions[index],
                "action_mask": trajectory.action_mask[index],
                "arm_action_mask": trajectory.arm_action_mask[index],
                "action_reference": "anchored_relative",
                "rotation_representation": "rmat6d",
                "active_arm": active_arm,
                **extras,
            },
        }

    def _iter_episode_records(
        self,
        episode: RldsEpisode,
    ) -> Iterator[Mapping[str, Any]]:
        trajectory = canonicalize_eef_trajectory(
            episode.eef_sequence,
            timebase=self.source.timebase,
        )
        offsets = self._latent_frame_offsets()
        for index in range(trajectory.sample_count):
            if not np.asarray(trajectory.action_mask[index], dtype=bool).any():
                continue
            yield self._create_record(episode, trajectory, index, offsets)

    def _iter_part_record_groups(
        self,
        part: Any,
        episodes: Iterable[Any],
    ) -> Iterator[tuple[Mapping[str, Any], ...]]:
        for raw_episode_index, raw_episode in episodes:
            episode_index = decode_rlds_episode_ordinal(raw_episode_index)
            episode = self.source.decode_episode(
                episode_id=self.source.create_episode_id(part, episode_index),
                episode=raw_episode,
            )
            records = tuple(self._iter_episode_records(episode))
            if records:
                yield records

    def _open_assigned_parts(
        self,
    ) -> tuple[tuple[Any, Iterable[Any], float], ...]:
        shard_count, shard_index = self._shard()
        capacities = [self.source.open_enumerated_part(part)[0] for part in self.parts]
        assignments = _assign_union_parts(
            self.parts,
            capacities,
            rank=shard_index,
            world_size=shard_count,
        )
        assigned_parts = []
        part_indices = {part: index for index, part in enumerate(self.parts)}
        for part, part_shard_index, part_shard_count, weight in assignments:
            _, episodes = self.source.open_enumerated_part(
                part,
                shard_index=part_shard_index,
                shard_count=part_shard_count,
                shuffle_files=self.config.loader.shuffle,
                shuffle_seed=(
                    self.seed + self.epoch + shard_index + part_indices[part] if self.config.loader.shuffle else None
                ),
            )
            assigned_parts.append((part, episodes, weight))
        return tuple(assigned_parts)

    def _interleave_part_records(
        self,
        streams: list[Iterator[tuple[Mapping[str, Any], ...]]],
        weights: list[float],
        *,
        seed: int,
    ) -> Iterator[Mapping[str, Any]]:
        rng = random.Random(seed)
        active = list(zip(streams, weights, strict=True))
        while active:
            selected_index = rng.choices(
                range(len(active)),
                weights=[weight for _, weight in active],
                k=1,
            )[0]
            stream, _ = active[selected_index]
            try:
                records = next(stream)
            except StopIteration:
                active.pop(selected_index)
                continue
            yield from records

    def _iter_assigned_records(
        self,
        assigned_parts: Sequence[tuple[Any, Iterable[Any], float]],
    ) -> Iterator[Mapping[str, Any]]:
        streams = [self._iter_part_record_groups(part, episodes) for part, episodes, _ in assigned_parts]
        if self.config.loader.shuffle:
            yield from self._interleave_part_records(
                streams,
                [weight for _, _, weight in assigned_parts],
                seed=self.seed + self.epoch + self._shard()[1],
            )
            return
        for stream in streams:
            for records in stream:
                yield from records

    def _iter_records(self) -> Iterator[Mapping[str, Any]]:
        yield from self._iter_assigned_records(self._open_assigned_parts())

    def __iter__(self) -> Iterator[Mapping[str, Any]]:
        records = self._iter_records()
        if not self.config.loader.shuffle:
            return records

        def shuffle_records() -> Iterator[Mapping[str, Any]]:
            rng = random.Random(self.seed + self.epoch + self._shard()[1])
            buffer: list[Mapping[str, Any]] = []
            for record in records:
                if len(buffer) < self.config.loader.shuffle_buffer_size:
                    buffer.append(record)
                    continue
                index = rng.randrange(len(buffer))
                yield buffer[index]
                buffer[index] = record
            rng.shuffle(buffer)
            yield from buffer

        return shuffle_records()


def create_rlds_dataset(
    config: DataConfig,
    *,
    latent_action_config: Any | None,
    seed: int,
) -> RldsDataset:
    """Create the online RLDS training dataset."""

    config.validate()
    return RldsDataset(
        config,
        adapter=config.source.resolve_adapter(),
        latent_action_config=latent_action_config,
        seed=seed,
    )


__all__ = ["RldsDataset", "create_rlds_dataset"]
