from __future__ import annotations

from types import SimpleNamespace

import pytest

from gear_vla.training.config import DataLoaderConfig
from gear_vla.training.rlds_data_source import (
    RldsDataset,
    _assign_union_parts,
)


def _even_split_bounds(
    example_count: int,
    *,
    shard_index: int,
    shard_count: int,
) -> tuple[int, int]:
    examples_per_shard, remainder = divmod(example_count, shard_count)
    start = shard_index * examples_per_shard + min(shard_index, remainder)
    stop = start + examples_per_shard + int(shard_index < remainder)
    return start, stop


class _PartSource:
    def __init__(self, capacities: dict[str, int]) -> None:
        self.capacities = capacities

    def open_enumerated_part(
        self,
        part: str,
        *,
        shard_index: int = 0,
        shard_count: int = 1,
        shuffle_files: bool = False,
        shuffle_seed: int | None = None,
    ) -> tuple[int, list[tuple[int, dict[str, str]]]]:
        del shuffle_files, shuffle_seed
        episode_count = self.capacities[part]
        start, stop = _even_split_bounds(
            episode_count,
            shard_index=shard_index,
            shard_count=shard_count,
        )
        episodes = [
            (index, {"id": f"{part}:{index}"})
            for index in range(start, stop)
        ]
        return episode_count, episodes

    def create_episode_id(self, part: str, episode_index: int) -> str:
        return f"{part}:{episode_index}"

    def decode_episode(
        self,
        *,
        episode_id: str,
        episode: dict[str, str],
    ) -> dict[str, str]:
        assert episode_id == episode["id"]
        return episode


def _create_dataset(
    capacities: dict[str, int],
    *,
    shard_index: int,
    shard_count: int,
    shuffle: bool = False,
    shuffle_buffer_size: int = 128,
) -> RldsDataset:
    dataset = object.__new__(RldsDataset)
    dataset.parts = tuple(capacities)
    dataset.source = _PartSource(capacities)
    dataset.config = SimpleNamespace(
        loader=DataLoaderConfig(
            shuffle=shuffle,
            shuffle_buffer_size=shuffle_buffer_size,
        )
    )
    dataset.seed = 42
    dataset.epoch = 0
    dataset._shard = lambda: (shard_count, shard_index)
    dataset._iter_episode_records = lambda episode: iter((episode,))
    return dataset


@pytest.mark.parametrize(
    ("rank", "worker_id", "expected"),
    [
        (0, 0, (6, 0)),
        (0, 1, (6, 1)),
        (1, 0, (6, 2)),
        (2, 1, (6, 5)),
    ],
)
def test_rlds_stream_assigns_one_shard_per_rank_and_worker(
    monkeypatch: pytest.MonkeyPatch,
    rank: int,
    worker_id: int,
    expected: tuple[int, int],
) -> None:
    monkeypatch.setenv("WORLD_SIZE", "3")
    monkeypatch.setenv("RANK", str(rank))
    monkeypatch.setattr(
        "gear_vla.training.rlds_data_source.get_worker_info",
        lambda: SimpleNamespace(num_workers=2, id=worker_id),
    )
    dataset = object.__new__(RldsDataset)

    assert dataset._shard() == expected


def test_union_part_assignment_follows_reference_capacity_layout() -> None:
    parts = ("part-a", "part-b", "part-c", "part-d")

    rank_zero = _assign_union_parts(
        parts,
        (10, 10, 10, 10),
        rank=0,
        world_size=2,
    )
    rank_one = _assign_union_parts(
        parts,
        (10, 10, 10, 10),
        rank=1,
        world_size=2,
    )

    assert [assignment[0] for assignment in rank_zero] == ["part-a", "part-b"]
    assert [assignment[0] for assignment in rank_one] == ["part-c", "part-d"]
    assert all(assignment[1:3] == (0, 1) for assignment in rank_zero + rank_one)


def test_union_part_assignment_splits_a_large_part_evenly() -> None:
    parts = ("part-a",)

    assignments = [
        _assign_union_parts(parts, (5,), rank=rank, world_size=2)
        for rank in range(2)
    ]

    assert assignments == [
        [("part-a", 0, 2, 1.0)],
        [("part-a", 1, 2, 1.0)],
    ]


def test_capacity_shards_cover_union_without_duplicate_episodes() -> None:
    capacities = {"part-a": 3, "part-b": 5}

    rank_records = [
        {
            record["id"]
            for record in _create_dataset(
                capacities,
                shard_index=rank,
                shard_count=4,
            )._iter_records()
        }
        for rank in range(4)
    ]

    assert all(
        left.isdisjoint(right)
        for index, left in enumerate(rank_records)
        for right in rank_records[index + 1 :]
    )
    assert set().union(*rank_records) == {
        "part-a:0",
        "part-a:1",
        "part-a:2",
        "part-b:0",
        "part-b:1",
        "part-b:2",
        "part-b:3",
        "part-b:4",
    }


def test_shuffled_stream_is_reproducible_within_an_epoch() -> None:
    dataset = _create_dataset(
        {"part-a": 3, "part-b": 2},
        shard_index=0,
        shard_count=1,
        shuffle=True,
        shuffle_buffer_size=2,
    )

    first = list(iter(dataset))
    second = list(iter(dataset))

    assert first == second
    assert {record["id"] for record in first} == {
        "part-a:0",
        "part-a:1",
        "part-a:2",
        "part-b:0",
        "part-b:1",
    }
