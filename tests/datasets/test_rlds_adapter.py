from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np
import pytest

from gear_vla.datasets.eef import AbsoluteEEFSequence, EEFArmSequence
from gear_vla.datasets.rlds import (
    RLDSDatasetSpec,
    RLDSObservation,
    RldsDataSource,
    RldsEpisode,
    decode_rlds_episode,
    decode_rlds_episode_ordinal,
    get_rlds_dataset_adapter,
    load_rlds_adapter_modules,
    register_rlds_dataset_adapter,
)
from gear_vla.shared.temporal import ActionTimebase


class _Tensor:
    def __init__(self, value: Any) -> None:
        self.value = value

    def numpy(self) -> Any:
        return self.value


class _FakeRldsStorage:
    def __init__(self, root: Path, **_: Any) -> None:
        self.source_root = root

    def discover_parts(self) -> tuple[Path, ...]:
        return (self.source_root / "part-a",)

    def part_key(self, part: Path) -> str:
        return part.relative_to(self.source_root).as_posix()

    def open_enumerated_part(self, part: Path) -> tuple[int, Any]:
        assert part == self.discover_parts()[0]
        steps = [
            {
                "observation": {
                    "position": _Tensor([float(index), 0.0, 0.0])
                }
            }
            for index in range(3)
        ]
        return 1, [(_Tensor(4), {"steps": steps})]


class _ExampleAdapter:
    spec = RLDSDatasetSpec(
        name="test_example_rlds",
        dataset_name="example_robot",
        robot_kind="sppro",
        primary_camera="cam_head",
        schema_version="1",
    )

    def decode_eef_episode(
        self,
        *,
        episode_id: str,
        episode_metadata: Mapping[str, Any],
        steps: Iterable[Mapping[str, Any]],
    ) -> AbsoluteEEFSequence:
        del episode_metadata
        positions = np.asarray(
            [step["observation"]["position"].numpy() for step in steps],
            dtype=np.float32,
        )
        frame_count = len(positions)
        return AbsoluteEEFSequence(
            episode_id=episode_id,
            step_ids=np.arange(frame_count, dtype=np.int64),
            left=EEFArmSequence(
                positions=positions,
                rotations=np.broadcast_to(
                    np.eye(3, dtype=np.float32),
                    (frame_count, 3, 3),
                ).copy(),
                gripper_open=np.ones(frame_count, dtype=np.float32),
            ),
            right=None,
            camera_valid_mask=(True, False, False),
        )

    def decode_observation(
        self,
        *,
        episode_metadata: Mapping[str, Any],
        step: Mapping[str, Any],
    ) -> RLDSObservation:
        del episode_metadata, step
        return RLDSObservation(
            images={"cam_head": np.zeros((2, 2, 3), dtype=np.uint8)},
            prompt="move",
        )


def test_decode_rlds_episode_rejects_missing_steps() -> None:
    with pytest.raises(ValueError, match="require a 'steps' field"):
        decode_rlds_episode(_ExampleAdapter(), episode_id="episode-0", episode={})


@pytest.mark.parametrize(("value", "expected"), [(_Tensor(7), 7), (8, 8)])
def test_decode_rlds_episode_ordinal_accepts_tensor_and_scalar(value: Any, expected: int) -> None:
    assert decode_rlds_episode_ordinal(value) == expected


def _create_example_sequence(episode_id: str) -> AbsoluteEEFSequence:
    step = {"observation": {"position": _Tensor([0.0, 0.0, 0.0])}}
    return _ExampleAdapter().decode_eef_episode(episode_id=episode_id, episode_metadata={}, steps=[step])


def test_rlds_episode_rejects_changed_episode_identity() -> None:
    observation = RLDSObservation(images={"cam_head": np.zeros((2, 2, 3), dtype=np.uint8)}, prompt="move")

    with pytest.raises(ValueError, match="framework-owned episode identity"):
        RldsEpisode(
            episode_id="episode-0",
            observations=(observation,),
            eef_sequence=_create_example_sequence("changed-episode"),
        )


def test_rlds_episode_rejects_camera_identity_mismatch() -> None:
    observation = RLDSObservation(
        images={
            "cam_head": np.zeros((2, 2, 3), dtype=np.uint8),
            "cam_left": np.zeros((2, 2, 3), dtype=np.uint8),
        },
        prompt="move",
    )

    with pytest.raises(ValueError, match="cameras do not match the EEF sequence"):
        RldsEpisode(
            episode_id="episode-0",
            observations=(observation,),
            eef_sequence=_create_example_sequence("episode-0"),
        )


class _InvalidObservationAdapter(_ExampleAdapter):
    def decode_observation(
        self,
        *,
        episode_metadata: Mapping[str, Any],
        step: Mapping[str, Any],
    ) -> Any:
        del episode_metadata, step
        return {"images": {}}


def test_decode_rlds_episode_rejects_invalid_observation_type() -> None:
    episode = {"steps": [{"observation": {"position": _Tensor([0.0, 0.0, 0.0])}}]}

    with pytest.raises(TypeError, match="RLDS observations must be RLDSObservation"):
        decode_rlds_episode(_InvalidObservationAdapter(), episode_id="episode-0", episode=episode)


def test_registered_rlds_adapter_decodes_online_episode(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    adapter = _ExampleAdapter()
    register_rlds_dataset_adapter(adapter)
    monkeypatch.setattr(
        "gear_vla.datasets.rlds.RldsStorage",
        _FakeRldsStorage,
    )
    source = RldsDataSource(
        tmp_path,
        adapter=get_rlds_dataset_adapter(adapter.spec.name),
        timebase=ActionTimebase(20.0, 30.0, 1.0),
    )

    episode = next(iter(source.iter_episodes(source.discover_parts()[0])))
    sequence = episode.eef_sequence

    assert source.adapter.spec.dataset_name == "example_robot"
    assert sequence.episode_id == "part-a:split=train:episode-000000000004"
    assert sequence.step_ids.tolist() == [0, 1, 2]
    assert sequence.left is not None
    np.testing.assert_allclose(sequence.left.positions[:, 0], [0.0, 1.0, 2.0])


def test_external_rlds_adapter_module_registers_the_example() -> None:
    loaded = load_rlds_adapter_modules(
        "gear_vla.examples.minimal_rlds_adapter"
    )

    assert loaded == ("gear_vla.examples.minimal_rlds_adapter",)
    assert get_rlds_dataset_adapter("my_robot").spec.dataset_name == (
        "my_robot_rlds"
    )


class _TruncatingAdapter(_ExampleAdapter):
    spec = RLDSDatasetSpec(
        name="test_truncating_rlds",
        dataset_name="example_robot",
        robot_kind="sppro",
        primary_camera="cam_head",
        schema_version="1",
    )

    def decode_eef_episode(
        self,
        *,
        episode_id: str,
        episode_metadata: Mapping[str, Any],
        steps: Iterable[Mapping[str, Any]],
    ) -> AbsoluteEEFSequence:
        values = list(steps)
        return super().decode_eef_episode(
            episode_id=episode_id,
            episode_metadata=episode_metadata,
            steps=values[:-1],
        )


def test_rlds_data_source_rejects_adapter_step_filtering(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    monkeypatch.setattr(
        "gear_vla.datasets.rlds.RldsStorage",
        _FakeRldsStorage,
    )
    source = RldsDataSource(
        tmp_path,
        adapter=_TruncatingAdapter(),
        timebase=ActionTimebase(20.0, 30.0, 1.0),
    )

    with pytest.raises(ValueError, match="one EEF frame for every step"):
        next(iter(source.iter_episodes(source.discover_parts()[0])))
