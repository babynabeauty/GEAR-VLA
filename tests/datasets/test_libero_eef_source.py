from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from gear_vla.datasets.eef import canonicalize_eef_trajectory
from gear_vla.datasets.rlds import RldsDataSource, get_rlds_dataset_adapter
from gear_vla.shared.temporal import ActionTimebase


class _Tensor:
    def __init__(self, value: Any) -> None:
        self.value = value

    def numpy(self) -> Any:
        return self.value


class _FakeRldsSource:
    dataset_name = "libero_abs_union"

    def __init__(self, root: Path) -> None:
        self.source_root = root

    def discover_parts(self) -> tuple[Path, ...]:
        return (self.source_root / "libero_goal",)

    def part_key(self, part: Path) -> str:
        return part.relative_to(self.source_root).as_posix()

    def open_enumerated_part(self, part: Path) -> tuple[int, Any]:
        assert part == self.discover_parts()[0]
        steps = [
            {
                "action": _Tensor(
                    np.asarray([99, 0, 0, 0, 0, 0, 1], dtype=np.float32)
                ),
                "observation": {
                    "image": _Tensor(np.zeros((2, 2, 3), dtype=np.uint8)),
                    "state": _Tensor(
                        np.asarray(
                            [index, 0, 0, 0, 0, 0, -0.04, 0.04],
                            dtype=np.float32,
                        )
                    ),
                    "wrist_image": _Tensor(
                        np.zeros((2, 2, 3), dtype=np.uint8)
                    ),
                },
                "language_instruction": _Tensor(b"pick up the object"),
            }
            for index in range(3)
        ]
        return 1, [(_Tensor(7), {"steps": steps})]


class _SingleFrameRldsSource(_FakeRldsSource):
    def open_enumerated_part(self, part: Path) -> tuple[int, Any]:
        count, episodes = super().open_enumerated_part(part)
        episode_index, episode = episodes[0]
        return count, [(episode_index, {"steps": episode["steps"][:1]})]


def test_libero_adapter_maps_rlds_schema_to_generic_eef_sequence(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    rlds = _FakeRldsSource(tmp_path)
    monkeypatch.setattr(
        "gear_vla.datasets.rlds.RldsStorage",
        lambda *_args, **_kwargs: rlds,
    )
    source = RldsDataSource(
        tmp_path,
        adapter=get_rlds_dataset_adapter("libero"),
        timebase=ActionTimebase(20.0, 30.0, 1.0),
    )

    episode = next(iter(source.iter_episodes(source.discover_parts()[0])))
    sequence = episode.eef_sequence

    assert sequence.episode_id == (
        "libero_goal:split=train:episode-000000000007"
    )
    assert sequence.left is not None
    np.testing.assert_allclose(sequence.left.positions[:, 0], [0.0, 1.0, 2.0])
    np.testing.assert_allclose(sequence.left.gripper_open, 1.0)
    assert sequence.left_command is not None
    np.testing.assert_allclose(sequence.left_command.positions[:, 0], 99.0)
    np.testing.assert_allclose(sequence.left_command.gripper_open, 0.0)
    assert sequence.right is None
    assert sequence.camera_valid_mask == (True, True, False)


def test_libero_is_registered_as_an_rlds_schema_example() -> None:
    adapter = get_rlds_dataset_adapter("libero")

    assert adapter.spec.dataset_name == "libero_abs_union"
    assert adapter.spec.robot_kind == "libero"
    assert adapter.spec.primary_camera == "cam_head"
    assert adapter.spec.split == "train"


def test_libero_adapter_rejects_invalid_action_shape() -> None:
    step = {
        "action": _Tensor(np.zeros(6, dtype=np.float32)),
        "observation": {"state": _Tensor(np.zeros(8, dtype=np.float32))},
    }

    with pytest.raises(ValueError, match="LIBERO action must have shape"):
        get_rlds_dataset_adapter("libero").decode_eef_episode(
            episode_id="episode-0",
            episode_metadata={},
            steps=[step],
        )


@pytest.mark.parametrize(
    ("step", "message"),
    [
        ({"action": _Tensor(np.zeros(7, dtype=np.float32))}, "observation mapping"),
        ({"observation": {"state": _Tensor(np.zeros(8, dtype=np.float32))}}, "step.action"),
        (
            {
                "action": _Tensor(np.zeros(7, dtype=np.float32)),
                "observation": {},
            },
            "observation.state",
        ),
    ],
)
def test_libero_adapter_rejects_missing_eef_fields(step: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        get_rlds_dataset_adapter("libero").decode_eef_episode(
            episode_id="episode-0",
            episode_metadata={},
            steps=[step],
        )


@pytest.mark.parametrize(
    ("step", "message"),
    [
        (
            {
                "observation": {"wrist_image": _Tensor(np.zeros((2, 2, 3), dtype=np.uint8))},
                "language_instruction": "pick",
            },
            "image fields",
        ),
        (
            {
                "observation": {
                    "image": _Tensor(np.zeros((2, 2, 3), dtype=np.uint8)),
                    "wrist_image": _Tensor(np.zeros((2, 2, 3), dtype=np.uint8)),
                }
            },
            "language instruction",
        ),
    ],
)
def test_libero_adapter_rejects_missing_observation_fields(step: dict[str, Any], message: str) -> None:
    with pytest.raises(ValueError, match=message):
        get_rlds_dataset_adapter("libero").decode_observation(episode_metadata={}, step=step)


def test_libero_conversion_keeps_single_frame_episodes(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    rlds = _SingleFrameRldsSource(tmp_path)
    monkeypatch.setattr(
        "gear_vla.datasets.rlds.RldsStorage",
        lambda *_args, **_kwargs: rlds,
    )
    source = RldsDataSource(
        tmp_path,
        adapter=get_rlds_dataset_adapter("libero"),
        timebase=ActionTimebase(20.0, 30.0, 1.0),
    )

    episode = next(iter(source.iter_episodes(source.discover_parts()[0])))
    sequence = episode.eef_sequence
    trajectory = canonicalize_eef_trajectory(
        sequence,
        timebase=source.timebase,
    )

    assert sequence.frame_count == 1
    assert trajectory.sample_count == 1
    assert trajectory.action_mask[0, :, :10].all()
    assert not trajectory.action_mask[0, :, 10:].any()
    np.testing.assert_allclose(trajectory.actions[0, :, 0], 99.0)
