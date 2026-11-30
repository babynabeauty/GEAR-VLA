from __future__ import annotations

import numpy as np
import pytest

from gear_vla.datasets.eef import (
    AbsoluteEEFSequence,
    EEFArmSequence,
    canonicalize_eef_trajectory,
)
from gear_vla.shared.temporal import ActionTimebase


def _identity_rotations(count: int) -> np.ndarray:
    return np.broadcast_to(np.eye(3, dtype=np.float32), (count, 3, 3)).copy()


def _stationary_arm(count: int) -> EEFArmSequence:
    return EEFArmSequence(
        positions=np.zeros((count, 3), dtype=np.float32),
        rotations=_identity_rotations(count),
        gripper_open=np.ones(count, dtype=np.float32),
    )


def test_single_arm_trajectory_becomes_masked_bimanual_action_chunks() -> None:
    frame_count = 22
    positions = np.zeros((frame_count, 3), dtype=np.float32)
    positions[:, 0] = np.arange(frame_count, dtype=np.float32) / 20.0
    sequence = AbsoluteEEFSequence(
        episode_id="episode-7",
        step_ids=np.arange(frame_count, dtype=np.int64),
        left=EEFArmSequence(
            positions=positions,
            rotations=_identity_rotations(frame_count),
            gripper_open=np.ones(frame_count, dtype=np.float32),
        ),
        right=None,
        camera_valid_mask=(True, True, False),
    )

    batch = canonicalize_eef_trajectory(
        sequence,
        timebase=ActionTimebase(
            source_frequency_hz=20.0,
            target_frequency_hz=30.0,
            duration_seconds=1.0,
        ),
    )

    assert batch.actions.shape == (22, 30, 20)
    np.testing.assert_allclose(
        batch.actions[0, :, 0],
        np.arange(1, 31, dtype=np.float32) / 30.0,
        atol=1e-6,
    )
    identity_arm = np.array(
        [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
        dtype=np.float32,
    )
    np.testing.assert_array_equal(
        batch.actions[0, :, 10:],
        np.broadcast_to(identity_arm, (30, 10)),
    )
    assert batch.action_mask[0, :, :10].all()
    assert not batch.action_mask[0, :, 10:].any()
    assert batch.state_mask[0].tolist() == [True, False]
    assert batch.camera_valid_mask[0].tolist() == [True, True, False]
    assert batch.episode_ids[0] == "episode-7"
    assert batch.step_ids[0] == 0
    assert batch.action_mask[-1, :, :10].all()
    assert not batch.action_mask[-1, :, 10:].any()
    np.testing.assert_allclose(batch.actions[-1, :, 0], 0.0)


def test_canonical_window_uses_source_rows_instead_of_irregular_timestamps() -> None:
    timestamps = np.asarray([0.0, 0.2, 0.6, 1.0], dtype=np.float64)
    positions = np.zeros((4, 3), dtype=np.float32)
    positions[:, 0] = timestamps
    sequence = AbsoluteEEFSequence(
        episode_id="irregular",
        step_ids=np.arange(4),
        left=EEFArmSequence(
            positions=positions,
            rotations=_identity_rotations(4),
            gripper_open=np.ones(4, dtype=np.float32),
        ),
        right=None,
        camera_valid_mask=(True, False, False),
        timestamps_seconds=timestamps,
    )

    batch = canonicalize_eef_trajectory(
        sequence,
        timebase=ActionTimebase(2.0, 30.0, 1.0),
    )

    np.testing.assert_allclose(batch.actions[0, -1, 0], 0.6, atol=1e-6)
    assert batch.action_mask[0, :, :10].all()


def test_eef_resampling_uses_linear_slerp_and_gripper_hold() -> None:
    rotations = _identity_rotations(2)
    rotations[1] = np.asarray(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float32,
    )
    sequence = AbsoluteEEFSequence(
        episode_id="interpolation",
        step_ids=np.arange(2),
        left=EEFArmSequence(
            positions=np.asarray(
                [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
                dtype=np.float32,
            ),
            rotations=rotations,
            gripper_open=np.asarray([0.0, 1.0], dtype=np.float32),
        ),
        right=None,
        camera_valid_mask=(True, False, False),
    )

    batch = canonicalize_eef_trajectory(
        sequence,
        timebase=ActionTimebase(1.0, 2.0, 1.0),
    )

    root_half = np.sqrt(0.5)
    np.testing.assert_allclose(batch.actions[0, :, 0], [0.5, 1.0], atol=1e-6)
    np.testing.assert_allclose(
        batch.actions[0, 0, 3:9],
        [root_half, root_half, 0.0, -root_half, root_half, 0.0],
        atol=1e-6,
    )
    np.testing.assert_allclose(batch.actions[0, :, 9], [0.0, 1.0], atol=0.0)


def test_command_trajectory_supplies_actions_without_replacing_reached_state() -> None:
    reached = EEFArmSequence(
        positions=np.asarray([[1.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float32),
        rotations=_identity_rotations(2),
        gripper_open=np.asarray([0.25, 0.5], dtype=np.float32),
    )
    command = EEFArmSequence(
        positions=np.asarray([[4.0, 0.0, 0.0], [5.0, 0.0, 0.0]], dtype=np.float32),
        rotations=_identity_rotations(2),
        gripper_open=np.asarray([0.75, 1.0], dtype=np.float32),
    )
    sequence = AbsoluteEEFSequence(
        episode_id="commands",
        step_ids=np.arange(2),
        left=reached,
        right=None,
        left_command=command,
        camera_valid_mask=(True, False, False),
    )

    batch = canonicalize_eef_trajectory(sequence, timebase=ActionTimebase(1.0, 1.0, 1.0))

    np.testing.assert_allclose(batch.state[0, [0, 9]], [1.0, 0.25])
    np.testing.assert_allclose(batch.actions[0, 0, [0, 9]], [4.0, 1.0])
    np.testing.assert_allclose(batch.actions[1, 0, [0, 9]], [3.0, 1.0])
    assert batch.action_mask[:, :, :10].all()


def test_eef_sequence_rejects_command_without_reached_arm() -> None:
    arm = _stationary_arm(2)

    with pytest.raises(ValueError, match="left_command requires a reached left arm"):
        AbsoluteEEFSequence(
            episode_id="commands",
            step_ids=np.arange(2),
            left=None,
            right=arm,
            left_command=arm,
            camera_valid_mask=(True, False, False),
        )


def test_eef_sequence_rejects_command_frame_count_mismatch() -> None:
    with pytest.raises(ValueError, match="same number of frames as its reached arm"):
        AbsoluteEEFSequence(
            episode_id="commands",
            step_ids=np.arange(2),
            left=_stationary_arm(2),
            right=None,
            left_command=_stationary_arm(1),
            camera_valid_mask=(True, False, False),
        )


def test_canonical_conversion_rejects_command_pose_semantics() -> None:
    with np.testing.assert_raises_regex(ValueError, "pose_semantics='reached'"):
        AbsoluteEEFSequence(
            episode_id="commands",
            step_ids=np.arange(2),
            left=EEFArmSequence(
                positions=np.zeros((2, 3), dtype=np.float32),
                rotations=_identity_rotations(2),
                gripper_open=np.ones(2, dtype=np.float32),
            ),
            right=None,
            camera_valid_mask=(True, False, False),
            pose_semantics="absolute_command",
        )


def test_action_windows_never_cross_segment_boundaries() -> None:
    positions = np.zeros((4, 3), dtype=np.float32)
    positions[:, 0] = [0.0, 0.1, 10.0, 10.1]
    sequence = AbsoluteEEFSequence(
        episode_id="segmented",
        step_ids=np.arange(4),
        left=EEFArmSequence(
            positions=positions,
            rotations=_identity_rotations(4),
            gripper_open=np.ones(4, dtype=np.float32),
        ),
        right=None,
        camera_valid_mask=(True, False, False),
        segment_ids=np.asarray([0, 0, 1, 1]),
    )

    batch = canonicalize_eef_trajectory(
        sequence,
        timebase=ActionTimebase(10.0, 10.0, 0.3),
    )

    assert batch.action_mask[0, 0, :10].all()
    assert not batch.action_mask[0, 1:, :10].any()
    assert not batch.action_mask[1, :, :10].any()
    assert batch.actions[0, :, 0].max() < 1.0
