"""Canonical conversion of dataset-neutral end-effector trajectories."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import numpy as np

from gear_vla.shared.temporal import ActionTimebase, resample_pose_trajectory


ARM_DIM = 10
ACTION_DIM = 20
JOINT_DIM = 14
PROJECTOR_STATE_DIM = ACTION_DIM + JOINT_DIM
CAMERA_COUNT = 3
IDENTITY_RMAT6D = np.array(
    [1.0, 0.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32
)
IDENTITY_ARM = np.concatenate(
    (np.zeros(3, dtype=np.float32), IDENTITY_RMAT6D, np.zeros(1, dtype=np.float32))
)


def _require_finite(value: np.ndarray, *, name: str) -> None:
    if not np.isfinite(value).all():
        raise ValueError(f"{name} contains non-finite values.")


@dataclass(frozen=True)
class EEFArmSequence:
    """Absolute reached poses and gripper state for one arm."""

    positions: np.ndarray
    rotations: np.ndarray
    gripper_open: np.ndarray

    def __post_init__(self) -> None:
        positions = np.asarray(self.positions, dtype=np.float32)
        rotations = np.asarray(self.rotations, dtype=np.float32)
        gripper = np.asarray(self.gripper_open, dtype=np.float32).reshape(-1)
        count = len(positions)
        if positions.shape != (count, 3):
            raise ValueError("EEF arm positions must have shape [N,3].")
        if rotations.shape != (count, 3, 3):
            raise ValueError("EEF arm rotations must have shape [N,3,3].")
        if gripper.shape != (count,) or count < 1:
            raise ValueError("EEF arm gripper state must have shape [N] with N >= 1.")
        _require_finite(positions, name="EEF positions")
        _require_finite(rotations, name="EEF rotations")
        _require_finite(gripper, name="EEF gripper")
        identity = np.broadcast_to(np.eye(3), rotations.shape)
        if not np.allclose(
            np.swapaxes(rotations, -1, -2) @ rotations,
            identity,
            atol=2e-4,
        ) or not np.allclose(np.linalg.det(rotations), 1.0, atol=2e-4):
            raise ValueError("EEF rotations must be valid SO(3) matrices.")
        if np.any((gripper < 0.0) | (gripper > 1.0)):
            raise ValueError("EEF gripper_open must lie in [0, 1].")
        object.__setattr__(self, "positions", positions)
        object.__setattr__(self, "rotations", rotations)
        object.__setattr__(self, "gripper_open", gripper)

    @property
    def frame_count(self) -> int:
        return len(self.positions)

    def poses(self) -> np.ndarray:
        poses = np.broadcast_to(
            np.eye(4, dtype=np.float32), (self.frame_count, 4, 4)
        ).copy()
        poses[:, :3, :3] = self.rotations
        poses[:, :3, 3] = self.positions
        return poses


@dataclass(frozen=True)
class AbsoluteEEFSequence:
    """Absolute reached EEF states and optional command trajectories."""

    episode_id: str
    step_ids: np.ndarray
    left: EEFArmSequence | None
    right: EEFArmSequence | None
    camera_valid_mask: tuple[bool, bool, bool]
    left_command: EEFArmSequence | None = None
    right_command: EEFArmSequence | None = None
    pose_semantics: Literal["reached"] = "reached"
    joint_positions: np.ndarray | None = None
    joint_valid_mask: np.ndarray | None = None
    timestamps_seconds: np.ndarray | None = None
    segment_ids: np.ndarray | None = None

    def __post_init__(self) -> None:
        if not str(self.episode_id).strip():
            raise ValueError("episode_id must be non-empty.")
        if self.pose_semantics != "reached":
            raise ValueError(
                "Canonical conversion requires pose_semantics='reached'; "
                f"got {self.pose_semantics!r}."
            )
        if self.left is None and self.right is None:
            raise ValueError("An EEF trajectory requires at least one arm.")
        arms = [arm for arm in (self.left, self.right) if arm is not None]
        frame_count = arms[0].frame_count
        if any(arm.frame_count != frame_count for arm in arms):
            raise ValueError("EEF arms must contain the same number of frames.")
        for arm_name, arm, command in (
            ("left", self.left, self.left_command),
            ("right", self.right, self.right_command),
        ):
            if command is not None and arm is None:
                raise ValueError(f"{arm_name}_command requires a reached {arm_name} arm.")
            if command is not None and command.frame_count != frame_count:
                raise ValueError(
                    f"{arm_name}_command must contain the same number of frames as its reached arm."
                )
        steps = np.asarray(self.step_ids, dtype=np.int64).reshape(-1)
        if steps.shape != (frame_count,) or np.any(steps < 0):
            raise ValueError("step_ids must contain one non-negative ID per frame.")
        if len(np.unique(steps)) != frame_count:
            raise ValueError("step_ids must be unique within an episode.")
        camera_mask = np.asarray(self.camera_valid_mask, dtype=bool)
        if camera_mask.shape != (CAMERA_COUNT,) or not camera_mask.any():
            raise ValueError("camera_valid_mask must contain three slots and one valid camera.")
        joints = (
            np.zeros((frame_count, JOINT_DIM), dtype=np.float32)
            if self.joint_positions is None
            else np.asarray(self.joint_positions, dtype=np.float32)
        )
        joint_mask = (
            np.zeros((frame_count, JOINT_DIM), dtype=bool)
            if self.joint_valid_mask is None
            else np.asarray(self.joint_valid_mask, dtype=bool)
        )
        if joints.shape != (frame_count, JOINT_DIM):
            raise ValueError(f"joint_positions must have shape [N,{JOINT_DIM}].")
        if joint_mask.shape != joints.shape:
            raise ValueError("joint_valid_mask must match joint_positions.")
        _require_finite(joints, name="joint_positions")
        joints = joints.copy()
        joints[~joint_mask] = 0.0
        timestamps = None
        if self.timestamps_seconds is not None:
            timestamps = np.asarray(self.timestamps_seconds, dtype=np.float64).reshape(-1)
            if timestamps.shape != (frame_count,) or not np.all(np.diff(timestamps) > 0):
                raise ValueError(
                    "timestamps_seconds must be a strictly increasing [N] vector."
                )
            _require_finite(timestamps, name="timestamps_seconds")
        segments = (
            np.zeros(frame_count, dtype=np.int64)
            if self.segment_ids is None
            else np.asarray(self.segment_ids, dtype=np.int64).reshape(-1)
        )
        if segments.shape != (frame_count,) or np.any(segments < 0):
            raise ValueError(
                "segment_ids must contain one non-negative ID per frame."
            )
        object.__setattr__(self, "step_ids", steps)
        object.__setattr__(self, "camera_valid_mask", tuple(bool(v) for v in camera_mask))
        object.__setattr__(self, "joint_positions", joints)
        object.__setattr__(self, "joint_valid_mask", joint_mask)
        object.__setattr__(self, "timestamps_seconds", timestamps)
        object.__setattr__(self, "segment_ids", segments)

    @property
    def frame_count(self) -> int:
        return len(self.step_ids)


@dataclass(frozen=True)
class CanonicalEEFTrajectory:
    """Canonical samples for every trainable anchor in one episode."""

    actions: np.ndarray
    action_mask: np.ndarray
    arm_action_mask: np.ndarray
    state: np.ndarray
    state_mask: np.ndarray
    projector_state: np.ndarray
    projector_state_mask: np.ndarray
    joint_positions: np.ndarray
    joint_valid_mask: np.ndarray
    camera_valid_mask: np.ndarray
    episode_ids: np.ndarray
    step_ids: np.ndarray

    @property
    def sample_count(self) -> int:
        return len(self.actions)


def _rmat6d(rotations: np.ndarray) -> np.ndarray:
    return np.concatenate((rotations[..., :, 0], rotations[..., :, 1]), axis=-1)


def _canonical_arm_span(
    arm: EEFArmSequence | None,
    *,
    command_arm: EEFArmSequence | None,
    anchor: int,
    stop: int,
    timebase: ActionTimebase,
    supervise_tail: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    horizon = timebase.target_intervals
    if arm is None:
        return (
            np.broadcast_to(IDENTITY_ARM, (horizon, ARM_DIM)).copy(),
            np.zeros((horizon, ARM_DIM), dtype=bool),
            IDENTITY_ARM.copy(),
            False,
        )
    reached_poses = arm.poses()[anchor:stop]
    action_arm = arm if command_arm is None else command_arm
    action_poses = action_arm.poses()[anchor:stop]
    resampled, gripper, valid = resample_pose_trajectory(
        action_poses,
        action_arm.gripper_open[anchor:stop],
        source_frequency_hz=timebase.source_frequency_hz,
        target_frequency_hz=timebase.target_frequency_hz,
        duration_seconds=timebase.duration_seconds,
    )
    if supervise_tail:
        valid = np.ones_like(valid, dtype=bool)
    relative = np.linalg.inv(reached_poses[0])[None] @ resampled[1:]
    actions = np.concatenate(
        (relative[:, :3, 3], _rmat6d(relative[:, :3, :3]), gripper[1:, None]),
        axis=-1,
    ).astype(np.float32)
    mask = np.repeat(valid[1:, None], ARM_DIM, axis=1)
    actions[~mask] = np.broadcast_to(IDENTITY_ARM, actions.shape)[~mask]
    state = np.concatenate(
        (
            reached_poses[0, :3, 3],
            _rmat6d(reached_poses[0, :3, :3][None])[0],
            arm.gripper_open[anchor : anchor + 1],
        )
    ).astype(np.float32)
    return actions, mask, state, True


def canonicalize_eef_trajectory(
    sequence: AbsoluteEEFSequence,
    *,
    timebase: ActionTimebase,
) -> CanonicalEEFTrajectory:
    """Convert one source trajectory with source-row-aligned action windows."""

    sample_count = sequence.frame_count
    horizon = timebase.target_intervals
    actions = np.empty((sample_count, horizon, ACTION_DIM), dtype=np.float32)
    action_mask = np.empty_like(actions, dtype=bool)
    arm_action_mask = np.empty((sample_count, horizon, 2), dtype=bool)
    states = np.empty((sample_count, ACTION_DIM), dtype=np.float32)
    state_mask = np.empty((sample_count, 2), dtype=bool)
    for anchor in range(sample_count):
        later_segment = np.flatnonzero(
            sequence.segment_ids[anchor:] != sequence.segment_ids[anchor]
        )
        segment_stop = (
            anchor + int(later_segment[0])
            if later_segment.size
            else sequence.frame_count
        )
        stop = min(segment_stop, anchor + timebase.source_intervals + 1)
        for arm_index, (arm, command_arm) in enumerate(
            (
                (sequence.left, sequence.left_command),
                (sequence.right, sequence.right_command),
            )
        ):
            arm_actions, arm_mask, arm_state, arm_valid = _canonical_arm_span(
                arm,
                command_arm=command_arm,
                anchor=anchor,
                stop=stop,
                timebase=timebase,
                supervise_tail=segment_stop == sequence.frame_count,
            )
            feature_start = arm_index * ARM_DIM
            actions[anchor, :, feature_start : feature_start + ARM_DIM] = arm_actions
            action_mask[anchor, :, feature_start : feature_start + ARM_DIM] = arm_mask
            arm_action_mask[anchor, :, arm_index] = arm_mask[:, 0]
            states[anchor, feature_start : feature_start + ARM_DIM] = arm_state
            state_mask[anchor, arm_index] = arm_valid
    joints = np.asarray(sequence.joint_positions, dtype=np.float32)
    joint_mask = np.asarray(sequence.joint_valid_mask, dtype=bool)
    projector_state = np.concatenate((states, joints), axis=-1)
    projector_mask = np.concatenate(
        (np.repeat(state_mask, ARM_DIM, axis=-1), joint_mask), axis=-1
    )
    return CanonicalEEFTrajectory(
        actions=actions,
        action_mask=action_mask,
        arm_action_mask=arm_action_mask,
        state=states,
        state_mask=state_mask,
        projector_state=projector_state,
        projector_state_mask=projector_mask,
        joint_positions=joints,
        joint_valid_mask=joint_mask,
        camera_valid_mask=np.broadcast_to(
            np.asarray(sequence.camera_valid_mask, dtype=bool),
            (sample_count, CAMERA_COUNT),
        ).copy(),
        episode_ids=np.repeat(np.asarray([sequence.episode_id]), sample_count),
        step_ids=sequence.step_ids.copy(),
    )


__all__ = [
    "ACTION_DIM",
    "ARM_DIM",
    "AbsoluteEEFSequence",
    "CanonicalEEFTrajectory",
    "EEFArmSequence",
    "IDENTITY_ARM",
    "JOINT_DIM",
    "PROJECTOR_STATE_DIM",
    "canonicalize_eef_trajectory",
]
