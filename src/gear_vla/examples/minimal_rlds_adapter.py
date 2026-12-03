"""Importable minimal single-arm RLDS adapter for a custom robot.

Expected step schema:
  observation.eef_pose: [4, 4] reached TCP transform in the robot base frame
  observation.gripper_open: scalar in [0, 1]
  observation.joint_position: [7]
  observation.image: head RGB image
  observation.wrist_image: left-wrist RGB image
  language_instruction: UTF-8 bytes or string
"""

from __future__ import annotations

from typing import Any, Iterable, Mapping

import numpy as np

from gear_vla.datasets import (
    AbsoluteEEFSequence,
    EEFArmSequence,
    RLDSDatasetSpec,
    RLDSObservation,
    register_rlds_dataset_adapter,
)


def _numpy(value: Any, *, dtype: Any | None = None) -> np.ndarray:
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value, dtype=dtype)


class MinimalRobotRLDSAdapter:
    spec = RLDSDatasetSpec(
        name="my_robot",
        dataset_name="my_robot",
        legacy_dataset_names=("my_robot_rlds",),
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
        positions: list[np.ndarray] = []
        rotations: list[np.ndarray] = []
        grippers: list[float] = []
        joints: list[np.ndarray] = []
        for step in steps:
            observation = step["observation"]
            pose = _numpy(observation["eef_pose"], dtype=np.float32)
            if pose.shape != (4, 4):
                raise ValueError(
                    f"observation.eef_pose must have shape [4,4], got {pose.shape}."
                )
            joint = _numpy(
                observation["joint_position"], dtype=np.float32
            ).reshape(-1)
            if joint.shape != (7,):
                raise ValueError(
                    "observation.joint_position must have shape [7]."
                )
            positions.append(pose[:3, 3])
            rotations.append(pose[:3, :3])
            grippers.append(float(_numpy(observation["gripper_open"])))
            joints.append(joint)
        if not positions:
            raise ValueError(
                "Custom robot RLDS episodes must contain at least one step."
            )

        frame_count = len(positions)
        joint_positions = np.zeros((frame_count, 14), dtype=np.float32)
        joint_positions[:, :7] = np.asarray(joints, dtype=np.float32)
        joint_valid_mask = np.zeros((frame_count, 14), dtype=bool)
        joint_valid_mask[:, :7] = True
        return AbsoluteEEFSequence(
            episode_id=episode_id,
            step_ids=np.arange(frame_count, dtype=np.int64),
            left=EEFArmSequence(
                positions=np.asarray(positions, dtype=np.float32),
                rotations=np.asarray(rotations, dtype=np.float32),
                gripper_open=np.asarray(grippers, dtype=np.float32),
            ),
            right=None,
            camera_valid_mask=(True, True, False),
            joint_positions=joint_positions,
            joint_valid_mask=joint_valid_mask,
        )

    def decode_observation(
        self,
        *,
        episode_metadata: Mapping[str, Any],
        step: Mapping[str, Any],
    ) -> RLDSObservation:
        observation = step["observation"]
        instruction = step.get("language_instruction")
        if instruction is None:
            instruction = episode_metadata["language_instruction"]
        if hasattr(instruction, "numpy"):
            instruction = instruction.numpy()
        if isinstance(instruction, bytes):
            instruction = instruction.decode("utf-8")
        return RLDSObservation(
            images={
                "cam_head": _numpy(observation["image"], dtype=np.uint8),
                "cam_left": _numpy(
                    observation["wrist_image"], dtype=np.uint8
                ),
            },
            prompt=str(instruction),
        )


register_rlds_dataset_adapter(MinimalRobotRLDSAdapter())


__all__ = ["MinimalRobotRLDSAdapter"]
