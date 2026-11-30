"""LIBERO example implementation of the generic RLDS adapter contract."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation

from .eef import AbsoluteEEFSequence, EEFArmSequence
from .rlds import (
    RLDSDatasetSpec,
    RLDSObservation,
    register_rlds_dataset_adapter,
)


LIBERO_SUBSETS = (
    "libero_spatial",
    "libero_object",
    "libero_goal",
    "libero_10",
    "libero_90",
)


def _numpy(value: Any) -> Any:
    return value.numpy() if hasattr(value, "numpy") else value


def _decode_reached_state(state: Any) -> dict[str, Any]:
    """Decode LIBERO's reached EEF pose and physical finger opening."""

    value = np.asarray(_numpy(state), dtype=np.float32)
    if value.shape != (8,):
        raise ValueError(
            "LIBERO reached state must have shape [8] as "
            f"[xyz, rotvec, finger_left, finger_right], got {value.shape}."
        )
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = Rotation.from_rotvec(value[3:6]).as_matrix()
    pose[:3, 3] = value[:3]
    return {
        "pose": pose,
        "gripper_open": float(
            np.clip(abs(float(value[6] - value[7])) / 0.08, 0.0, 1.0)
        ),
    }


def _decode_absolute_command(action: Any) -> dict[str, Any]:
    value = np.asarray(_numpy(action), dtype=np.float32)
    if value.shape != (7,):
        raise ValueError(
            "LIBERO action must have shape [7] as "
            f"[xyz, rotvec, gripper_command], got {value.shape}."
        )
    pose = np.eye(4, dtype=np.float32)
    pose[:3, :3] = Rotation.from_rotvec(value[3:6]).as_matrix()
    pose[:3, 3] = value[:3]
    return {
        "pose": pose,
        "gripper_open": float(1.0 - np.clip(value[6], 0.0, 1.0)),
    }


def _get_libero_observation(step: Mapping[str, Any]) -> Mapping[str, Any]:
    if not isinstance(step, Mapping):
        raise ValueError("LIBERO RLDS step must be a mapping.")
    observation = step.get("observation")
    if not isinstance(observation, Mapping):
        raise ValueError("LIBERO RLDS step requires an observation mapping.")
    return observation


def _parse_libero_eef_step(step: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    observation = _get_libero_observation(step)
    if "state" not in observation:
        raise ValueError("LIBERO RLDS step requires observation.state.")
    if "action" not in step:
        raise ValueError("LIBERO RLDS step requires step.action.")
    return _decode_reached_state(observation["state"]), _decode_absolute_command(step["action"])


class LiberoRLDSAdapter:
    """Map LIBERO RLDS fields to framework-owned EEF and observation contracts."""

    spec = RLDSDatasetSpec(
        name="libero",
        dataset_name="libero_abs_union",
        robot_kind="libero",
        primary_camera="cam_head",
        schema_version="2",
        default_subsets=LIBERO_SUBSETS,
    )

    def decode_eef_episode(
        self,
        *,
        episode_id: str,
        episode_metadata: Mapping[str, Any],
        steps: Iterable[Mapping[str, Any]],
    ) -> AbsoluteEEFSequence:
        del episode_metadata
        decoded_steps = [_parse_libero_eef_step(step) for step in steps]
        if not decoded_steps:
            raise ValueError("LIBERO RLDS episodes must contain at least one step.")
        reached = [values[0] for values in decoded_steps]
        commands = [values[1] for values in decoded_steps]
        reached_poses = np.stack([value["pose"] for value in reached])
        command_poses = np.stack([value["pose"] for value in commands])
        frame_count = len(decoded_steps)
        return AbsoluteEEFSequence(
            episode_id=episode_id,
            step_ids=np.arange(frame_count, dtype=np.int64),
            left=EEFArmSequence(
                positions=reached_poses[:, :3, 3],
                rotations=reached_poses[:, :3, :3],
                gripper_open=np.asarray(
                    [value["gripper_open"] for value in reached],
                    dtype=np.float32,
                ),
            ),
            right=None,
            camera_valid_mask=(True, True, False),
            left_command=EEFArmSequence(
                positions=command_poses[:, :3, 3],
                rotations=command_poses[:, :3, :3],
                gripper_open=np.asarray(
                    [value["gripper_open"] for value in commands],
                    dtype=np.float32,
                ),
            ),
        )

    def decode_observation(
        self,
        *,
        episode_metadata: Mapping[str, Any],
        step: Mapping[str, Any],
    ) -> RLDSObservation:
        observation = _get_libero_observation(step)
        missing_images = [name for name in ("image", "wrist_image") if name not in observation]
        if missing_images:
            raise ValueError(f"LIBERO RLDS observation requires image fields: {missing_images}.")
        instruction = step.get("language_instruction")
        if instruction is None:
            instruction = episode_metadata.get("language_instruction")
        if instruction is None:
            raise ValueError("LIBERO RLDS episode requires a language instruction.")
        instruction = _numpy(instruction)
        if isinstance(instruction, bytes):
            instruction = instruction.decode("utf-8")
        return RLDSObservation(
            images={
                "cam_head": np.asarray(
                    _numpy(observation["image"]), dtype=np.uint8
                ),
                "cam_left": np.asarray(
                    _numpy(observation["wrist_image"]), dtype=np.uint8
                ),
            },
            prompt=str(instruction).strip().lower(),
        )


register_rlds_dataset_adapter(LiberoRLDSAdapter())


__all__ = [
    "LIBERO_SUBSETS",
    "LiberoRLDSAdapter",
]
