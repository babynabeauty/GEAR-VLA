from __future__ import annotations

from typing import Any, Mapping

import numpy as np
from scipy.spatial.transform import Rotation


LIBERO_EEF_REQUEST_FORMAT = "libero_eef_site_rmat6d_v1"
LIBERO_EEF_STATE_REFERENCE = "osc_grip_site"
RAW_IMAGE_SIZE = 256
TRAINING_IMAGE_SIZE = 448


def _float_vector(value: Any, *, name: str, width: int) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float32).reshape(-1)
    if vector.shape != (width,):
        raise ValueError(f"{name} must have shape [{width}], got {vector.shape}.")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain only finite values.")
    return vector


def _raw_image(value: Any, *, name: str) -> np.ndarray:
    image = np.asarray(value)
    if image.dtype != np.uint8:
        raise TypeError(f"{name} must be HWC uint8 image bytes.")
    expected_shape = (RAW_IMAGE_SIZE, RAW_IMAGE_SIZE, 3)
    if image.shape != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}, got {image.shape}.")
    return np.ascontiguousarray(image)


def _resize_like_training(image: np.ndarray, *, name: str) -> np.ndarray:
    """Resize with the TensorFlow dlimp transform used during training."""

    try:
        import tensorflow as tf

        tf.config.set_visible_devices([], "GPU")
    except ImportError as error:
        raise RuntimeError(
            "LIBERO inference requires TensorFlow for the training image resize."
        ) from error
    except RuntimeError as error:
        raise RuntimeError(
            "TensorFlow initialized GPU state before LIBERO image preprocessing was configured for CPU execution."
        ) from error
    with tf.device("/CPU:0"):
        tensor = tf.convert_to_tensor(image, dtype=tf.uint8)
        try:
            import dlimp as dl
        except ImportError:
            resized = tf.image.resize(
                tensor,
                size=(TRAINING_IMAGE_SIZE, TRAINING_IMAGE_SIZE),
                method="lanczos3",
                antialias=True,
            )
            resized = tf.cast(
                tf.clip_by_value(tf.round(resized), 0.0, 255.0),
                tf.uint8,
            )
        else:
            resized = dl.transforms.resize_image(
                tensor,
                size=(TRAINING_IMAGE_SIZE, TRAINING_IMAGE_SIZE),
            )
    result = resized.numpy()
    expected_shape = (TRAINING_IMAGE_SIZE, TRAINING_IMAGE_SIZE, 3)
    if result.dtype != np.uint8 or result.shape != expected_shape:
        raise RuntimeError(
            f"Training resize returned an invalid {name} image: dtype={result.dtype}, shape={result.shape}."
        )
    return np.ascontiguousarray(result)


def rotation_matrix_to_rmat6d(rotation: Any) -> np.ndarray:
    """Flatten the first two rotation columns in grouped-column order."""

    matrix = np.asarray(rotation, dtype=np.float64)
    if matrix.shape != (3, 3) or not np.all(np.isfinite(matrix)):
        raise ValueError("controller.ee_ori_mat must be one finite [3,3] matrix.")
    if not np.allclose(matrix.T @ matrix, np.eye(3), atol=1e-4) or not np.isclose(
        np.linalg.det(matrix), 1.0, atol=1e-4
    ):
        raise ValueError("controller.ee_ori_mat must be a proper rotation matrix.")
    return np.ascontiguousarray(matrix[:, :2].T.reshape(6), dtype=np.float32)


def controller_site_pose_to_canonical_state(
    *,
    position: Any,
    rotation: Any,
    gripper_qpos: Any,
) -> np.ndarray:
    """Map the OSC grip-site pose to the training-side 10D reached state."""

    position = _float_vector(position, name="controller.ee_pos", width=3)
    gripper_qpos = _float_vector(gripper_qpos, name="robot0_gripper_qpos", width=2)
    gripper_open = np.clip(abs(float(gripper_qpos[0] - gripper_qpos[1])) / 0.08, 0.0, 1.0)
    return np.concatenate(
        (position, rotation_matrix_to_rmat6d(rotation), [gripper_open]),
        dtype=np.float32,
    )


def observation_to_canonical_state(observation: Mapping[str, Any]) -> np.ndarray:
    """Convert simulator EEF position/quaternion fields to the 10D state."""

    position = _float_vector(
        observation["robot0_eef_pos"],
        name="robot0_eef_pos",
        width=3,
    )
    quaternion = _float_vector(
        observation["robot0_eef_quat"],
        name="robot0_eef_quat",
        width=4,
    )
    norm = float(np.linalg.norm(quaternion))
    if norm <= 1e-8:
        raise ValueError("robot0_eef_quat must be non-degenerate.")
    return controller_site_pose_to_canonical_state(
        position=position,
        rotation=Rotation.from_quat(quaternion / norm).as_matrix(),
        gripper_qpos=observation["robot0_gripper_qpos"],
    )


def build_libero_observation(
    observation: Mapping[str, Any],
    *,
    instruction: str,
    controller_site_position: Any | None = None,
    controller_site_rotation: Any | None = None,
) -> dict[str, Any]:
    """Build the canonical LIBERO EEF server request."""

    head = _raw_image(observation["agentview_image"], name="agentview_image")
    wrist = _raw_image(observation["robot0_eye_in_hand_image"], name="robot0_eye_in_hand_image")
    state = (
        observation_to_canonical_state(observation)
        if controller_site_position is None or controller_site_rotation is None
        else controller_site_pose_to_canonical_state(
            position=controller_site_position,
            rotation=controller_site_rotation,
            gripper_qpos=observation["robot0_gripper_qpos"],
        )
    )
    return {
        "request_format": LIBERO_EEF_REQUEST_FORMAT,
        "state_reference": LIBERO_EEF_STATE_REFERENCE,
        "active_arm": "left",
        "state_valid_mask": np.asarray([True, False], dtype=bool),
        "state": state,
        "images": {
            "cam_head": _resize_like_training(
                np.ascontiguousarray(head[::-1, ::-1, ::-1]),
                name="agentview_image",
            ),
            "cam_left": _resize_like_training(
                np.ascontiguousarray(wrist[..., ::-1]),
                name="robot0_eye_in_hand_image",
            ),
        },
        "prompt": str(instruction).lower(),
    }


def target_pose_to_policy_state(target: np.ndarray) -> np.ndarray:
    """Convert an absolute target to the legacy policy-state representation."""

    target = np.asarray(target, dtype=np.float32).reshape(-1)
    if target.size != 7:
        raise ValueError("LIBERO target must contain xyz, rotation vector, and gripper.")
    rotation_vector = target[3:6]
    angle = float(np.linalg.norm(rotation_vector))
    if angle < 1e-8:
        quaternion = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32)
    else:
        half_angle = angle / 2.0
        quaternion = np.concatenate((rotation_vector / angle * np.sin(half_angle), [np.cos(half_angle)]))
    gripper_open = float(target[6] < 0.0)
    return np.concatenate((target[:3], quaternion, [gripper_open])).astype(np.float32)


__all__ = [
    "LIBERO_EEF_REQUEST_FORMAT",
    "LIBERO_EEF_STATE_REFERENCE",
    "TRAINING_IMAGE_SIZE",
    "build_libero_observation",
    "controller_site_pose_to_canonical_state",
    "observation_to_canonical_state",
    "rotation_matrix_to_rmat6d",
    "target_pose_to_policy_state",
]
