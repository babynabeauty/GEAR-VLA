from __future__ import annotations

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from gear_vla.policies.libero_policy import (
    LiberoInputs,
    LiberoOutputs,
    LiberoPolicyConfig,
)


def _norm_stats() -> dict:
    return {
        "proprio": {"q01": [-1.0] * 20, "q99": [1.0] * 20},
        "projector_state": {
            "q01": [-1.0] * 34,
            "q99": [1.0] * 34,
            "mask": [True] * 27 + [False] * 7,
        },
        "action": {
            "q01": [[-1.0] * 20],
            "q99": [[1.0] * 20],
        },
    }


def test_libero_inputs_preserve_canonical_projector_mask() -> None:
    inputs = LiberoInputs(
        config=LiberoPolicyConfig(image_size=4, action_horizon=1),
        norm_stats=_norm_stats(),
    )
    state = np.zeros(20, dtype=np.float32)
    state[[3, 7, 13, 17]] = 1.0
    projector_mask = np.zeros(34, dtype=bool)
    projector_mask[:10] = True
    projector_mask[20:27] = True

    canonical = inputs(
        {
            "state": state,
            "state_valid_mask": np.asarray([True, False]),
            "state_representation": "rmat6d",
            "active_arm": "left",
            "state_projector_inputs": np.concatenate(
                (state, np.arange(14, dtype=np.float32))
            ),
            "state_projector_valid_mask": projector_mask,
            "images": {
                "cam_head": np.zeros((4, 4, 3), dtype=np.uint8),
                "cam_left": np.zeros((4, 4, 3), dtype=np.uint8),
            },
        }
    )

    np.testing.assert_array_equal(
        canonical["state_projector_valid_mask"][0],
        projector_mask,
    )
    np.testing.assert_array_equal(
        canonical["state"][0, ~projector_mask],
        0.0,
    )


def test_libero_outputs_orthogonalize_rmat6d_before_rotvec_conversion() -> None:
    outputs = LiberoOutputs(
        config=LiberoPolicyConfig(action_horizon=1),
        norm_stats={
            "action": {
                "q01": [[-1.0] * 20],
                "q99": [[1.0] * 20],
            }
        },
    )
    predicted = np.zeros((1, 1, 20), dtype=np.float32)
    predicted[0, 0, :10] = [0.2, -0.4, 0.6, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.75]
    anchor = np.eye(4, dtype=np.float32)
    anchor[:3, :3] = Rotation.from_euler("z", 90, degrees=True).as_matrix()
    anchor[:3, 3] = [0.5, -0.5, 0.25]

    decoded = outputs(
        {
            "predicted_actions": predicted,
            "_libero_context": {"anchor_pose": anchor},
        }
    )

    inverse_sqrt_two = 1.0 / np.sqrt(2.0)
    inverse_sqrt_six = 1.0 / np.sqrt(6.0)
    inverse_sqrt_three = 1.0 / np.sqrt(3.0)
    delta_rotation = np.array(
        [
            [inverse_sqrt_two, inverse_sqrt_six, inverse_sqrt_three],
            [inverse_sqrt_two, -inverse_sqrt_six, -inverse_sqrt_three],
            [0.0, 2.0 * inverse_sqrt_six, -inverse_sqrt_three],
        ]
    )
    expected_rotation = anchor[:3, :3] @ delta_rotation
    expected_position = anchor[:3, :3] @ predicted[0, 0, :3] + anchor[:3, 3]

    np.testing.assert_allclose(
        expected_rotation.T @ expected_rotation,
        np.eye(3),
        atol=1e-6,
    )
    np.testing.assert_allclose(np.linalg.det(expected_rotation), 1.0, atol=1e-6)
    np.testing.assert_allclose(decoded["actions"][0, :3], expected_position, atol=1e-6)
    np.testing.assert_allclose(
        decoded["actions"][0, 3:6],
        Rotation.from_matrix(expected_rotation).as_rotvec(),
        atol=1e-6,
    )
    assert decoded["actions"].dtype == np.float32
    assert decoded["actions"][0, 6] == -0.5
    assert decoded["action_reference"] == "absolute_target_pose"
    assert decoded["active_arm"] == "left"


def test_libero_outputs_clip_normalized_coordinates_before_denormalizing() -> None:
    stats = _norm_stats()
    stats["action"]["q01"][0][:3] = [1.0, 2.0, 3.0]
    stats["action"]["q99"][0][:3] = [3.0, 6.0, 3.0]
    outputs = LiberoOutputs(LiberoPolicyConfig(action_horizon=1), stats)
    rotation = Rotation.from_euler("z", 30.0, degrees=True)
    predicted = np.zeros((1, 20), dtype=np.float32)
    predicted[0, :3] = [4.0, -4.0, 9.0]
    predicted[0, 3:9] = 3.0 * rotation.as_matrix()[:, :2].T.reshape(6)
    original = predicted.copy()

    decoded = outputs(
        {
            "predicted_actions": predicted,
            "_libero_context": {"anchor_pose": np.eye(4)},
        }
    )

    np.testing.assert_allclose(decoded["actions"][0, :3], [3.5, 1.0, 3.0])
    np.testing.assert_allclose(
        decoded["actions"][0, 3:6], rotation.as_rotvec(), atol=1e-6
    )
    np.testing.assert_array_equal(predicted, original)


def test_libero_inputs_accept_source_site_request_without_mask() -> None:
    inputs = LiberoInputs(config=LiberoPolicyConfig(action_horizon=1), norm_stats=_norm_stats())
    state = np.array([0.1, -0.2, 0.3, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.75], dtype=np.float32)
    image = np.zeros((448, 448, 3), dtype=np.uint8)

    canonical = inputs(
        {
            "request_format": "libero_eef_site_rmat6d_v1",
            "state_reference": "osc_grip_site",
            "active_arm": "left",
            "state": state,
            "images": {"cam_head": image, "cam_left": image},
            "prompt": "Pick Up The Object",
        }
    )

    np.testing.assert_array_equal(canonical["state_mask"], [True, False])
    np.testing.assert_array_equal(canonical["state_projector_valid_mask"][0], [True] * 10 + [False] * 24)
    np.testing.assert_allclose(canonical["_libero_context"]["anchor_pose"][:3, 3], state[:3])
    assert canonical["instruction"] == "pick up the object"
    assert canonical["images"]["head"].shape == (448, 448, 3)


def test_libero_inputs_reject_legacy_request() -> None:
    inputs = LiberoInputs(config=LiberoPolicyConfig(action_horizon=1), norm_stats=_norm_stats())

    with pytest.raises(ValueError, match="request_format"):
        inputs({"state": np.zeros(8, dtype=np.float32), "images": {}, "prompt": "pick"})


def test_libero_inputs_reject_noncanonical_mask_and_image_size() -> None:
    inputs = LiberoInputs(config=LiberoPolicyConfig(action_horizon=1), norm_stats=_norm_stats())
    request = {
        "request_format": "libero_eef_site_rmat6d_v1",
        "state_reference": "osc_grip_site",
        "active_arm": "left",
        "state_valid_mask": np.asarray([1, 0]),
        "state": np.asarray([0.1, 0.2, 0.3, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.5]),
        "images": {
            "cam_head": np.zeros((448, 448, 3), dtype=np.uint8),
            "cam_left": np.zeros((448, 448, 3), dtype=np.uint8),
        },
        "prompt": "pick",
    }

    with pytest.raises(ValueError, match="state_valid_mask"):
        inputs(request)
    request["state_valid_mask"] = np.asarray([True, False])
    request["images"]["cam_head"] = np.zeros((256, 256, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="images.cam_head must have shape"):
        inputs(request)


def test_libero_training_transform_round_trips_to_controller_targets() -> None:
    horizon = 2
    stats = {
        "proprio": {"q01": [[-1.0] * 20], "q99": [[1.0] * 20]},
        "projector_state": {
            "q01": [[-1.0] * 34],
            "q99": [[1.0] * 34],
            "mask": [[True] * 10 + [False] * 24],
        },
        "action": {
            "q01": [[-1.0] * 20 for _ in range(horizon)],
            "q99": [[1.0] * 20 for _ in range(horizon)],
            "mask": [[True] * 10 + [False] * 10 for _ in range(horizon)],
        },
    }
    config = LiberoPolicyConfig(image_size=4, action_horizon=horizon)
    inputs = LiberoInputs(config, stats)
    outputs = LiberoOutputs(config, stats)
    rotation = Rotation.from_euler("z", 30.0, degrees=True).as_matrix()
    rmat6d = rotation[:, :2].T.reshape(6)
    left_state = np.concatenate(([0.4, -0.2, 0.3], rmat6d, [0.75]))
    state = np.concatenate((left_state, [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0]))
    observation = inputs(
        {
            "state": state,
            "state_valid_mask": np.asarray([True, False]),
            "state_representation": "rmat6d",
            "active_arm": "left",
            "images": {
                "cam_head": np.zeros((4, 4, 3), dtype=np.uint8),
                "cam_left": np.zeros((4, 4, 3), dtype=np.uint8),
            },
        }
    )
    relative = np.zeros((horizon, 20), dtype=np.float32)
    relative[:, 3] = 1.0
    relative[:, 7] = 1.0
    relative[:, 9] = 0.75
    mask = np.zeros_like(relative, dtype=bool)
    mask[:, :10] = True

    transformed = inputs.transform_training_targets(
        {
            "actions": relative,
            "action_mask": mask,
            "action_reference": "anchored_relative",
            "rotation_representation": "rmat6d",
            "active_arm": "left",
        },
        observation=observation,
    )
    decoded = outputs(
        {
            **observation,
            "predicted_actions": transformed["actions"][None],
        }
    )

    assert decoded["actions"].shape == (horizon, 7)
    assert decoded["action_reference"] == "absolute_target_pose"
    np.testing.assert_allclose(
        decoded["actions"][:, :3],
        np.broadcast_to(left_state[:3], (horizon, 3)),
        atol=1e-6,
    )
    np.testing.assert_allclose(
        decoded["actions"][:, 3:6],
        np.broadcast_to(
            Rotation.from_matrix(rotation).as_rotvec(),
            (horizon, 3),
        ),
        atol=1e-6,
    )
    np.testing.assert_allclose(decoded["actions"][:, 6], [-0.5, -0.5])
