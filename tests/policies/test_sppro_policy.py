from __future__ import annotations

import numpy as np

from gear_vla.policies.sppro_policy import (
    SPPROInputs,
    SPPROOutputs,
    SPPROPolicyConfig,
    canonicalize_sppro_actions,
)


def _norm_stats() -> dict:
    return {
        "proprio": {"q01": [-1.0] * 20, "q99": [1.0] * 20},
        "projector_state": {"q01": [-1.0] * 34, "q99": [1.0] * 34},
        "action": {
            "q01": [[-1.0] * 20 for _ in range(30)],
            "q99": [[1.0] * 20 for _ in range(30)],
        },
    }


def _asymmetric_action_norm_stats() -> dict:
    stats = _norm_stats()
    stats["action"] = {
        "q01": [[-1.0] * 10 + [10.0] * 10 for _ in range(30)],
        "q99": [[1.0] * 10 + [20.0] * 10 for _ in range(30)],
    }
    return stats


def test_sppro_inputs_and_outputs_match_canonical_single_arm_contract() -> None:
    config = SPPROPolicyConfig(
        image_size=4,
        action_style="eef_pose",
        control_reference="anchored_relative",
        rotation_representation="rmat6d",
        is_bimanual=False,
    )
    inputs = SPPROInputs(config=config, norm_stats=_norm_stats())
    outputs = SPPROOutputs(config=config, norm_stats=_norm_stats())
    raw = {
        "state": np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
        "images": {
            "cam_head": np.zeros((4, 4, 3), dtype=np.uint8),
            "cam_left": np.zeros((4, 4, 3), dtype=np.uint8),
        },
        "prompt": b"place the part",
    }

    canonical = inputs(raw)

    assert canonical["instruction"] == "place the part"
    assert tuple(canonical["images"]) == ("head", "left_wrist", "right_wrist")
    assert canonical["image_masks"].tolist() == [True, True, False]
    np.testing.assert_allclose(
        canonical["state"][0, 3:9],
        np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]),
    )

    predicted_actions = np.zeros((1, 30, 20), dtype=np.float32)
    predicted_actions[..., 3] = 1.0
    predicted_actions[..., 7] = 1.0
    decoded = outputs({**canonical, "predicted_actions": predicted_actions})

    assert decoded["actions"].shape == (30, 7)
    np.testing.assert_allclose(decoded["actions"][:, :6], 0.0, atol=1e-6)


def test_sppro_single_arm_rmat6d_output_uses_source_pose() -> None:
    config = SPPROPolicyConfig(
        image_size=4,
        action_style="eef_pose",
        control_reference="anchored_relative",
        rotation_representation="rmat6d",
        is_bimanual=False,
    )
    inputs = SPPROInputs(config=config, norm_stats=_norm_stats())
    outputs = SPPROOutputs(config=config, norm_stats=_norm_stats())
    state = np.array(
        [0.2, -0.1, 0.3, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0],
        dtype=np.float32,
    )
    observation = inputs(
        {
            "state": state,
            "images": {"cam_head": np.zeros((4, 4, 3), dtype=np.uint8)},
        }
    )
    predicted_actions = np.zeros((1, 30, 20), dtype=np.float32)
    predicted_actions[..., 3] = 1.0
    predicted_actions[..., 7] = 1.0

    decoded = outputs({**observation, "predicted_actions": predicted_actions})

    assert decoded["actions"].shape == (30, 7)
    np.testing.assert_allclose(
        decoded["actions"][:, :3],
        np.broadcast_to(state[:3], (30, 3)),
        atol=1e-6,
    )


def test_sppro_single_right_arm_selects_right_canonical_slot() -> None:
    config = SPPROPolicyConfig(
        image_size=4,
        action_style="eef_pose",
        control_reference="anchored_relative",
        rotation_representation="rmat6d",
        is_bimanual=False,
    )
    stats = _asymmetric_action_norm_stats()
    inputs = SPPROInputs(config=config, norm_stats=stats)
    outputs = SPPROOutputs(config=config, norm_stats=stats)
    observation = inputs(
        {
            "state": np.array(
                [0.2, -0.1, 0.3, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0],
                dtype=np.float32,
            ),
            "active_arm": "right",
            "images": {"cam_head": np.zeros((4, 4, 3), dtype=np.uint8)},
        }
    )
    predicted_actions = np.zeros((1, 30, 20), dtype=np.float32)
    predicted_actions[..., 10:13] = -3.0
    predicted_actions[..., 13] = 1.0
    predicted_actions[..., 17] = 1.0

    decoded = outputs({**observation, "predicted_actions": predicted_actions})

    assert decoded["actions"].shape == (30, 7)
    np.testing.assert_allclose(
        decoded["actions"][:, :3],
        np.broadcast_to([0.2, -0.1, 0.3], (30, 3)),
        atol=1e-6,
    )


def test_sppro_training_targets_use_policy_normalization() -> None:
    inputs = SPPROInputs(
        config=SPPROPolicyConfig(image_size=4),
        norm_stats=_norm_stats(),
    )
    actions = np.zeros((30, 10), dtype=np.float32)
    actions[:, 3:9] = np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0])

    targets = inputs.transform_training_targets(
        {
            "actions": actions,
            "action_mask": np.ones_like(actions, dtype=bool),
        }
    )

    assert targets["actions"].shape == (30, 20)
    assert targets["action_mask"].shape == (30, 20)
    np.testing.assert_array_equal(targets["actions"][:, 3:9], actions[:, 3:9])
    assert not targets["action_mask"][:, 10:].any()


def test_sppro_builds_published_state_projector_input() -> None:
    config = SPPROPolicyConfig(
        image_size=4,
        is_bimanual=True,
        state_projector_input_dim=34,
    )
    inputs = SPPROInputs(config=config, norm_stats=_norm_stats())

    canonical = inputs(
        {
            "state": np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
            "joint_positions": np.arange(7, dtype=np.float32),
            "images": {
                "cam_head": np.zeros((4, 4, 3), dtype=np.uint8),
                "cam_left": np.zeros((4, 4, 3), dtype=np.uint8),
                "cam_right": np.zeros((4, 4, 3), dtype=np.uint8),
            },
        }
    )

    assert canonical["state"].shape == (1, 34)
    np.testing.assert_array_equal(
        canonical["state"][0, 20:27],
        np.clip(np.arange(7), -1.5, 1.5),
    )
    assert canonical["state_projector_valid_mask"].shape == (1, 34)
    assert canonical["state_projector_valid_mask"][0, :10].all()
    assert not canonical["state_projector_valid_mask"][0, 10:20].any()
    assert canonical["state_projector_valid_mask"][0, 20:27].all()
    assert not canonical["state_projector_valid_mask"][0, 27:].any()


def test_sppro_preserves_explicit_canonical_arm_validity() -> None:
    config = SPPROPolicyConfig(
        image_size=4,
        is_bimanual=True,
        state_projector_input_dim=34,
    )
    inputs = SPPROInputs(config=config, norm_stats=_norm_stats())
    state = np.zeros(20, dtype=np.float32)
    state[[3, 7, 13, 17]] = 1.0
    projector_mask = np.zeros(34, dtype=bool)
    projector_mask[:10] = True
    projector_mask[20:27] = True

    canonical = inputs(
        {
            "state": state,
            "state_valid_mask": np.asarray([True, False]),
            "state_projector_inputs": np.concatenate(
                (state, np.zeros(14, dtype=np.float32))
            ),
            "state_projector_valid_mask": projector_mask,
            "images": {
                "cam_head": np.zeros((4, 4, 3), dtype=np.uint8),
            },
        }
    )

    assert canonical["state_mask"].tolist() == [True, False]
    np.testing.assert_array_equal(
        canonical["state_projector_valid_mask"][0],
        projector_mask,
    )
    np.testing.assert_array_equal(
        canonical["state"][0, ~projector_mask],
        0.0,
    )


def test_absolute_single_arm_actions_use_one_anchored_reference_pose() -> None:
    current = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0])
    future = np.repeat(current[None], 2, axis=0)
    future[:, 0] = [1.0, 2.0]

    actions, mask = canonicalize_sppro_actions(
        current_state=current,
        future_actions=future,
        is_bimanual=True,
        active_arm="right",
    )

    np.testing.assert_allclose(actions[:, 10], [1.0, 2.0])
    np.testing.assert_allclose(
        actions[:, 13:19],
        np.broadcast_to(np.array([1.0, 0.0, 0.0, 0.0, 1.0, 0.0]), (2, 6)),
    )
    assert not mask[:, :10].any()
    assert mask[:, 10:].all()


def test_absolute_action_conversion_preserves_invalid_timestep_mask() -> None:
    config = SPPROPolicyConfig(
        image_size=4,
        is_bimanual=True,
        action_horizon=2,
    )
    stats = _norm_stats()
    stats["action"] = {
        "q01": [[-1.0] * 20 for _ in range(2)],
        "q99": [[1.0] * 20 for _ in range(2)],
    }
    inputs = SPPROInputs(config=config, norm_stats=stats)
    observation = inputs(
        {
            "state": np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
            "active_arm": "right",
            "images": {"cam_head": np.zeros((4, 4, 3), dtype=np.uint8)},
        }
    )
    future = np.repeat(
        np.array([[0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32),
        2,
        axis=0,
    )
    transformed = inputs.transform_training_targets(
        {
            "actions": future,
            "action_mask": np.array(
                [[True] * 8, [False] * 8],
                dtype=bool,
            ),
            "action_reference": "absolute",
        },
        observation=observation,
    )

    assert transformed["action_mask"][0, 10:].all()
    assert not transformed["action_mask"][1].any()
