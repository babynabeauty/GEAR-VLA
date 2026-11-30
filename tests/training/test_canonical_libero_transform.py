from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from gear_vla.models.model import create_observation
from gear_vla.policies.libero_policy import LiberoInputs, LiberoPolicyConfig
from gear_vla.training.data_loader import _TrainingRecordTransformer


def test_canonical_libero_record_keeps_projector_mask_through_loader_transform() -> None:
    projector_mask = np.zeros(34, dtype=bool)
    projector_mask[:10] = True
    state = np.zeros(20, dtype=np.float32)
    state[[3, 7, 13, 17]] = 1.0
    stats = {
        "proprio": {"q01": [-1.0] * 20, "q99": [1.0] * 20},
        "projector_state": {
            "q01": [-1.0] * 34,
            "q99": [1.0] * 34,
            "mask": projector_mask.tolist(),
        },
        "action": {
            "q01": [[-1.0] * 20],
            "q99": [[1.0] * 20],
            "mask": [[True] * 10 + [False] * 10],
        },
    }
    robot = LiberoPolicyConfig(image_size=4, action_horizon=1)
    transform = _TrainingRecordTransformer(
        LiberoInputs(robot, stats),
        create_observation,
        data_config=SimpleNamespace(latent_action_target_source="offline"),
        latent_action_config=None,
    )
    record = {
        "observation": {
            "state": state,
            "state_valid_mask": np.asarray([True, False]),
            "state_representation": "rmat6d",
            "active_arm": "left",
            "state_projector_inputs": np.concatenate(
                (state, np.zeros(14, dtype=np.float32))
            ),
            "state_projector_valid_mask": projector_mask,
            "images": {
                "cam_head": np.zeros((4, 4, 3), dtype=np.uint8),
                "cam_left": np.zeros((4, 4, 3), dtype=np.uint8),
            },
        },
        "targets": {
            "actions": np.zeros((1, 20), dtype=np.float32),
            "action_mask": np.asarray([[True] * 10 + [False] * 10]),
            "action_reference": "anchored_relative",
            "rotation_representation": "rmat6d",
            "active_arm": "left",
        },
    }

    batch = transform(record)

    assert batch.observation.state_valid_mask is not None
    np.testing.assert_array_equal(
        batch.observation.state_valid_mask.numpy()[0, 0],
        projector_mask,
    )
    assert not batch.observation.state[0, 0, ~batch.observation.state_valid_mask[0, 0]].any()
