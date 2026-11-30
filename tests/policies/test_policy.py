from __future__ import annotations

import numpy as np
import torch

from gear_vla.models.model import ActionPrediction
from gear_vla.policies.policy import GearVLAPolicy
from gear_vla.shared.types import Observation


def _observation() -> Observation:
    return Observation(
        images={"head": torch.zeros(1, 3, 2, 2)},
        image_masks={"head": torch.ones(1, dtype=torch.bool)},
        state=torch.zeros(1, 1, 20),
        tokenized_prompt=torch.ones(1, 2, dtype=torch.long),
        prompt_mask=torch.ones(1, 2, dtype=torch.bool),
        state_projector_id=torch.zeros(1, dtype=torch.long),
    )


class _Model:
    def sample_actions(self, observation, *, noise=None, num_steps=None):
        assert observation.state.shape == (1, 1, 20)
        assert noise is None
        assert num_steps == 3
        return ActionPrediction(actions=torch.ones(1, 2, 20))


def test_policy_uses_action_chunk_interface() -> None:
    def inputs(data):
        return {"observation": _observation(), "episode": data["episode"]}

    def outputs(data):
        return {
            "episode": data["episode"],
            "actions": data["predicted_actions"][0, :, :3],
        }

    policy = GearVLAPolicy(
        model=_Model(),
        inputs=inputs,
        outputs=outputs,
        num_steps=3,
    )

    result = policy.infer({"episode": "episode-1"})

    assert result["episode"] == "episode-1"
    np.testing.assert_array_equal(result["actions"], np.ones((2, 3)))
    assert not hasattr(policy, "predict_" + "action")
