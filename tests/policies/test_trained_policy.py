from __future__ import annotations

import numpy as np
import torch

from gear_vla.models.gear_vla_config import GearVLAConfig
from gear_vla.models.model import create_model
from gear_vla.policies.policy_config import PolicyConfig
from gear_vla.policies.policy_factory import create_trained_policy
from gear_vla.policies.sppro_policy import SPPROPolicyConfig
from gear_vla.training.checkpoints import save_model_checkpoint


def test_checkpoint_creates_a_runnable_policy(tmp_path) -> None:
    model_config = GearVLAConfig(
        architecture="debug",
        action_horizon=2,
        action_dim=20,
        state_dim=20,
    )
    model = create_model(model_config)
    with torch.no_grad():
        model.action_scale.fill_(0.5)
    checkpoint = save_model_checkpoint(
        checkpoint_dir=tmp_path,
        step=7,
        model=model,
        model_config=model_config,
        norm_stats={
            "proprio": {"q01": [-1.0] * 20, "q99": [1.0] * 20},
            "action": {
                "q01": [[-1.0] * 20 for _ in range(2)],
                "q99": [[1.0] * 20 for _ in range(2)],
            },
        },
    )
    policy = create_trained_policy(
        config=PolicyConfig(
            model=model_config,
            robot=SPPROPolicyConfig(image_size=4, action_horizon=2),
            checkpoint_path=str(checkpoint),
            normalization_path=str(tmp_path / "norm_stats.json"),
            num_steps=2,
        ),
    )
    assert policy.model.action_scale.item() == 0.5

    result = policy.infer({
        "state": np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
        "images": {
            "cam_head": np.zeros((4, 4, 3), dtype=np.uint8),
            "cam_left": np.zeros((4, 4, 3), dtype=np.uint8),
        },
        "prompt": "pick",
    })

    assert result["actions"].shape == (2, 7)

    trace = policy.infer_with_trace(
        {
            "state": np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
            "images": {
                "cam_head": np.zeros((4, 4, 3), dtype=np.uint8),
                "cam_left": np.zeros((4, 4, 3), dtype=np.uint8),
            },
            "prompt": "pick",
        }
    )
    direct = policy.model.sample_actions(
        trace.observation,
        noise=torch.zeros(1, 2, 20, device=trace.observation.state.device),
        num_steps=2,
    )
    np.testing.assert_allclose(
        trace.predicted_actions,
        direct.actions.detach().cpu().numpy(),
        atol=1e-6,
    )
