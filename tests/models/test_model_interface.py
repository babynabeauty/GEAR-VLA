from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import torch

from gear_vla.models.gear_vla import GearVLA
from gear_vla.models.gear_vla_config import GearVLAConfig
from gear_vla.models.losses import compute_token_losses, weighted_token_loss
from gear_vla.models.model import create_model, create_observation
from gear_vla.shared.types import Observation, TrainingTargets


def test_model_uses_separate_training_and_action_chunk_interfaces() -> None:
    config = GearVLAConfig(
        architecture="debug",
        action_horizon=3,
        action_dim=20,
        state_dim=20,
    )
    model = create_model(config)
    canonical = {
        "images": {"head": np.zeros((4, 4, 3), dtype=np.uint8)},
        "image_masks": np.array([True]),
        "state": np.zeros((1, 20), dtype=np.float32),
        "instruction": "pick",
        "state_projector_name": "default",
    }
    observation = create_observation(canonical)
    targets = TrainingTargets(
        actions=torch.zeros(1, 3, 20),
        action_mask=torch.ones(1, 3, 20, dtype=torch.bool),
    )

    losses = model.compute_loss(observation, targets)
    prediction = model.sample_actions(
        observation,
        noise=torch.zeros(1, 3, 20),
        num_steps=2,
    )

    assert losses["loss"].ndim == 0
    assert prediction.actions.shape == (1, 3, 20)
    assert not hasattr(model, "predict_" + "action")


def test_model_applies_coordinate_state_validity_mask() -> None:
    config = GearVLAConfig(
        architecture="debug",
        action_horizon=1,
        action_dim=20,
        state_dim=20,
    )
    model = create_model(config)
    state = np.ones((1, 20), dtype=np.float32)
    valid = np.zeros((1, 20), dtype=bool)
    valid[:, :10] = True
    observation = create_observation(
        {
            "images": {"head": np.zeros((4, 4, 3), dtype=np.uint8)},
            "image_masks": np.array([True]),
            "state": state,
            "state_projector_valid_mask": valid,
            "instruction": "pick",
        }
    )

    prediction = model.sample_actions(observation)

    assert observation.state_valid_mask is not None
    assert prediction.actions[0, 0, :10].count_nonzero() > 0
    torch.testing.assert_close(
        prediction.actions[0, 0, [10, 11, 12, 19]],
        torch.zeros(4),
    )


def test_full_model_payload_masks_invalid_projector_coordinates() -> None:
    valid = torch.zeros(1, 1, 34, dtype=torch.bool)
    valid[..., :10] = True
    observation = Observation(
        images={"head": torch.zeros(1, 3, 2, 2)},
        image_masks={"head": torch.ones(1, dtype=torch.bool)},
        state=torch.ones(1, 1, 34),
        state_valid_mask=valid,
        tokenized_prompt=torch.ones(1, 2, dtype=torch.long),
        prompt_mask=torch.ones(1, 2, dtype=torch.bool),
        state_projector_id=torch.zeros(1, dtype=torch.long),
        model_inputs={
            "pixel_values": torch.zeros(1),
            "vggt_images": torch.zeros(1),
        },
    )

    payload = GearVLA._payload(
        SimpleNamespace(config=SimpleNamespace(state_dim=20)),
        observation,
    )

    assert payload["state_projector_inputs"][..., :10].count_nonzero() == 10
    assert payload["state_projector_inputs"][..., 10:].count_nonzero() == 0
    assert payload["proprios"][..., 10:].count_nonzero() == 0
    torch.testing.assert_close(payload["proprio_valid_mask"], valid[..., :20])
    torch.testing.assert_close(payload["projector_state_valid_mask"], valid)


def test_token_loss_keeps_one_causal_mean_across_text_and_action_targets() -> None:
    logits = torch.tensor(
        [
            [
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
                [0.0, 0.0],
            ]
        ]
    )
    labels = torch.tensor([[0, 0, 0, 0]])
    fast_mask = torch.tensor([[False, False, True, False]])
    latent_mask = torch.tensor([[False, False, False, True]])

    losses = compute_token_losses(
        logits=logits,
        labels=labels,
        fast_token_mask=fast_mask,
        latent_action_token_mask=latent_mask,
    )

    torch.testing.assert_close(losses["vlm_loss"], torch.tensor(0.6931472))
    assert losses["text_token_count"].item() == 1
    assert losses["fast_token_count"].item() == 1
    assert losses["latent_action_token_count"].item() == 1


def test_zero_weight_fast_tokens_do_not_backpropagate_ce_gradients() -> None:
    logits = torch.zeros(1, 4, 3, requires_grad=True)
    labels = torch.tensor([[0, 0, 1, 2]])
    fast_mask = torch.tensor([[False, False, True, False]])
    latent_mask = torch.tensor([[False, False, False, True]])

    losses = compute_token_losses(
        logits=logits,
        labels=labels,
        fast_token_mask=fast_mask,
        latent_action_token_mask=latent_mask,
    )
    objective = weighted_token_loss(
        losses,
        text_weight=1.0,
        fast_weight=0.0,
        latent_action_weight=1.0,
    )
    objective.backward()

    assert logits.grad is not None
    assert logits.grad[0, 0].count_nonzero() > 0
    assert logits.grad[0, 1].count_nonzero() == 0
    assert logits.grad[0, 2].count_nonzero() > 0


def test_unit_token_weights_preserve_reference_causal_mean() -> None:
    logits = torch.tensor(
        [[[2.0, -1.0], [0.0, 0.0], [-1.0, 2.0], [0.0, 0.0]]]
    )
    labels = torch.tensor([[0, 0, 1, 0]])
    losses = compute_token_losses(
        logits=logits,
        labels=labels,
        fast_token_mask=torch.tensor([[False, False, True, False]]),
        latent_action_token_mask=torch.tensor([[False, False, False, True]]),
    )

    weighted = weighted_token_loss(
        losses,
        text_weight=1.0,
        fast_weight=1.0,
        latent_action_weight=1.0,
    )

    torch.testing.assert_close(weighted, losses["vlm_loss"])


def test_full_prefix_mode_keeps_latent_vq_artifact_contract() -> None:
    config = GearVLAConfig(
        architecture="debug",
        enable_latent_action_tokens=True,
        latent_action_kv_only=True,
        full_prompt_kv=True,
    )
    model = GearVLA(
        config=config,
        backbone_adapter=SimpleNamespace(get_tokenizer=lambda: object()),
        backbone=torch.nn.Identity(),
        state_projector=None,
        action_expert=torch.nn.Identity(),
    )

    assert model.config.latent_action_kv_only
    assert not model.conditioner.use_latent_only_kv
