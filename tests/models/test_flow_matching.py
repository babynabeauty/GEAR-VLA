from __future__ import annotations

import torch
from torch import nn

from gear_vla.models.action_expert import DiT, _rotate_interleaved_pairs
from gear_vla.models.flow_matching import FlowMatchingMixin
from gear_vla.models.gear_vla_config import ExecutionPlan
from gear_vla.models.conditioning import (
    crop_kv_to_attention_prefix,
    crop_kv_to_latent_prefix,
)
from gear_vla.models.losses import rmat6d_to_rotation_matrix


class _FlowLoss(FlowMatchingMixin):
    pass


class _ForbiddenProjector(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.called = False

    def forward(self, *args, **kwargs):
        del args, kwargs
        self.called = True
        raise AssertionError("The state projector must not condition DiT.")


class _ProjectionHarness(FlowMatchingMixin):
    def __init__(self) -> None:
        self.state_projector = _ForbiddenProjector()


class _MultiNoiseHarness(FlowMatchingMixin):
    def __init__(self) -> None:
        self.calls = 0
        self.config = type(
            "Config",
            (),
            {
                "execution": ExecutionPlan(run_action_expert=True),
                "multi_noise_samples": 2,
            },
        )()

    def action_expert_forward(self, batch, vlm_keys, vlm_values, training=True):
        del vlm_keys, vlm_values, training
        self.calls += 1
        loss = batch["actions"].new_tensor(float(self.calls))
        self._last_flow_matching_loss = loss
        self._last_rotation_aux_loss = loss * 10
        return batch["actions"], loss


def test_multi_noise_losses_are_summed() -> None:
    harness = _MultiNoiseHarness()

    _, loss = harness.compute_flow_loss(
        {"actions": torch.zeros(1, 1, 1)},
        None,
        None,
        execution_plan=ExecutionPlan(run_action_expert=True),
    )

    torch.testing.assert_close(loss, torch.tensor(3.0))
    torch.testing.assert_close(harness._last_flow_matching_loss, torch.tensor(3.0))
    torch.testing.assert_close(harness._last_rotation_aux_loss, torch.tensor(30.0))


def test_action_condition_is_raw_masked_proprio_and_skips_projector() -> None:
    harness = _ProjectionHarness()
    state_inputs = torch.arange(34, dtype=torch.float32).reshape(1, 1, 34)
    proprio_valid_mask = torch.tensor([[[True] * 10 + [False] * 10]])

    proprios = harness.project_proprios_for_action(
        {
            "proprios": state_inputs[..., :20],
            "state_projector_inputs": state_inputs,
            "projector_state_valid_mask": torch.ones_like(
                state_inputs, dtype=torch.bool
            ),
            "proprio_valid_mask": proprio_valid_mask,
        }
    )

    assert not harness.state_projector.called
    torch.testing.assert_close(proprios[..., :10], state_inputs[..., :10])
    torch.testing.assert_close(proprios[..., 10:], torch.zeros(1, 1, 10))


def test_full_prefix_kv_crop_excludes_latent_end_and_padding() -> None:
    keys = torch.arange(1 * 2 * 6 * 1, dtype=torch.float32).reshape(1, 2, 6, 1)
    values = keys + 100
    input_ids = torch.tensor([[10, 11, 12, 13, 99, 0], [20, 21, 22, 99, 0, 0]])
    attention_mask = torch.tensor(
        [[True, True, True, True, True, False], [True, True, True, True, False, False]]
    )

    cropped_keys, cropped_values, prefix_mask = crop_kv_to_latent_prefix(
        keys,
        values,
        input_ids=input_ids,
        attention_mask=attention_mask,
        latent_end_token_id=99,
    )

    assert cropped_keys.shape == (1, 2, 4, 1)
    assert prefix_mask.tolist() == [[True, True, True, True], [True, True, True, False]]
    torch.testing.assert_close(cropped_keys[0, 1, 3], torch.zeros(1))
    torch.testing.assert_close(cropped_values[0, 1, 3], torch.zeros(1))


def test_prompt_only_kv_uses_the_unextended_attention_prefix() -> None:
    keys = torch.arange(1 * 2 * 5 * 1, dtype=torch.float32).reshape(1, 2, 5, 1)
    values = keys + 100
    attention_mask = torch.tensor(
        [[True, True, True, True, True], [True, True, True, False, False]]
    )

    masked_keys, masked_values, kv_mask = crop_kv_to_attention_prefix(
        keys,
        values,
        attention_mask=attention_mask,
    )

    assert masked_keys.shape == (1, 2, 5, 1)
    assert kv_mask.tolist() == [[True, True, True, True, True], [True, True, True, False, False]]
    torch.testing.assert_close(masked_keys[0, 1, 3:], torch.zeros(2, 1))
    torch.testing.assert_close(masked_values[0, 1, 3:], torch.zeros(2, 1))


def test_prompt_only_kv_keeps_tokens_after_internal_padding() -> None:
    keys = torch.arange(1 * 1 * 6 * 1, dtype=torch.float32).reshape(1, 1, 6, 1)
    values = keys + 100
    attention_mask = torch.tensor([[True, True, False, True, True, True]])

    masked_keys, masked_values, kv_mask = crop_kv_to_attention_prefix(
        keys,
        values,
        attention_mask=attention_mask,
    )

    assert masked_keys.shape == (1, 1, 6, 1)
    assert kv_mask.tolist() == [[True, True, False, True, True, True]]
    torch.testing.assert_close(masked_keys[0, 0, 2], torch.zeros(1))
    torch.testing.assert_close(masked_keys[0, 0, 5], keys[0, 0, 5])
    torch.testing.assert_close(masked_values[0, 0, 5], values[0, 0, 5])


def test_dit_has_absolute_state_positions_and_runs_action_suffix_rope() -> None:
    cfg = type(
        "Cfg",
        (),
        {
            "hidden_size": 8,
            "num_heads": 2,
            "action_dim": 4,
            "proprio_dim": 3,
            "gated": True,
            "dropout": 0.0,
        },
    )()
    dit = DiT(cfg, num_layers=1, llm_emb_dim=6)
    output = dit(
        torch.zeros(2, 1, 3),
        torch.zeros(2, 5, 4),
        torch.ones(2),
        torch.zeros(1, 2, 3, 6),
        torch.zeros(1, 2, 3, 6),
    )

    assert output.shape == (2, 5, 4)
    assert "timestep_position_embedding" in dict(dit.named_parameters())
    assert "state_position_embedding" in dict(dit.named_parameters())


def test_rotary_embedding_rotates_adjacent_feature_pairs() -> None:
    value = torch.tensor([1.0, 2.0, 3.0, 4.0])

    torch.testing.assert_close(
        _rotate_interleaved_pairs(value),
        torch.tensor([-2.0, 1.0, -4.0, 3.0]),
    )


def test_rmat6d_projection_returns_orthonormal_rotations() -> None:
    rotation = rmat6d_to_rotation_matrix(
        torch.tensor([[2.0, 0.0, 0.0, 1.0, 3.0, 0.0]])
    )

    identity = torch.eye(3).unsqueeze(0)
    torch.testing.assert_close(rotation.transpose(-1, -2) @ rotation, identity)


def test_rotation_auxiliary_uses_clean_bimanual_action_rotations() -> None:
    loss = _FlowLoss()
    target = torch.zeros(1, 1, 20)
    target[..., 3] = 1.0
    target[..., 7] = 1.0
    target[..., 13] = 1.0
    target[..., 17] = 1.0
    predicted = target.clone()
    predicted[..., 3:9] = torch.tensor([0.0, 1.0, 0.0, 1.0, 0.0, 0.0])

    auxiliary = loss._rotation_auxiliary_loss(
        predicted_actions=predicted,
        target_actions=target,
        action_loss_mask=torch.ones_like(target, dtype=torch.bool),
    )

    assert auxiliary > 0
