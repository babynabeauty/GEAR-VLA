from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from gear_vla.training import data_loader as data_loader_module
from gear_vla.training.data_loader import (
    _TrainingRecordTransformer,
    _arm_slot_rng_seed,
    _remap_arm_slot,
    _should_randomize_single_arm,
)


def test_arm_slot_seed_is_reproducible_and_rank_worker_specific() -> None:
    assert _arm_slot_rng_seed(7, 2, 3) == _arm_slot_rng_seed(7, 2, 3)
    assert _arm_slot_rng_seed(7, 2, 3) != _arm_slot_rng_seed(7, 3, 3)
    assert _arm_slot_rng_seed(7, 2, 3) != _arm_slot_rng_seed(7, 2, 4)


def test_rank_worker_context_requires_global_rank_for_distributed_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(data_loader_module.torch.distributed, "is_available", lambda: False)
    monkeypatch.delenv("RANK", raising=False)
    monkeypatch.setenv("WORLD_SIZE", "2")
    with pytest.raises(RuntimeError, match="Global RANK"):
        data_loader_module._rank_worker_context()


def test_transformer_arm_stream_uses_rank_and_worker_context(monkeypatch: pytest.MonkeyPatch) -> None:
    class Worker:
        id = 3

    monkeypatch.setattr(data_loader_module, "get_worker_info", lambda: Worker())
    monkeypatch.setenv("WORLD_SIZE", "8")
    streams = []
    for rank in (2, 3):
        monkeypatch.setenv("RANK", str(rank))
        first = object.__new__(_TrainingRecordTransformer)
        first.arm_slot_seed = 42
        first._arm_slot_rng = None
        first._arm_slot_rng_context = None
        second = object.__new__(_TrainingRecordTransformer)
        second.arm_slot_seed = 42
        second._arm_slot_rng = None
        second._arm_slot_rng_context = None
        stream = tuple(first._sample_active_arm() for _ in range(32))
        repeated = tuple(second._sample_active_arm() for _ in range(32))
        assert stream == repeated
        streams.append(stream)
    assert streams[0] != streams[1]


def test_single_arm_random_padding_requires_bimanual_output_and_explicit_opt_in() -> None:
    assert not _should_randomize_single_arm(
        SimpleNamespace(
            bimanual=True,
            single_to_bimanual_random_pad=False,
            robot=SimpleNamespace(kind="libero"),
        )
    )
    assert _should_randomize_single_arm(
        SimpleNamespace(
            bimanual=True,
            single_to_bimanual_random_pad=True,
            robot=SimpleNamespace(kind="sppro"),
        )
    )


def test_single_arm_remap_moves_state_action_masks_and_wrist_view_together() -> None:
    state = np.arange(34, dtype=np.float32).reshape(1, 34)
    state_mask = np.array([True, False])
    projector_mask = np.array([[True] * 10 + [False] * 10 + [True] * 7 + [False] * 7])
    observation = {
        "state": state,
        "state_mask": state_mask,
        "state_valid_mask": state_mask,
        "state_projector_valid_mask": projector_mask,
        "projector_state": state.copy(),
        "proprios": state[..., :20].copy(),
        "proprio_valid_mask": projector_mask[..., :20].copy(),
        "joint_positions": state[..., 20:].copy(),
        "joint_valid_mask": projector_mask[..., 20:].copy(),
        "images": {"head": "head", "left_wrist": "left", "right_wrist": "right"},
        "image_masks": np.array([True, True, False]),
        "camera_valid_mask": {"head": True, "left_wrist": True},
        "_libero_context": {"active_arm": "left", "anchor_pose": "keep"},
    }
    actions = np.arange(40, dtype=np.float32).reshape(2, 20)
    action_mask = np.zeros((2, 20), dtype=bool)
    action_mask[:, :10] = True
    targets = {
        "actions": actions,
        "action_mask": action_mask,
        "action_valid_mask": action_mask.copy(),
        "proprios": state[..., :20].copy(),
        "proprio_valid_mask": projector_mask[..., :20].copy(),
        "state_projector_inputs": state.copy(),
        "projector_state_valid_mask": projector_mask.copy(),
        "joint_positions": state[..., 20:].copy(),
        "joint_valid_mask": projector_mask[..., 20:].copy(),
        "arm_action_mask": np.array([[True, False], [True, False]]),
        "arm_action_valid_mask": np.array([[True, False], [True, False]]),
        "active_arm": "left",
    }

    remapped_observation, remapped_targets = _remap_arm_slot(
        observation,
        targets,
        active_arm="right",
    )

    np.testing.assert_array_equal(remapped_observation["state"][..., :10], state[..., 10:20])
    np.testing.assert_array_equal(remapped_observation["state"][..., 10:20], state[..., :10])
    np.testing.assert_array_equal(remapped_observation["state"][..., 20:27], state[..., 27:34])
    np.testing.assert_array_equal(remapped_observation["state_mask"], [False, True])
    np.testing.assert_array_equal(remapped_observation["state_valid_mask"], [False, True])
    np.testing.assert_array_equal(remapped_observation["proprios"][..., 10:], state[..., :10])
    np.testing.assert_array_equal(remapped_observation["joint_positions"][..., 7:], state[..., 20:27])
    assert remapped_observation["images"]["left_wrist"] == "right"
    assert remapped_observation["images"]["right_wrist"] == "left"
    assert "left_wrist" not in remapped_observation["camera_valid_mask"]
    assert remapped_observation["camera_valid_mask"]["right_wrist"] is True
    np.testing.assert_array_equal(remapped_observation["image_masks"], [True, False, True])
    assert remapped_observation["_libero_context"]["active_arm"] == "right"
    assert remapped_observation["_libero_context"]["anchor_pose"] == "keep"
    np.testing.assert_array_equal(remapped_targets["actions"][..., 10:], actions[..., :10])
    assert remapped_targets["action_mask"][..., 10:].all()
    assert not remapped_targets["action_mask"][..., :10].any()
    assert remapped_targets["action_valid_mask"][..., 10:].all()
    np.testing.assert_array_equal(remapped_targets["proprios"][..., 10:], state[..., :10])
    np.testing.assert_array_equal(remapped_targets["state_projector_inputs"][..., 20:27], state[..., 27:34])
    np.testing.assert_array_equal(remapped_targets["joint_positions"][..., 7:], state[..., 20:27])
    np.testing.assert_array_equal(
        remapped_targets["arm_action_mask"],
        [[False, True], [False, True]],
    )
    np.testing.assert_array_equal(
        remapped_targets["arm_action_valid_mask"],
        [[False, True], [False, True]],
    )
    assert remapped_targets["active_arm"] == "right"
