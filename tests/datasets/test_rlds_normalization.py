from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Iterable

import numpy as np
import pytest

from gear_vla.datasets.eef import AbsoluteEEFSequence, EEFArmSequence
from gear_vla.datasets.rlds_normalization import create_rlds_normalization_artifact
from gear_vla.shared.assets import load_norm_stats
from gear_vla.shared.temporal import ActionTimebase


class _RldsSource:
    adapter = SimpleNamespace(
        spec=SimpleNamespace(name="test_adapter", dataset_name="test_robot", schema_version="3")
    )
    timebase = ActionTimebase(1.0, 1.0, 1.0)

    def __init__(self, sequence: AbsoluteEEFSequence) -> None:
        self.sequence = sequence

    def discover_parts(self) -> tuple[str, ...]:
        return ("part",)

    def iter_eef_sequences(self, part: Any) -> Iterable[AbsoluteEEFSequence]:
        assert part == "part"
        yield self.sequence


class _EmptyRldsSource(_RldsSource):
    def __init__(self) -> None:
        pass

    def discover_parts(self) -> tuple[str, ...]:
        return ()


def test_rlds_normalization_uses_online_canonical_values_and_masks() -> None:
    positions = np.asarray([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0]], dtype=np.float32)
    rotations = np.broadcast_to(np.eye(3, dtype=np.float32), (2, 3, 3)).copy()
    sequence = AbsoluteEEFSequence(
        episode_id="episode",
        step_ids=np.arange(2),
        left=EEFArmSequence(
            positions=positions,
            rotations=rotations,
            gripper_open=np.ones(2, dtype=np.float32),
        ),
        right=None,
        camera_valid_mask=(True, False, False),
    )

    artifact = create_rlds_normalization_artifact(_RldsSource(sequence))
    stats = load_norm_stats(artifact)

    assert artifact["format"] == "gear-vla-canonical-norm-v2"
    assert artifact["source_format"] == "online_rlds"
    assert artifact["source_adapter"] == {"name": "test_adapter", "schema_version": "3"}
    assert artifact["sample_count"] == 2
    assert artifact["contract"] == {
        "action_dim": 20,
        "action_horizon": 1,
        "control_reference": "anchored_relative",
        "invalid_arm_padding": "identity_pose+closed_gripper",
        "projector_state_dim": 34,
        "proprio_dim": 20,
        "rotation_representation": "rmat6d_grouped_column",
        "temporal": {
            "action_duration_seconds": 1.0,
            "gripper_interpolation": "zero_order_hold",
            "pose_interpolation": "linear_translation+slerp_rotation",
            "rotation_interpolation_stage": "before_rmat6d",
            "source_action_frequency_hz": 1.0,
            "source_action_intervals": 1,
            "tail_policy": "clamp_last_and_supervise",
            "target_action_frequency_hz": 1.0,
            "target_action_intervals": 1,
            "window_alignment": "source_row_index",
        },
    }
    assert stats["action"]["mask"][0][:10] == [True] * 10
    assert stats["action"]["mask"][0][10:] == [False] * 10
    assert stats["proprio"]["q99"][0] == 1.98
    assert stats["projector_state"]["mask"][20:] == [False] * 14


def test_rlds_normalization_rejects_nonpositive_sample_limit() -> None:
    with pytest.raises(ValueError, match="max_samples must be positive"):
        create_rlds_normalization_artifact(_EmptyRldsSource(), max_samples=0)


def test_rlds_normalization_rejects_empty_source() -> None:
    with pytest.raises(ValueError, match="produced no canonical samples"):
        create_rlds_normalization_artifact(_EmptyRldsSource())
