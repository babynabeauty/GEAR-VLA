from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Iterable

import numpy as np
import pytest
import yaml

from gear_vla.datasets.eef import AbsoluteEEFSequence, EEFArmSequence
from gear_vla.datasets.libero_rlds import LIBERO_SUBSETS
from gear_vla.datasets.rlds import RldsStorage
from gear_vla.datasets.rlds_normalization import create_rlds_normalization_artifact
from gear_vla.shared.assets import load_norm_stats
from gear_vla.shared.temporal import ActionTimebase
from scripts import compute_norm_stats


@pytest.mark.parametrize("suite", ["spatial", "object", "goal", "long", "90"])
def test_bundled_suite_recipes_keep_shared_normalization(suite):
    args = compute_norm_stats.parse_args(["--config", f"gear_vla_libero_{suite}"])
    assert args.subsets == LIBERO_SUBSETS


def test_partial_statistics_use_a_separate_output(tmp_path, capsys):
    argv = ["--config", "gear_vla_libero_finetune", "--max-samples", "8"]
    with pytest.raises(SystemExit):
        compute_norm_stats.parse_args(argv)
    assert "--output" in capsys.readouterr().err
    example = tmp_path / "sample.json"
    assert compute_norm_stats.parse_args([*argv, "--output", str(example)]).output == example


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


def test_stats_recipe_uses_training_subsets_and_clocks_before_weights_exist(tmp_path, monkeypatch):
    (tmp_path / "pyproject.toml").touch()
    root = tmp_path / "demos"
    for suite in ("libero_goal", "libero_object"):
        (root / suite).mkdir(parents=True)
        (root / suite / "dataset_info.json").touch()
    legacy = tmp_path / "artifacts/libero_30hz_norm_v5_reference_tail/norm.json"
    legacy.parent.mkdir(parents=True)
    legacy.write_text("archived")
    output = "artifacts/libero/norm_stats.json"
    recipe = tmp_path / "recipe.yaml"
    recipe.write_text(yaml.safe_dump({"data": {
        "source": {"path": "demos", "adapter": "libero", "action_frequency_hz": 10,
                   "subsets": ["libero_goal"], "private_threadpool_size": 1},
        "robot": {"kind": "libero", "model_action_frequency_hz": 20, "action_horizon": 10},
        "norm_stats": output,
    }}))

    def open_part(storage, part):
        assert part == root / "libero_goal"
        assert storage.private_threadpool_size == 1
        step = {"observation": {"state": np.zeros(8)}, "action": np.zeros(7)}
        return 1, [(0, {"steps": [step, step]})]

    monkeypatch.setattr(RldsStorage, "open_enumerated_part", open_part)
    artifact = compute_norm_stats.main(compute_norm_stats.parse_args(["--config", str(recipe)]))
    explicit = compute_norm_stats.parse_args([
        "--source-root", str(root), "--adapter", "libero", "--subsets", "libero_goal",
        "--source-action-frequency-hz", "10", "--target-action-frequency-hz", "20",
        "--action-duration-seconds", "0.5", "--private-threadpool-size", "1",
        "--output", str(tmp_path / "explicit.json"),
    ])
    assert compute_norm_stats.main(explicit)["artifact_hash"] == artifact["artifact_hash"]
    assert artifact["sample_count"] == 2
    assert load_norm_stats(tmp_path / output) == artifact["statistics"]
    assert legacy.read_text() == "archived"
