import sys
from dataclasses import replace
from importlib.util import find_spec
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest
import yaml

from examples.canonical_eef import convert_data as legacy_converter
from examples.custom_robot import convert_data
from gear_vla.policies.policy_config import get_policy_config, policy_normalization_path
from gear_vla.shared.recipes import resolve_recipe
from gear_vla.training.config import parse_data_source_and_robot
from scripts import compute_norm_stats


@pytest.fixture
def recording(tmp_path: Path) -> Path:
    rgb = np.zeros((3, 8, 8, 3), dtype=np.uint8)
    path = tmp_path / "episode.npz"
    np.savez(
        path,
        eef_pose=np.tile(np.eye(4), (3, 1, 1)),
        gripper_open=np.ones(3),
        joint_position=np.zeros((3, 7)),
        image=rgb,
        wrist_image=rgb,
        language_instruction="pick up the block",
    )
    return path


def test_single_arm_recording_matches_training_and_serving(recording: Path) -> None:
    recipe = resolve_recipe("my_robot", groups=("stage2",))
    training = yaml.safe_load(recipe.read_text(encoding="utf-8"))
    source, robot = parse_data_source_and_robot(training["data"], root=recording.parent)
    policy = get_policy_config("my_robot")
    assert recipe.parent == resolve_recipe("my_robot", groups=("policy",)).parent
    assert recipe.parent.name == "custom_robot"
    assert source.path == recording.parent / "data/my_robot"
    assert training["checkpoint_dir"] == "runs/my_robot"
    assert training["data"]["asset_id"] == policy.asset_id == "my_robot"
    assert policy.robot == robot
    assert not robot.is_bimanual
    assert training["trainable_state_projectors"] == [robot.state_projector_name]

    episode = convert_data.read_episode(recording)
    steps = episode["steps"]
    adapter = source.resolve_adapter()
    decoded = adapter.decode_eef_episode(episode_id="0", episode_metadata=episode, steps=steps)
    observation = adapter.decode_observation(episode_metadata=episode, step=steps[0])
    assert decoded.frame_count == 3 and decoded.right is None
    assert observation.prompt == "pick up the block"
    assert set(observation.images) == {"cam_head", "cam_left"}
    assert [step["is_last"] for step in steps] == [False, False, True]

    with np.load(recording) as arrays:
        fields = dict(arrays)
    np.savez(recording, **{**fields, "wrist_image": fields["wrist_image"][:2]})
    with pytest.raises(ValueError, match="frame count"):
        convert_data.read_episode(recording)


def test_original_single_arm_recipe_keeps_its_run_and_dataset_paths() -> None:
    old = yaml.safe_load(resolve_recipe("gear_vla_single_arm", groups=("stage2",)).read_text(encoding="utf-8"))
    assert old["checkpoint_dir"] == "runs/gear_vla_single_arm"
    assert old["data"]["source"]["path"] == "data/my_robot_rlds"
    assert get_policy_config("gear_vla_single_arm").robot == get_policy_config("my_robot").robot


def test_custom_robot_serves_paired_statistics_in_preference_order(tmp_path: Path) -> None:
    policy = get_policy_config("my_robot")
    checkpoint = tmp_path / "5000/model.safetensors"
    expected = checkpoint.parent / "assets/my_robot/norm_stats.json"
    assert policy_normalization_path(policy, checkpoint) == expected
    for name in ("default", "sppro", "my_robot"):
        stats = checkpoint.parent / "assets" / name / "norm_stats.json"
        stats.parent.mkdir(parents=True)
        stats.touch()
        assert policy_normalization_path(policy, checkpoint) == expected
        assert policy_normalization_path(replace(policy, allow_legacy_stats=True), checkpoint) == stats


@pytest.mark.parametrize("asset_id", ["", "..", "../robot", r"..\robot", "C:robot"])
def test_custom_robot_requires_a_portable_asset_name(asset_id: str) -> None:
    with pytest.raises(ValueError, match="asset name"):
        replace(get_policy_config("my_robot"), asset_id=asset_id).validate()


@pytest.mark.skipif(find_spec("tensorflow") is None, reason="Requires the rlds extra")
@pytest.mark.parametrize(
    ("preset", "converter", "dataset"),
    [
        ("my_robot", convert_data, "my_robot"),
        ("gear_vla_single_arm", legacy_converter, "my_robot_rlds/single_arm"),
    ],
)
def test_recording_export_feeds_the_training_statistics_command(
    recording: Path, monkeypatch, preset: str, converter: ModuleType, dataset: str
) -> None:
    monkeypatch.chdir(recording.parent)
    monkeypatch.setattr(sys, "argv", ["convert_data.py", str(recording.parent)])
    converter.main()
    assert (recording.parent / "data" / dataset / "1.0.0/dataset_info.json").is_file()
    stats = recording.parent / "norm_stats.json"
    recipe = resolve_recipe(preset, groups=("stage2",))
    data = yaml.safe_load(recipe.read_text(encoding="utf-8"))["data"]
    data["norm_stats"] = str(stats)
    config = recording.parent / "training.yaml"
    config.write_text(yaml.safe_dump({"data": data}), encoding="utf-8")
    artifact = compute_norm_stats.main(compute_norm_stats.parse_args(["--config", str(config)]))
    assert stats.is_file() and artifact["sample_count"] > 0
    assert artifact["dataset_name"] == "my_robot"
    assert artifact["source_adapter"]["name"] == "my_robot"
    assert sum(artifact["statistics"]["projector_state"]["mask"]) == 17
