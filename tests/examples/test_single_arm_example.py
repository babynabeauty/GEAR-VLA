from importlib.util import find_spec
from pathlib import Path
import sys

import numpy as np
import pytest
import yaml

from examples.canonical_eef import convert_data
from gear_vla.policies.policy_config import get_policy_config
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
    recipe = resolve_recipe("gear_vla_single_arm", groups=("stage2",))
    training = yaml.safe_load(recipe.read_text(encoding="utf-8"))
    source, robot = parse_data_source_and_robot(training["data"], root=recording.parent)
    policy = get_policy_config("gear_vla_single_arm")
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


@pytest.mark.skipif(find_spec("tensorflow") is None, reason="Requires the rlds extra")
def test_recording_export_feeds_the_training_statistics_command(recording: Path, monkeypatch) -> None:
    output = recording.parent / "rlds"
    monkeypatch.setattr(
        sys, "argv", ["convert_data.py", str(recording.parent), "--output-dir", str(output)]
    )
    convert_data.main()
    stats = recording.parent / "norm_stats.json"
    recipe = resolve_recipe("gear_vla_single_arm", groups=("stage2",))
    data = yaml.safe_load(recipe.read_text(encoding="utf-8"))["data"]
    data["source"]["path"] = str(output)
    data["norm_stats"] = str(stats)
    config = recording.parent / "training.yaml"
    config.write_text(yaml.safe_dump({"data": data}), encoding="utf-8")
    artifact = compute_norm_stats.main(compute_norm_stats.parse_args(["--config", str(config)]))
    assert stats.is_file() and artifact["sample_count"] > 0
    assert artifact["source_adapter"]["name"] == "my_robot"
    assert sum(artifact["statistics"]["projector_state"]["mask"]) == 17
