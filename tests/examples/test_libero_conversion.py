from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from examples.libero.convert_data import (
    controller_bounds,
    hand_to_grip_site,
    read_episode,
)
from gear_vla.datasets.eef import canonicalize_eef_trajectory
from gear_vla.datasets.libero_rlds import LiberoRLDSAdapter
from gear_vla.shared.temporal import ActionTimebase

MODEL = """<mujoco><body name="robot0_right_hand"><body quat="0.70710678 0 0 -0.70710678">
<site name="gripper0_grip_site"/></body></body></mujoco>"""


class Episode(dict):
    attrs = {"model_file": MODEL}


def test_reconstruct_goals_at_endpoint_timestamps():
    cfg = {
        "type": "OSC_POSE",
        "control_delta": True,
        "impedance_mode": "fixed",
        "input_min": -1,
        "input_max": 1,
        "output_min": [-0.05] * 3 + [-0.5] * 3,
        "output_max": [0.05] * 3 + [0.5] * 3,
    }
    bounds = controller_bounds(
        {"robots": ["Panda"], "control_freq": 20, "controller_configs": cfg}
    )
    # t=1 has an unknown prior orientation goal. t=2 issues a new turn,
    # t=3 holds that goal while the reached hand continues to rotate.
    reached = np.array([[0, 0, 0, 0.1 * i, 0, 0] for i in range(4)])
    reached[:, 0] = range(4)
    actions = np.zeros((4, 7))
    actions[:, 6] = [-1, -1, 1, -1]
    actions[2, [0, 4]] = [2, 1]
    image = np.arange(4 * 2 * 3 * 3, dtype=np.uint8).reshape(4, 2, 3, 3)
    demo = Episode(
        actions=actions,
        obs={
            "ee_states": reached,
            "gripper_states": np.zeros((4, 2)),
            "agentview_rgb": image,
            "eye_in_hand_rgb": image,
        },
    )
    output = read_episode(demo, bounds, "opengl")["steps"]
    assert len(output) == 2 and output[0]["is_first"] and output[1]["is_last"]
    hand_offset = Rotation.from_euler("z", -90, degrees=True)
    goal = (
        Rotation.from_rotvec([0, 0.5, 0])
        * Rotation.from_rotvec(reached[1, 3:])
        * hand_offset
    )
    for row, index in zip(output, (2, 3)):
        np.testing.assert_allclose(row["action"][3:6], goal.as_rotvec(), atol=1e-6)
        np.testing.assert_array_equal(
            row["observation"]["image"], image[index, ::-1, ::-1, ::-1]
        )
        np.testing.assert_array_equal(
            row["observation"]["wrist_image"], image[index, :, :, ::-1]
        )
    assert np.allclose(output[0]["action"][[0, 6]], [1.05, 1])
    assert np.allclose(output[1]["action"][[0, 6]], [2.0, 0])
    seq = LiberoRLDSAdapter().decode_eef_episode(
        episode_id="one", episode_metadata={}, steps=output
    )
    training = canonicalize_eef_trajectory(seq, timebase=ActionTimebase(20, 20, 0.05))
    expected = np.linalg.inv(seq.left.poses()[0]) @ seq.left_command.poses()[1]
    np.testing.assert_allclose(training.actions[0, 0, :3], expected[:3, 3], atol=1e-6)
    np.testing.assert_allclose(
        training.actions[0, 0, 3:9], expected[:3, :2].T.reshape(6), atol=1e-6
    )
    assert training.actions[0, 0, 9] == 1
    actions[:, 3:6] = 0
    assert read_episode(demo, bounds, "opengl") is None
    with pytest.raises(ValueError, match="grip site"):
        hand_to_grip_site('<mujoco><body name="robot0_right_hand"/></mujoco>')


def test_official_hdf5_writes_readable_rlds(tmp_path: Path):
    import json

    h5py = pytest.importorskip("h5py")
    tfds = pytest.importorskip("tensorflow_datasets")
    pytest.importorskip("tensorflow")
    from examples.libero.convert_data import convert

    suite = "libero_10"
    source = tmp_path / "hdf5" / suite
    source.mkdir(parents=True)
    with h5py.File(source / "pick_cup_demo.hdf5", "w") as file:
        data = file.create_group("data")
        data.attrs["problem_info"] = json.dumps(
            {"language_instruction": "pick up the cup"}
        )
        controller = {
            "type": "OSC_POSE",
            "control_delta": True,
            "impedance_mode": "fixed",
            "input_min": -1,
            "input_max": 1,
            "output_min": -0.1,
            "output_max": 0.1,
        }
        data.attrs["env_args"] = json.dumps(
            {
                "env_kwargs": {
                    "robots": ["Panda"],
                    "control_freq": 20,
                    "controller_configs": controller,
                }
            }
        )
        data.attrs["macros_image_convention"] = "opengl"
        episode = data.create_group("demo_0")
        episode.attrs["model_file"] = MODEL
        episode["actions"] = np.ones((5, 7))
        obs = episode.create_group("obs")
        obs["ee_states"] = np.zeros((5, 6))
        obs["gripper_states"] = np.zeros((5, 2))
        for key in ("agentview_rgb", "eye_in_hand_rgb"):
            obs[key] = np.zeros((5, 4, 4, 3), dtype=np.uint8)
    output = tmp_path / "rlds"
    convert(source.parent, output, (suite,))
    dataset = tfds.builder_from_directory(str(output / suite / "1.0.0")).as_dataset(
        split="train"
    )
    item = next(iter(dataset))
    steps = list(item["steps"])
    adapter = LiberoRLDSAdapter()
    assert (
        adapter.decode_observation(episode_metadata=item, step=steps[0]).prompt
        == "pick up the cup"
    )
    assert (
        adapter.decode_eef_episode(
            episode_id="one", episode_metadata=item, steps=steps
        ).frame_count
        == 4
    )
    with pytest.raises(FileExistsError, match="already exists"):
        convert(source.parent, output, (suite,))
