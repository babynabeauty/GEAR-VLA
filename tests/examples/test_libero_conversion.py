from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from examples.libero.convert_data import (
    controller_bounds,
    grip_site_poses,
    read_episode,
)
from gear_vla.datasets.eef import canonicalize_eef_trajectory
from gear_vla.datasets.libero_rlds import LiberoRLDSAdapter
from gear_vla.shared.temporal import ActionTimebase

MODEL = (
    '<mujoco><worldbody><body><freejoint name="object"/></body>'
    + "".join(
        f'<body><joint name="robot0_joint{i}" axis="1 0 0"/>' for i in range(1, 8)
    )
    + '<body quat="0.70710678 0 0 -0.70710678"><site name="gripper0_grip_site" pos="0 0 0.2"/></body>'
    + "</body>" * 7
    + "</worldbody></mujoco>"
)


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
    joints = np.zeros((4, 7))
    joints[:, 0] = np.arange(4) * 0.1
    states = np.zeros((4, 15))
    states[0, 8] = -0.25  # time and a free object's 7 qpos precede the arm
    actions = np.zeros((4, 7))
    actions[:, 6] = [-1, -1, 1, -1]
    actions[2, [0, 4]] = [2, 1]
    image = np.arange(4 * 2 * 3 * 3, dtype=np.uint8).reshape(4, 2, 3, 3)
    demo = Episode(
        actions=actions,
        states=states,
        obs={
            "joint_states": joints,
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
        * Rotation.from_rotvec([joints[1, 0], 0, 0])
        * hand_offset
    )
    for row, index in zip(output, (2, 3)):
        post = Rotation.from_rotvec([joints[index, 0], 0, 0])
        np.testing.assert_allclose(
            row["observation"]["state"][:3], post.apply([0, 0, 0.2]), atol=1e-6
        )
        np.testing.assert_allclose(
            row["observation"]["state"][3:6],
            (post * hand_offset).as_rotvec(),
            atol=1e-6,
        )
        np.testing.assert_allclose(row["action"][3:6], goal.as_rotvec(), atol=1e-6)
        np.testing.assert_array_equal(
            row["observation"]["image"], image[index, ::-1, ::-1, ::-1]
        )
        np.testing.assert_array_equal(
            row["observation"]["wrist_image"], image[index, :, :, ::-1]
        )
    for i, translation in enumerate(([0.05, 0, 0], [0, 0, 0])):
        pre = Rotation.from_rotvec([joints[i + 1, 0], 0, 0]).apply([0, 0, 0.2])
        np.testing.assert_allclose(
            output[i]["action"][:3], pre + translation, atol=1e-6
        )
    assert [row["action"][6] for row in output] == [1, 0]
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
    actions[0, 3] = 1
    first = read_episode(demo, bounds, "opencv")["steps"][0]
    np.testing.assert_allclose(
        first["action"][:3],
        Rotation.from_rotvec([-0.25, 0, 0]).apply([0, 0, 0.2]),
        atol=1e-6,
    )
    initial_goal = Rotation.from_rotvec([0.25, 0, 0]) * hand_offset
    np.testing.assert_allclose(
        first["action"][3:6], initial_goal.as_rotvec(), atol=1e-6
    )
    np.testing.assert_array_equal(
        first["observation"]["image"], image[0, :, ::-1, ::-1]
    )
    with pytest.raises(ValueError, match="grip site"):
        grip_site_poses("<mujoco><worldbody/></mujoco>", states[0], joints)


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
        episode["states"] = np.zeros((5, 15))
        obs = episode.create_group("obs")
        obs["joint_states"] = np.zeros((5, 7))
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
        == 5
    )
    with pytest.raises(FileExistsError, match="already exists"):
        convert(source.parent, output, (suite,))
