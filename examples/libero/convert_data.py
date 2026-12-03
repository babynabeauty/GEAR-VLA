"""Convert the official LIBERO Panda demonstrations to absolute-action RLDS."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import numpy as np
from scipy.spatial.transform import Rotation

from gear_vla.datasets.libero_rlds import LIBERO_SUBSETS


def grip_site_poses(
    model_xml: str, initial_state: np.ndarray, recorded_joints: np.ndarray
) -> tuple[np.ndarray, Rotation]:
    """Forward kinematics at the initial state and each post-action observation."""
    world = ElementTree.fromstring(model_xml).find("worldbody")
    site = None if world is None else world.find(".//site[@name='gripper0_grip_site']")
    if site is None or world is None:
        raise ValueError("Missing Panda grip site in the episode model XML.")
    # A flattened MuJoCo state starts with time, then qpos in model joint order.
    names = [f"robot0_joint{i}" for i in range(1, 8)]
    offsets = {}
    column = 1
    for joint in world.iter():
        if joint.tag in ("joint", "freejoint"):
            kind = "free" if joint.tag == "freejoint" else joint.get("type", "hinge")
            offsets[joint.get("name")] = column
            column += {"free": 7, "ball": 4, "hinge": 1, "slide": 1}[kind]
    if not all(name in offsets for name in names) or len(initial_state) < column:
        raise ValueError("The stored simulator state does not match the Panda model.")
    qpos = np.vstack((initial_state[[offsets[n] for n in names]], recorded_joints))
    if not np.isfinite(qpos).all():
        raise ValueError("Panda joint positions must be finite.")

    parents = {child: parent for parent in world.iter() for child in parent}
    chain = []
    node = site
    while node is not world:
        chain.append(node)
        node = parents[node]
    position = np.zeros((len(qpos), 3))
    rotation = Rotation.identity(len(qpos))
    arm_joints = []
    for node in reversed(chain):
        if any(k in node.attrib for k in ("euler", "axisangle", "xyaxes", "zaxis")):
            raise ValueError(
                "Expected quaternion body frames in the official Panda model."
            )
        position += rotation.apply(
            np.asarray(node.get("pos", "0 0 0").split(), dtype=float)
        )
        quat = np.asarray(node.get("quat", "1 0 0 0").split(), dtype=float)
        rotation = rotation * Rotation.from_quat(np.roll(quat, -1))
        for joint in node.findall("joint"):
            name = joint.get("name")
            if name not in names or joint.get("type", "hinge") != "hinge":
                raise ValueError(
                    "Expected the seven Panda hinge joints on the grip-site chain."
                )
            arm_joints.append(name)
            axis = np.asarray(joint.get("axis", "0 0 1").split(), dtype=float)
            anchor = np.asarray(joint.get("pos", "0 0 0").split(), dtype=float)
            angle = qpos[:, names.index(name)] - float(joint.get("ref", 0))
            turned = rotation * Rotation.from_rotvec(
                angle[:, None] * (axis / np.linalg.norm(axis))
            )
            position += rotation.apply(anchor) - turned.apply(anchor)
            rotation = turned
    if arm_joints != names:
        raise ValueError("Incomplete Panda joint chain in the episode model XML.")
    return position, rotation


def controller_bounds(env: dict) -> tuple[np.ndarray, ...]:
    cfg = env["controller_configs"]
    if (
        env["robots"] not in (["Panda"], "Panda")
        or env["control_freq"] != 20
        or cfg["type"] != "OSC_POSE"
        or not cfg["control_delta"]
        or cfg["impedance_mode"] != "fixed"
        or cfg.get("position_limits") is not None
        or cfg.get("orientation_limits") is not None
    ):
        raise ValueError(
            "Expected the official 20 Hz Panda delta OSC_POSE controller with fixed impedance and no pose limits."
        )
    bounds = tuple(
        np.broadcast_to(np.asarray(cfg[k], dtype=float), (6,))
        for k in ("input_min", "input_max", "output_min", "output_max")
    )
    lo, hi, out_lo, out_hi = bounds
    if (
        not all(np.isfinite(bound).all() for bound in bounds)
        or np.any(lo >= hi)
        or np.any(out_lo >= out_hi)
    ):
        raise ValueError("Invalid OSC action scaling bounds.")
    return bounds


def read_episode(
    episode, bounds: tuple[np.ndarray, ...], convention: str
) -> dict | None:
    obs = episode["obs"]
    actions = episode["actions"][:]
    joints = obs["joint_states"][:]
    fingers = obs["gripper_states"][:]
    count = len(actions)
    if (
        actions.shape != (count, 7)
        or joints.shape != (count, 7)
        or episode["states"].ndim != 2
        or episode["states"].shape[0] != count
        or fingers.shape != (count, 2)
        or not all(np.isfinite(x).all() for x in (actions, fingers))
    ):
        raise ValueError(
            "Expected actions [T,7], simulator states [T,D], joint_states [T,7] and gripper_states [T,2]."
        )
    if not np.isin(actions[:, 6], [-1, 1]).all():
        raise ValueError(
            "Expected the official binary gripper commands (-1 open, +1 close)."
        )
    for key in ("agentview_rgb", "eye_in_hand_rgb"):
        images = obs[key]
        if (
            images.ndim != 4
            or images.shape[0] != count
            or images.shape[-1] != 3
            or images.dtype != np.uint8
        ):
            raise ValueError(f"Expected {key} to contain uint8 images [T,H,W,3].")
    lo, hi, out_lo, out_hi = bounds
    delta = out_lo + (np.clip(actions[:, :6], lo, hi) - lo) * (
        (out_hi - out_lo) / (hi - lo)
    )
    turning = np.flatnonzero(np.any(delta[:, 3:] != 0, axis=1))
    if not turning.size:
        return None
    first = int(turning[0])
    # OSC refreshes kinematics before setting a goal. LIBERO records joint
    # observations after stepping, so joints[t-1] is the input for action[t].
    position, site = grip_site_poses(
        episode.attrs["model_file"], episode["states"][0], joints
    )
    goals = (Rotation.from_rotvec(delta[turning, 3:]) * site[turning]).as_rotvec()
    # robosuite 1.4 keeps the last orientation goal on a zero rotation
    # command. Its goal before the first observable turn is unavailable.
    previous_goal = np.searchsorted(turning, np.arange(first, count), side="right") - 1
    state = np.column_stack((position[1:], site[1:].as_rotvec(), fingers)).astype(
        np.float32
    )
    target = np.column_stack(
        (
            position[first:-1] + delta[first:, :3],
            goals[previous_goal],
            (actions[first:, 6] + 1) / 2,
        )
    ).astype(np.float32)
    # Match the two camera conventions in the LIBERO deployment client.
    # OpenCV recordings use the opposite vertical direction from OpenGL.
    vertical = 1 if convention == "opengl" else -1
    # GEAR resamples the commanded pose trajectory at future timestamps.
    # Store goal[t] with the post-action frame at t so an anchor trains on goal[t+1].
    head = obs["agentview_rgb"][first:][:, ::-vertical, ::-1, ::-1]
    wrist = obs["eye_in_hand_rgb"][first:][:, ::vertical, :, ::-1]
    return {
        "steps": [
            {
                "observation": {
                    "state": state[first + i],
                    "image": head[i],
                    "wrist_image": wrist[i],
                },
                "action": action,
                "is_first": i == 0,
                "is_last": i == len(target) - 1,
            }
            for i, action in enumerate(target)
        ]
    }


def episodes(files: list[Path]):
    import h5py

    for path in files:
        with h5py.File(path, "r") as recording:
            data = recording["data"]
            instruction = json.loads(data.attrs["problem_info"])["language_instruction"]
            if not isinstance(instruction, str) or not instruction.strip():
                raise ValueError(f"Missing language instruction in {path.name}.")
            bounds = controller_bounds(json.loads(data.attrs["env_args"])["env_kwargs"])
            convention = data.attrs["macros_image_convention"]
            if isinstance(convention, bytes):
                convention = convention.decode()
            if convention not in ("opengl", "opencv"):
                raise ValueError(
                    f"Unknown image convention in {path.name}: {convention!r}"
                )
            skipped = 0
            for name in sorted(data, key=lambda key: int(key.removeprefix("demo_"))):
                try:
                    episode = read_episode(data[name], bounds, convention)
                except (KeyError, ValueError) as error:
                    raise ValueError(f"{path.name}/{name}: {error}") from error
                if episode is None:
                    skipped += 1
                    continue
                key = f"{path.stem}/{name}"
                yield (
                    key,
                    {"episode_id": key, "language_instruction": instruction, **episode},
                )
            if skipped:
                print(
                    f"{path.name}: skipped {skipped} episodes without an observable orientation target.",
                    flush=True,
                )


def convert(source: Path, output: Path, suites: tuple[str, ...]) -> None:
    import tensorflow_datasets as tfds

    inputs = {suite: sorted((source / suite).glob("*_demo.hdf5")) for suite in suites}
    for suite, files in inputs.items():
        if not files:
            raise FileNotFoundError(
                f"No official *_demo.hdf5 files in {source / suite}."
            )
        if (output / suite / "1.0.0").exists():
            raise FileExistsError(
                f"{output / suite / '1.0.0'} already exists. Select another --output-dir or --suite."
            )
    obs = {
        "state": tfds.features.Tensor(shape=(8,), dtype=np.float32),
        "image": tfds.features.Image(),
        "wrist_image": tfds.features.Image(),
    }
    features = tfds.features.FeaturesDict(
        {
            "episode_id": tfds.features.Text(),
            "language_instruction": tfds.features.Text(),
            "steps": tfds.features.Dataset(
                {
                    "observation": obs,
                    "action": tfds.features.Tensor(shape=(7,), dtype=np.float32),
                    "is_first": np.bool_,
                    "is_last": np.bool_,
                }
            ),
        }
    )
    for suite, files in inputs.items():
        destination = output / suite / "1.0.0"
        destination.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=output.parent, prefix=f".{suite}-") as work:
            builder = tfds.dataset_builders.AdhocBuilder(
                name=suite,
                version="1.0.0",
                data_dir=work,
                features=features,
                split_datasets={"train": episodes(files)},
            )
            builder.download_and_prepare(
                download_config=tfds.download.DownloadConfig(try_download_gcs=False)
            )
            Path(str(builder.data_path)).rename(destination)
            print(
                f"{suite}: {builder.info.splits['train'].num_examples} episodes in {destination}",
                flush=True,
            )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "demonstrations",
        type=Path,
        help="Directory containing the official LIBERO suite folders.",
    )
    parser.add_argument(
        "--suite",
        action="append",
        choices=LIBERO_SUBSETS,
        help="Convert this suite (repeatable). Defaults to all five.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/libero_abs_rlds"))
    args = parser.parse_args()
    convert(
        args.demonstrations,
        args.output_dir,
        tuple(dict.fromkeys(args.suite or LIBERO_SUBSETS)),
    )


if __name__ == "__main__":
    main()
