"""Convert one NPZ recording per single-arm demonstration to TFDS/RLDS."""

import argparse
from pathlib import Path

import numpy as np


def read_episode(path: Path) -> dict:
    with np.load(path, allow_pickle=False) as recording:
        fields = ("eef_pose", "gripper_open", "joint_position", "image", "wrist_image")
        observations = {key: recording[key] for key in fields}
        instruction = recording["language_instruction"]
    if instruction.shape != () or instruction.dtype.kind not in {"U", "S"}:
        raise ValueError(f"{path.name} requires a UTF-8 instruction per episode.")
    if any(value.ndim == 0 for value in observations.values()):
        raise ValueError(f"{path.name} requires a time dimension on every observation field.")
    count = len(observations["eef_pose"])
    if not count or any(len(value) != count for value in observations.values()):
        raise ValueError(f"{path.name} requires the same nonzero frame count for all fields.")
    for key in ("image", "wrist_image"):
        frames = observations[key]
        if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype != np.uint8:
            raise ValueError(f"{path.name}: {key} must contain uint8 RGB frames [T, H, W, 3].")
    for key, shape in (("eef_pose", (4, 4)), ("gripper_open", ()), ("joint_position", (7,))):
        if observations[key].shape[1:] != shape:
            raise ValueError(f"{path.name}: expected per-step shape {shape} for {key}.")
        observations[key] = observations[key].astype(np.float32, copy=False)
    return {
        "language_instruction": instruction.item(),
        "steps": [
            {
                "is_first": index == 0,
                "is_last": index == count - 1,
                "observation": {key: values[index] for key, values in observations.items()},
            }
            for index in range(count)
        ],
    }


def main(*, dataset_name: str = "my_robot", default_output_dir: Path = Path("data")) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recordings", type=Path, help="Directory with one .npz per episode.")
    parser.add_argument("--output-dir", type=Path, default=default_output_dir, help="TFDS data root.")
    parser.add_argument("--dataset-name", default=dataset_name, help="Dataset directory name within the TFDS root.")
    args = parser.parse_args()
    paths = sorted(args.recordings.glob("*.npz"))
    if not paths:
        parser.error(f"No .npz recordings in {args.recordings}")

    import tensorflow_datasets as tfds

    obs = {
        "eef_pose": tfds.features.Tensor(shape=(4, 4), dtype=np.float32),
        "gripper_open": np.float32,
        "joint_position": tfds.features.Tensor(shape=(7,), dtype=np.float32),
        "image": tfds.features.Image(),
        "wrist_image": tfds.features.Image(),
    }
    features = tfds.features.FeaturesDict({
        "language_instruction": tfds.features.Text(),
        "steps": tfds.features.Dataset({
            "is_first": np.bool_,
            "is_last": np.bool_,
            "observation": obs,
        }),
    })
    builder = tfds.dataset_builders.AdhocBuilder(
        name=args.dataset_name,
        version="1.0.0",
        data_dir=args.output_dir,
        features=features,
        split_datasets={"train": ((p.stem, read_episode(p)) for p in paths)},
    )
    if (builder.data_path / "dataset_info.json").exists():
        parser.error(f"A dataset already exists at {builder.data_path}. Use a new --output-dir for a new export.")
    builder.download_and_prepare(download_config=tfds.download.DownloadConfig(try_download_gcs=False))
    print(builder.data_path)


if __name__ == "__main__":
    main()
