from __future__ import annotations

from pathlib import Path
from typing import Any, Iterable, Mapping

import numpy as np

from gear_vla.datasets.eef import AbsoluteEEFSequence, EEFArmSequence
from gear_vla.datasets.rlds import (
    RLDSDatasetSpec,
    RLDSObservation,
    register_rlds_dataset_adapter,
)
from gear_vla.models.gear_vla_config import GearVLAConfig
from gear_vla.policies.sppro_policy import SPPROPolicyConfig
from gear_vla.training.config import (
    DataConfig,
    DataLoaderConfig,
    OptimizerConfig,
    RldsSourceConfig,
    TrainConfig,
    TrainableModulesConfig,
    WeightLoaderConfig,
)
from gear_vla.training.data_loader import create_data_loader


class _Tensor:
    def __init__(self, value: Any) -> None:
        self.value = value

    def numpy(self) -> Any:
        return self.value


class _FakeRldsStorage:
    def __init__(self, root: Path, **_: Any) -> None:
        self.source_root = root

    def discover_parts(self) -> tuple[Path, ...]:
        return (self.source_root / "part-a",)

    def part_key(self, part: Path) -> str:
        return part.relative_to(self.source_root).as_posix()

    def open_enumerated_part(
        self,
        part: Path,
        *,
        shard_index: int = 0,
        shard_count: int = 1,
        shuffle_files: bool = False,
        shuffle_seed: int | None = None,
    ) -> tuple[int, Iterable[Any]]:
        assert shuffle_seed in (None, 0)
        assert (shard_index, shard_count, shuffle_files) == (0, 1, False)
        assert part == self.discover_parts()[0]
        image = np.zeros((4, 4, 3), dtype=np.uint8)
        steps = [
            {
                "observation": {
                    "position": _Tensor([float(index) / 2.0, 0.0, 0.0]),
                    "image": _Tensor(image + index),
                },
            }
            for index in range(4)
        ]
        return 1, [
            (
                _Tensor(0),
                {
                    "language_instruction": _Tensor(b"move the arm"),
                    "steps": steps,
                },
            )
        ]


class _RuntimeAdapter:
    spec = RLDSDatasetSpec(
        name="test_runtime_rlds",
        dataset_name="runtime_robot",
        robot_kind="sppro",
        primary_camera="cam_head",
        schema_version="1",
    )

    def decode_eef_episode(
        self,
        *,
        episode_id: str,
        episode_metadata: Mapping[str, Any],
        steps: Iterable[Mapping[str, Any]],
    ) -> AbsoluteEEFSequence:
        del episode_metadata
        positions = np.asarray(
            [step["observation"]["position"].numpy() for step in steps],
            dtype=np.float32,
        )
        frame_count = len(positions)
        return AbsoluteEEFSequence(
            episode_id=episode_id,
            step_ids=np.arange(frame_count, dtype=np.int64),
            left=EEFArmSequence(
                positions=positions,
                rotations=np.broadcast_to(
                    np.eye(3, dtype=np.float32),
                    (frame_count, 3, 3),
                ).copy(),
                gripper_open=np.ones(frame_count, dtype=np.float32),
            ),
            right=None,
            camera_valid_mask=(True, False, False),
        )

    def decode_observation(
        self,
        *,
        episode_metadata: Mapping[str, Any],
        step: Mapping[str, Any],
    ) -> RLDSObservation:
        prompt = episode_metadata["language_instruction"].numpy().decode(
            "utf-8"
        )
        return RLDSObservation(
            images={"cam_head": step["observation"]["image"].numpy()},
            prompt=prompt,
        )


def test_create_data_loader_converts_rlds_episodes_online(
    tmp_path: Path,
    monkeypatch: Any,
) -> None:
    adapter = _RuntimeAdapter()
    register_rlds_dataset_adapter(adapter)
    monkeypatch.setattr(
        "gear_vla.datasets.rlds.RldsStorage",
        _FakeRldsStorage,
    )
    stats = {
        "proprio": {"q01": [-2.0] * 20, "q99": [2.0] * 20},
        "projector_state": {"q01": [-2.0] * 34, "q99": [2.0] * 34},
        "action": {
            "q01": [[-2.0] * 20 for _ in range(2)],
            "q99": [[2.0] * 20 for _ in range(2)],
        },
    }
    robot = SPPROPolicyConfig(
        image_size=4,
        is_bimanual=False,
        action_horizon=2,
        state_projector_input_dim=34,
    )
    config = TrainConfig(
        name="rlds-loader-test",
        stage="full_policy_finetuning",
        model=GearVLAConfig(architecture="debug", action_horizon=2),
        data=DataConfig(
            source=RldsSourceConfig(
                path=tmp_path,
                adapter=adapter.spec.name,
                action_frequency_hz=30.0,
                video_frequency_hz=20.0,
            ),
            robot=robot,
            norm_stats=stats,
            loader=DataLoaderConfig(shuffle=False, num_workers=0),
        ),
        weight_loader=WeightLoaderConfig(kind="none"),
        trainable_modules=TrainableModulesConfig(names=("action_scale",)),
        optimizer=OptimizerConfig(learning_rate=1e-3),
        checkpoint_dir=tmp_path / "checkpoints",
        batch_size=1,
        num_train_steps=1,
        gradient_accumulation_steps=1,
        precision="float32",
        seed=0,
    )

    batches = list(create_data_loader(config))

    assert len(batches) == 4
    assert batches[0].observation.state.shape == (1, 1, 34)
    assert batches[0].targets.actions.shape == (1, 2, 20)
    assert batches[0].targets.action_mask[..., :10].all()
    assert not batches[0].targets.action_mask[..., 10:].any()
