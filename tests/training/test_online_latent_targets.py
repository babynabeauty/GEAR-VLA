from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import IterableDataset

from gear_vla.models.action_tokenizer.latent_action_tokenizer import (
    LatentActionTokenConfig,
)
from gear_vla.models.gear_vla_config import GearVLAConfig
from gear_vla.policies.sppro_policy import SPPROPolicyConfig
from gear_vla.shared.types import Observation, TrainingTargets
from gear_vla.training.config import (
    DataConfig,
    DataLoaderConfig,
    OptimizerConfig,
    RldsSourceConfig,
    TrainableModulesConfig,
    TrainConfig,
    WeightLoaderConfig,
)
from gear_vla.training.data_loader import create_data_loader
from gear_vla.training.online_latent_targets import (
    OnlineLatentActionTargetEncoder,
)


class _FakeLapaTokenizer(torch.nn.Module):
    config = LatentActionTokenConfig(
        codec="lapa_dual",
        codebook_size=32,
        codebook_groups=1,
        codebook_size_per_group=32,
        frame_count=2,
        codes_per_transition=8,
        fps=5.0,
        frame_stride=4,
    )

    def extract_ids(
        self,
        videos: torch.Tensor,
        *,
        frame_valid_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        batch_size = videos.shape[0]
        ids = torch.arange(8, device=videos.device).expand(batch_size, -1)
        valid = frame_valid_mask.all(dim=1, keepdim=True).expand(-1, 8)
        return {
            "latent_action_ids": ids.reshape(batch_size, 1, 8),
            "latent_action_id_mask": valid.reshape(batch_size, 1, 8),
        }


def _norm_stats(action_horizon: int) -> dict:
    return {
        "proprio": {"q01": [-1.0] * 20, "q99": [1.0] * 20},
        "action": {
            "q01": [[-1.0] * 20 for _ in range(action_horizon)],
            "q99": [[1.0] * 20 for _ in range(action_horizon)],
        },
    }


class _InMemoryRldsDataset(IterableDataset):
    def __init__(self, record: dict) -> None:
        self.record = record

    def __iter__(self):
        yield self.record

    def set_epoch(self, epoch: int) -> None:
        del epoch


def test_data_loader_builds_online_lapa_slots_and_video(
    tmp_path: Path,
    monkeypatch,
) -> None:
    video = np.stack(
        (
            np.zeros((4, 4, 3), dtype=np.uint8),
            np.full((4, 4, 3), 255, dtype=np.uint8),
        )
    )
    record = {
        "observation": {
            "state": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            "images": {"cam_head": video[0].tolist()},
            "prompt": "pick",
        },
        "targets": {
            "actions": np.zeros((2, 20)).tolist(),
            "action_mask": np.ones((2, 20), dtype=bool).tolist(),
            "latent_action_video": video.tolist(),
            "latent_action_frame_mask": [True, True],
        },
    }
    monkeypatch.setattr(
        "gear_vla.training.data_loader.create_rlds_dataset",
        lambda *args, **kwargs: _InMemoryRldsDataset(record),
    )
    tokenizer_path = tmp_path / "dual.ckpt"
    tokenizer_path.touch()
    robot = SPPROPolicyConfig(image_size=4, action_horizon=2)
    model = GearVLAConfig(
        architecture="debug",
        action_horizon=2,
        latent_action_tokens=_FakeLapaTokenizer.config,
    )
    config = TrainConfig(
        name="online-target-data",
        stage="state_projector_alignment",
        model=model,
        data=DataConfig(
            source=RldsSourceConfig(
                path=tmp_path,
                adapter="my_robot",
                adapter_modules=("gear_vla.examples.minimal_rlds_adapter",),
                action_frequency_hz=30.0,
            ),
            robot=robot,
            norm_stats=_norm_stats(2),
            latent_action_target_source="online",
            latent_action_tokenizer_path=tokenizer_path,
            loader=DataLoaderConfig(shuffle=False),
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

    batch = next(
        iter(
            create_data_loader(config)
        )
    )

    assert batch.targets.latent_action_ids.tolist() == [[[0] * 8]]
    assert batch.targets.latent_action_mask.tolist() == [[[True] * 8]]
    assert batch.targets.latent_action_video.shape == (1, 2, 3, 4, 4)
    torch.testing.assert_close(
        batch.targets.latent_action_video[:, 1].mean(),
        torch.tensor(1.0),
    )
    assert batch.targets.latent_action_frame_mask.tolist() == [[True, True]]


def test_online_lapa_ids_replace_teacher_forced_slots() -> None:
    encoder = OnlineLatentActionTargetEncoder.__new__(
        OnlineLatentActionTargetEncoder
    )
    encoder.tokenizer = _FakeLapaTokenizer()
    encoder.raw_to_tokenizer_id = torch.arange(32, dtype=torch.long) + 100
    encoder.metadata = {"target_source": "online"}
    positions = torch.arange(2, 10).expand(2, -1)
    input_ids = torch.zeros(2, 12, dtype=torch.long)
    labels = torch.full((2, 12), -100, dtype=torch.long)
    observation = Observation(
        images={"head": torch.zeros(2, 3, 4, 4)},
        image_masks={"head": torch.ones(2, dtype=torch.bool)},
        state=torch.zeros(2, 1, 20),
        tokenized_prompt=input_ids,
        prompt_mask=torch.ones_like(input_ids, dtype=torch.bool),
        state_projector_id=torch.zeros(2, dtype=torch.long),
        model_inputs={
            "labels": labels,
            "latent_action_id_token_positions": positions,
            "latent_action_id_token_mask": torch.ones(2, 8, dtype=torch.bool),
            "latent_action_id_token_label_mask": torch.zeros(
                2, 12, dtype=torch.bool
            ),
            "token_span_info": {
                "latent_action": {
                    "positions": positions,
                    "mask": torch.ones(2, 8, dtype=torch.bool),
                }
            },
        },
    )
    targets = TrainingTargets(
        actions=torch.zeros(2, 2, 20),
        action_mask=torch.ones(2, 2, 20, dtype=torch.bool),
        latent_action_ids=torch.zeros(2, 1, 8, dtype=torch.long),
        latent_action_mask=torch.ones(2, 1, 8, dtype=torch.bool),
        latent_action_video=torch.rand(2, 2, 3, 4, 4),
        latent_action_frame_mask=torch.tensor(
            [[True, True], [True, False]], dtype=torch.bool
        ),
    )

    prepared_observation, prepared_targets = encoder.prepare_batch(
        observation,
        targets,
    )

    expected_tokens = (torch.arange(8) + 100).expand(2, -1)
    assert torch.equal(
        prepared_observation.tokenized_prompt.gather(1, positions),
        expected_tokens,
    )
    prepared_labels = prepared_observation.model_inputs["labels"]
    assert torch.equal(prepared_labels[0].gather(0, positions[0]), expected_tokens[0])
    assert prepared_labels[1].gather(0, positions[1]).eq(-100).all()
    assert prepared_targets.latent_action_ids.tolist() == [
        [list(range(8))],
        [list(range(8))],
    ]
    assert prepared_targets.latent_action_mask[0].all()
    assert not prepared_targets.latent_action_mask[1].any()
