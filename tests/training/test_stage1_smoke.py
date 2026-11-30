from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import IterableDataset

from gear_vla.models.checkpoint import VlaCheckpoint
from gear_vla.models.gear_vla_config import GearVLAConfig
from gear_vla.models.model import create_model
from gear_vla.policies.sppro_policy import SPPROPolicyConfig
from gear_vla.training.config import (
    DataConfig,
    DataLoaderConfig,
    OptimizerConfig,
    RldsSourceConfig,
    TrainConfig,
    TrackingConfig,
    TrainableModulesConfig,
    WeightLoaderConfig,
)
from gear_vla.training.checkpoints import save_model_checkpoint
from gear_vla.training.data_loader import create_data_loader
from gear_vla.training.trainer import create_trainer


def _norm_stats(action_horizon: int) -> dict:
    return {
        "proprio": {"q01": [-1.0] * 20, "q99": [1.0] * 20},
        "action": {
            "q01": [[-1.0] * 20 for _ in range(action_horizon)],
            "q99": [[1.0] * 20 for _ in range(action_horizon)],
        },
    }


def _records(*, action_horizon: int) -> list[dict]:
    image = np.zeros((4, 4, 3), dtype=np.uint8).tolist()
    actions = np.zeros((action_horizon, 20), dtype=np.float32)
    record = {
        "observation": {
            "state": [0.25] * 8,
            "images": {"cam_head": image, "cam_left": image},
            "prompt": "pick",
        },
        "targets": {
            "actions": actions.tolist(),
            "action_mask": np.ones_like(actions, dtype=bool).tolist(),
            "fast_token_ids": [1, 2],
        },
    }
    return [record for _ in range(8)]


class _InMemoryRldsDataset(IterableDataset):
    def __init__(self, records: list[dict]) -> None:
        self.records = records

    def __iter__(self):
        return iter(self.records)

    def set_epoch(self, epoch: int) -> None:
        del epoch


def test_state_projector_alignment_trains_two_steps_and_loads_into_stage2(
    tmp_path: Path,
    monkeypatch,
) -> None:
    action_horizon = 2
    model_config = GearVLAConfig.from_mapping({
        "architecture": "debug",
        "action_horizon": action_horizon,
        "action_dim": 20,
        "state_dim": 20,
        "execution": {
            "run_vlm": True,
            "run_action_expert": True,
            "detach_action_condition": False,
        },
        "objective": {
            "text_ce_weight": 0.0,
            "fast_ce_weight": 0.0,
            "latent_action_ce_weight": 0.0,
            "flow_matching_weight": 1.0,
        },
    })
    base_model = create_model(model_config)
    base_model.action_scale.data.fill_(0.75)

    records = _records(action_horizon=action_horizon)
    monkeypatch.setattr(
        "gear_vla.training.data_loader.create_rlds_dataset",
        lambda *args, **kwargs: _InMemoryRldsDataset(records),
    )
    robot_config = SPPROPolicyConfig(image_size=4, action_horizon=action_horizon)
    norm_stats = _norm_stats(action_horizon)
    base_weights = save_model_checkpoint(
        checkpoint_dir=tmp_path / "pretrained",
        step=0,
        model=base_model,
        model_config=model_config,
        norm_stats=norm_stats,
    )
    config = TrainConfig(
        name="debug_stage1",
        stage="state_projector_alignment",
        model=model_config,
        data=DataConfig(
            source=RldsSourceConfig(
                path=tmp_path,
                adapter="my_robot",
                adapter_modules=("gear_vla.examples.minimal_rlds_adapter",),
                action_frequency_hz=30.0,
            ),
            robot=robot_config,
            norm_stats=norm_stats,
            loader=DataLoaderConfig(shuffle=False),
        ),
        weight_loader=WeightLoaderConfig(kind="vla_checkpoint", path=base_weights),
        trainable_modules=TrainableModulesConfig(names=("action_scale",)),
        optimizer=OptimizerConfig(learning_rate=0.1),
        checkpoint_dir=tmp_path / "stage1",
        batch_size=1,
        num_train_steps=2,
        gradient_accumulation_steps=1,
        precision="float32",
        seed=11,
        tracking=TrackingConfig(
            backend="jsonl",
            log_dir=str(tmp_path / "logs"),
            log_interval=1,
        ),
    )
    data_loader = create_data_loader(config)
    model = create_model(config.model)
    trainer = create_trainer(config=config, model=model, data_loader=data_loader)

    public_config = json.dumps(config.to_tracking_dict())
    assert str(tmp_path) not in public_config
    tracking_config = trainer._tracking_config()
    assert tracking_config["checkpoint/source_format"] == "iflybot-vla-target-v3"
    assert tracking_config["checkpoint/source_version"] == 3
    assert model.action_scale.item() == 0.75
    result = trainer.train()

    assert result.global_step == 2
    assert result.checkpoint_path.is_file()
    assert model.action_scale.item() != 0.75
    records = [
        json.loads(line)
        for line in (tmp_path / "logs" / "debug_stage1" / "metrics.jsonl")
        .read_text()
        .splitlines()
    ]
    assert records[-1]["global_step"] == 2
    assert "stage1/state_feature_norm" in records[-1]
    assert "data/action_mask_ratio" in records[-1]
    assert "performance/forward_time_ms" in records[-1]
    assert "performance/backward_time_ms" in records[-1]
    assert (tmp_path / "logs" / "debug_stage1" / "media" / "step-00000000.json").is_file()
    run_config = json.loads(
        (tmp_path / "logs" / "debug_stage1" / "run_config.json").read_text()
    )
    assert run_config["model"]["architecture"] == "debug"
    assert run_config["data"]["source"]["adapter"] == "my_robot"
    assert run_config["runtime/world_size"] == 1
    assert run_config["model/trainable_parameters"] == 1
    stage2_model = create_model(model_config)
    VlaCheckpoint.open(result.checkpoint_path).load_into(stage2_model)
    torch.testing.assert_close(
        stage2_model.action_scale.detach().cpu(),
        model.action_scale.detach().cpu(),
    )
