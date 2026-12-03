from __future__ import annotations

import json
import shutil
from dataclasses import replace

import numpy as np
import pytest
import torch
from torch.utils.data import IterableDataset

from gear_vla.models.checkpoint import VlaCheckpoint
from gear_vla.models.gear_vla_config import GearVLAConfig
from gear_vla.models.model import create_model
from gear_vla.policies.policy_config import PolicyConfig
from gear_vla.policies.policy_factory import create_trained_policy
from gear_vla.policies.sppro_policy import SPPROInputs, SPPROPolicyConfig
from gear_vla.training.checkpoints import checkpoint_state_dir, save_model_checkpoint
from gear_vla.training.config import (
    DataConfig,
    DataLoaderConfig,
    OptimizerConfig,
    RldsSourceConfig,
    TrackingConfig,
    TrainableModulesConfig,
    TrainConfig,
    WeightLoaderConfig,
    validate_config,
)
from gear_vla.training.data_loader import create_data_loader
from gear_vla.training.trainer import create_trainer
from scripts import train as train_script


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
    actions[..., 3] = 0.5
    actions[..., 7] = 0.5
    record = {
        "observation": {
            "state": [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
            "images": {"cam_head": image, "cam_left": image},
            "prompt": "pick",
        },
        "targets": {
            "actions": actions.tolist(),
            "action_mask": np.ones_like(actions, dtype=bool).tolist(),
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


@pytest.mark.parametrize("legacy_resume", [False, True])
def test_full_policy_finetuning_trains_two_steps_and_serves_checkpoint(
    tmp_path,
    monkeypatch,
    legacy_resume: bool,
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
    robot_config = SPPROPolicyConfig(image_size=4, action_horizon=action_horizon)
    norm_stats = _norm_stats(action_horizon)
    stage1_model = create_model(model_config)
    stage1_checkpoint = save_model_checkpoint(
        checkpoint_dir=tmp_path / "stage1",
        step=2,
        model=stage1_model,
        model_config=model_config,
        norm_stats=norm_stats,
    )
    training_records = _records(action_horizon=action_horizon)
    monkeypatch.setattr(
        "gear_vla.training.data_loader.create_rlds_dataset",
        lambda *args, **kwargs: _InMemoryRldsDataset(training_records),
    )
    config = TrainConfig(
        name="debug_stage2",
        stage="full_policy_finetuning",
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
            asset_id=None if legacy_resume else "my_robot",
            loader=DataLoaderConfig(shuffle=False),
        ),
        weight_loader=WeightLoaderConfig(
            kind="vla_checkpoint",
            path=stage1_checkpoint,
        ),
        trainable_modules=TrainableModulesConfig(names=("action_scale",)),
        optimizer=OptimizerConfig(learning_rate=0.1),
        checkpoint_dir=tmp_path / "stage2",
        batch_size=1,
        num_train_steps=2,
        gradient_accumulation_steps=2,
        precision="float32",
        seed=7,
        checkpoint_interval=1,
        tracking=TrackingConfig(
            backend="jsonl",
            log_dir=str(tmp_path / "logs"),
            log_interval=1,
        ),
    )
    invalid_rotation_config = replace(
        config,
        model=replace(model_config, rotation_aux_loss_weight=0.1),
        data=replace(
            config.data,
            robot=replace(robot_config, action_style="joint"),
        ),
    )
    with pytest.raises(ValueError, match="canonical 20D two-arm-slot rmat6d"):
        validate_config(invalid_rotation_config)
    data_loader = create_data_loader(config)
    model = create_model(config.model)
    trainer = create_trainer(config=config, model=model, data_loader=data_loader)

    result = trainer.train()

    assert result.global_step == 2
    assert result.checkpoint_path.is_file()
    asset_id = "sppro" if legacy_resume else "my_robot"
    assert (result.checkpoint_path.parent / "assets" / asset_id / "norm_stats.json").is_file()
    assert sorted(path.parent.name for path in config.checkpoint_dir.glob("*/model.safetensors")) == ["1", "2"]
    assert model.action_scale.item() != 1.0
    records = [
        json.loads(line)
        for line in (tmp_path / "logs" / "debug_stage2" / "metrics.jsonl")
        .read_text()
        .splitlines()
    ]
    assert records[-1]["global_step"] == 2
    monkeypatch.setattr(train_script, "get_config", lambda _: config)
    with pytest.raises(RuntimeError, match="--exp-name"):
        with train_script.training_run(config):
            pytest.fail("An existing run must be rejected before training.")
    experiment = train_script.load_train_config(["--config", "debug_stage2", "--exp-name", "trial2"])
    assert experiment.checkpoint_dir == config.checkpoint_dir / "trial2"
    with train_script.training_run(experiment):
        with pytest.raises(RuntimeError, match="Cannot start training"):
            with train_script.training_run(experiment):
                pytest.fail("Two trainers must not own the same output.")
    assert "stage2/action_target_norm" in records[-1]
    assert "stage2/action_mask_ratio" in records[-1]
    assert (tmp_path / "logs" / "debug_stage2" / "media" / "step-00000000.json").is_file()
    assert isinstance(data_loader.robot_inputs, SPPROInputs)
    policy = create_trained_policy(
        config=PolicyConfig(
            model=model_config,
            robot=robot_config,
            normalization_path=str(config.checkpoint_dir / "norm_stats.json"),
            asset_id="my_robot",
            allow_legacy_stats=legacy_resume,
            num_steps=2,
        ),
        checkpoint_path=result.checkpoint_path,
    )
    output = policy.infer({
        "state": np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]),
        "images": {
            "cam_head": np.zeros((4, 4, 3), dtype=np.uint8),
            "cam_left": np.zeros((4, 4, 3), dtype=np.uint8),
        },
        "prompt": "pick",
    })
    assert output["actions"].shape == (2, 7)

    resume_path = result.checkpoint_path
    if legacy_resume:
        loaded = VlaCheckpoint.open(resume_path)
        contract = dict(loaded.contract)
        del contract["global_step"]
        legacy_path = config.checkpoint_dir / "checkpoints/step-000002-epoch-00-loss=inf.pt"
        VlaCheckpoint.save(legacy_path, contract=contract, model_state=loaded.model_state)
        old_state = checkpoint_state_dir(legacy_path)
        old_state.mkdir()
        metadata = torch.load(resume_path.parent / "metadata.pt", weights_only=True)
        metadata["optimizer"] = torch.load(resume_path.parent / "optimizer.pt", weights_only=True)
        torch.save(metadata, old_state / "trainer_state.pt")
        shutil.copyfile(resume_path.parent / "tracker_state.json", old_state / "tracker_state.json")
        resume_path = legacy_path
    monkeypatch.setattr(train_script, "get_config", lambda _: config)
    resume_args = ["--resume-from", str(resume_path)] if legacy_resume else ["--resume-step", "2"]
    resumed_config = replace(
        train_script.load_train_config(["--config", "debug_stage2", *resume_args]),
        checkpoint_dir=tmp_path / "stage2-resumed",
        data=replace(config.data, asset_id="my_robot"),
        num_train_steps=3,
    )
    assert resumed_config.resume_from_checkpoint == resume_path
    resumed_loader = create_data_loader(resumed_config)
    resumed_model = create_model(resumed_config.model)
    resumed_trainer = create_trainer(
        config=resumed_config,
        model=resumed_model,
        data_loader=resumed_loader,
    )
    assert resumed_trainer.global_step == 2
    resumed_result = resumed_trainer.train()

    assert resumed_result.global_step == 3
    assert resumed_result.checkpoint_path == resumed_config.checkpoint_dir / "3/model.safetensors"
    assert (resumed_result.checkpoint_path.parent / "assets/my_robot/norm_stats.json").is_file()
    trainer_state = torch.load(
        checkpoint_state_dir(resumed_result.checkpoint_path) / "metadata.pt",
        weights_only=True,
    )["trainer_state"]
    assert trainer_state["per_rank"] == [
        {
                "action_tokens_seen": 12,
                "data_batch_index": 6,
            "data_epoch": 0,
            "samples_seen": 6,
            "skipped_steps": 0,
        }
    ]
    assert trainer_state["world_size"] == 1
    resumed_records = [
        json.loads(line)
        for line in (tmp_path / "logs" / "debug_stage2" / "metrics.jsonl")
        .read_text()
        .splitlines()
    ]
    assert resumed_records[-1]["trainer/samples_seen"] == 6
    assert len(list((tmp_path / "logs" / "debug_stage2" / "media").glob("*.json"))) == 1
