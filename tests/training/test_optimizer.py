from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gear_vla.models.gear_vla_config import GearVLAConfig
from gear_vla.training.checkpoints import CheckpointManager
from gear_vla.training.config import OptimizerConfig
from gear_vla.training.optimizer import create_optimizer, create_scheduler
from gear_vla.training.trainer import _select_parameters


class _Backbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.mlp1 = nn.Linear(3, 3)
        self.geometry_norm = nn.LayerNorm(3)
        self.language_model = nn.Linear(3, 3)


class _Model(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.backbone = _Backbone()
        self.action = nn.Module()
        self.action.expert = nn.Linear(3, 3)

    @property
    def action_expert(self) -> nn.Module:
        return self.action.expert


def _group_for(optimizer: torch.optim.Optimizer, parameter: nn.Parameter) -> dict:
    return next(
        group for group in optimizer.param_groups if any(candidate is parameter for candidate in group["params"])
    )


def _create_stage2_optimizer(
    model: _Model,
    config: OptimizerConfig,
) -> torch.optim.Optimizer:
    _select_parameters(
        model,
        GearVLAConfig(architecture="debug"),
        (
            "backbone.language_model",
            "backbone.geometry_connector",
            "action.expert",
        ),
    )
    wrapped = nn.Module()
    wrapped.add_module("module", model)
    return create_optimizer(wrapped, config)


def test_pretrain_stage2_groups_match_borrowed_core_contract() -> None:
    model = _Model()
    config = OptimizerConfig(
        learning_rate=2e-5,
        weight_decay=0.1,
        mode="pretrain_stage_2",
    )

    optimizer = _create_stage2_optimizer(model, config)

    assert len(optimizer.param_groups) == 4
    language_group = _group_for(optimizer, model.backbone.language_model.weight)
    assert language_group["lr"] == pytest.approx(2e-6)
    assert language_group["weight_decay"] == pytest.approx(0.1)
    # Geometry connector parameters are no-decay even when they are matrices.
    assert _group_for(optimizer, model.backbone.mlp1.weight) is optimizer.param_groups[1]
    assert _group_for(optimizer, model.backbone.geometry_norm.weight) is optimizer.param_groups[1]
    assert _group_for(optimizer, model.action_expert.weight) is optimizer.param_groups[2]
    assert _group_for(optimizer, model.action_expert.bias) is optimizer.param_groups[3]
    assert _group_for(optimizer, model.action_expert.weight)["lr"] == pytest.approx(2e-5)


def test_pretrain_stage2_scheduler_warms_only_vlm_groups() -> None:
    model = _Model()
    config = OptimizerConfig(
        learning_rate=2e-5,
        warmup_steps=4,
        mode="pretrain_stage_2",
    )
    optimizer = _create_stage2_optimizer(model, config)
    scheduler = create_scheduler(optimizer, config, num_train_steps=20)

    assert [group["lr"] for group in optimizer.param_groups] == pytest.approx([0.0, 0.0, 2e-5, 2e-5])
    for expected in (0.25, 0.5, 0.75, 1.0):
        optimizer.step()
        scheduler.step()
        assert [group["lr"] for group in optimizer.param_groups] == pytest.approx(
            [2e-6 * expected, 2e-6 * expected, 2e-5, 2e-5]
        )


def test_pretrain_stage2_requires_trainable_action_expert_parameters() -> None:
    model = nn.Linear(3, 3)
    with pytest.raises(ValueError, match="action.expert"):
        create_optimizer(
            model,
            OptimizerConfig(learning_rate=1e-3, mode="pretrain_stage_2"),
        )


def test_optimizer_mode_is_validated() -> None:
    with pytest.raises(ValueError, match="optimizer.mode"):
        OptimizerConfig(learning_rate=1e-3, mode="other").validate()
    with pytest.raises(ValueError, match="scheduler=constant"):
        OptimizerConfig(
            learning_rate=1e-3,
            mode="pretrain_stage_2",
            scheduler="linear",
        ).validate()


def test_optimizer_mode_is_recorded_in_training_checkpoint_state(tmp_path) -> None:
    model = nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    manager = CheckpointManager(
        output_dir=tmp_path,
        stage="full_policy_finetuning",
        model=model,
        model_config=GearVLAConfig(architecture="debug"),
        norm_stats={},
        optimizer=optimizer,
        scheduler=scheduler,
        parallel_runtime=SimpleNamespace(resume_contract={"strategy": "ddp", "world_size": 1}),
        optimizer_mode="pretrain_stage_2",
    )

    state = manager._training_state(
        global_step=1,
        optimizer_step=1,
        trainer_state={},
        rng_states=[],
        accelerator_state_dir=None,
    )

    assert state["optimizer_mode"] == "pretrain_stage_2"
    expected_config = manager.model_config.to_dict()
    del expected_config["base_model_path"]
    assert state["model_config"] == expected_config
