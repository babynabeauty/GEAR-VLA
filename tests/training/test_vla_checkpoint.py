from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from gear_vla.models import checkpoint as checkpoint_module
from gear_vla.models.checkpoint import (
    VLA_CHECKPOINT_FORMAT,
    VLA_CHECKPOINT_VERSION,
    VlaCheckpoint,
    build_checkpoint_header,
    validate_checkpoint_header,
)
from gear_vla.models.gear_vla_config import (
    GEAR_VLA_STATE_PROJECTOR_NAMES,
    IFLYBOT_STATE_PROJECTOR_NAMES,
    ExecutionPlan,
    GearVLAConfig,
    ObjectiveConfig,
)
from gear_vla.models.gear_vla import GearVLA
from gear_vla.models.model import create_model
from gear_vla.models.state_projector import GearStateProjector
from gear_vla.training.checkpoints import load_initial_weights, save_model_checkpoint
from gear_vla.training.config import WeightLoaderConfig


def _norm_stats() -> dict:
    return {
        "proprio": {"q01": [-1.0] * 20, "q99": [1.0] * 20},
        "action": {
            "q01": [[-1.0] * 20 for _ in range(2)],
            "q99": [[1.0] * 20 for _ in range(2)],
        },
    }


def test_model_checkpoint_uses_reference_sections_and_separate_norm(tmp_path: Path) -> None:
    config = GearVLAConfig(architecture="debug", action_horizon=2)
    source = create_model(config)
    source.action_scale.data.fill_(0.25)

    path = save_model_checkpoint(
        checkpoint_dir=tmp_path,
        step=7,
        model=source,
        model_config=config,
        norm_stats=_norm_stats(),
    )

    payload = torch.load(path, map_location="cpu", weights_only=True)
    assert set(payload) == {"contract", "model"}
    assert set(payload["model"]) == {"vlm", "action_head", "state_projector"}
    assert tuple(payload["model"]["action_head"]) == ("action_scale",)
    assert path.name == "step-000007.pt"
    assert (path.parent / "latest-checkpoint.pt").is_file()
    assert json.loads((tmp_path / "norm_stats.json").read_text()) == _norm_stats()

    target = create_model(config)
    VlaCheckpoint.open(path).load_into(target)

    torch.testing.assert_close(target.action_scale, source.action_scale)
    assert target.checkpoint_step == 7
    assert target.checkpoint_contract is not None
    assert target.checkpoint_contract["format"] == VLA_CHECKPOINT_FORMAT


def test_initial_weights_load_checkpoint_or_noop(tmp_path: Path) -> None:
    config = GearVLAConfig(architecture="debug", action_horizon=2)
    source = create_model(config)
    source.action_scale.data.fill_(0.25)
    path = save_model_checkpoint(
        checkpoint_dir=tmp_path,
        step=7,
        model=source,
        model_config=config,
        norm_stats=_norm_stats(),
    )
    target = create_model(config)

    load_initial_weights(target, WeightLoaderConfig(kind="none"))
    torch.testing.assert_close(target.action_scale, torch.ones_like(target.action_scale))

    load_initial_weights(
        target,
        WeightLoaderConfig(kind="vla_checkpoint", path=path),
    )
    torch.testing.assert_close(target.action_scale, source.action_scale)
    assert target.checkpoint_step == 7


def test_release_filename_and_legacy_weights(tmp_path: Path) -> None:
    config = GearVLAConfig(architecture="debug")
    model = create_model(config)
    options = dict(checkpoint_dir=tmp_path, step=7, model=model,
                   model_config=config, norm_stats=_norm_stats())
    step_path = save_model_checkpoint(**options)
    release_path = step_path.rename(step_path.with_name("model.pt"))
    assert VlaCheckpoint.open(release_path).step == 7

    legacy = step_path.with_name("step-000007-epoch-00-loss=inf.pt")
    VlaCheckpoint.save(
        legacy,
        contract={**build_checkpoint_header(), "format": "iflybot-vla-target-v3"},
        model_state=model.get_checkpoint_weights(),
    )
    target = create_model(config)
    VlaCheckpoint.open(legacy).load_into(target)
    assert target.checkpoint_step == 7
    torch.testing.assert_close(target.action_scale, model.action_scale)
    with pytest.raises(FileExistsError, match="already exists"):
        save_model_checkpoint(**options)


def test_checkpoint_loader_rejects_an_empty_directory(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Safetensors file or shard index"):
        VlaCheckpoint.open(tmp_path)


def test_checkpoint_loader_requires_all_reference_sections(tmp_path: Path) -> None:
    path = tmp_path / "step-000001.pt"
    torch.save(
        {
            "contract": build_checkpoint_header(),
            "model": {"vlm": {}, "action_head": {}},
        },
        path,
    )

    with pytest.raises(ValueError, match="missing model sections"):
        VlaCheckpoint.open(path)


def test_checkpoint_loader_rejects_extra_reference_sections(tmp_path: Path) -> None:
    path = tmp_path / "step-000001.pt"
    torch.save(
        {
            "contract": build_checkpoint_header(),
            "model": {
                "vlm": {},
                "action_head": {"action_scale": torch.ones(())},
                "state_projector": {},
                "optimizer": {},
            },
        },
        path,
    )

    with pytest.raises(ValueError, match="unsupported model sections"):
        VlaCheckpoint.open(path)


def test_checkpoint_open_uses_weights_only_mmap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = GearVLAConfig(architecture="debug")
    model = create_model(config)
    path = VlaCheckpoint.save(
        tmp_path / "step-000001.pt",
        contract=build_checkpoint_header(),
        model_state=model.get_checkpoint_weights(),
    ).path
    load_kwargs = []
    original_load = torch.load

    def recording_load(*args, **kwargs):
        load_kwargs.append(kwargs)
        return original_load(*args, **kwargs)

    monkeypatch.setattr(checkpoint_module.torch, "load", recording_load)

    VlaCheckpoint.open(path)

    assert load_kwargs == [
        {"map_location": "cpu", "weights_only": True, "mmap": True}
    ]


def test_checkpoint_save_does_not_publish_partial_file(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = GearVLAConfig(architecture="debug")
    model = create_model(config)
    target = tmp_path / "step-000001.pt"

    def fail_save(_payload, path) -> None:
        Path(path).write_bytes(b"partial")
        raise OSError("disk full")

    monkeypatch.setattr(checkpoint_module.torch, "save", fail_save)

    with pytest.raises(OSError, match="disk full"):
        VlaCheckpoint.save(
            target,
            contract=build_checkpoint_header(),
            model_state=model.get_checkpoint_weights(),
        )

    assert not target.exists()
    assert not list(tmp_path.glob(".*.tmp"))


def test_model_checkpoint_requires_matching_model_config(tmp_path: Path) -> None:
    model = create_model(GearVLAConfig(architecture="debug", action_horizon=2))

    with pytest.raises(ValueError, match="does not match model.config"):
        save_model_checkpoint(
            checkpoint_dir=tmp_path,
            step=1,
            model=model,
            model_config=GearVLAConfig(architecture="debug", action_horizon=3),
            norm_stats=_norm_stats(),
        )


def test_weight_loader_config_validates_checkpoint_paths(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="requires a .pt file"):
        WeightLoaderConfig(kind="vla_checkpoint", path=tmp_path).validate()
    with pytest.raises(ValueError, match="cannot define a path"):
        WeightLoaderConfig(kind="none", path=tmp_path).validate()


def test_checkpoint_contract_ignores_extra_metadata() -> None:
    contract = {**build_checkpoint_header(), "behavior": {"deprecated": True}}

    validate_checkpoint_header(contract)


def test_checkpoint_contract_rejects_old_versions() -> None:
    contract = {**build_checkpoint_header(), "version": 2}

    with pytest.raises(ValueError, match="Unsupported VLA checkpoint version"):
        validate_checkpoint_header(contract)


def test_debug_loader_rejects_extra_checkpoint_tensors(tmp_path: Path) -> None:
    config = GearVLAConfig(architecture="debug")
    model = create_model(config)
    state = model.get_checkpoint_weights()
    state["action_head"]["unused.weight"] = torch.ones(1)
    path = VlaCheckpoint.save(
        tmp_path / "step-000001.pt",
        contract=build_checkpoint_header(),
        model_state=state,
    ).path

    with pytest.raises(ValueError, match="must contain only action_scale"):
        VlaCheckpoint.open(path).load_into(model)


def test_debug_loader_rejects_missing_model_tensors(tmp_path: Path) -> None:
    config = GearVLAConfig(architecture="debug")
    path = VlaCheckpoint.save(
        tmp_path / "step-000001.pt",
        contract=build_checkpoint_header(),
        model_state={"vlm": {}, "action_head": {}, "state_projector": {}},
    ).path

    with pytest.raises(ValueError, match="action_scale"):
        VlaCheckpoint.open(path).load_into(create_model(config))


def test_full_model_allows_only_extra_projector_tensors() -> None:
    model = GearVLA(
        config=GearVLAConfig(architecture="debug"),
        backbone_adapter=SimpleNamespace(get_tokenizer=lambda: object()),
        backbone=nn.Linear(2, 2),
        state_projector=GearStateProjector(
            input_dim=4,
            hidden_dim=8,
            projector_names=("default",),
            latent_hidden_dim=6,
        ),
        action_expert=nn.Linear(2, 2),
    )
    weights = model.get_checkpoint_weights()
    weights["state_projector"]["unused.weight"] = torch.ones(1)

    model.load_checkpoint_weights(weights)

    weights = model.get_checkpoint_weights()
    weights["vlm"]["unused.weight"] = torch.ones(1)
    with pytest.raises(RuntimeError, match="Unexpected key"):
        model.load_checkpoint_weights(weights)


def test_iflybot_model_requires_reference_projector_bank() -> None:
    config = GearVLAConfig(
        architecture="iflybot_vlm",
        base_model_path="unused",
        state_projector_names=("libero_abs_union",),
        execution=ExecutionPlan(),
        objective=ObjectiveConfig(),
    )

    with pytest.raises(ValueError, match="fixed 13-branch"):
        config.validate()


def test_iflybot_model_requires_fixed_lapa_vocabulary() -> None:
    config = GearVLAConfig(
        architecture="iflybot_vlm",
        base_model_path="unused",
        enable_latent_action_tokens=True,
        state_projector_names=IFLYBOT_STATE_PROJECTOR_NAMES,
    )

    with pytest.raises(ValueError, match="fixed lapa_dual"):
        config.validate()


def test_new_contract_uses_current_reference_version() -> None:
    contract = build_checkpoint_header()

    assert contract["format"] == VLA_CHECKPOINT_FORMAT == "gear-vla-policy-v3"
    assert contract["version"] == VLA_CHECKPOINT_VERSION


def test_legacy_projector_names_keep_their_weight_indices() -> None:
    config = GearVLAConfig.from_mapping({
        "architecture": "iflybot_vlm", "base_model_path": "backbone",
        "state_projector_names": IFLYBOT_STATE_PROJECTOR_NAMES,
    })
    projector = GearStateProjector(
        input_dim=2, hidden_dim=2, projector_names=GEAR_VLA_STATE_PROJECTOR_NAMES,
    )
    assert config.architecture == "gear_vla_vlm"
    assert config.state_projector_names == GEAR_VLA_STATE_PROJECTOR_NAMES
    assert len(config.state_projector_names) == 13
    for index, names in enumerate(zip(IFLYBOT_STATE_PROJECTOR_NAMES, GEAR_VLA_STATE_PROJECTOR_NAMES)):
        for name in names:
            assert config.state_projector_index(name) == projector.projector_index(name) == index

    custom = GearVLAConfig(architecture="debug", state_projector_names=("sppro", "sppro_fold_v7"))
    assert custom.state_projector_index("sppro") == 0
    assert custom.state_projector_index("sppro_fold_v7") == 1
