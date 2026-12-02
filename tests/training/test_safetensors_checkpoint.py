from __future__ import annotations

import json

import pytest
import torch
from safetensors.torch import save_file

from gear_vla.models.checkpoint import VlaCheckpoint, build_checkpoint_header
from gear_vla.models.gear_vla_config import GearVLAConfig
from gear_vla.models.model import create_model
from gear_vla.policies.libero_policy import LiberoPolicyConfig
from gear_vla.policies.policy_config import PolicyConfig, resolve_policy_checkpoint_path
from gear_vla.policies.policy_factory import create_trained_policy
from gear_vla.shared.assets import file_sha256
from gear_vla.training.checkpoints import load_initial_weights
from gear_vla.training.config import WeightLoaderConfig
from scripts.serve_policy import _server_metadata


@pytest.mark.parametrize("sharded", [True, False])
def test_training_and_serving_open_released_weights(tmp_path, sharded):
    model_config = GearVLAConfig(architecture="debug")
    model = create_model(model_config)
    tensor = torch.full_like(model.action_scale, 0.25)
    key = "action_head.action_scale"
    contract = build_checkpoint_header(step=270000)
    if sharded:
        shard = tmp_path / "model-00001-of-00001.safetensors"
        save_file({key: tensor}, shard)
        selected = tmp_path / "model.safetensors.index.json"
        selected.write_text(json.dumps({
            "metadata": {
                "gear_vla_contract": contract,
                "shard_sha256": {shard.name: file_sha256(shard).removeprefix("sha256:")},
            },
            "weight_map": {key: shard.name},
        }))
        with pytest.raises(ValueError, match="open its directory"):
            VlaCheckpoint.open(shard)
    else:
        selected = tmp_path / "model.safetensors"
        save_file({key: tensor}, selected, metadata={"gear_vla_contract": json.dumps(contract)})

    loader = WeightLoaderConfig(kind="vla_checkpoint", path=tmp_path)
    loader.validate()
    load_initial_weights(model, loader)
    torch.testing.assert_close(model.action_scale, tensor)
    norm = tmp_path / "norm_stats.json"
    norm.write_text(json.dumps({
        "proprio": {"q01": [-1.0] * 20, "q99": [1.0] * 20},
        "action": {"q01": [[-1.0] * 20] * 30, "q99": [[1.0] * 20] * 30},
    }))
    config = PolicyConfig(
        model=model_config,
        robot=LiberoPolicyConfig(state_projector_name="default"),
        checkpoint_path=str(tmp_path),
        normalization_path=str(norm),
    )
    assert resolve_policy_checkpoint_path(config, selected) == selected
    policy = create_trained_policy(config=config)
    torch.testing.assert_close(policy.model.action_scale, tensor)
    metadata = _server_metadata(config, policy)
    assert metadata["checkpoint_step"] == 270000
    assert metadata["checkpoint_path"] == selected.name
    assert metadata["checkpoint_sha256"] == file_sha256(selected)


def test_index_validates_every_shard_and_its_tensor_names(tmp_path):
    weight_map, hashes = {}, {}
    tensor = torch.tensor([1], dtype=torch.bfloat16)
    for i, key in enumerate(("vlm.layer.weight", "action_head.scale", "state_projector.bias"), 1):
        shard = tmp_path / f"model-{i:05d}-of-00003.safetensors"
        save_file({key: tensor}, shard)
        weight_map[key] = shard.name
        hashes[shard.name] = file_sha256(shard).removeprefix("sha256:")
    index = tmp_path / "model.safetensors.index.json"
    metadata = {"gear_vla_contract": build_checkpoint_header(), "shard_sha256": hashes}

    def write_index():
        index.write_text(json.dumps({"metadata": metadata, "weight_map": weight_map}))

    write_index()
    loaded = VlaCheckpoint.open(tmp_path)
    for key in weight_map:
        section, name = key.split(".", 1)
        assert torch.equal(loaded.model_state[section][name], tensor)
    del loaded
    with shard.open("ab") as stream:
        stream.write(b"!")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        VlaCheckpoint.open(index)
    save_file({"state_projector.bias": tensor}, shard)
    del metadata["shard_sha256"]
    write_index()
    identity = VlaCheckpoint.open(index).sha256
    save_file({"state_projector.bias": tensor + 1}, shard)
    assert VlaCheckpoint.open(index).sha256 != identity
    save_file({"state_projector.other": tensor}, shard)
    with pytest.raises(ValueError, match="differ from the Safetensors index"):
        VlaCheckpoint.open(index)
    weight_map["state_projector.bias"] = "../model.safetensors"
    write_index()
    with pytest.raises(ValueError, match="Invalid local"):
        VlaCheckpoint.open(index)
