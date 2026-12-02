from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from gear_vla.models.checkpoint import VlaCheckpoint, build_checkpoint_header
from gear_vla.models.gear_vla_config import GearVLAConfig
from gear_vla.models.model import create_model
from gear_vla.policies.libero_policy import LiberoPolicyConfig
from gear_vla.policies.policy_config import PolicyConfig
from gear_vla.shared.assets import content_hash, file_sha256
from gear_vla.training.checkpoints import save_model_checkpoint
from scripts import serve_policy
from scripts.serve_policy import _normalization_artifact_hash, _server_metadata


def _write_canonical_norm(path: Path) -> str:
    artifact = {
        "format": "gear-vla-canonical-norm-v2",
        "statistics": {
            "proprio": {"q01": [-1.0] * 20, "q99": [1.0] * 20},
            "action": {
                "q01": [[-1.0] * 20 for _ in range(30)],
                "q99": [[1.0] * 20 for _ in range(30)],
            },
        },
    }
    artifact_hash = content_hash(artifact)
    artifact["artifact_hash"] = artifact_hash
    path.write_text(json.dumps(artifact), encoding="utf-8")
    return artifact_hash


def test_server_metadata_uses_loaded_checkpoint_and_normalization_contracts(
    tmp_path: Path,
) -> None:
    norm_path = tmp_path / "norm.json"
    norm_hash = _write_canonical_norm(norm_path)
    config = PolicyConfig(
        model=GearVLAConfig(architecture="debug"),
        robot=LiberoPolicyConfig(state_projector_name="default"),
        normalization_path=str(norm_path),
        num_steps=7,
    )
    policy = SimpleNamespace(
        model=SimpleNamespace(
            checkpoint_contract={
                "format": "iflybot-vla-target-v3",
                "version": 3,
                "checkpoint_semantics": "weight_only_warm_start",
            },
            checkpoint_step=10_000,
        )
    )

    metadata = _server_metadata(config, policy)

    assert metadata["checkpoint_format"] == "gear-vla-policy-v3"
    assert metadata["policy"] == "gear_vla_libero"
    assert metadata["checkpoint_version"] == 3
    assert metadata["checkpoint_semantics"] == "weight_only_warm_start"
    assert metadata["checkpoint_step"] == 10_000
    assert metadata["norm_artifact_hash"] == norm_hash
    assert metadata["request_format"] == "libero_eef_site_rmat6d_v1"
    assert metadata["dataset_name"] == "default"
    assert metadata["control_frequency_hz"] == 30
    assert metadata["denoise_steps"] == 7


def test_server_metadata_records_checkpoint_identity(
    tmp_path: Path,
) -> None:
    norm_path = tmp_path / "norm.json"
    _write_canonical_norm(norm_path)
    checkpoint_path = tmp_path / "step-000010.pt"
    checkpoint_path.write_bytes(b"checkpoint")
    config = PolicyConfig(
        model=GearVLAConfig(architecture="debug"),
        robot=LiberoPolicyConfig(state_projector_name="default"),
        normalization_path=str(norm_path),
    )
    policy = SimpleNamespace(
        model=SimpleNamespace(
            checkpoint_contract={
                "format": "iflybot-vla-target-v3",
                "version": 3,
                "checkpoint_semantics": "weight_only_warm_start",
            },
            checkpoint_path=checkpoint_path,
            checkpoint_step=10,
        )
    )

    metadata = _server_metadata(config, policy)

    assert metadata["checkpoint_path"] == checkpoint_path.name
    assert metadata["checkpoint_sha256"] == (
        "sha256:47320987f9a49d5b00119b960f247a956773f57543982b8bfcb6da5bb3afd9ef"
    )


def test_server_metadata_hashes_plain_explicit_normalization_json(
    tmp_path: Path,
) -> None:
    path = tmp_path / "norm.json"
    stats = {"action": {}, "proprio": {}}
    path.write_text(json.dumps(stats), encoding="utf-8")

    assert _normalization_artifact_hash(path) == content_hash(stats)


def test_server_metadata_rejects_a_model_without_checkpoint_contract(
    tmp_path: Path,
) -> None:
    norm_path = tmp_path / "norm.json"
    _write_canonical_norm(norm_path)
    config = PolicyConfig(
        model=GearVLAConfig(architecture="debug"),
        robot=LiberoPolicyConfig(state_projector_name="default"),
        normalization_path=str(norm_path),
    )

    with pytest.raises(TypeError, match="checkpoint contract"):
        _server_metadata(config, SimpleNamespace(model=SimpleNamespace()))


def test_serve_training_run_uses_saved_statistics_and_selected_weights(
    tmp_path, monkeypatch, capsys
):
    (tmp_path / "pyproject.toml").touch()
    config_path = tmp_path / "policy.yaml"
    config_path.write_text(
        "model: {architecture: debug}\nrobot: {kind: libero}\nnormalization_path: preset.json\n",
        encoding="utf-8",
    )
    preset_path = tmp_path / "preset.json"
    preset_hash = _write_canonical_norm(preset_path)
    stats = json.loads(preset_path.read_text(encoding="utf-8"))["statistics"]
    stats["proprio"]["q01"][0] = -2.0
    run = tmp_path / "training run"
    model = create_model(GearVLAConfig(architecture="debug"))
    for step in (5000, 6000):
        stats["proprio"]["q01"][0] = -step / 1000
        save_model_checkpoint(
            checkpoint_dir=run, step=step, model=model, model_config=model.config, norm_stats=stats, asset_id="libero"
        )

    servers = []
    monkeypatch.setattr(
        serve_policy.WebSocketPolicyServer, "serve_forever", lambda server: servers.append(server)
    )
    argv = ["serve_policy.py", "--config", str(config_path), "--run-dir", str(run)]
    for args, step in (
        ([], 6000),
        (["--step", "5000"], 5000),
    ):
        monkeypatch.setattr(sys, "argv", argv + args)
        serve_policy.main()
        server = servers[-1]
        assert server.metadata["checkpoint_step"] == step
        stats["proprio"]["q01"][0] = -step / 1000
        assert server.metadata["checkpoint_sha256"] == file_sha256(run / str(step) / "model.safetensors")
        assert server.metadata["norm_artifact_hash"] == content_hash(stats)
        assert server.policy.inputs.norm_stats == server.policy.outputs.norm_stats == stats

    monkeypatch.setattr(sys, "argv", argv + ["--step", "4000"])
    with pytest.raises(SystemExit) as missing_step:
        serve_policy.main()
    assert missing_step.value.code == 2
    assert "4000" in capsys.readouterr().err

    (run / "6000/assets/libero/norm_stats.json").unlink()
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as missing_stats:
        serve_policy.main()
    assert missing_stats.value.code == 2
    assert "norm_stats.json" in capsys.readouterr().err

    checkpoint = run / "5000"
    monkeypatch.setattr(sys, "argv", ["serve_policy.py", "--config", str(config_path), "--checkpoint", str(checkpoint)])
    serve_policy.main()
    assert servers[-1].metadata["norm_artifact_hash"] == content_hash(stats)

    checkpoint = run / "checkpoints" / "step-005000.pt"
    VlaCheckpoint.save(checkpoint, contract=build_checkpoint_header(step=5000), model_state=model.get_checkpoint_weights())
    monkeypatch.setattr(
        sys, "argv", ["serve_policy.py", "--config", str(config_path), "--checkpoint", str(checkpoint)]
    )
    serve_policy.main()
    assert servers[-1].metadata["norm_artifact_hash"] == preset_hash

    legacy_run = tmp_path / "old run"
    legacy_file = legacy_run / "checkpoints/step-005000-epoch-00-loss=0.25.pt"
    legacy_file.parent.mkdir(parents=True)
    checkpoint.rename(legacy_file)
    (legacy_run / "norm_stats.json").write_text(json.dumps(stats), encoding="utf-8")
    monkeypatch.setattr(sys, "argv", ["serve_policy.py", "--config", str(config_path), "--run-dir", str(legacy_run), "--step", "5000"])
    serve_policy.main()
    assert servers[-1].metadata["checkpoint_step"] == 5000
    assert servers[-1].metadata["norm_artifact_hash"] == content_hash(stats)
