from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from gear_vla.models.gear_vla_config import GearVLAConfig
from gear_vla.policies.libero_policy import LiberoPolicyConfig
from gear_vla.policies.policy_config import PolicyConfig
from gear_vla.shared.assets import content_hash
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
