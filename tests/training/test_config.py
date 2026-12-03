from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml

from gear_vla.policies.sppro_policy import SPPROPolicyConfig
from gear_vla.shared.assets import content_hash
from gear_vla.shared.recipes import resolve_recipe
from gear_vla.training.config import DataConfig, RldsSourceConfig, get_config


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]
_MISSING = object()


def _write_norm_artifact(
    tmp_path: Path,
    *,
    field_path: tuple[str, ...] | None = None,
    value: Any = None,
) -> Path:
    artifact = {
        "format": "gear-vla-canonical-norm-v2",
        "dataset_name": "my_robot",
        "source_adapter": {"name": "my_robot", "schema_version": "1"},
        "contract": {
            "action_horizon": 2,
            "action_dim": 20,
            "projector_state_dim": 20,
            "control_reference": "anchored_relative",
            "rotation_representation": "rmat6d_grouped_column",
            "temporal": {
                "source_action_frequency_hz": 2.0,
                "target_action_frequency_hz": 30.0,
                "action_duration_seconds": 2.0 / 30.0,
                "tail_policy": "clamp_last_and_supervise",
                "window_alignment": "source_row_index",
            },
        },
        "statistics": {"action": {}, "proprio": {}},
    }
    if field_path is not None:
        target = artifact
        for field_name in field_path[:-1]:
            target = target[field_name]
        if value is _MISSING:
            target.pop(field_path[-1])
        else:
            target[field_path[-1]] = value
    artifact["artifact_hash"] = content_hash(artifact)
    path = tmp_path / "norm.json"
    path.write_text(json.dumps(artifact), encoding="utf-8")
    return path


def _write_debug_config(tmp_path: Path, norm_path: Path) -> Path:
    payload = yaml.safe_load((REPOSITORY_ROOT / "configs/stage1/debug_stage1.yaml").read_text(encoding="utf-8"))
    payload["data"]["norm_stats"] = str(norm_path)
    path = tmp_path / "train.yaml"
    path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    return path


def test_config_rejects_normalization_for_another_dataset(tmp_path: Path) -> None:
    norm_path = _write_norm_artifact(tmp_path, field_path=("dataset_name",), value="other_dataset")
    config_path = _write_debug_config(tmp_path, norm_path)

    with pytest.raises(ValueError, match="dataset_name"):
        get_config(config_path)


@pytest.mark.parametrize(
    ("field_path", "value"),
    [
        (("contract", "action_horizon"), 3),
        (("contract", "action_dim"), 10),
        (("contract", "projector_state_dim"), 34),
        (("contract", "control_reference"), "absolute"),
        (("contract", "rotation_representation"), "rmat6d"),
        (("contract", "temporal", "source_action_frequency_hz"), 20.0),
        (("contract", "temporal", "target_action_frequency_hz"), 20.0),
        (("contract", "temporal", "action_duration_seconds"), 1.0),
        (("contract", "temporal", "tail_policy"), "drop_incomplete"),
        (("contract", "temporal", "window_alignment"), "source_interval"),
        (("source_adapter", "name"), "other_adapter"),
        (("source_adapter", "schema_version"), "2"),
    ],
)
def test_config_rejects_mismatched_normalization_contract(
    tmp_path: Path,
    field_path: tuple[str, ...],
    value: Any,
) -> None:
    norm_path = _write_norm_artifact(tmp_path, field_path=field_path, value=value)
    config_path = _write_debug_config(tmp_path, norm_path)

    with pytest.raises(ValueError, match=r"\.".join(field_path)):
        get_config(config_path)


def test_config_rejects_incomplete_normalization_contract(tmp_path: Path) -> None:
    field_path = ("contract", "temporal", "tail_policy")
    norm_path = _write_norm_artifact(tmp_path, field_path=field_path, value=_MISSING)
    config_path = _write_debug_config(tmp_path, norm_path)

    with pytest.raises(ValueError, match=r"requires contract\.temporal\.tail_policy"):
        get_config(config_path)


@pytest.mark.parametrize("dataset_name", ["my_robot", "my_robot_rlds"])
def test_config_accepts_reference_tail_normalization_contract(tmp_path: Path, dataset_name: str) -> None:
    norm = _write_norm_artifact(tmp_path, field_path=("dataset_name",), value=dataset_name)
    config = get_config(_write_debug_config(tmp_path, norm))

    assert config.data.dataset_name == "my_robot"


def test_copied_template_uses_its_own_data_with_the_same_decoder(tmp_path: Path) -> None:
    norm = _write_norm_artifact(tmp_path)
    config_path = _write_debug_config(tmp_path, norm)
    payload = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    payload["data"]["asset_id"] = "panda"
    config_path.write_text(yaml.safe_dump(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="dataset_name"):
        get_config(config_path)
    _write_norm_artifact(tmp_path, field_path=("dataset_name",), value="panda")
    assert get_config(config_path).data.dataset_name == "panda"


def test_training_resolves_environment_normalization(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    norm_path = _write_norm_artifact(tmp_path)
    monkeypatch.setenv("GEAR_VLA_TEST_NORM", str(norm_path))
    config_path = _write_debug_config(tmp_path, norm_path)
    config_path.write_text(config_path.read_text().replace(str(norm_path), "${GEAR_VLA_TEST_NORM}"))

    assert get_config(config_path).data.dataset_name == "my_robot"


def test_config_accepts_reference_artifact_without_adapter_metadata(tmp_path: Path) -> None:
    norm_path = _write_norm_artifact(tmp_path, field_path=("source_adapter",), value=_MISSING)

    assert get_config(_write_debug_config(tmp_path, norm_path)).data.dataset_name == "my_robot"


def test_programmatic_data_config_accepts_statistics_without_metadata(tmp_path: Path) -> None:
    statistics = {"action": {}, "proprio": {}}
    config = DataConfig(
        source=RldsSourceConfig(
            path=tmp_path,
            adapter="my_robot",
            adapter_modules=("gear_vla.examples.minimal_rlds_adapter",),
            action_frequency_hz=2.0,
        ),
        robot=SPPROPolicyConfig(action_horizon=2),
        norm_stats=statistics,
    )

    config.validate()
    assert config.norm_stats is statistics


@pytest.mark.parametrize(
    "config_path",
    (
        "configs/stage1/gear_vla_libero_align.yaml",
        "configs/stage2/gear_vla_libero.yaml",
    ),
)
def test_libero_recipe_uses_reference_rlds_settings(config_path: str) -> None:
    payload = yaml.safe_load((REPOSITORY_ROOT / config_path).read_text(encoding="utf-8"))

    assert payload["data"]["loader"]["shuffle_buffer_size"] == 5000
    assert payload["data"]["source"]["private_threadpool_size"] == 1


@pytest.mark.parametrize(
    ("previous", "preset"),
    [
        ("libero_stage2", "gear_vla_libero"),
        ("gear_vla_libero_finetune", "gear_vla_libero"),
        ("libero_stage2_flow_only", "gear_vla_libero_joint"),
        ("libero_stage2_flow_only_libero_10_drop40", "gear_vla_libero_long"),
    ],
)
def test_training_preset_selects_the_renamed_recipe(previous: str, preset: str) -> None:
    directory = REPOSITORY_ROOT / "configs/stage2"
    groups = ("stage1", "stage2")
    path = resolve_recipe(preset, groups=groups)
    assert path == resolve_recipe(directory / f"{previous}.yaml", groups=groups)
    assert yaml.safe_load(path.read_text(encoding="utf-8"))["name"] == preset


def test_libero_stage2_keeps_fast_context_without_fast_ce() -> None:
    train_payload = yaml.safe_load(
        (REPOSITORY_ROOT / "configs/stage2/gear_vla_libero.yaml").read_text(
            encoding="utf-8"
        )
    )
    policy_payload = yaml.safe_load(
        (REPOSITORY_ROOT / "configs/policy/gear_vla_libero.yaml").read_text(
            encoding="utf-8"
        )
    )

    assert train_payload["weight_loader"] == {
        "kind": "vla_checkpoint",
        "path": "checkpoints/gear_vla_base/model.safetensors",
    }
    assert train_payload["model"]["enable_fast_action_tokens"] is True
    assert train_payload["model"]["teacher_force_fast_action_tokens"] is True
    assert train_payload["model"]["objective"]["fast_ce_weight"] == 0.0
    assert policy_payload["model"]["enable_fast_action_tokens"] is False

    assert train_payload["model"]["enable_latent_action_tokens"] is True
    assert train_payload["model"]["objective"]["latent_action_ce_weight"] == 1.0
    assert train_payload["model"]["objective"]["flow_matching_weight"] == 1.0
    assert train_payload["data"]["latent_action_target_source"] == "online"
    assert train_payload["data"]["latent_action_tokenizer_path"] == "artifacts/lapa/tokenizer.ckpt"
    assert train_payload["batch_size"] == 1
    assert train_payload["gradient_accumulation_steps"] == 4
    assert (
        train_payload["batch_size"]
        * train_payload["gradient_accumulation_steps"]
        == 4
    )
    assert train_payload["parallelism"]["zero_stage"] == 1
    assert policy_payload["model"]["enable_latent_action_tokens"] is True
