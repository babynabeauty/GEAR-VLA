from __future__ import annotations

from pathlib import Path

import pytest

from gear_vla.models.gear_vla_config import GearVLAConfig
from gear_vla.policies.policy_config import (
    PolicyConfig,
    get_policy_config,
    resolve_policy_checkpoint_path,
)
from gear_vla.policies.sppro_policy import SPPROPolicyConfig
from gear_vla.shared.paths import resolve_path


def test_recipe_paths_resolve_from_repository_root(tmp_path) -> None:
    (tmp_path / "pyproject.toml").write_text("[project]\nname = 'test'\n")
    config_dir = tmp_path / "configs" / "policy"
    config_dir.mkdir(parents=True)
    config_path = config_dir / "recipe.yaml"
    config_path.write_text(
        """
model:
  architecture: debug
robot:
  kind: libero
checkpoint_path: artifacts/step-000007.pt
normalization_path: artifacts/norm.json
""".strip()
        + "\n"
    )

    config = get_policy_config(config_path)

    assert config.checkpoint_path == str(
        (tmp_path / "artifacts/step-000007.pt").resolve()
    )
    assert config.normalization_path == str(
        (tmp_path / "artifacts/norm.json").resolve()
    )


def _policy_config(
    tmp_path: Path,
    *,
    checkpoint_path: str | None = None,
    normalization_path: str | None = None,
) -> PolicyConfig:
    return PolicyConfig(
        model=GearVLAConfig(architecture="debug"),
        robot=SPPROPolicyConfig(),
        checkpoint_path=checkpoint_path,
        normalization_path=(
            normalization_path
            if normalization_path is not None
            else str(tmp_path / "norm.json")
        ),
    )


def test_policy_resolves_environment_artifacts(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("GEAR_VLA_TEST_ROOT", str(tmp_path))
    config_path = tmp_path / "policy.yaml"
    config_path.write_text(
        'model:\n  architecture: debug\n  base_model_path: ${GEAR_VLA_TEST_ROOT}/base\n'
        'robot: {}\ncheckpoint_path: ${GEAR_VLA_TEST_ROOT}/policy.pt\n'
        'normalization_path: ${GEAR_VLA_TEST_ROOT}/norm.json\n'
    )

    config = get_policy_config(config_path)

    assert config.model.base_model_path == str(tmp_path / "base")
    assert config.checkpoint_path == str(tmp_path / "policy.pt")
    assert config.normalization_path == str(tmp_path / "norm.json")


def test_policy_config_requires_an_explicit_normalization_json(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="requires normalization_path"):
        _policy_config(tmp_path, normalization_path="").validate()

    with pytest.raises(ValueError, match="explicit JSON file"):
        _policy_config(tmp_path, normalization_path=str(tmp_path / "norm")).validate()


def test_public_and_legacy_libero_presets_select_the_same_policy() -> None:
    root = Path(__file__).resolve().parents[2] / "configs" / "policy"
    evaluated = get_policy_config("gear_vla_libero")
    finetuned = get_policy_config("gear_vla_libero_finetune")
    assert evaluated == get_policy_config(root / "libero_policy_joint270k.yaml")
    assert finetuned == get_policy_config(root / "libero_policy.yaml")
    assert evaluated.model.execution.detach_action_condition is True
    assert finetuned.model.execution.detach_action_condition is False
    assert evaluated.normalization_path != finetuned.normalization_path


def test_existing_assets_and_warm_start_remain_addressable(tmp_path, monkeypatch) -> None:
    old = tmp_path / "artifacts/libero_30hz_norm_v5_reference_tail/norm.json"
    new = Path("artifacts/libero/norm_stats.json")
    old.parent.mkdir(parents=True)
    old.touch()
    assert resolve_path(new, root=tmp_path) == old
    (tmp_path / new).parent.mkdir()
    (tmp_path / new).touch()
    assert resolve_path(new, root=tmp_path) == tmp_path / new

    monkeypatch.delenv("GEAR_VLA_WARM_START", raising=False)
    monkeypatch.delenv("GEAR_VLA_BASE", raising=False)
    monkeypatch.delenv("GEAR_VLA_PRETRAINED_270K", raising=False)
    warm = tmp_path / "checkpoints/libero-warm-start"
    index = warm / "model.safetensors.index.json"
    base = tmp_path / "checkpoints/gear_vla_base/model.safetensors"
    base.parent.mkdir(parents=True)
    (base.parent / "model.pt").touch()  # Older 110000-step checkpoint.
    assert resolve_path("${GEAR_VLA_WARM_START}", root=tmp_path) == base
    legacy = tmp_path / "checkpoints/libero_warm_start/model.pt"
    legacy.parent.mkdir(parents=True)
    legacy.touch()
    assert resolve_path("${GEAR_VLA_WARM_START}", root=tmp_path) == legacy
    warm.mkdir()
    index.touch()
    assert resolve_path("${GEAR_VLA_WARM_START}", root=tmp_path) == index
    base.touch()
    assert resolve_path("${GEAR_VLA_WARM_START}", root=tmp_path) == base
    monkeypatch.setenv("GEAR_VLA_PRETRAINED_270K", str(tmp_path / "old.pt"))
    assert resolve_path("${GEAR_VLA_WARM_START}", root=tmp_path) == tmp_path / "old.pt"
    monkeypatch.setenv("GEAR_VLA_WARM_START", str(tmp_path / "new.pt"))
    assert resolve_path("${GEAR_VLA_WARM_START}", root=tmp_path) == tmp_path / "new.pt"


def test_tokenizer_paths_support_both_checkpoint_formats(tmp_path: Path) -> None:
    current = "artifacts/lapa/tokenizer.safetensors"
    legacy = "artifacts/lapa/tokenizer.ckpt"
    original = "artifacts/dual.ckpt"
    (tmp_path / current).parent.mkdir(parents=True)
    (tmp_path / original).touch()
    assert resolve_path(current, root=tmp_path) == tmp_path / original
    assert resolve_path(current, root=tmp_path, allow_legacy=False) == tmp_path / current
    (tmp_path / legacy).touch()
    assert resolve_path(current, root=tmp_path) == tmp_path / legacy
    (tmp_path / current).touch()
    assert resolve_path(current, root=tmp_path) == tmp_path / current
    (tmp_path / legacy).unlink()
    (tmp_path / original).unlink()
    assert resolve_path(legacy, root=tmp_path) == tmp_path / current
    assert resolve_path(original, root=tmp_path) == tmp_path / current


def test_policy_checkpoint_resolution_rejects_hidden_overrides(tmp_path: Path) -> None:
    pinned = tmp_path / "step-000007.pt"
    config = _policy_config(tmp_path, checkpoint_path=str(pinned))

    assert resolve_policy_checkpoint_path(config) == pinned.resolve()
    assert resolve_policy_checkpoint_path(config, pinned) == pinned.resolve()
    with pytest.raises(ValueError, match="cannot override"):
        resolve_policy_checkpoint_path(config, tmp_path / "step-000008.pt")


def test_policy_checkpoint_resolution_requires_a_pt_path(tmp_path: Path) -> None:
    config = _policy_config(tmp_path)

    with pytest.raises(ValueError, match="required"):
        resolve_policy_checkpoint_path(config)
    with pytest.raises(ValueError, match=r"\.pt file"):
        resolve_policy_checkpoint_path(config, tmp_path / "checkpoint")


@pytest.mark.parametrize(
    ("recipe_name", "pins_checkpoint"),
    [
        ("gear_vla_libero_finetune.yaml", False),
        ("gear_vla_sppro.yaml", False),
    ],
)
def test_policy_recipes_make_checkpoint_pinning_explicit(
    recipe_name: str,
    pins_checkpoint: bool,
) -> None:
    repository_root = Path(__file__).resolve().parents[2]

    config = get_policy_config(repository_root / "configs/policy" / recipe_name)

    assert Path(config.normalization_path or "").suffix == ".json"
    assert (config.checkpoint_path is not None) is pins_checkpoint
    if config.checkpoint_path is not None:
        assert Path(config.checkpoint_path).suffix == ".pt"
