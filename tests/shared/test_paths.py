from __future__ import annotations

from pathlib import Path

import pytest

from gear_vla.shared.paths import resolve_path


def test_resolve_path_expands_environment_variables(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    artifact = tmp_path / "checkpoint.pt"
    monkeypatch.setenv("GEAR_VLA_TEST_ARTIFACT", str(artifact))

    assert resolve_path("${GEAR_VLA_TEST_ARTIFACT}", root=Path("/repo")) == artifact


def test_resolve_path_rejects_unset_environment_variables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("GEAR_VLA_MISSING_ARTIFACT", raising=False)
    with pytest.raises(ValueError, match="unset environment variable"):
        resolve_path("${GEAR_VLA_MISSING_ARTIFACT}", root=tmp_path)


@pytest.mark.parametrize(
    "value",
    [
        "${GEAR_VLA_TEST_ARTIFACT}",
        "${GEAR_VLA_TEST_ARTIFACT}/model",
        "$GEAR_VLA_TEST_ARTIFACT/model",
    ],
)
def test_resolve_path_rejects_empty_environment_variables(
    value: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("GEAR_VLA_TEST_ARTIFACT", "")
    with pytest.raises(ValueError, match="must not be empty"):
        resolve_path(value, root=tmp_path)
