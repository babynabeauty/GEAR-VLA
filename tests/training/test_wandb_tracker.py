from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

from gear_vla.training.config import TrackingConfig
from gear_vla.training.tracking import (
    CompositeTracker,
    JsonlTracker,
    WandbTracker,
    create_experiment_tracker,
)


class FakeRun:
    id = "fake-run-123"

    def __init__(self) -> None:
        self.defined: list[tuple[str, str | None]] = []
        self.logged: list[dict] = []
        self.summary: dict = {}
        self.finished: list[int] = []
        self.artifacts: list[tuple[object, list[str] | None]] = []

    def define_metric(self, name: str, step_metric: str | None = None) -> None:
        self.defined.append((name, step_metric))

    def log(self, payload: dict) -> None:
        self.logged.append(payload)

    def finish(self, *, exit_code: int) -> None:
        self.finished.append(exit_code)

    def log_artifact(self, artifact, *, aliases=None) -> None:
        self.artifacts.append((artifact, aliases))


class FakeWandb:
    def __init__(self, *, error: Exception | None = None) -> None:
        self.error = error
        self.init_calls: list[dict] = []
        self.run = FakeRun()

    def init(self, **kwargs):
        self.init_calls.append(kwargs)
        if self.error is not None:
            raise self.error
        return self.run

    @staticmethod
    def Image(value, *, caption=None):  # noqa: N802 - W&B API
        return {"image": value, "caption": caption}

    @staticmethod
    def Histogram(value):  # noqa: N802 - W&B API
        return {"histogram": value}

    class Artifact:
        def __init__(self, *, name: str, type: str) -> None:
            self.name = name
            self.type = type
            self.paths: list[str] = []

        def add_file(self, path: str) -> None:
            self.paths.append(path)

        def add_dir(self, path: str) -> None:
            self.paths.append(path)


def _install_wandb(monkeypatch, fake: FakeWandb) -> None:
    monkeypatch.setitem(sys.modules, "wandb", fake)


@pytest.mark.parametrize("mode", ["online", "offline"])
def test_wandb_tracker_initializes_with_mode_and_defines_global_step(
    monkeypatch,
    tmp_path: Path,
    mode: str,
) -> None:
    fake = FakeWandb()
    _install_wandb(monkeypatch, fake)
    config = TrackingConfig(mode=mode, run_name="demo", project="gear-vla", log_dir=str(tmp_path))
    tracker = WandbTracker(config)
    tracker.start(config={"seed": 7})
    tracker.log_metrics({"loss/total": 1.5}, step=4)
    tracker.set_summary({"final/loss": 1.5})
    tracker.finish(status="finished")

    assert fake.init_calls[0]["mode"] == mode
    assert fake.init_calls[0]["config"] == {"seed": 7}
    assert fake.run.defined == [
        ("trainer/global_step", None),
        ("*", "trainer/global_step"),
    ]
    assert fake.run.logged == [{"trainer/global_step": 4, "loss/total": 1.5}]
    assert fake.run.summary == {"final/loss": 1.5}
    assert fake.run.finished == [0]


def test_resume_uses_original_run_id_and_must(monkeypatch, tmp_path: Path) -> None:
    fake = FakeWandb()
    _install_wandb(monkeypatch, fake)
    tracker = WandbTracker(TrackingConfig(log_dir=str(tmp_path)))
    tracker.start(config={"new": "config"}, resume_run_id="original")

    assert fake.init_calls == [
        {
            "project": "gear-vla",
            "entity": None,
            "id": "original",
            "resume": "must",
            "mode": "online",
            "dir": str(tmp_path.resolve()),
        }
    ]
    assert tracker.run_id == "fake-run-123"


def test_media_converts_images_and_keeps_scalar_payloads(monkeypatch, tmp_path: Path) -> None:
    fake = FakeWandb()
    _install_wandb(monkeypatch, fake)
    tracker = WandbTracker(TrackingConfig(log_dir=str(tmp_path)))
    tracker.start(config={})
    tracker.log_media(
        {
            "media/camera_views": [torch.zeros(4, 8, 3, dtype=torch.uint8)],
            "media/action_targets": torch.zeros(1, 2, 3),
            "media/prompt_examples": ["pick"],
        },
        step=0,
    )

    payload = fake.run.logged[-1]
    assert payload["media/camera_views"][0]["caption"] == "media/camera_views"
    assert payload["media/action_targets"] == [[[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]]
    assert payload["media/prompt_examples"] == ["pick"]


def test_artifact_upload_is_explicit(monkeypatch, tmp_path: Path) -> None:
    fake = FakeWandb()
    _install_wandb(monkeypatch, fake)
    tracker = WandbTracker(TrackingConfig(log_dir=str(tmp_path)))
    tracker.start(config={})
    checkpoint = tmp_path / "checkpoint"
    checkpoint.write_text("metadata", encoding="utf-8")
    tracker.log_artifact(
        str(checkpoint),
        name="debug-checkpoint",
        artifact_type="checkpoint",
        aliases=("final",),
    )

    artifact, aliases = fake.run.artifacts[0]
    assert artifact.name == "debug-checkpoint"
    assert artifact.type == "checkpoint"
    assert artifact.paths == [str(checkpoint)]
    assert aliases == ["final"]


def test_histograms_use_wandb_histogram_type(monkeypatch, tmp_path: Path) -> None:
    fake = FakeWandb()
    _install_wandb(monkeypatch, fake)
    tracker = WandbTracker(TrackingConfig(log_dir=str(tmp_path)))
    tracker.start(config={})
    tracker.log_media(
        {"histograms/state_projector.weight": torch.zeros(2, 2)},
        step=20,
    )

    assert "histograms/state_projector.weight" in fake.run.logged[-1]
    assert "histogram" in fake.run.logged[-1]["histograms/state_projector.weight"]


def test_network_failure_keeps_jsonl_when_not_required(
    monkeypatch,
    tmp_path: Path,
) -> None:
    fake = FakeWandb(error=ConnectionError("offline"))
    _install_wandb(monkeypatch, fake)
    config = TrackingConfig(run_name="fallback", log_dir=str(tmp_path))
    tracker = create_experiment_tracker(config, is_main_process=True)
    assert isinstance(tracker, CompositeTracker)

    tracker.start(config={"stage": "stage1"})
    tracker.log_metrics({"loss/total": 1.0}, step=1)
    tracker.finish(status="finished")

    assert (tmp_path / "fallback" / "metrics.jsonl").is_file()


def test_required_network_failure_raises(monkeypatch, tmp_path: Path) -> None:
    fake = FakeWandb(error=ConnectionError("offline"))
    _install_wandb(monkeypatch, fake)
    tracker = WandbTracker(TrackingConfig(required=True, log_dir=str(tmp_path)))

    with pytest.raises(ConnectionError, match="offline"):
        tracker.start(config={})


def test_network_failure_after_start_preserves_run_id(
    monkeypatch,
    tmp_path: Path,
) -> None:
    fake = FakeWandb()
    _install_wandb(monkeypatch, fake)
    tracker = WandbTracker(TrackingConfig(log_dir=str(tmp_path)))
    tracker.start(config={})

    def fail_log(payload: dict) -> None:
        del payload
        raise ConnectionError("network lost")

    fake.run.log = fail_log

    tracker.log_metrics({"loss/total": 1.0}, step=1)

    assert tracker.run_id == "fake-run-123"


def test_resume_init_failure_preserves_requested_run_id(
    monkeypatch,
    tmp_path: Path,
) -> None:
    fake = FakeWandb(error=ConnectionError("still offline"))
    _install_wandb(monkeypatch, fake)
    tracker = WandbTracker(TrackingConfig(log_dir=str(tmp_path)))

    tracker.start(config={}, resume_run_id="existing-run")

    assert tracker.run_id == "existing-run"


def test_mode_disabled_does_not_initialize_wandb(tmp_path: Path) -> None:
    tracker = create_experiment_tracker(
        TrackingConfig(mode="disabled", run_name="disabled", log_dir=str(tmp_path)),
        is_main_process=True,
    )

    assert isinstance(tracker, JsonlTracker)


def test_missing_wandb_falls_back_or_raises(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setitem(sys.modules, "wandb", None)
    fallback = create_experiment_tracker(
        TrackingConfig(run_name="missing", log_dir=str(tmp_path)),
        is_main_process=True,
    )
    assert isinstance(fallback, JsonlTracker)

    with pytest.raises(ImportError, match="optional dependency"):
        create_experiment_tracker(
            TrackingConfig(required=True, log_dir=str(tmp_path)),
            is_main_process=True,
        )
