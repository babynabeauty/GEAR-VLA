from __future__ import annotations

import sys
from pathlib import Path

import pytest

from gear_vla.training.checkpoints import TrackerCheckpointState
from gear_vla.training.config import TrackingConfig
from gear_vla.training.tracking import WandbTracker


def test_tracker_checkpoint_metadata_round_trips() -> None:
    state = TrackerCheckpointState(
        backend="wandb",
        run_id="abc123",
        project="gear-vla",
        entity=None,
    )

    raw = state.to_dict()

    assert raw == {
        "backend": "wandb",
        "entity": None,
        "project": "gear-vla",
        "run_id": "abc123",
    }
    assert TrackerCheckpointState.from_mapping(raw) == state


def test_tracker_checkpoint_metadata_rejects_invalid_field_types() -> None:
    with pytest.raises(TypeError, match="run_id"):
        TrackerCheckpointState.from_mapping(
            {
                "backend": "wandb",
                "run_id": 123,
                "project": "gear-vla",
                "entity": None,
            }
        )


def test_stage_transition_starts_a_new_run(monkeypatch, tmp_path: Path) -> None:
    class Run:
        id = "new-stage2-run"

        def define_metric(self, *args, **kwargs) -> None:
            del args, kwargs

    class FakeWandb:
        def __init__(self) -> None:
            self.calls: list[dict] = []

        def init(self, **kwargs):
            self.calls.append(kwargs)
            return Run()

    fake = FakeWandb()
    monkeypatch.setitem(sys.modules, "wandb", fake)
    tracker = WandbTracker(
        TrackingConfig(
            run_name="stage2",
            group="sppro-post-training",
            log_dir=str(tmp_path),
        )
    )
    tracker.start(config={"stage": "full_policy_finetuning"})

    assert fake.calls[0]["name"] == "stage2"
    assert "id" not in fake.calls[0]
    assert "resume" not in fake.calls[0]
