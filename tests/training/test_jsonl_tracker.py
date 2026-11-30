from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch

from gear_vla.training.config import TrackingConfig
from gear_vla.training.tracking import JsonlTracker


def test_jsonl_tracker_appends_metrics_without_overwriting_run_config(
    tmp_path: Path,
) -> None:
    tracking = TrackingConfig(
        backend="jsonl",
        run_name="stage-one",
        log_dir=str(tmp_path),
    )
    tracker = JsonlTracker(tracking)
    tracker.start(config={
        "stage": "stage1",
        "data": {"paths": [
            "/private/data", r"D:\research\checkpoints\model.pt",
            r"\\server\share\stats\norm.json", "assets/gear_vla",
        ]},
    })
    tracker.log_metrics({"loss/total": 1.25}, step=1)
    tracker.finish(status="finished")

    tracker.start(config={"stage": "changed"}, resume_run_id="ignored")
    tracker.log_metrics({"loss/total": 0.75}, step=2)
    tracker.finish(status="finished")

    log_dir = tmp_path / "stage-one"
    run_config = json.loads((log_dir / "run_config.json").read_text())
    records = [json.loads(line) for line in (log_dir / "metrics.jsonl").read_text().splitlines()]
    assert run_config == {
        "data": {"paths": ["data", "model.pt", "norm.json", "assets/gear_vla"]},
        "stage": "stage1",
    }
    assert [record["global_step"] for record in records] == [1, 2]
    assert records[1]["loss/total"] == 0.75
    assert (log_dir / "media").is_dir()


def test_jsonl_tracker_rejects_tensor_values(tmp_path: Path) -> None:
    tracker = JsonlTracker(TrackingConfig(backend="jsonl", run_name="strict", log_dir=str(tmp_path)))
    tracker.start(config={})

    with pytest.raises(TypeError, match="must be a float or integer"):
        tracker.log_metrics({"loss/total": torch.tensor(1.0)}, step=1)  # type: ignore[dict-item]

    tracker.finish(status="failed")
