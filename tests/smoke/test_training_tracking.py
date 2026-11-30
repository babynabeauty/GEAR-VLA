from __future__ import annotations

import json
from pathlib import Path

from gear_vla.training.config import TrackingConfig
from gear_vla.training.tracking import create_experiment_tracker


def test_core_install_can_write_jsonl_without_wandb(tmp_path: Path) -> None:
    tracker = create_experiment_tracker(
        TrackingConfig(
            enabled=False,
            run_name="core-smoke",
            log_dir=str(tmp_path),
        ),
        is_main_process=True,
    )
    tracker.start(config={"tracking": {"api_key": "must-not-leak"}})
    tracker.log_metrics({"loss/total": 1.0}, step=1)
    tracker.finish(status="finished")

    path = tmp_path / "core-smoke" / "metrics.jsonl"
    record = json.loads(path.read_text().splitlines()[0])
    run_config = (tmp_path / "core-smoke" / "run_config.json").read_text()
    assert record["global_step"] == 1
    assert "must-not-leak" not in run_config
