from __future__ import annotations

from pathlib import Path

import pytest

from gear_vla.training.config import TrackingConfig, validate_tracking_config
from gear_vla.training.tracking import NoOpTracker, create_experiment_tracker


@pytest.mark.parametrize(
    ("config", "message"),
    [
        (TrackingConfig(log_interval=0), "log_interval"),
        (TrackingConfig(media_log_interval=0), "media_log_interval"),
        (
            TrackingConfig(log_interval=20, histogram_log_interval=10),
            "histogram_log_interval",
        ),
        (TrackingConfig(backend="none", required=True), "conflicts"),
    ],
)
def test_tracking_config_rejects_invalid_values(
    config: TrackingConfig,
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        validate_tracking_config(config)


def test_disabled_and_worker_tracking_use_noop() -> None:
    disabled = create_experiment_tracker(
        TrackingConfig(backend="none"),
        is_main_process=True,
    )
    worker = create_experiment_tracker(
        TrackingConfig(),
        is_main_process=False,
    )

    assert isinstance(disabled, NoOpTracker)
    assert isinstance(worker, NoOpTracker)


def test_disabled_wandb_keeps_local_jsonl(tmp_path: Path) -> None:
    tracker = create_experiment_tracker(
        TrackingConfig(
            enabled=False,
            run_name="disabled-wandb",
            log_dir=str(tmp_path),
        ),
        is_main_process=True,
    )

    from gear_vla.training.tracking import JsonlTracker

    assert isinstance(tracker, JsonlTracker)


def test_factory_generates_empty_run_name_from_experiment(tmp_path: Path) -> None:
    from gear_vla.training.tracking import JsonlTracker

    tracker = create_experiment_tracker(
        TrackingConfig(
            backend="jsonl",
            run_name="",
            log_dir=str(tmp_path),
        ),
        is_main_process=True,
        experiment_name="experiment-name",
    )
    assert isinstance(tracker, JsonlTracker)
    tracker.start(config={})
    tracker.finish(status="finished")
    assert (tmp_path / "experiment-name" / "run_config.json").is_file()


def test_yaml_api_key_is_rejected(tmp_path: Path) -> None:
    config_path = tmp_path / "train.yaml"
    config_path.write_text(
        "name: unsafe\ntracking:\n  wandb_api_key: secret\n",
        encoding="utf-8",
    )

    from gear_vla.training.config import get_config

    with pytest.raises(ValueError, match="API keys are not allowed"):
        get_config(config_path)
