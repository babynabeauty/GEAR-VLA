from __future__ import annotations

import logging
from pathlib import Path
from typing import Mapping


class _RankFilter(logging.Filter):
    def __init__(self, rank: int) -> None:
        super().__init__()
        self.rank = rank

    def filter(self, record: logging.LogRecord) -> bool:
        record.rank = self.rank
        return True


def configure_training_logging(*, log_dir: str | Path, rank: int) -> logging.Logger:
    logger = logging.getLogger(f"gear_vla.training.rank{rank}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    directory = Path(log_dir)
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / f"training-rank{rank}.log"
    if not logger.handlers:
        formatter = logging.Formatter(
            "%(asctime)s | rank=%(rank)s | %(levelname)s | %(message)s"
        )
        rank_filter = _RankFilter(rank)
        stream = logging.StreamHandler()
        stream.setFormatter(formatter)
        stream.addFilter(rank_filter)
        logger.addHandler(stream)
        file_handler = logging.FileHandler(destination, encoding="utf-8")
        file_handler.setFormatter(formatter)
        file_handler.addFilter(rank_filter)
        logger.addHandler(file_handler)
    return logger


def log_training_progress(
    logger: logging.Logger,
    metrics: Mapping[str, float | int],
    *,
    step: int,
    total_steps: int,
) -> None:
    fields = [f"Step {step}/{total_steps}"]
    for name, label, formatter in (
        ("loss/total", "loss", lambda value: f"{value:.4f}"),
        ("loss/flow_matching", "flow", lambda value: f"{value:.4f}"),
        ("optimization/learning_rate", "lr", lambda value: f"{value:.3e}"),
        ("optimization/grad_norm", "grad_norm", lambda value: f"{value:.3f}"),
        (
            "performance/samples_per_second",
            "samples/s",
            lambda value: f"{value:.1f}",
        ),
        ("performance/step_time_ms", "step_time", lambda value: f"{value:.0f}ms"),
    ):
        if name in metrics:
            fields.append(f"{label}={formatter(float(metrics[name]))}")
    logger.info(" | ".join(fields))


__all__ = ["configure_training_logging", "log_training_progress"]
