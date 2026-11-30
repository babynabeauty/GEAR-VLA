from __future__ import annotations

import torch

from gear_vla.training.metrics import MetricAccumulator, sanitize_metrics


def test_metric_accumulator_uses_sample_weights_and_detaches_tensors() -> None:
    accumulator = MetricAccumulator()
    value = torch.tensor(2.0, requires_grad=True)

    accumulator.update({"loss/total": value}, weight=1)
    accumulator.update({"loss/total": torch.tensor(8.0)}, weight=3)

    assert accumulator.compute() == {"loss/total": 6.5}


def test_metric_accumulator_tracks_each_present_key_independently() -> None:
    accumulator = MetricAccumulator()
    accumulator.update({"loss/total": 2.0, "loss/fast_ce": 4.0}, weight=2)
    accumulator.update({"loss/total": 8.0}, weight=1)

    assert accumulator.compute() == {
        "loss/total": 4.0,
        "loss/fast_ce": 4.0,
    }
    accumulator.reset()
    assert accumulator.compute() == {}


def test_non_finite_metrics_are_removed_and_marked() -> None:
    metrics = sanitize_metrics(
        {"loss/total": 1.0, "bad/nan": float("nan"), "bad/inf": float("inf")}
    )

    assert metrics == {"loss/total": 1.0, "trainer/non_finite_metrics": 2}
