from __future__ import annotations

import math
import os
from collections import defaultdict
from collections.abc import Mapping
from pathlib import Path

import torch

from .parallel import DistributedContext

MetricValue = torch.Tensor | float | int


def scalar_value(value: MetricValue) -> float:
    if torch.is_tensor(value):
        detached = value.detach()
        if detached.numel() != 1:
            raise ValueError(f"Metrics must be scalar tensors, got shape {tuple(detached.shape)}.")
        return float(detached.to(device="cpu", dtype=torch.float64).item())
    if isinstance(value, bool) or not isinstance(value, (float, int)):
        raise TypeError("Metrics must contain only scalar tensors, floats, or integers.")
    return float(value)


class MetricAccumulator:
    def __init__(self) -> None:
        self._totals: dict[str, torch.Tensor | float] = {}
        self._weights: dict[str, float] = defaultdict(float)

    def update(
        self,
        metrics: Mapping[str, MetricValue],
        *,
        weight: int = 1,
    ) -> None:
        if weight <= 0:
            raise ValueError("Metric weight must be positive.")
        for name, value in metrics.items():
            if torch.is_tensor(value):
                detached = value.detach()
                if detached.numel() != 1:
                    raise ValueError(f"Metrics must be scalar tensors, got shape {tuple(detached.shape)}.")
                if name not in self._totals:
                    self._totals[name] = detached.clone() * weight
                else:
                    total = self._totals[name]
                    if not torch.is_tensor(total):
                        total = detached.new_tensor(total)
                    self._totals[name] = total + detached * weight
            else:
                scalar = scalar_value(value)
                total = self._totals.get(name, 0.0)
                self._totals[name] = (
                    total + total.new_tensor(scalar * weight)
                    if torch.is_tensor(total)
                    else float(total) + scalar * weight
                )
            self._weights[name] += weight

    def compute(self) -> dict[str, float]:
        return {name: scalar_value(total) / self._weights[name] for name, total in self._totals.items()}

    def state_dict(self) -> dict[str, tuple[float, float]]:
        return {name: (scalar_value(total), self._weights[name]) for name, total in self._totals.items()}

    def tensor_state(self, *, device: torch.device) -> dict[str, torch.Tensor]:
        state: dict[str, torch.Tensor] = {}
        for name, total in self._totals.items():
            total_tensor = total if torch.is_tensor(total) else torch.tensor(total, dtype=torch.float64, device=device)
            state[name] = torch.stack(
                (
                    total_tensor.to(device=device, dtype=torch.float64),
                    torch.tensor(
                        self._weights[name],
                        dtype=torch.float64,
                        device=device,
                    ),
                )
            )
        return state

    def reset(self) -> None:
        self._totals.clear()
        self._weights.clear()


def sanitize_metrics(
    metrics: Mapping[str, MetricValue],
) -> dict[str, float | int]:
    sanitized: dict[str, float | int] = {}
    non_finite = 0
    for name, value in metrics.items():
        scalar = scalar_value(value)
        if not math.isfinite(scalar):
            non_finite += 1
            continue
        sanitized[name] = scalar
    if non_finite:
        sanitized["trainer/non_finite_metrics"] = non_finite
    return sanitized


def _validate_distributed_keys(names: tuple[str, ...]) -> None:
    gathered: list[tuple[str, ...] | None] = [None] * torch.distributed.get_world_size()
    torch.distributed.all_gather_object(gathered, names)
    if any(item != names for item in gathered):
        raise RuntimeError(f"All ranks must reduce the same metric keys; received {gathered}.")


def reduce_weighted_metrics(
    metric_state: Mapping[str, torch.Tensor],
    *,
    distributed_runtime: DistributedContext,
) -> dict[str, float]:
    names = tuple(sorted(metric_state))
    if not names:
        return {}
    values = torch.stack([metric_state[name].detach().to(dtype=torch.float64) for name in names])
    if values.ndim != 2 or values.shape[1] != 2:
        raise ValueError("Weighted metric state must contain [sum, weight] tensors.")
    if distributed_runtime.enabled:
        _validate_distributed_keys(names)
        torch.distributed.all_reduce(values, op=torch.distributed.ReduceOp.SUM)
    return {
        name: float((value[0] / value[1].clamp_min(1.0)).to(device="cpu").item()) for name, value in zip(names, values)
    }


def reduce_interval_totals(
    *,
    samples_seen: int,
    action_tokens_seen: int,
    interval_samples: int,
    interval_action_tokens: int,
    interval_seconds: float,
    device: torch.device,
    distributed_runtime: DistributedContext,
) -> tuple[int, int, int, int, float]:
    counts = torch.tensor(
        [samples_seen, action_tokens_seen, interval_samples, interval_action_tokens],
        dtype=torch.float64,
        device=device,
    )
    elapsed = torch.tensor(interval_seconds, dtype=torch.float64, device=device)
    if distributed_runtime.enabled:
        torch.distributed.all_reduce(counts, op=torch.distributed.ReduceOp.SUM)
        torch.distributed.all_reduce(elapsed, op=torch.distributed.ReduceOp.MAX)
    return (
        int(counts[0].to(device="cpu").item()),
        int(counts[1].to(device="cpu").item()),
        int(counts[2].to(device="cpu").item()),
        int(counts[3].to(device="cpu").item()),
        float(elapsed.to(device="cpu").item()),
    )


def parameter_norm(parameters) -> float:
    values = list(parameters)
    if not values:
        return 0.0
    device = values[0].device
    squares = torch.zeros((), dtype=torch.float64, device=device)
    for parameter in values:
        squares += parameter.detach().float().square().sum().to(dtype=torch.float64)
    return float(squares.sqrt().to(device="cpu").item())


def process_rss_gb() -> float:
    statm = Path("/proc/self/statm")
    if not statm.is_file():
        return 0.0
    resident_pages = int(statm.read_text(encoding="utf-8").split()[1])
    return resident_pages * os.sysconf("SC_PAGE_SIZE") / (1024**3)


def collect_system_metrics(device: torch.device) -> dict[str, float]:
    metrics = {"system/process_rss_gb": process_rss_gb()}
    if device.type == "cuda" and torch.cuda.is_available():
        metrics.update(
            {
                "system/gpu_memory_allocated_gb": torch.cuda.memory_allocated(device) / (1024**3),
                "system/gpu_memory_reserved_gb": torch.cuda.memory_reserved(device) / (1024**3),
                "system/gpu_peak_memory_gb": torch.cuda.max_memory_allocated(device) / (1024**3),
            }
        )
    return metrics


__all__ = [
    "MetricAccumulator",
    "collect_system_metrics",
    "parameter_norm",
    "reduce_interval_totals",
    "reduce_weighted_metrics",
    "sanitize_metrics",
    "scalar_value",
]
