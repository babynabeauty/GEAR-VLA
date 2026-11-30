from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping

from .environment import EnvironmentState


class TerminationReason(str, Enum):
    TERMINATED = "terminated"
    TRUNCATED = "truncated"
    MAX_STEPS = "max_steps"
    STOPPED = "stopped"
    ERROR = "error"


@dataclass(frozen=True)
class EpisodeResult:
    episode_index: int
    steps: int
    termination: TerminationReason
    success: bool | None
    elapsed_s: float
    final_state: EnvironmentState | None
    error: str | None = None


@dataclass(frozen=True)
class EpisodeStarted:
    episode_index: int
    state: EnvironmentState


@dataclass(frozen=True)
class StepCompleted:
    episode_index: int
    step_index: int
    observation: Mapping[str, Any]
    action: Mapping[str, Any]
    state: EnvironmentState
    elapsed_s: float


@dataclass(frozen=True)
class EpisodeEnded:
    episode_index: int
    result: EpisodeResult


RuntimeEvent = EpisodeStarted | StepCompleted | EpisodeEnded


__all__ = [
    "EpisodeEnded",
    "EpisodeResult",
    "EpisodeStarted",
    "RuntimeEvent",
    "StepCompleted",
    "TerminationReason",
]
