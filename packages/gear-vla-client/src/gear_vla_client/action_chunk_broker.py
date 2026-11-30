from __future__ import annotations

import time
from typing import Any, Mapping

import numpy as np

from .policy import Policy


class ActionChunkBroker:
    """Adapt a chunk-producing policy to return one action per call."""

    def __init__(
        self,
        policy: Policy,
        *,
        action_key: str = "actions",
        execute_steps: int | None = None,
    ) -> None:
        if not action_key:
            raise ValueError("action_key must be non-empty.")
        if execute_steps is not None and execute_steps <= 0:
            raise ValueError("execute_steps must be positive.")
        self.policy = policy
        self.action_key = action_key
        self.execute_steps = execute_steps
        self._result: dict[str, Any] | None = None
        self._actions: np.ndarray | None = None
        self._step = 0
        self._step_limit = 0
        self._inference_count = 0
        self._inference_seconds = 0.0

    @property
    def inference_count(self) -> int:
        return self._inference_count

    @property
    def inference_seconds(self) -> float:
        return self._inference_seconds

    def act(self, observation: Mapping[str, Any]) -> dict[str, Any]:
        if self._result is None:
            self._load_chunk(observation)
        assert self._result is not None
        assert self._actions is not None
        result = dict(self._result)
        result[self.action_key] = self._actions[self._step]
        self._step += 1
        if self._step >= self._step_limit:
            self._clear_chunk()
        return result

    def reset(self) -> None:
        try:
            self.policy.reset()
        finally:
            self._clear_chunk()
            self._inference_count = 0
            self._inference_seconds = 0.0

    def _load_chunk(self, observation: Mapping[str, Any]) -> None:
        started = time.monotonic()
        result = dict(self.policy.infer(observation))
        self._inference_seconds += time.monotonic() - started
        self._inference_count += 1
        if self.action_key not in result:
            raise KeyError(
                f"Policy result is missing action field {self.action_key!r}."
            )
        actions = np.asarray(result[self.action_key])
        if actions.ndim < 1 or len(actions) == 0:
            raise ValueError(
                f"Policy action chunk must be non-empty, got {actions.shape}."
            )
        step_limit = self.execute_steps or len(actions)
        if step_limit > len(actions):
            raise ValueError(
                f"execute_steps={step_limit} exceeds action chunk length "
                f"{len(actions)}."
            )
        self._result = result
        self._actions = actions
        self._step = 0
        self._step_limit = step_limit

    def _clear_chunk(self) -> None:
        self._result = None
        self._actions = None
        self._step = 0
        self._step_limit = 0


__all__ = ["ActionChunkBroker"]
