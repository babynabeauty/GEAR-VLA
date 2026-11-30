from __future__ import annotations

import logging
import threading
import time
from typing import Sequence

from .agent import Agent
from .environment import Environment, EnvironmentState
from .events import (
    EpisodeEnded,
    EpisodeResult,
    EpisodeStarted,
    RuntimeEvent,
    StepCompleted,
    TerminationReason,
)
from .observer import RuntimeObserver


logger = logging.getLogger(__name__)


class Runtime:
    """Run closed-loop episodes across Agent and Environment seams."""

    def __init__(
        self,
        *,
        environment: Environment,
        agent: Agent,
        observers: Sequence[RuntimeObserver] = (),
        max_episode_steps: int | None = None,
        max_hz: float | None = None,
    ) -> None:
        if max_episode_steps is not None and max_episode_steps <= 0:
            raise ValueError("max_episode_steps must be positive.")
        if max_hz is not None and max_hz <= 0:
            raise ValueError("max_hz must be positive.")
        self.environment = environment
        self.agent = agent
        self.observers = tuple(observers)
        self.max_episode_steps = max_episode_steps
        self.max_hz = max_hz
        self._stop_requested = threading.Event()

    def run(self, *, num_episodes: int = 1) -> list[EpisodeResult]:
        if num_episodes <= 0:
            raise ValueError("num_episodes must be positive.")
        results: list[EpisodeResult] = []
        for episode_index in range(num_episodes):
            result = self.run_episode(episode_index=episode_index)
            results.append(result)
            if (
                result.termination == TerminationReason.STOPPED
                or self._stop_requested.is_set()
            ):
                break
        return results

    def stop(self) -> None:
        """Permanently request shutdown of this Runtime instance."""
        self._stop_requested.set()

    def run_episode(self, *, episode_index: int = 0) -> EpisodeResult:
        started = time.monotonic()
        state: EnvironmentState | None = None
        steps = 0

        try:
            state = self.environment.reset()
            self.agent.reset()
            self._notify(
                EpisodeStarted(episode_index=episode_index, state=state)
            )
            while True:
                termination = self._termination(state, steps)
                if termination is not None:
                    break
                observation = state.observation
                step_started = time.monotonic()
                action = dict(self.agent.act(observation))
                state = self.environment.step(action)
                steps += 1
                self._notify(
                    StepCompleted(
                        episode_index=episode_index,
                        step_index=steps - 1,
                        observation=observation,
                        action=action,
                        state=state,
                        elapsed_s=time.monotonic() - step_started,
                    )
                )
                if self.max_hz is not None and self._termination(state, steps) is None:
                    remaining_s = 1.0 / self.max_hz - (
                        time.monotonic() - step_started
                    )
                    if remaining_s > 0:
                        self._stop_requested.wait(remaining_s)
        except Exception as exc:
            result = EpisodeResult(
                episode_index=episode_index,
                steps=steps,
                termination=TerminationReason.ERROR,
                success=None,
                elapsed_s=time.monotonic() - started,
                final_state=state,
                error=f"{type(exc).__name__}: {exc}",
            )
            self._notify(
                EpisodeEnded(episode_index=episode_index, result=result)
            )
            raise

        assert state is not None
        result = EpisodeResult(
            episode_index=episode_index,
            steps=steps,
            termination=termination,
            success=state.success,
            elapsed_s=time.monotonic() - started,
            final_state=state,
        )
        self._notify(EpisodeEnded(episode_index=episode_index, result=result))
        return result

    def _termination(
        self,
        state: EnvironmentState,
        steps: int,
    ) -> TerminationReason | None:
        if state.terminated:
            return TerminationReason.TERMINATED
        if state.truncated:
            return TerminationReason.TRUNCATED
        if self._stop_requested.is_set():
            return TerminationReason.STOPPED
        if self.max_episode_steps is not None and steps >= self.max_episode_steps:
            return TerminationReason.MAX_STEPS
        return None

    def _notify(self, event: RuntimeEvent) -> None:
        for observer in self.observers:
            try:
                observer.on_event(event)
            except Exception:
                logger.exception(
                    "Runtime observer %r failed while handling %s.",
                    observer,
                    type(event).__name__,
                )


__all__ = ["Runtime"]
