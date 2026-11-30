from __future__ import annotations

import threading
import time
from typing import Any, Mapping

import pytest

from gear_vla_client.runtime import (
    EnvironmentState,
    EpisodeEnded,
    EpisodeStarted,
    Runtime,
    StepCompleted,
    TerminationReason,
)


class _CountingEnvironment:
    def __init__(self) -> None:
        self.actions: list[Mapping[str, Any]] = []
        self.reset_count = 0

    def reset(self) -> EnvironmentState:
        self.reset_count += 1
        return EnvironmentState(observation={"step": 0})

    def step(self, action: Mapping[str, Any]) -> EnvironmentState:
        self.actions.append(action)
        return EnvironmentState(observation={"step": len(self.actions)})


class _Agent:
    def __init__(self) -> None:
        self.observations: list[Mapping[str, Any]] = []
        self.reset_count = 0

    def act(self, observation: Mapping[str, Any]) -> dict[str, int]:
        self.observations.append(observation)
        return {"action": len(self.observations)}

    def reset(self) -> None:
        self.reset_count += 1


class _Observer:
    def __init__(self) -> None:
        self.events: list[object] = []

    def on_event(self, event: object) -> None:
        self.events.append(event)


def test_runtime_stops_after_exact_maximum_steps_and_emits_events() -> None:
    environment = _CountingEnvironment()
    agent = _Agent()
    observer = _Observer()
    runtime = Runtime(
        environment=environment,
        agent=agent,
        observers=[observer],
        max_episode_steps=2,
    )

    result = runtime.run_episode(episode_index=3)

    assert result.steps == 2
    assert result.termination == TerminationReason.MAX_STEPS
    assert result.success is None
    assert environment.reset_count == 1
    assert agent.reset_count == 1
    assert environment.actions == [{"action": 1}, {"action": 2}]
    assert agent.observations == [{"step": 0}, {"step": 1}]
    assert [type(event) for event in observer.events] == [
        EpisodeStarted,
        StepCompleted,
        StepCompleted,
        EpisodeEnded,
    ]
    assert observer.events[-1].result == result


class _SuccessfulEnvironment:
    def __init__(self) -> None:
        self.episode_step = 0
        self.reset_count = 0

    def reset(self) -> EnvironmentState:
        self.episode_step = 0
        self.reset_count += 1
        return EnvironmentState(observation={"episode": self.reset_count})

    def step(self, action: Mapping[str, Any]) -> EnvironmentState:
        del action
        self.episode_step += 1
        return EnvironmentState(
            observation={"episode": self.reset_count},
            terminated=True,
            success=True,
            info={"episode_step": self.episode_step},
        )


def test_runtime_runs_multiple_successful_episodes() -> None:
    environment = _SuccessfulEnvironment()
    agent = _Agent()
    runtime = Runtime(environment=environment, agent=agent)

    results = runtime.run(num_episodes=2)

    assert [result.termination for result in results] == [
        TerminationReason.TERMINATED,
        TerminationReason.TERMINATED,
    ]
    assert [result.success for result in results] == [True, True]
    assert [result.steps for result in results] == [1, 1]
    assert environment.reset_count == 2
    assert agent.reset_count == 2


class _FailingEnvironment(_CountingEnvironment):
    def step(self, action: Mapping[str, Any]) -> EnvironmentState:
        del action
        raise RuntimeError("actuator unavailable")


def test_runtime_emits_error_result_before_reraising() -> None:
    observer = _Observer()
    runtime = Runtime(
        environment=_FailingEnvironment(),
        agent=_Agent(),
        observers=[observer],
    )

    with pytest.raises(RuntimeError, match="actuator unavailable"):
        runtime.run_episode()

    assert [type(event) for event in observer.events] == [
        EpisodeStarted,
        EpisodeEnded,
    ]
    result = observer.events[-1].result
    assert result.termination == TerminationReason.ERROR
    assert result.steps == 0
    assert result.success is None
    assert result.error == "RuntimeError: actuator unavailable"


class _StoppingObserver:
    def __init__(self) -> None:
        self.runtime: Runtime | None = None

    def on_event(self, event: object) -> None:
        if isinstance(event, StepCompleted):
            assert self.runtime is not None
            self.runtime.stop()


def test_runtime_can_be_stopped_after_a_completed_step() -> None:
    environment = _CountingEnvironment()
    observer = _StoppingObserver()
    runtime = Runtime(
        environment=environment,
        agent=_Agent(),
        observers=[observer],
    )
    observer.runtime = runtime

    result = runtime.run_episode()

    assert result.termination == TerminationReason.STOPPED
    assert result.steps == 1
    assert len(environment.actions) == 1


def test_runtime_can_limit_wall_clock_step_rate() -> None:
    runtime = Runtime(
        environment=_CountingEnvironment(),
        agent=_Agent(),
        max_episode_steps=2,
        max_hz=100.0,
    )

    started = time.monotonic()
    result = runtime.run_episode()

    assert result.steps == 2
    assert time.monotonic() - started >= 0.009


class _FailingObserver:
    def on_event(self, event: object) -> None:
        if isinstance(event, StepCompleted):
            raise RuntimeError("recorder unavailable")


def test_observer_failure_does_not_interrupt_control_loop() -> None:
    recording_observer = _Observer()
    runtime = Runtime(
        environment=_CountingEnvironment(),
        agent=_Agent(),
        observers=[_FailingObserver(), recording_observer],
        max_episode_steps=2,
    )

    result = runtime.run_episode()

    assert result.termination == TerminationReason.MAX_STEPS
    assert result.steps == 2
    assert [type(event) for event in recording_observer.events] == [
        EpisodeStarted,
        StepCompleted,
        StepCompleted,
        EpisodeEnded,
    ]


class _ResetFailingEnvironment(_CountingEnvironment):
    def reset(self) -> EnvironmentState:
        raise RuntimeError("reset failed")


def test_runtime_reports_initialization_error() -> None:
    observer = _Observer()
    runtime = Runtime(
        environment=_ResetFailingEnvironment(),
        agent=_Agent(),
        observers=[observer],
    )

    with pytest.raises(RuntimeError, match="reset failed"):
        runtime.run_episode()

    assert [type(event) for event in observer.events] == [EpisodeEnded]
    result = observer.events[0].result
    assert result.termination == TerminationReason.ERROR
    assert result.steps == 0
    assert result.final_state is None
    assert result.error == "RuntimeError: reset failed"


def test_stop_requested_before_episode_prevents_actions() -> None:
    environment = _CountingEnvironment()
    runtime = Runtime(
        environment=environment,
        agent=_Agent(),
        max_episode_steps=1,
    )
    runtime.stop()

    result = runtime.run_episode()

    assert result.termination == TerminationReason.STOPPED
    assert result.steps == 0
    assert environment.actions == []


class _DelayedStopObserver:
    def __init__(self) -> None:
        self.runtime: Runtime | None = None
        self.thread: threading.Thread | None = None

    def on_event(self, event: object) -> None:
        if not isinstance(event, StepCompleted):
            return
        assert self.runtime is not None

        def stop_later() -> None:
            time.sleep(0.02)
            assert self.runtime is not None
            self.runtime.stop()

        self.thread = threading.Thread(target=stop_later)
        self.thread.start()


def test_stop_interrupts_wall_clock_rate_limit_wait() -> None:
    observer = _DelayedStopObserver()
    runtime = Runtime(
        environment=_CountingEnvironment(),
        agent=_Agent(),
        observers=[observer],
        max_episode_steps=2,
        max_hz=1.0,
    )
    observer.runtime = runtime

    started = time.monotonic()
    result = runtime.run_episode()
    elapsed_s = time.monotonic() - started
    assert observer.thread is not None
    observer.thread.join()

    assert result.termination == TerminationReason.STOPPED
    assert result.steps == 1
    assert elapsed_s < 0.5
