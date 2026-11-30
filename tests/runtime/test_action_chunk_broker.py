from __future__ import annotations

from typing import Any, Mapping

import numpy as np
import pytest

from gear_vla_client import ActionChunkBroker


class _RecordingPolicy:
    def __init__(self) -> None:
        self.observations: list[Mapping[str, Any]] = []
        self.reset_count = 0

    def infer(self, observation: Mapping[str, Any]) -> dict[str, Any]:
        chunk_index = len(self.observations)
        self.observations.append(observation)
        start = chunk_index * 10
        return {
            "actions": np.asarray(
                [[start], [start + 1], [start + 2]],
                dtype=np.float32,
            ),
            "action_reference": "absolute_target_pose",
            "chunk_index": chunk_index,
        }

    def reset(self) -> None:
        self.reset_count += 1


def test_action_chunk_broker_reuses_chunk_until_execute_steps() -> None:
    policy = _RecordingPolicy()
    broker = ActionChunkBroker(policy, execute_steps=2)

    first = broker.act({"step": 0})
    second = broker.act({"step": 1})
    third = broker.act({"step": 2})

    np.testing.assert_array_equal(first["actions"], np.asarray([0.0]))
    np.testing.assert_array_equal(second["actions"], np.asarray([1.0]))
    np.testing.assert_array_equal(third["actions"], np.asarray([10.0]))
    assert first["action_reference"] == "absolute_target_pose"
    assert second["chunk_index"] == 0
    assert third["chunk_index"] == 1
    assert policy.observations == [{"step": 0}, {"step": 2}]


def test_action_chunk_broker_reset_discards_chunk_and_metrics() -> None:
    policy = _RecordingPolicy()
    broker = ActionChunkBroker(policy)
    broker.act({"step": 0})
    broker.act({"step": 1})

    assert broker.inference_count == 1
    assert broker.inference_seconds >= 0.0

    broker.reset()

    assert policy.reset_count == 1
    assert broker.inference_count == 0
    assert broker.inference_seconds == 0.0
    result = broker.act({"step": 2})
    np.testing.assert_array_equal(result["actions"], np.asarray([10.0]))
    assert policy.observations == [{"step": 0}, {"step": 2}]


class _FailingResetPolicy(_RecordingPolicy):
    def reset(self) -> None:
        raise RuntimeError("server reset failed")


def test_action_chunk_broker_discards_actions_when_policy_reset_fails() -> None:
    policy = _FailingResetPolicy()
    broker = ActionChunkBroker(policy)
    broker.act({"step": 0})

    with pytest.raises(RuntimeError, match="server reset failed"):
        broker.reset()

    result = broker.act({"step": 1})
    np.testing.assert_array_equal(result["actions"], np.asarray([10.0]))
    assert policy.observations == [{"step": 0}, {"step": 1}]
