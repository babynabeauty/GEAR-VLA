from __future__ import annotations

import numpy as np
import pytest

from examples.libero import runtime_environment
from examples.libero.runtime_environment import LiberoEnvironmentAdapter


def _observation() -> dict[str, np.ndarray]:
    return {
        "agentview_image": np.arange(12, dtype=np.uint8).reshape(2, 2, 3),
        "robot0_eye_in_hand_image": np.arange(12, 24, dtype=np.uint8).reshape(
            2, 2, 3
        ),
        "robot0_eef_pos": np.array([0.25, -0.5, 0.75], dtype=np.float32),
        "robot0_eef_quat": np.array(
            [0.0, 0.0, 2**-0.5, 2**-0.5],
            dtype=np.float32,
        ),
        "robot0_gripper_qpos": np.array([-0.02, 0.02], dtype=np.float32),
    }


class _Controller:
    def __init__(self) -> None:
        self.ee_pos = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        self.ee_ori_mat = np.array(
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        self.use_delta = True
        self.force_updated = False

    def update(self, *, force: bool = False) -> None:
        self.force_updated = force


class _RawEnvironment:
    def __init__(self) -> None:
        self.controller = _Controller()
        self.env = type(
            "EnvironmentState",
            (),
            {"robots": [type("Robot", (), {"controller": self.controller})()]},
        )()
        self.actions: list[np.ndarray] = []

    def reset(self) -> None:
        return None

    def set_init_state(self, initial_state: np.ndarray) -> dict[str, np.ndarray]:
        del initial_state
        return _observation()

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[dict[str, np.ndarray], float, bool, dict]:
        self.actions.append(action)
        observation = _observation()
        observation["robot0_eef_pos"] = np.array(
            [-0.1, 0.2, 0.3], dtype=np.float32
        )
        observation["robot0_eef_quat"] = np.array(
            [0.0, 0.0, 0.0, 1.0], dtype=np.float32
        )
        observation["robot0_gripper_qpos"] = np.array(
            [-0.03, 0.03], dtype=np.float32
        )
        return observation, 0.0, True, {"success": True}


@pytest.fixture(autouse=True)
def _stub_libero_request_builder(monkeypatch: pytest.MonkeyPatch) -> list[tuple[object, object]]:
    calls: list[tuple[object, object]] = []

    def build_request(
        observation: dict[str, np.ndarray],
        *,
        instruction: str,
        controller_site_position: object,
        controller_site_rotation: object,
    ) -> dict[str, object]:
        calls.append((controller_site_position, controller_site_rotation))
        position = np.asarray(controller_site_position, dtype=np.float32)
        rotation = np.asarray(controller_site_rotation, dtype=np.float32)
        gripper_qpos = observation["robot0_gripper_qpos"]
        gripper_open = np.clip(abs(float(gripper_qpos[0] - gripper_qpos[1])) / 0.08, 0.0, 1.0)
        return {
            "state": np.concatenate((position, rotation[:, :2].T.reshape(6), [gripper_open])),
            "prompt": instruction,
        }

    monkeypatch.setattr(runtime_environment, "build_libero_observation", build_request)
    return calls


def test_libero_environment_uses_controller_site_as_next_anchor(
    _stub_libero_request_builder: list[tuple[object, object]],
) -> None:
    raw_environment = _RawEnvironment()
    environment = LiberoEnvironmentAdapter(
        raw_environment,
        instruction="pick",
        initial_state=np.zeros(1),
        wait_steps=0,
    )

    initial = environment.reset()

    np.testing.assert_allclose(
        initial.observation["state"],
        np.array(
            [1.0, 2.0, 3.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.5],
            dtype=np.float32,
        ),
        atol=1e-6,
    )
    assert raw_environment.controller.force_updated
    assert not raw_environment.controller.use_delta

    target = np.array(
        [4.0, 5.0, 6.0, 0.0, 0.0, 0.0, -1.0],
        dtype=np.float32,
    )
    result = environment.step(
        {
            "actions": target,
            "action_reference": "absolute_target_pose",
        }
    )

    assert result.terminated
    assert result.success
    np.testing.assert_array_equal(raw_environment.actions, [target])
    np.testing.assert_allclose(
        result.observation["state"],
        np.array(
            [1.0, 2.0, 3.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.75],
            dtype=np.float32,
        ),
        atol=1e-6,
    )
    np.testing.assert_array_equal(
        result.info["frame"],
        _observation()["agentview_image"][::-1, ::-1],
    )
    assert result.info["frame"].flags.c_contiguous
    position, rotation = _stub_libero_request_builder[-1]
    assert position is raw_environment.controller.ee_pos
    assert rotation is raw_environment.controller.ee_ori_mat


def test_libero_environment_rejects_non_finite_absolute_targets() -> None:
    raw_environment = _RawEnvironment()
    environment = LiberoEnvironmentAdapter(
        raw_environment,
        instruction="pick",
        initial_state=np.zeros(1),
        wait_steps=0,
    )
    environment.reset()

    with pytest.raises(ValueError, match="finite"):
        environment.step(
            {
                "actions": np.array(
                    [np.nan, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0],
                    dtype=np.float32,
                ),
                "action_reference": "absolute_target_pose",
            }
        )

    assert raw_environment.actions == []


class _SuccessEnvironment(_RawEnvironment):
    def __init__(
        self,
        *,
        done: bool,
        info: dict[str, bool],
        check_success_results: list[bool],
    ) -> None:
        super().__init__()
        self.done = done
        self.info = info
        self.check_success_results = list(check_success_results)
        self.check_success_calls = 0

    def step(self, action: np.ndarray) -> tuple[dict[str, np.ndarray], float, bool, dict]:
        self.actions.append(action)
        return _observation(), 0.0, self.done, dict(self.info)

    def check_success(self) -> bool:
        result = self.check_success_results[self.check_success_calls]
        self.check_success_calls += 1
        return result


@pytest.mark.parametrize(
    ("done", "info", "check_success_results", "expected_success", "expected_calls"),
    [
        (True, {"success": False}, [False], False, 1),
        (True, {}, [False], True, 1),
        (False, {}, [False, True], True, 2),
    ],
)
def test_libero_environment_success_priority(
    done: bool,
    info: dict[str, bool],
    check_success_results: list[bool],
    expected_success: bool,
    expected_calls: int,
) -> None:
    raw_environment = _SuccessEnvironment(
        done=done,
        info=info,
        check_success_results=check_success_results,
    )
    environment = LiberoEnvironmentAdapter(
        raw_environment,
        instruction="pick",
        initial_state=np.zeros(1),
        wait_steps=0,
    )
    initial = environment.reset()

    assert not initial.terminated
    result = environment.step(
        {
            "actions": np.zeros(7, dtype=np.float32),
            "action_reference": "absolute_target_pose",
        }
    )

    assert result.terminated
    assert result.success is expected_success
    assert raw_environment.check_success_calls == expected_calls


class _SettlingEnvironment(_RawEnvironment):
    def __init__(self) -> None:
        super().__init__()
        self.delta_modes: list[bool] = []

    def step(self, action: np.ndarray) -> tuple[dict[str, np.ndarray], float, bool, dict]:
        self.actions.append(action)
        self.delta_modes.append(bool(self.controller.use_delta))
        return _observation(), 0.0, False, {"success": False}


def test_libero_environment_settles_in_delta_mode_then_switches_to_absolute() -> None:
    raw_environment = _SettlingEnvironment()
    environment = LiberoEnvironmentAdapter(
        raw_environment,
        instruction="pick",
        initial_state=np.zeros(1),
        wait_steps=2,
    )

    state = environment.reset()

    assert not state.terminated
    assert raw_environment.delta_modes == [True, True]
    assert not raw_environment.controller.use_delta
