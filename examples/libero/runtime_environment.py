from __future__ import annotations

import logging
from typing import Any, Mapping

import numpy as np

from gear_vla_client import build_libero_observation
from gear_vla_client.runtime import EnvironmentState


_SETTLING_ACTION = np.array([0.0] * 6 + [-1.0], dtype=np.float32)
LOGGER = logging.getLogger("gear_vla.libero.gripper")


def _gripper_opening(observation: Mapping[str, Any]) -> float:
    gripper_qpos = np.asarray(
        observation["robot0_gripper_qpos"], dtype=np.float32
    ).reshape(-1)
    if gripper_qpos.shape != (2,):
        raise ValueError(
            "LIBERO gripper observation must contain two finger positions."
        )
    return float(
        np.clip(abs(float(gripper_qpos[0] - gripper_qpos[1])) / 0.08, 0.0, 1.0)
    )


class LiberoEnvironmentAdapter:
    """Expose a LIBERO simulator episode through the runtime Environment seam."""

    def __init__(
        self,
        environment: Any,
        *,
        instruction: str,
        initial_state: np.ndarray,
        wait_steps: int,
    ) -> None:
        if wait_steps < 0:
            raise ValueError("wait_steps cannot be negative.")
        self.environment = environment
        self.instruction = str(instruction)
        self.initial_state = np.asarray(initial_state)
        self.wait_steps = int(wait_steps)
        self._raw_observation: Mapping[str, Any] | None = None
        self._gripper_open = 1.0
        self._step_index = 0
        self._last_gripper_command: float | None = None

    def reset(self) -> EnvironmentState:
        self._step_index = 0
        self._last_gripper_command = None
        self.environment.reset()
        raw_observation = self.environment.set_init_state(self.initial_state)
        controllers = [robot.controller for robot in self.environment.env.robots]
        if not controllers:
            raise RuntimeError("LIBERO environment exposes no robot controllers.")
        for controller in controllers:
            controller.use_delta = True

        done = False
        raw_info: Mapping[str, Any] = {}
        try:
            for _ in range(self.wait_steps):
                raw_observation, _, done, raw_info = self.environment.step(
                    _SETTLING_ACTION
                )
                if done:
                    break
        finally:
            for controller in controllers:
                controller.use_delta = False

        self._gripper_open = _gripper_opening(raw_observation)
        self._raw_observation = raw_observation
        return self._state(done=bool(done), raw_info=raw_info)

    def step(self, action: Mapping[str, Any]) -> EnvironmentState:
        if action.get("action_reference") != "absolute_target_pose":
            raise ValueError(
                "LIBERO actions require action_reference='absolute_target_pose'."
            )
        target = np.asarray(action.get("actions"), dtype=np.float32).reshape(-1)
        if target.shape != (7,):
            raise ValueError(
                f"LIBERO runtime actions must have shape [7], got {target.shape}."
            )
        if not np.isfinite(target).all():
            raise ValueError("LIBERO runtime actions must contain only finite values.")
        gripper_command = float(target[6])
        if gripper_command != self._last_gripper_command:
            LOGGER.info(
                "step=%d gripper_command=%+.0f sensed_open=%.4f",
                self._step_index,
                gripper_command,
                self._gripper_open,
            )
            self._last_gripper_command = gripper_command
        raw_observation, _, done, raw_info = self.environment.step(target)
        self._step_index += 1
        self._gripper_open = _gripper_opening(raw_observation)
        self._raw_observation = raw_observation
        return self._state(done=bool(done), raw_info=raw_info)

    def _state(self, *, done: bool, raw_info: Mapping[str, Any]) -> EnvironmentState:
        if self._raw_observation is None:
            raise RuntimeError("LIBERO environment must be reset before use.")
        controllers = [robot.controller for robot in self.environment.env.robots]
        if len(controllers) != 1:
            raise RuntimeError("LIBERO evaluation requires exactly one robot controller.")
        controller = controllers[0]
        controller.update(force=True)
        observation = build_libero_observation(
            self._raw_observation,
            instruction=self.instruction,
            controller_site_position=controller.ee_pos,
            controller_site_rotation=controller.ee_ori_mat,
        )
        display_frame = np.ascontiguousarray(
            np.asarray(self._raw_observation["agentview_image"])[::-1, ::-1]
        )
        success = self._success(done=done, raw_info=raw_info)
        return EnvironmentState(
            observation=observation,
            terminated=done or success,
            success=success,
            info={
                "frame": display_frame,
                "environment": dict(raw_info),
            },
        )

    def _success(self, *, done: bool, raw_info: Mapping[str, Any]) -> bool:
        if "success" in raw_info:
            return bool(raw_info["success"])
        if done:
            return True
        check_success = getattr(self.environment, "check_success", None)
        return bool(check_success()) if callable(check_success) else False


__all__ = ["LiberoEnvironmentAdapter"]
