from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, MutableMapping

import numpy as np
import torch

from gear_vla.shared.types import Observation
from gear_vla.transforms import move_to_device


@dataclass(frozen=True)
class PolicyTrace:
    canonical_observation: Mapping[str, Any]
    observation: Observation
    predicted_actions: np.ndarray
    output: MutableMapping[str, Any]


class GearVLAPolicy:
    """Apply shared robot transforms around the public GearVLA model API."""

    def __init__(
        self,
        *,
        model: Any,
        inputs: Callable[[Mapping[str, Any]], Mapping[str, Any]],
        outputs: Callable[[Mapping[str, Any]], MutableMapping[str, Any]],
        model_transform: Callable[[Mapping[str, Any]], Observation] | None = None,
        device: str | torch.device = "cpu",
        dtype: torch.dtype = torch.float32,
        num_steps: int = 5,
        execute_steps: int | None = None,
        replan_interval: int | None = None,
        timeout_s: float = 10.0,
    ) -> None:
        self.model = model
        self.inputs = inputs
        self.outputs = outputs
        self.model_transform = model_transform or self._observation_from_payload
        self.device = torch.device(device)
        self.dtype = dtype
        self.num_steps = int(num_steps)
        self.execute_steps = execute_steps
        self.replan_interval = replan_interval
        self.timeout_s = float(timeout_s)
        if self.num_steps <= 0:
            raise ValueError("num_steps must be positive.")
        if self.timeout_s <= 0:
            raise ValueError("timeout_s must be positive.")
        if hasattr(self.model, "to"):
            self.model.to(device=self.device, dtype=self.dtype)
        if hasattr(self.model, "eval"):
            self.model.eval()

    @staticmethod
    def _observation_from_payload(payload: Mapping[str, Any]) -> Observation:
        observation = payload.get("observation")
        if not isinstance(observation, Observation):
            raise TypeError(
                "Policy inputs must provide Observation or configure model_transform."
            )
        return observation

    def infer(self, data: Mapping[str, Any]) -> MutableMapping[str, Any]:
        return self.infer_with_trace(data).output

    def infer_with_trace(self, data: Mapping[str, Any]) -> PolicyTrace:
        canonical = dict(self.inputs(data))
        observation = self.model_transform(canonical)
        observation = move_to_device(observation, self.device, dtype=self.dtype)
        started = time.monotonic()
        with torch.no_grad():
            prediction = self.model.sample_actions(
                observation,
                num_steps=self.num_steps,
            )
        predicted_actions = prediction.actions.detach().to(
            device="cpu",
            dtype=torch.float32,
        ).numpy()
        output = self.outputs({**canonical, "predicted_actions": predicted_actions})
        elapsed_s = time.monotonic() - started
        if elapsed_s > self.timeout_s:
            raise TimeoutError(
                f"Policy inference exceeded timeout_s={self.timeout_s}: {elapsed_s:.3f}s."
            )
        limits = [
            limit
            for limit in (self.execute_steps, self.replan_interval)
            if limit is not None
        ]
        action_limit = min(limits) if limits else None
        if action_limit is not None and "actions" in output:
            output["actions"] = output["actions"][:action_limit]
        output["policy_timing"] = {"infer_ms": elapsed_s * 1000.0}
        return PolicyTrace(
            canonical_observation=canonical,
            observation=observation,
            predicted_actions=predicted_actions,
            output=output,
        )

    def reset(self) -> None:
        reset = getattr(self.inputs, "reset", None)
        if callable(reset):
            reset()


__all__ = ["GearVLAPolicy", "PolicyTrace"]
