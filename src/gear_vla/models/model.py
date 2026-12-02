from __future__ import annotations

from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from torch import nn

from gear_vla.shared.types import Observation, TrainingTargets

from .gear_vla_config import GearVLAConfig


@dataclass(frozen=True)
class ActionPrediction:
    actions: torch.Tensor


class GearVLAModel(nn.Module, ABC):
    """Public model boundary used by both Trainer and GearVLAPolicy."""

    def __init__(self) -> None:
        super().__init__()
        self.checkpoint_contract: Mapping[str, Any] | None = None
        self.checkpoint_path: Path | None = None
        self.checkpoint_step: int | None = None
        self.checkpoint_sha256: str | None = None

    @abstractmethod
    def compute_loss(
        self,
        observation: Observation,
        targets: TrainingTargets,
    ) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    def forward(
        self,
        observation: Observation,
        targets: TrainingTargets,
    ) -> dict[str, torch.Tensor]:
        return self.compute_loss(observation, targets)

    def set_diagnostics_enabled(self, enabled: bool) -> None:
        self._diagnostics_enabled = bool(enabled)

    @abstractmethod
    def get_checkpoint_weights(
        self,
        state_dict: Mapping[str, torch.Tensor] | None = None,
    ) -> dict[str, Mapping[str, torch.Tensor]]:
        raise NotImplementedError

    @abstractmethod
    def load_checkpoint_weights(
        self,
        state: Mapping[str, Mapping[str, torch.Tensor]],
    ) -> None:
        raise NotImplementedError

    @abstractmethod
    def sample_actions(
        self,
        observation: Observation,
        *,
        noise: torch.Tensor | None = None,
        num_steps: int | None = None,
    ) -> ActionPrediction:
        raise NotImplementedError


class DebugGearVLA(GearVLAModel):
    """Small deterministic backend for public smoke tests and examples."""

    def __init__(self, config: GearVLAConfig) -> None:
        super().__init__()
        self.config = config
        self.action_scale = nn.Parameter(torch.ones(()))

    def get_checkpoint_weights(
        self,
        state_dict: Mapping[str, torch.Tensor] | None = None,
    ) -> dict[str, Mapping[str, torch.Tensor]]:
        flat_state = self.state_dict() if state_dict is None else state_dict
        if set(flat_state) != {"action_scale"}:
            raise ValueError(
                "Debug checkpoint state must contain only action_scale."
            )
        return {
            "vlm": OrderedDict(),
            "action_head": OrderedDict(action_scale=flat_state["action_scale"]),
            "state_projector": OrderedDict(),
        }

    def load_checkpoint_weights(
        self,
        state: Mapping[str, Mapping[str, torch.Tensor]],
    ) -> None:
        if state.get("vlm") or state.get("state_projector"):
            raise ValueError("Debug checkpoints require empty VLM and projector state.")
        if set(state["action_head"]) != {"action_scale"}:
            raise ValueError("Debug checkpoint action weights must contain only action_scale.")
        self.load_state_dict(
            {"action_scale": state["action_head"]["action_scale"]},
            strict=True,
        )

    def _base_actions(self, observation: Observation) -> torch.Tensor:
        state = observation.state[:, -1]
        if observation.state_valid_mask is not None:
            state = state.masked_fill(
                ~observation.state_valid_mask[:, -1],
                0.0,
            )
        if state.shape[-1] < self.config.action_dim:
            state = torch.nn.functional.pad(
                state,
                (0, self.config.action_dim - state.shape[-1]),
            )
        state = state[:, : self.config.action_dim]
        actions = state[:, None].expand(-1, self.config.action_horizon, -1).clone()
        if self.config.action_dim >= 8:
            actions[..., 3] = 1.0
            actions[..., 7] = 1.0
        if self.config.action_dim >= 18:
            actions[..., 13] = 1.0
            actions[..., 17] = 1.0
        return actions * self.action_scale

    def compute_loss(
        self,
        observation: Observation,
        targets: TrainingTargets,
    ) -> dict[str, torch.Tensor]:
        prediction = self._base_actions(observation)
        mask = targets.action_mask.to(dtype=prediction.dtype)
        error = (prediction - targets.actions).square() * mask
        denominator = mask.sum().clamp_min(1.0)
        loss = error.sum() / denominator
        metrics = {"loss": loss, "flow_loss": loss}
        if getattr(self, "_diagnostics_enabled", False):
            metrics.update(
                {
                    "stage1/state_feature_norm": observation.state.detach()
                    .float()
                    .square()
                    .mean()
                    .sqrt(),
                    "stage1/state_context_count": torch.tensor(
                        float(observation.state.shape[1]),
                        device=observation.state.device,
                    ),
                    "stage2/action_target_norm": targets.actions.detach()
                    .float()
                    .square()
                    .mean()
                    .sqrt(),
                    "stage2/action_mask_ratio": targets.action_mask.detach()
                    .float()
                    .mean(),
                }
            )
            if targets.fast_token_ids is not None:
                metrics["stage1/valid_fast_tokens"] = torch.tensor(
                    float(targets.fast_token_ids.numel()),
                    device=loss.device,
                )
            if targets.latent_action_mask is not None:
                metrics["stage1/valid_latent_tokens"] = (
                    targets.latent_action_mask.detach().float().sum()
                )
        return metrics

    @torch.no_grad()
    def sample_actions(
        self,
        observation: Observation,
        *,
        noise: torch.Tensor | None = None,
        num_steps: int | None = None,
    ) -> ActionPrediction:
        del num_steps
        actions = self._base_actions(observation)
        if noise is not None:
            if noise.shape != actions.shape:
                raise ValueError("noise must match the sampled action chunk shape.")
            actions = actions + noise
        return ActionPrediction(actions=actions)


def _image_tensor(value: Any) -> torch.Tensor:
    tensor = torch.from_numpy(np.asarray(value).copy())
    if tensor.ndim != 3:
        raise ValueError(f"Canonical images must be HWC arrays, got {tuple(tensor.shape)}.")
    if tensor.shape[-1] != 3:
        raise ValueError("Canonical images must have three RGB channels.")
    return tensor.permute(2, 0, 1).unsqueeze(0).to(dtype=torch.float32) / 255.0


def create_observation(
    canonical: Mapping[str, Any],
    targets: Mapping[str, Any] | None = None,
    *,
    config: GearVLAConfig | None = None,
) -> Observation:
    del targets
    instruction = str(canonical.get("instruction", ""))
    encoded = list(instruction.encode("utf-8")) or [0]
    images = {name: _image_tensor(value) for name, value in canonical["images"].items()}
    mask_values = np.asarray(canonical["image_masks"], dtype=bool)
    image_masks = {
        name: torch.tensor([bool(mask_values[index])])
        for index, name in enumerate(images)
    }
    state = torch.as_tensor(np.asarray(canonical["state"]), dtype=torch.float32)
    if state.ndim == 2:
        state = state.unsqueeze(0)
    state_valid_mask = torch.as_tensor(
        np.asarray(
            canonical.get(
                "state_projector_valid_mask",
                np.ones(np.asarray(canonical["state"]).shape, dtype=bool),
            )
        ),
        dtype=torch.bool,
    )
    if state_valid_mask.ndim == 2:
        state_valid_mask = state_valid_mask.unsqueeze(0)
    default_projector = (
        config.state_projector_names[0] if config is not None else "default"
    )
    projector_name = str(
        canonical.get("state_projector_name", default_projector)
    )
    projector_id = (
        config.state_projector_index(projector_name)
        if config is not None
        else 0
    )
    observation = Observation(
        images=images,
        image_masks=image_masks,
        state=state,
        tokenized_prompt=torch.tensor([encoded], dtype=torch.long),
        prompt_mask=torch.ones(1, len(encoded), dtype=torch.bool),
        state_projector_id=torch.tensor([projector_id], dtype=torch.long),
        state_valid_mask=state_valid_mask,
    )
    observation.validate()
    return observation


def create_model(
    config: GearVLAConfig,
    *,
    torch_dtype: torch.dtype | None = None,
) -> GearVLAModel:
    config.validate()
    if config.architecture == "debug":
        model = DebugGearVLA(config)
        return model.to(dtype=torch_dtype) if torch_dtype is not None else model
    from .gear_vla import create_gear_vla_model

    return create_gear_vla_model(config, torch_dtype=torch_dtype)


def create_model_transform(config: GearVLAConfig):
    config.validate()
    if config.architecture == "debug":
        return partial(create_observation, config=config)
    from .iflybot_vlm.transform import InternVLVGGTTransform

    return InternVLVGGTTransform(config)


__all__ = [
    "ActionPrediction",
    "DebugGearVLA",
    "GearVLAModel",
    "create_model",
    "create_model_transform",
    "create_observation",
]
