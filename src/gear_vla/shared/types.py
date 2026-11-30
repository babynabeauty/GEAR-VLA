from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping

import torch


@dataclass(frozen=True)
class Observation:
    """Model inputs shared by training and inference."""

    images: dict[str, torch.Tensor]
    image_masks: dict[str, torch.Tensor]
    state: torch.Tensor
    tokenized_prompt: torch.Tensor
    prompt_mask: torch.Tensor
    state_projector_id: torch.Tensor
    state_valid_mask: torch.Tensor | None = None
    token_padding_id: int = 0
    model_inputs: Mapping[str, Any] = field(default_factory=dict)

    def validate(self) -> None:
        if not self.images:
            raise ValueError("Observation.images must contain at least one camera.")
        if set(self.images) != set(self.image_masks):
            raise ValueError("Observation image masks must match the image keys.")
        if self.state.ndim != 3:
            raise ValueError("Observation.state must have shape [B, T, D].")
        if (
            self.state_valid_mask is not None
            and self.state_valid_mask.shape != self.state.shape
        ):
            raise ValueError("state_valid_mask must match Observation.state.")
        if (
            self.state_valid_mask is not None
            and self.state_valid_mask.dtype != torch.bool
        ):
            raise ValueError("state_valid_mask must be boolean.")
        if self.tokenized_prompt.ndim != 2:
            raise ValueError("tokenized_prompt must have shape [B, L].")
        if self.prompt_mask.shape != self.tokenized_prompt.shape:
            raise ValueError("prompt_mask must match tokenized_prompt.")
        if self.token_padding_id < 0:
            raise ValueError("token_padding_id must be non-negative.")
        if self.state_projector_id.ndim != 1:
            raise ValueError("state_projector_id must have shape [B].")


@dataclass(frozen=True)
class TrainingTargets:
    """Supervision kept separate from model observations."""

    actions: torch.Tensor
    action_mask: torch.Tensor
    fast_token_ids: torch.Tensor | None = None
    latent_action_ids: torch.Tensor | None = None
    latent_action_mask: torch.Tensor | None = None
    latent_action_video: torch.Tensor | None = None
    latent_action_frame_mask: torch.Tensor | None = None
    language_labels: torch.Tensor | None = None

    def validate(self) -> None:
        if self.actions.ndim != 3:
            raise ValueError("TrainingTargets.actions must have shape [B, T, D].")
        if self.action_mask.shape != self.actions.shape:
            raise ValueError("action_mask must match actions.")
        if self.latent_action_mask is not None:
            if self.latent_action_ids is None:
                raise ValueError("latent_action_mask requires latent_action_ids.")
            if self.latent_action_mask.shape != self.latent_action_ids.shape:
                raise ValueError("latent_action_mask must match latent_action_ids.")
        if self.latent_action_video is not None:
            if self.latent_action_video.ndim != 5:
                raise ValueError(
                    "latent_action_video must have shape [B, F, 3, H, W]."
                )
            if self.latent_action_video.shape[2] != 3:
                raise ValueError("latent_action_video must contain RGB frames.")
            if self.latent_action_frame_mask is None:
                raise ValueError(
                    "latent_action_video requires latent_action_frame_mask."
                )
            if self.latent_action_frame_mask.shape != self.latent_action_video.shape[:2]:
                raise ValueError(
                    "latent_action_frame_mask must match video [B, F]."
                )
        elif self.latent_action_frame_mask is not None:
            raise ValueError(
                "latent_action_frame_mask requires latent_action_video."
            )


@dataclass(frozen=True)
class TrainingBatch:
    observation: Observation
    targets: TrainingTargets

    def validate(self) -> None:
        self.observation.validate()
        self.targets.validate()
        if self.observation.state.shape[0] != self.targets.actions.shape[0]:
            raise ValueError("Observation and targets must have the same batch size.")


TensorMapping = Mapping[str, torch.Tensor]

__all__ = ["Observation", "TrainingBatch", "TrainingTargets"]
