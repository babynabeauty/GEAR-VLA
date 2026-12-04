"""Device-local, frozen LAPA target generation for teacher-forced training."""

from __future__ import annotations

from contextlib import nullcontext
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

import torch
from torch import nn

from gear_vla.models.action_tokenizer.lapa import load_lapa_dual_tokenizer
from gear_vla.models.action_tokenizer.latent_action_tokenizer import (
    LatentActionTokenConfig,
)
from gear_vla.shared.types import Observation, TrainingTargets

from .config import TrainConfig


class LatentTargetPreparer(Protocol):
    metadata: Mapping[str, Any]

    def prepare_batch(
        self,
        observation: Observation,
        targets: TrainingTargets,
    ) -> tuple[Observation, TrainingTargets]: ...


class OnlineLatentActionTargetEncoder:
    """Generate LAPA IDs and replace preallocated VLM token positions."""

    def __init__(
        self,
        tokenizer_path: str | Path,
        *,
        raw_to_tokenizer_id: torch.Tensor,
        expected_config: LatentActionTokenConfig,
    ) -> None:
        self.tokenizer_path = Path(tokenizer_path)
        self.tokenizer = load_lapa_dual_tokenizer(self.tokenizer_path)
        if self.tokenizer.config != expected_config:
            raise ValueError(
                "LAPA tokenizer configuration does not match model.latent_action_tokens."
            )
        self.tokenizer.eval()
        for parameter in self.tokenizer.parameters():
            parameter.requires_grad_(False)
        self.raw_to_tokenizer_id = raw_to_tokenizer_id.to(
            device="cpu", dtype=torch.long
        )
        self.metadata = {**self.tokenizer.metadata, "target_source": "online"}

    def _ensure_device(self, device: torch.device) -> None:
        parameter = next(self.tokenizer.parameters(), None)
        if parameter is None or parameter.device != device:
            self.tokenizer.to(device=device)
        self.tokenizer.eval()

    def _extract_ids(
        self,
        video: torch.Tensor,
        frame_mask: torch.Tensor,
    ) -> Mapping[str, torch.Tensor]:
        self._ensure_device(video.device)
        autocast = (
            torch.autocast(device_type=video.device.type, enabled=False)
            if video.device.type in {"cpu", "cuda"}
            else nullcontext()
        )
        with torch.inference_mode(), autocast:
            return self.tokenizer.extract_ids(
                video.to(dtype=torch.float32),
                frame_valid_mask=frame_mask.to(dtype=torch.bool),
            )

    def prepare_batch(
        self,
        observation: Observation,
        targets: TrainingTargets,
    ) -> tuple[Observation, TrainingTargets]:
        video = targets.latent_action_video
        frame_mask = targets.latent_action_frame_mask
        if video is None or frame_mask is None:
            raise KeyError(
                "Online latent targets require video and frame-valid mask tensors."
            )
        output = self._extract_ids(video, frame_mask)
        raw_ids = output["latent_action_ids"].to(dtype=torch.long)
        raw_mask = output["latent_action_id_mask"].to(dtype=torch.bool)
        flat_ids = raw_ids.reshape(raw_ids.shape[0], -1)
        flat_mask = raw_mask.reshape(raw_mask.shape[0], -1)

        model_inputs = dict(observation.model_inputs)
        positions = self._require_tensor(
            model_inputs, "latent_action_id_token_positions"
        ).to(device=flat_ids.device, dtype=torch.long)
        position_mask = self._require_tensor(
            model_inputs, "latent_action_id_token_mask"
        ).to(device=flat_ids.device, dtype=torch.bool)
        labels = self._require_tensor(model_inputs, "labels")
        label_mask = self._require_tensor(
            model_inputs, "latent_action_id_token_label_mask"
        )
        input_ids = observation.tokenized_prompt
        if tuple(positions.shape) != tuple(flat_ids.shape):
            raise ValueError(
                "Online latent token positions must have one slot per generated ID: "
                f"positions={tuple(positions.shape)}, ids={tuple(flat_ids.shape)}."
            )
        if tuple(position_mask.shape) != tuple(flat_ids.shape):
            raise ValueError(
                "Online latent token mask must have one slot per generated ID."
            )
        if input_ids.ndim != 2 or labels.shape != input_ids.shape:
            raise ValueError("VLM input_ids and labels must have shape [B, S].")
        if label_mask.shape != input_ids.shape:
            raise ValueError(
                "latent_action_id_token_label_mask must match VLM input_ids."
            )
        if positions.numel() and (
            int(positions.min().item()) < 0
            or int(positions.max().item()) >= input_ids.shape[1]
        ):
            raise ValueError(
                "Online latent token positions are outside the VLM sequence."
            )
        mapping = self.raw_to_tokenizer_id.to(device=flat_ids.device)
        if flat_ids.numel() and int(flat_ids.max().item()) >= mapping.numel():
            raise ValueError("Generated LAPA ID exceeds the tokenizer mapping.")

        valid = flat_mask & position_mask
        tokenizer_ids = mapping[flat_ids]
        batch_indices = torch.arange(
            flat_ids.shape[0], device=flat_ids.device
        ).unsqueeze(1)
        prepared_input_ids = input_ids.clone()
        prepared_labels = labels.clone()
        prepared_label_mask = label_mask.clone()
        prepared_input_ids[batch_indices, positions] = tokenizer_ids.to(
            device=prepared_input_ids.device,
            dtype=prepared_input_ids.dtype,
        )
        prepared_labels[batch_indices, positions] = tokenizer_ids.to(
            device=prepared_labels.device,
            dtype=prepared_labels.dtype,
        )
        prepared_labels[batch_indices, positions] = prepared_labels[
            batch_indices, positions
        ].masked_fill(~valid.to(device=prepared_labels.device), -100)
        prepared_label_mask[batch_indices, positions] = valid.to(
            device=prepared_label_mask.device
        )

        token_span_info = dict(model_inputs.get("token_span_info", {}))
        latent_span = dict(token_span_info.get("latent_action", {}))
        if latent_span:
            latent_span["mask"] = valid
            token_span_info["latent_action"] = latent_span
        model_inputs.update(
            {
                "labels": prepared_labels,
                "latent_action_id_token_mask": valid,
                "latent_action_id_token_label_mask": prepared_label_mask,
                "token_span_info": token_span_info,
            }
        )
        return (
            replace(
                observation,
                tokenized_prompt=prepared_input_ids,
                model_inputs=model_inputs,
            ),
            replace(
                targets,
                latent_action_ids=raw_ids,
                latent_action_mask=raw_mask,
            ),
        )

    @staticmethod
    def _require_tensor(values: Mapping[str, Any], name: str) -> torch.Tensor:
        value = values.get(name)
        if not torch.is_tensor(value):
            raise KeyError(f"Online latent targets require {name!r} as a tensor.")
        return value


def create_online_latent_target_encoder(
    config: TrainConfig,
    model: nn.Module,
) -> LatentTargetPreparer | None:
    if config.data.latent_action_target_source != "online":
        return None
    if config.model.latent_action_tokens.codec != "lapa_dual":
        raise ValueError(
            "Online target generation currently requires codec='lapa_dual'."
        )
    adapter = getattr(model, "backbone_adapter", None)
    tokenizer_info = getattr(adapter, "gear_vq_tokenizer_info", None)
    token_ids = (
        tokenizer_info.get("token_ids")
        if isinstance(tokenizer_info, Mapping)
        else None
    )
    if not isinstance(token_ids, Sequence) or isinstance(token_ids, (str, bytes)):
        raise RuntimeError(
            "Online latent targets require the model's raw-to-tokenizer ID mapping."
        )
    if len(token_ids) != config.model.latent_action_tokens.codebook_size:
        raise RuntimeError(
            "Online latent targets require the model's raw-to-tokenizer ID mapping."
        )
    assert config.data.latent_action_tokenizer_path is not None
    return OnlineLatentActionTargetEncoder(
        config.data.latent_action_tokenizer_path,
        raw_to_tokenizer_id=torch.tensor(token_ids, dtype=torch.long),
        expected_config=config.model.latent_action_tokens,
    )


__all__ = [
    "LatentTargetPreparer",
    "OnlineLatentActionTargetEncoder",
    "create_online_latent_target_encoder",
]
