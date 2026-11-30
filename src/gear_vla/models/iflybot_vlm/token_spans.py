"""Token-span validation and modality attention masks."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import torch

from gear_vla.models.gear_vla_config import GearVLAConfig


DROP_WRIST_INDEX = 0
DROP_STATE_INDEX = 1
MODE_KEEP = 0
MODE_DROP_WRIST = 1
MODE_DROP_STATE = 2
MODE_DROP_BOTH = 3


def _validate_dropout(
    *,
    wrist_probability: float,
    state_probability: float,
    both_probability: float,
    keep_probability: float,
) -> None:
    probabilities = (
        wrist_probability,
        state_probability,
        both_probability,
        keep_probability,
    )
    if any(value < 0.0 or value > 1.0 for value in probabilities):
        raise ValueError("Attention modality dropout probabilities must be in [0, 1].")
    if abs(sum(probabilities) - 1.0) > 1e-6:
        raise ValueError("Attention modality dropout probabilities must sum to one.")


def _sample_dropout(
    *,
    batch_size: int,
    device: torch.device,
    wrist_probability: float,
    state_probability: float,
    both_probability: float,
    keep_probability: float,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    if batch_size < 1:
        raise ValueError(f"batch_size must be positive, got {batch_size}")
    _validate_dropout(
        wrist_probability=wrist_probability,
        state_probability=state_probability,
        both_probability=both_probability,
        keep_probability=keep_probability,
    )
    probabilities = torch.tensor(
        [
            keep_probability,
            wrist_probability,
            state_probability,
            both_probability,
        ],
        device=device,
        dtype=torch.float32,
    )
    modes = torch.multinomial(
        probabilities,
        num_samples=batch_size,
        replacement=True,
        generator=generator,
    )
    flags = torch.stack(
        [
            (modes == MODE_DROP_WRIST) | (modes == MODE_DROP_BOTH),
            (modes == MODE_DROP_STATE) | (modes == MODE_DROP_BOTH),
        ],
        dim=-1,
    )
    return flags


class TokenSpans:
    def __init__(self, config: GearVLAConfig) -> None:
        self.config = config
        self.last_dropout_mask: torch.Tensor | None = None

    def _ensure_vq_positions(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        required = ("latent_action_id_token_positions", "latent_action_id_token_mask")
        missing = [key for key in required if key not in batch]
        if missing:
            raise KeyError(
                "Real GEAR VQ-ID action conditioning requires generated or teacher-forced "
                f"token positions, missing={missing}."
            )
        positions = batch["latent_action_id_token_positions"]
        mask = batch["latent_action_id_token_mask"]
        if positions.ndim != 2 or mask.shape != positions.shape:
            raise ValueError("Real GEAR VQ-ID positions/mask must have shape [B, N].")
        expected_count = self.config.latent_action_tokens.ids_per_window
        if int(positions.shape[1]) != expected_count:
            raise ValueError(
                "Real GEAR VQ-ID token count does not match tokenizer contract: "
                f"{positions.shape[1]} != {expected_count}"
            )
        return batch

    def latent_positions(self, batch: Dict[str, Any]) -> Tuple[torch.Tensor, torch.Tensor]:
        if not self.config.enable_latent_action_tokens:
            raise RuntimeError("Latent DiT K/V is only available in real GEAR VQ-ID mode.")
        conditioned = self._ensure_vq_positions(batch)
        return (
            conditioned["latent_action_id_token_positions"],
            conditioned["latent_action_id_token_mask"],
        )

    @staticmethod
    def _empty_token_span(
        *,
        batch_size: int,
        device: torch.device,
    ) -> Dict[str, torch.Tensor]:
        return {
            "positions": torch.empty((batch_size, 0), dtype=torch.long, device=device),
            "mask": torch.empty((batch_size, 0), dtype=torch.bool, device=device),
        }

    def ensure_action_spans(
        self,
        batch: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Complete the stable token-span contract for train and deployment batches."""

        positions, mask = self.latent_positions(batch)
        spans = dict(batch.get("token_span_info", {}))
        batch_size = int(positions.shape[0])
        for name in ("head_image", "left_wrist_image", "right_wrist_image"):
            spans.setdefault(
                name,
                self._empty_token_span(batch_size=batch_size, device=positions.device),
            )
        latent_span = {"positions": positions, "mask": mask}
        spans.setdefault(
            "state",
            {
                "positions": batch["state_context_positions"],
                "mask": batch["state_context_mask"],
            }
            if "state_context_positions" in batch
            else self._empty_token_span(batch_size=batch_size, device=positions.device),
        )
        spans["latent_action"] = latent_span
        conditioned = dict(batch)
        conditioned["token_span_info"] = spans
        return conditioned

    @staticmethod
    def _concat_token_spans(
        spans: List[Dict[str, torch.Tensor]],
        *,
        batch_size: int,
        device: torch.device,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        positions = []
        masks = []
        for span in spans:
            span_positions = span["positions"].to(device=device, dtype=torch.long)
            span_mask = span["mask"].to(device=device, dtype=torch.bool)
            if span_positions.ndim != 2 or span_mask.shape != span_positions.shape:
                raise ValueError("token-span positions and mask must have shape [B, N].")
            if span_positions.shape[0] != batch_size:
                raise ValueError("token-span batch size must match input_ids.")
            positions.append(span_positions)
            masks.append(span_mask)
        if not positions:
            return (
                torch.empty((batch_size, 0), dtype=torch.long, device=device),
                torch.empty((batch_size, 0), dtype=torch.bool, device=device),
            )
        return torch.cat(positions, dim=1), torch.cat(masks, dim=1)

    def apply_dropout(
        self,
        batch: Dict[str, Any],
        *,
        training: bool,
    ) -> Dict[str, Any]:
        """Remove sampled modalities before visual fusion and VLM conditioning."""

        self.last_dropout_mask = None
        if not training or not self.config.modality_dropout_enabled:
            return batch

        attention_mask = batch.get("attention_mask")
        input_ids = batch.get("input_ids")
        if attention_mask is None or input_ids is None:
            raise KeyError("Modality dropout requires input_ids and attention_mask.")
        if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
            raise ValueError(
                "Modality dropout requires input_ids and attention_mask with matching [B, S] shapes."
            )

        batch_size = int(input_ids.shape[0])
        flags = _sample_dropout(
            batch_size=batch_size,
            device=input_ids.device,
            wrist_probability=self.config.modality_dropout_wrist_probability,
            state_probability=self.config.modality_dropout_state_probability,
            both_probability=self.config.modality_dropout_both_probability,
            keep_probability=self.config.modality_dropout_keep_probability,
        )
        conditioned = dict(batch)
        conditioned["modality_dropout_mask"] = flags

        drop_wrist = flags[:, DROP_WRIST_INDEX]
        drop_state = flags[:, DROP_STATE_INDEX]
        if bool((drop_wrist | drop_state).any().item()):
            # Mask keys for every VLM query, including other prompt tokens that
            # could otherwise relay the dropped modality into the Flow cache.
            conditioned["attention_mask"] = attention_mask.clone()
            spans = conditioned["token_span_info"]
            for names, dropped in (
                (("left_wrist_image", "right_wrist_image"), drop_wrist),
                (("state",), drop_state),
            ):
                if not bool(dropped.any().item()):
                    continue
                positions, valid = self._concat_token_spans(
                    [spans[name] for name in names],
                    batch_size=batch_size,
                    device=attention_mask.device,
                )
                selected = valid & dropped.to(attention_mask.device)[:, None]
                keys = positions[selected]
                if bool(((keys < 0) | (keys >= attention_mask.shape[1])).any().item()):
                    raise ValueError("Dropped modality token position falls outside the VLM sequence.")
                rows = torch.arange(batch_size, device=attention_mask.device)[:, None]
                conditioned["attention_mask"][rows.expand_as(positions)[selected], keys] = 0

        if bool(drop_wrist.any().item()):
            camera_mask = batch["camera_valid_mask"]
            if tuple(camera_mask.shape) != (batch_size, 3):
                raise ValueError("Wrist dropout requires head/left/right camera_valid_mask [B, 3].")
            dropped_views = torch.zeros_like(camera_mask, dtype=torch.bool)
            dropped_views[:, 1:] = drop_wrist.to(camera_mask.device)[:, None]
            # Blank both physical wrists and LIBERO's copied VGGT wrist before
            # cross-view fusion. Keep the physical camera masks unchanged:
            # changing them per random draw changes VGGT's module call count,
            # which can desynchronize ZeRO-3 parameter gathers across ranks.
            pixels = batch["pixel_values"]
            geometry_images = batch["vggt_images"]
            if pixels.ndim != 4 or pixels.shape[0] != batch_size * 3:
                raise ValueError("Wrist dropout requires pixel_values [B * 3, C, H, W].")
            if geometry_images.ndim != 5 or tuple(geometry_images.shape[:2]) != (batch_size, 3):
                raise ValueError("Wrist dropout requires vggt_images [B, 3, C, H, W].")
            conditioned["pixel_values"] = pixels.masked_fill(
                dropped_views.to(pixels.device).reshape(-1, 1, 1, 1), 0.0
            )
            conditioned["vggt_images"] = geometry_images.masked_fill(
                dropped_views.to(geometry_images.device)[:, :, None, None, None], 0.0
            )

        if bool(drop_state.any().item()) and "state_projector_inputs" in batch:
            state = batch["state_projector_inputs"]
            conditioned["state_projector_inputs"] = state.masked_fill(
                drop_state.to(state.device)[:, None, None], 0.0
            )

        self.last_dropout_mask = flags
        return conditioned


__all__ = ["TokenSpans"]
