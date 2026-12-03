"""Action-space loss transforms retained from the training implementation."""

from __future__ import annotations

from collections.abc import Mapping

import torch
from torch.nn import functional as F  # noqa: N812

IGNORE_INDEX = -100


def rmat6d_to_rotation_matrix(rotation_6d: torch.Tensor) -> torch.Tensor:
    """Project grouped-column rmat6D values onto SO(3)."""

    if rotation_6d.shape[-1] != 6:
        raise ValueError(
            "rotation_6d must have six grouped-column coordinates, got "
            f"shape {tuple(rotation_6d.shape)}"
        )
    epsilon = 1e-6
    column_0_raw = rotation_6d[..., 0:3]
    column_1_raw = rotation_6d[..., 3:6]
    column_0_norm = torch.linalg.vector_norm(
        column_0_raw, dim=-1, keepdim=True
    )
    default_column_0 = torch.zeros_like(column_0_raw)
    default_column_0[..., 0] = 1.0
    column_0 = torch.where(
        column_0_norm > epsilon,
        column_0_raw / column_0_norm.clamp_min(epsilon),
        default_column_0,
    )
    column_1 = column_1_raw - (column_1_raw * column_0).sum(
        dim=-1, keepdim=True
    ) * column_0
    column_1_norm = torch.linalg.vector_norm(
        column_1, dim=-1, keepdim=True
    )
    fallback_axis = torch.zeros_like(column_0)
    fallback_axis.scatter_(
        -1,
        column_0.abs().argmin(dim=-1, keepdim=True),
        1.0,
    )
    fallback_column_1 = fallback_axis - (fallback_axis * column_0).sum(
        dim=-1, keepdim=True
    ) * column_0
    fallback_column_1 = fallback_column_1 / torch.linalg.vector_norm(
        fallback_column_1, dim=-1, keepdim=True
    ).clamp_min(epsilon)
    column_1 = torch.where(
        column_1_norm > epsilon,
        column_1 / column_1_norm.clamp_min(epsilon),
        fallback_column_1,
    )
    column_2 = torch.cross(column_0, column_1, dim=-1)
    return torch.stack((column_0, column_1, column_2), dim=-1)


def masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weights = mask.to(dtype=value.dtype, device=value.device)
    return (value * weights).sum() / weights.sum().clamp_min(1.0)


def compute_token_losses(
    *,
    logits: torch.Tensor,
    labels: torch.Tensor,
    fast_token_mask: torch.Tensor | None = None,
    latent_action_token_mask: torch.Tensor | None = None,
    include_accuracy: bool = False,
) -> dict[str, torch.Tensor]:
    """Compute the unchanged shifted causal-token objectives by token group."""

    shift_logits = logits[..., :-1, :]
    shift_labels = labels[..., 1:].contiguous().to(shift_logits.device)
    valid = shift_labels.ne(IGNORE_INDEX)
    valid_count = valid.sum()
    predictions = torch.zeros_like(shift_labels) if include_accuracy else None
    if valid_count.item() == 0:
        # Keep a zero-gradient connection to logits without materializing the
        # complete sequence-by-vocabulary tensor in FP32.
        per_token = shift_logits[..., 0].float() * 0.0
    else:
        valid_logits = shift_logits[valid]
        valid_losses = F.cross_entropy(
            valid_logits.float(),
            shift_labels[valid],
            reduction="none",
        )
        per_token = torch.zeros_like(
            shift_labels,
            dtype=valid_losses.dtype,
        ).masked_scatter(valid, valid_losses)
        if predictions is not None:
            predictions = predictions.masked_scatter(
                valid,
                valid_logits.argmax(dim=-1),
            )

    def shifted_mask(mask: torch.Tensor | None) -> torch.Tensor:
        if mask is None:
            return torch.zeros_like(valid)
        return mask[..., 1:].to(device=valid.device, dtype=torch.bool) & valid

    fast = shifted_mask(fast_token_mask)
    latent = shifted_mask(latent_action_token_mask)
    text = valid & ~fast & ~latent

    def group(
        name: str,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        del name
        count = mask.sum().to(dtype=torch.float32)
        loss = masked_mean(per_token, mask)
        accuracy = (
            masked_mean(predictions.eq(shift_labels).float(), mask)
            if predictions is not None
            else per_token.new_zeros(())
        )
        if count.item() == 0:
            loss = per_token.sum() * 0.0
            accuracy = per_token.new_zeros(())
        return loss, count, accuracy

    vlm_loss = masked_mean(per_token, valid)
    text_loss, text_count, text_accuracy = group("text", text)
    fast_loss, fast_count, fast_accuracy = group("fast", fast)
    latent_loss, latent_count, latent_accuracy = group("latent_action", latent)
    return {
        "vlm_loss": vlm_loss,
        "text_ce_loss": text_loss,
        "text_token_count": text_count,
        "text_token_accuracy": text_accuracy,
        "fast_ce_loss": fast_loss,
        "fast_token_count": fast_count,
        "fast_token_accuracy": fast_accuracy,
        "latent_action_ce_loss": latent_loss,
        "latent_action_token_count": latent_count,
        "latent_action_token_accuracy": latent_accuracy,
    }


def weighted_token_loss(
    token_losses: Mapping[str, torch.Tensor],
    *,
    text_weight: float,
    fast_weight: float,
    latent_action_weight: float,
) -> torch.Tensor:
    """Average token CE using objective weights without changing group sizes."""

    weighted_sum = token_losses["vlm_loss"] * 0.0
    weighted_count = token_losses["text_token_count"] * 0.0
    for name, weight in (
        ("text", text_weight),
        ("fast", fast_weight),
        ("latent_action", latent_action_weight),
    ):
        count = token_losses[f"{name}_token_count"]
        weighted_sum = (
            weighted_sum
            + token_losses[f"{name}_ce_loss"] * count * float(weight)
        )
        weighted_count = weighted_count + count * float(weight)
    return weighted_sum / weighted_count.clamp_min(1.0)


__all__ = [
    "IGNORE_INDEX",
    "compute_token_losses",
    "masked_mean",
    "rmat6d_to_rotation_matrix",
    "weighted_token_loss",
]
