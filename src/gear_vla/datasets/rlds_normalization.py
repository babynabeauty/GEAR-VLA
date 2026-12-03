"""Compute normalization statistics through the online RLDS converter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from gear_vla.shared.assets import content_hash, save_norm_stats, validate_asset_id

from .eef import (
    ACTION_DIM,
    ARM_DIM,
    PROJECTOR_STATE_DIM,
    CanonicalEEFTrajectory,
    canonicalize_eef_trajectory,
)
from .rlds import RldsDataSource


_FIELD_SHAPES = {
    "proprio": (ACTION_DIM,),
    "projector_state": (PROJECTOR_STATE_DIM,),
}


def _get_trajectory_fields(
    trajectory: CanonicalEEFTrajectory,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    return {
        "action": (trajectory.actions, trajectory.action_mask),
        "proprio": (
            trajectory.state,
            np.repeat(trajectory.state_mask, ARM_DIM, axis=-1),
        ),
        "projector_state": (
            trajectory.projector_state,
            trajectory.projector_state_mask,
        ),
    }


def _compute_statistics(
    source: RldsDataSource,
    *,
    max_samples: int | None,
) -> tuple[dict[str, Any], int]:
    if max_samples is not None and max_samples <= 0:
        raise ValueError("max_samples must be positive when provided.")

    field_shapes = {
        "action": (source.timebase.target_intervals, ACTION_DIM),
        **_FIELD_SHAPES,
    }
    collected = {
        field_name: {coordinate: [] for coordinate in np.ndindex(shape)}
        for field_name, shape in field_shapes.items()
    }
    sample_count = 0
    for part in source.discover_parts():
        for sequence in source.iter_eef_sequences(part):
            trajectory = canonicalize_eef_trajectory(
                sequence,
                timebase=source.timebase,
            )
            take = trajectory.sample_count
            if max_samples is not None:
                take = min(take, max_samples - sample_count)
            if take <= 0:
                break
            for field_name, (values, mask) in _get_trajectory_fields(trajectory).items():
                for coordinate in np.ndindex(field_shapes[field_name]):
                    index = (slice(0, take), *coordinate)
                    selected = np.asarray(values[index])[
                        np.asarray(mask[index], dtype=bool)
                    ]
                    if selected.size:
                        collected[field_name][coordinate].append(selected.reshape(-1))
            sample_count += take
            if max_samples is not None and sample_count >= max_samples:
                break
        if max_samples is not None and sample_count >= max_samples:
            break
    if sample_count == 0:
        raise ValueError("RLDS source produced no canonical samples.")

    statistics: dict[str, Any] = {}
    for field_name, shape in field_shapes.items():
        metrics = {
            name: np.zeros(shape, dtype=np.float64)
            for name in ("mean", "std", "q01", "q99")
        }
        valid = np.zeros(shape, dtype=bool)
        for coordinate, chunks in collected[field_name].items():
            if not chunks:
                continue
            values = np.concatenate(chunks).astype(np.float64, copy=False)
            values = values[np.isfinite(values)]
            if not values.size:
                continue
            valid[coordinate] = True
            metrics["mean"][coordinate] = values.mean()
            metrics["std"][coordinate] = values.std()
            metrics["q01"][coordinate] = np.quantile(values, 0.01)
            metrics["q99"][coordinate] = np.quantile(values, 0.99)
        statistics[field_name] = {
            **{name: values.tolist() for name, values in metrics.items()},
            "mask": valid.tolist(),
        }
    return statistics, sample_count


def create_rlds_normalization_artifact(
    source: RldsDataSource,
    *,
    max_samples: int | None = None,
    asset_id: str | None = None,
) -> dict[str, Any]:
    """Create exact masked statistics from online canonical trajectories."""

    if asset_id is not None:
        validate_asset_id(asset_id)
    statistics, sample_count = _compute_statistics(
        source,
        max_samples=max_samples,
    )
    timebase = source.timebase
    payload = {
        "format": "gear-vla-canonical-norm-v2",
        "source_format": "online_rlds",
        "dataset_name": asset_id or source.adapter.spec.dataset_name,
        "source_adapter": {
            "name": source.adapter.spec.name,
            "schema_version": source.adapter.spec.schema_version,
        },
        "sample_count": sample_count,
        "contract": {
            "action_horizon": timebase.target_intervals,
            "action_dim": ACTION_DIM,
            "proprio_dim": ACTION_DIM,
            "projector_state_dim": PROJECTOR_STATE_DIM,
            "control_reference": "anchored_relative",
            "invalid_arm_padding": "identity_pose+closed_gripper",
            "rotation_representation": "rmat6d_grouped_column",
            "temporal": {
                "source_action_frequency_hz": timebase.source_frequency_hz,
                "source_action_intervals": timebase.source_intervals,
                "target_action_frequency_hz": timebase.target_frequency_hz,
                "target_action_intervals": timebase.target_intervals,
                "action_duration_seconds": timebase.duration_seconds,
                "pose_interpolation": "linear_translation+slerp_rotation",
                "rotation_interpolation_stage": "before_rmat6d",
                "gripper_interpolation": "zero_order_hold",
                "tail_policy": "clamp_last_and_supervise",
                "window_alignment": "source_row_index",
            },
        },
        "statistics": statistics,
    }
    payload["artifact_hash"] = content_hash(payload)
    return payload


def write_rlds_normalization_artifact(
    source: RldsDataSource,
    output: str | Path,
    *,
    max_samples: int | None = None,
    asset_id: str | None = None,
) -> dict[str, Any]:
    """Build and write an online RLDS normalization artifact."""

    artifact = create_rlds_normalization_artifact(
        source,
        max_samples=max_samples,
        asset_id=asset_id,
    )
    save_norm_stats(artifact, output)
    return artifact


__all__ = [
    "create_rlds_normalization_artifact",
    "write_rlds_normalization_artifact",
]
