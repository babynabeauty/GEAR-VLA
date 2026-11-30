"""Physical-time alignment for robot action trajectories."""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np
from scipy.spatial.transform import Rotation, Slerp


@dataclass(frozen=True)
class ActionTimebase:
    """Map a fixed-duration action span between source and model clocks."""

    source_frequency_hz: float
    target_frequency_hz: float
    duration_seconds: float

    def __post_init__(self) -> None:
        for name, value in (
            ("source_frequency_hz", self.source_frequency_hz),
            ("target_frequency_hz", self.target_frequency_hz),
            ("duration_seconds", self.duration_seconds),
        ):
            if not math.isfinite(float(value)) or float(value) <= 0.0:
                raise ValueError(f"{name} must be finite and positive, got {value!r}.")
        _ = self.source_intervals
        _ = self.target_intervals

    @staticmethod
    def _intervals(frequency_hz: float, duration_seconds: float) -> int:
        value = float(frequency_hz) * float(duration_seconds)
        rounded = int(round(value))
        if rounded <= 0 or not math.isclose(
            value, rounded, rel_tol=0.0, abs_tol=1e-6
        ):
            raise ValueError(
                "frequency * duration must be a positive whole number of "
                f"intervals, got {value}."
            )
        return rounded

    @property
    def source_intervals(self) -> int:
        return self._intervals(self.source_frequency_hz, self.duration_seconds)

    @property
    def target_intervals(self) -> int:
        return self._intervals(self.target_frequency_hz, self.duration_seconds)

    def span_offsets(self, frame_count: int) -> tuple[int, ...]:
        """Return source-row offsets spanning both action-chunk endpoints."""

        if frame_count < 2:
            raise ValueError("An action-span video requires at least two frames.")
        return tuple(
            int(round(index * self.source_intervals / (frame_count - 1)))
            for index in range(frame_count)
        )


def resample_pose_trajectory(
    poses: np.ndarray,
    gripper: np.ndarray,
    *,
    source_frequency_hz: float,
    target_frequency_hz: float,
    duration_seconds: float,
    source_timestamps_seconds: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Resample absolute poses before any rotation-vector/rmat6d encoding.

    Translation uses linear interpolation, rotation uses SO(3) SLERP, and the
    discrete gripper command uses causal zero-order hold. Returned arrays
    include the observation at ``t=0`` and the action-span endpoint.
    """

    timebase = ActionTimebase(
        source_frequency_hz=source_frequency_hz,
        target_frequency_hz=target_frequency_hz,
        duration_seconds=duration_seconds,
    )
    poses = np.asarray(poses, dtype=np.float64)
    gripper = np.asarray(gripper, dtype=np.float64).reshape(-1)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4):
        raise ValueError(f"poses must have shape [N,4,4], got {poses.shape}.")
    if len(poses) == 0 or len(gripper) != len(poses):
        raise ValueError("poses and gripper must contain the same non-zero rows.")

    if source_timestamps_seconds is None:
        source_times = np.arange(len(poses), dtype=np.float64) / float(
            source_frequency_hz
        )
    else:
        source_times = np.asarray(
            source_timestamps_seconds,
            dtype=np.float64,
        ).reshape(-1)
        if source_times.shape != (len(poses),):
            raise ValueError("source_timestamps_seconds must have shape [N].")
        if not np.isfinite(source_times).all() or not np.all(
            np.diff(source_times) > 0
        ):
            raise ValueError(
                "source_timestamps_seconds must be finite and strictly increasing."
            )
        source_times = source_times - source_times[0]
    target_times = np.arange(
        timebase.target_intervals + 1, dtype=np.float64
    ) / float(target_frequency_hz)
    valid = target_times <= source_times[-1] + 1e-9
    sample_times = np.minimum(target_times, source_times[-1])
    positions = np.stack(
        [
            np.interp(sample_times, source_times, poses[:, axis, 3])
            for axis in range(3)
        ],
        axis=-1,
    )
    if len(poses) == 1:
        rotations = np.repeat(poses[:1, :3, :3], len(sample_times), axis=0)
    else:
        rotations = Slerp(
            source_times,
            Rotation.from_matrix(poses[:, :3, :3]),
        )(sample_times).as_matrix()

    result = np.broadcast_to(
        np.eye(4, dtype=np.float64), (len(sample_times), 4, 4)
    ).copy()
    result[:, :3, :3] = rotations
    result[:, :3, 3] = positions
    gripper_indices = np.searchsorted(
        source_times, sample_times, side="right"
    ) - 1
    resampled_gripper = gripper[np.maximum(gripper_indices, 0)]
    return (
        result.astype(np.float32),
        resampled_gripper.astype(np.float32),
        valid,
    )


__all__ = ["ActionTimebase", "resample_pose_trajectory"]
