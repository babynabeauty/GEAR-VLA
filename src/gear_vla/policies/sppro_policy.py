from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Any, Literal, Mapping

import numpy as np
from scipy.spatial.transform import Rotation

from .canonical import (
    ARM_NAMES,
    CAMERA_ORDER,
    IDENTITY_RMAT6D,
    denormalize_actions,
    normalize_values,
    parse_policy_image,
    rmat6d_to_matrix,
    rotation_to_rmat6d,
    select_feature_stats,
)


SPPRO_FREQUENCY_HZ = 30.0


@dataclass(frozen=True)
class SPPROPolicyConfig:
    image_size: int = 224
    action_style: str = "eef_pose"
    control_reference: str = "anchored_relative"
    rotation_representation: str = "rmat6d"
    is_bimanual: bool = False
    ignore_states: bool = False
    state_horizon: int = 1
    state_projector_name: str = "default"
    state_projector_input_dim: int = 20
    action_horizon: int = 30

    @property
    def kind(self) -> Literal["sppro"]:
        return "sppro"

    @property
    def model_action_frequency_hz(self) -> float:
        return SPPRO_FREQUENCY_HZ

    @property
    def effective_action_duration_seconds(self) -> float:
        return float(self.action_horizon) / self.model_action_frequency_hz

    @property
    def has_rmat6d_action_layout(self) -> bool:
        return (
            self.action_style == "eef_pose"
            and self.rotation_representation == "rmat6d"
        )

    def validate(self) -> None:
        if self.image_size <= 0:
            raise ValueError("SPPRO image_size must be positive.")
        if self.action_style not in {"eef_pose", "joint"}:
            raise ValueError(f"Unsupported SPPRO action_style: {self.action_style!r}.")
        if self.rotation_representation not in {"quat", "rmat6d"}:
            raise ValueError("SPPRO rotation_representation must be quat or rmat6d.")
        if self.state_horizon <= 0:
            raise ValueError("SPPRO state_horizon must be positive.")
        if not self.state_projector_name:
            raise ValueError("SPPRO state_projector_name must be non-empty.")
        if self.state_projector_input_dim < 20:
            raise ValueError("SPPRO state_projector_input_dim must be at least 20.")
        if self.action_horizon <= 0:
            raise ValueError("SPPRO action_horizon must be positive.")
        if self.control_reference not in {"absolute", "relative", "anchored_relative"}:
            raise ValueError(
                "SPPRO control_reference must be absolute, relative, or anchored_relative."
            )


def _state_wxyz_to_xyzw(state: np.ndarray, is_bimanual: bool) -> np.ndarray:
    converted = np.asarray(state).copy()
    converted[..., 3:7] = np.roll(converted[..., 3:7], -1, axis=-1)
    if is_bimanual:
        converted[..., 11:15] = np.roll(converted[..., 11:15], -1, axis=-1)
    return converted


def _identity_arm_state() -> np.ndarray:
    state = np.zeros(10, dtype=np.float32)
    state[3:9] = IDENTITY_RMAT6D
    return state


def _pad_single_arm(
    value: np.ndarray,
    *,
    active_arm: str,
    per_arm_dim: int,
) -> tuple[np.ndarray, np.ndarray]:
    if active_arm not in ARM_NAMES:
        raise ValueError(f"active_arm must be one of {ARM_NAMES}, got {active_arm!r}.")
    padded = np.zeros((*value.shape[:-1], 2 * per_arm_dim), dtype=value.dtype)
    start = 0 if active_arm == "left" else per_arm_dim
    padded[..., start : start + per_arm_dim] = value
    arm_mask = np.array([active_arm == "left", active_arm == "right"], dtype=bool)
    return padded, arm_mask


def canonicalize_sppro_state(
    state: np.ndarray,
    *,
    is_bimanual: bool,
    active_arm: str = "left",
) -> tuple[np.ndarray, np.ndarray]:
    """Convert SPPRO pose state to canonical padded rmat6d state."""

    value = np.asarray(state, dtype=np.float32).reshape(-1)
    if value.size in {8, 16}:
        source_is_bimanual = value.size == 16
        value = _state_wxyz_to_xyzw(value, source_is_bimanual)
        value = _pose_state_to_rmat6d(value, source_is_bimanual)
    elif value.size not in {10, 20}:
        raise ValueError("SPPRO pose state must contain 8, 10, 16, or 20 values.")

    source_is_bimanual = value.size == 20
    if is_bimanual:
        if source_is_bimanual:
            return value.copy(), np.ones(2, dtype=bool)
        padded = np.concatenate((_identity_arm_state(), _identity_arm_state()))
        start = 0 if active_arm == "left" else 10
        padded[start : start + 10] = value
        return padded, np.array(
            [active_arm == "left", active_arm == "right"],
            dtype=bool,
        )
    if source_is_bimanual:
        raise ValueError("Single-arm SPPRO policy cannot consume a bimanual state.")
    return np.pad(value, (0, 10)), np.array([True, False], dtype=bool)


def _pose_vector_to_matrix(value: np.ndarray) -> np.ndarray:
    pose = np.asarray(value, dtype=np.float32)
    if pose.shape[-1] != 8:
        raise ValueError("Absolute SPPRO poses must use [xyz, wxyz, gripper].")
    xyzw = np.roll(pose[..., 3:7], -1, axis=-1)
    matrix = np.broadcast_to(np.eye(4, dtype=np.float32), (*pose.shape[:-1], 4, 4)).copy()
    matrix[..., :3, :3] = Rotation.from_quat(xyzw.reshape(-1, 4)).as_matrix().reshape(
        *pose.shape[:-1], 3, 3
    )
    matrix[..., :3, 3] = pose[..., :3]
    return matrix


def canonicalize_sppro_actions(
    *,
    current_state: np.ndarray,
    future_actions: np.ndarray,
    is_bimanual: bool,
    active_arm: str = "left",
) -> tuple[np.ndarray, np.ndarray]:
    """Convert absolute quaternion poses to anchored-relative 20D rmat6d actions."""

    current = np.asarray(current_state, dtype=np.float32).reshape(-1)
    future = np.asarray(future_actions, dtype=np.float32)
    if future.ndim != 2:
        raise ValueError("SPPRO future actions must have shape [T, D].")
    if future.shape[-1] in {10, 20}:
        canonical = future.copy()
        if canonical.shape[-1] == 10:
            canonical, arm_mask = _pad_single_arm(
                canonical,
                active_arm=active_arm,
                per_arm_dim=10,
            )
        else:
            arm_mask = np.ones(2, dtype=bool)
        mask = np.repeat(arm_mask[None, :], future.shape[0], axis=0)
        return canonical, np.repeat(mask, 10, axis=1)
    if future.shape[-1] not in {8, 16} or current.size != future.shape[-1]:
        raise ValueError(
            "Absolute SPPRO action chunks must match the current 8D/16D pose layout."
        )

    arm_count = 2 if future.shape[-1] == 16 else 1
    encoded_arms = []
    for arm_index in range(arm_count):
        start = arm_index * 8
        current_pose = _pose_vector_to_matrix(current[start : start + 8])
        future_pose = _pose_vector_to_matrix(future[:, start : start + 8])
        delta = np.linalg.inv(current_pose)[None] @ future_pose
        encoded_arms.append(
            np.concatenate(
                (
                    delta[:, :3, 3],
                    rotation_to_rmat6d(delta[:, :3, :3]),
                    future[:, start + 7 : start + 8],
                ),
                axis=-1,
            )
        )
    canonical = np.concatenate(encoded_arms, axis=-1)
    if arm_count == 1:
        canonical, arm_mask = _pad_single_arm(
            canonical,
            active_arm=active_arm,
            per_arm_dim=10,
        )
    else:
        arm_mask = np.ones(2, dtype=bool)
    mask = np.repeat(arm_mask[None, :], future.shape[0], axis=0)
    return canonical.astype(np.float32), np.repeat(mask, 10, axis=1)


def _pose_state_to_rmat6d(state: np.ndarray, is_bimanual: bool) -> np.ndarray:
    value = np.asarray(state)
    squeeze = value.ndim == 1
    work = value[None] if squeeze else value
    expected_quat_dim = 16 if is_bimanual else 8
    expected_rmat_dim = 20 if is_bimanual else 10
    if work.shape[-1] == expected_rmat_dim:
        return value.copy()
    if work.shape[-1] != expected_quat_dim:
        raise ValueError(
            f"SPPRO state must have {expected_quat_dim} or {expected_rmat_dim} values."
        )
    arms = []
    for arm_index in range(2 if is_bimanual else 1):
        start = arm_index * 8
        arm = work[:, start : start + 8]
        rotation = Rotation.from_quat(arm[:, 3:7]).as_matrix()
        arms.append(
            np.concatenate(
                (arm[:, :3], rotation_to_rmat6d(rotation), arm[:, 7:8]),
                axis=-1,
            )
        )
    result = np.concatenate(arms, axis=-1)
    return result[0] if squeeze else result


def _recover_rmat_arm_action(
    actions: np.ndarray,
    current_state: np.ndarray,
    *,
    relative_pose: bool,
) -> np.ndarray:
    current_position = current_state[:3]
    current_rotation = rmat6d_to_matrix(current_state[3:9][None])[0]
    relative_position = actions[:, :3]
    relative_rotation = rmat6d_to_matrix(actions[:, 3:9])
    if relative_pose:
        rotation = current_rotation @ relative_rotation
        position = (current_rotation @ relative_position.T).T + current_position
    else:
        rotation = relative_rotation
        position = relative_position
    axis_angle = Rotation.from_matrix(rotation).as_rotvec()
    gripper = np.sign(1.0 - 2.0 * actions[:, 9:10])
    return np.concatenate((position, axis_angle, gripper), axis=-1)


def _recover_quat_arm_action(
    actions: np.ndarray,
    current_state: np.ndarray,
    *,
    relative_pose: bool,
) -> np.ndarray:
    current_position = current_state[:3]
    current_rotation = Rotation.from_quat(current_state[3:7])
    position = actions[:, :3]
    rotation = Rotation.from_quat(actions[:, 3:7])
    if relative_pose:
        position = current_rotation.apply(position) + current_position
        rotation = current_rotation * rotation
    gripper = np.sign(1.0 - 2.0 * actions[:, 7:8])
    return np.concatenate((position, rotation.as_rotvec(), gripper), axis=-1)


@dataclass(frozen=True)
class SPPROInputs:
    """Convert raw SPPRO observations into the shared canonical representation."""

    config: SPPROPolicyConfig
    norm_stats: Mapping[str, Any]
    _history: deque[np.ndarray] = field(
        default_factory=deque,
        init=False,
        repr=False,
        compare=False,
    )

    def __post_init__(self) -> None:
        self.config.validate()
        object.__setattr__(
            self,
            "_history",
            deque(maxlen=self.config.state_horizon + 1),
        )

    def reset(self) -> None:
        self._history.clear()

    def _state_history(self, current_state: np.ndarray) -> np.ndarray:
        if self.config.control_reference not in {"relative", "anchored_relative"}:
            self._history.append(current_state)
        available = list(self._history)[-self.config.state_horizon :]
        if not available:
            available = [current_state]
        available = [available[0]] * (self.config.state_horizon - len(available)) + available
        return np.stack(available, axis=0)

    def __call__(self, data: Mapping[str, Any]) -> dict[str, Any]:
        source_state = np.asarray(data["state"], dtype=np.float32).reshape(-1)
        active_arm = str(data.get("active_arm", "left"))
        explicit_state_mask = data.get("state_valid_mask")
        if data.get("state_representation") == "rmat6d":
            if source_state.shape != (20,):
                raise ValueError(
                    "Canonical SPPRO rmat6d state must contain 20 values."
                )
            if explicit_state_mask is None:
                raise ValueError(
                    "Canonical SPPRO state requires state_valid_mask."
                )
            canonical_state = source_state.copy()
            state_mask = np.asarray(explicit_state_mask, dtype=bool).reshape(-1)
            if state_mask.shape != (2,) or not state_mask.any():
                raise ValueError(
                    "state_valid_mask must enable at least one canonical arm."
                )
            if not self.config.is_bimanual and int(state_mask.sum()) != 1:
                raise ValueError(
                    "Single-arm SPPRO policy requires exactly one valid arm."
                )
            expected_active_arm = (
                "right" if state_mask.tolist() == [False, True] else "left"
            )
            if active_arm != expected_active_arm:
                raise ValueError(
                    "active_arm must match the canonical state_valid_mask."
                )
        else:
            canonical_state, state_mask = canonicalize_sppro_state(
                source_state,
                is_bimanual=self.config.is_bimanual,
                active_arm=active_arm,
            )
            if explicit_state_mask is not None:
                state_mask = np.asarray(
                    explicit_state_mask,
                    dtype=bool,
                ).reshape(-1)
                if state_mask.shape != (2,) or not state_mask.any():
                    raise ValueError(
                        "state_valid_mask must enable at least one canonical arm."
                    )
        state_history = self._state_history(canonical_state)
        state = normalize_values(state_history, self.norm_stats["proprio"])
        state_coordinate_mask = np.repeat(state_mask, 10)
        projector_valid_mask = np.broadcast_to(
            state_coordinate_mask,
            state_history.shape,
        ).copy()
        if self.config.ignore_states:
            state = np.zeros_like(state)

        if self.config.state_projector_input_dim > 20:
            expected_suffix = self.config.state_projector_input_dim - 20
            if "state_projector_inputs" in data:
                projector_state = np.asarray(
                    data["state_projector_inputs"], dtype=np.float32
                )
                if projector_state.ndim == 1:
                    projector_state = projector_state[None]
                expected_shape = (*state_history.shape[:-1], self.config.state_projector_input_dim)
                if projector_state.shape != expected_shape:
                    raise ValueError(
                        "state_projector_inputs must have shape "
                        f"{expected_shape}, got {projector_state.shape}."
                    )
                if not np.allclose(projector_state[..., :20], state_history, atol=1e-6):
                    raise ValueError(
                        "state_projector_inputs must begin with unnormalized canonical state."
                    )
                explicit_projector_mask = data.get(
                    "state_projector_valid_mask"
                )
                if explicit_projector_mask is None:
                    projector_valid_mask = np.broadcast_to(
                        np.concatenate(
                            (
                                state_coordinate_mask,
                                np.ones(expected_suffix, dtype=bool),
                            )
                        ),
                        projector_state.shape,
                    ).copy()
                else:
                    projector_valid_mask = np.asarray(
                        explicit_projector_mask,
                        dtype=bool,
                    )
                    if projector_valid_mask.ndim == 1:
                        projector_valid_mask = np.broadcast_to(
                            projector_valid_mask,
                            projector_state.shape,
                        ).copy()
                    if projector_valid_mask.shape != projector_state.shape:
                        raise ValueError(
                            "state_projector_valid_mask must match "
                            "state_projector_inputs."
                        )
                    if not np.array_equal(
                        projector_valid_mask[..., :20],
                        np.broadcast_to(
                            state_coordinate_mask,
                            projector_state[..., :20].shape,
                        ),
                    ):
                        raise ValueError(
                            "state_projector_valid_mask must preserve canonical "
                            "arm validity."
                        )
            elif "joint_positions" in data:
                joints = np.asarray(data["joint_positions"], dtype=np.float32).reshape(-1)
                if joints.size > expected_suffix or joints.size not in {7, expected_suffix}:
                    raise ValueError(
                        f"joint_positions has {joints.size} values; "
                        f"expected 7 or {expected_suffix}."
                    )
                joint_mask = np.asarray(
                    data.get("joint_valid_mask", np.ones(joints.size, dtype=bool)),
                    dtype=bool,
                ).reshape(-1)
                if joint_mask.shape != joints.shape:
                    raise ValueError(
                        "joint_valid_mask must match joint_positions."
                    )
                if joints.size == 7 and expected_suffix == 14:
                    joints, _ = _pad_single_arm(
                        joints,
                        active_arm=active_arm,
                        per_arm_dim=7,
                    )
                    joint_mask, _ = _pad_single_arm(
                        joint_mask,
                        active_arm=active_arm,
                        per_arm_dim=7,
                    )
                joints = np.pad(joints, (0, expected_suffix - joints.size))
                joint_mask = np.pad(
                    joint_mask,
                    (0, expected_suffix - joint_mask.size),
                    constant_values=False,
                )
                joint_history = np.broadcast_to(
                    joints,
                    (*state_history.shape[:-1], joints.size),
                )
                projector_state = np.concatenate((state_history, joint_history), axis=-1)
                projector_valid_mask = np.broadcast_to(
                    np.concatenate((state_coordinate_mask, joint_mask)),
                    projector_state.shape,
                ).copy()
            else:
                raise ValueError(
                    "This SPPRO checkpoint requires joint_positions or explicit "
                    "state_projector_inputs."
                )
            projector_stats = self.norm_stats.get("projector_state")
            if not isinstance(projector_stats, Mapping):
                raise ValueError(
                    "34D SPPRO state projectors require projector_state normalization statistics."
                )
            state = normalize_values(projector_state, projector_stats)
            if self.config.ignore_states:
                state = np.zeros_like(state)

        state = np.where(projector_valid_mask, state, 0.0)

        if source_state.size in {8, 16}:
            source_is_bimanual = source_state.size == 16
            current_state = _state_wxyz_to_xyzw(source_state, source_is_bimanual)
            if self.config.is_bimanual and not source_is_bimanual:
                inactive = np.array(
                    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0],
                    dtype=np.float32,
                )
                current_state = (
                    np.concatenate((current_state, inactive))
                    if active_arm == "left"
                    else np.concatenate((inactive, current_state))
                )
        else:
            # Keep the source pose for controller decoding when this is a
            # single-arm policy. The model still receives the padded canonical
            # state above, while outputs select the active arm consistently.
            current_state = (
                canonical_state if self.config.is_bimanual else source_state.copy()
            )

        images = data["images"]
        source_names = ("cam_head", "cam_left", "cam_right")
        valid_images = {
            name: images.get(name)
            for name in source_names
            if images.get(name) is not None
        }
        if not valid_images:
            raise ValueError("SPPRO observations require at least one valid camera.")
        parsed = {
            name: parse_policy_image(value, self.config.image_size)
            for name, value in valid_images.items()
        }
        placeholder = np.zeros_like(next(iter(parsed.values())))
        ordered_images = [parsed.get(name, placeholder.copy()) for name in source_names]
        image_mask = np.asarray([name in parsed for name in source_names], dtype=bool)
        prompt = data.get("prompt", "")
        if isinstance(prompt, bytes):
            prompt = prompt.decode("utf-8")
        return {
            "images": dict(zip(CAMERA_ORDER, ordered_images, strict=True)),
            "image_masks": image_mask,
            "state": state.astype(np.float32),
            "state_mask": state_mask,
            "state_projector_valid_mask": projector_valid_mask,
            "instruction": str(prompt),
            "state_projector_name": self.config.state_projector_name,
            "_sppro_context": {
                "active_arm": active_arm,
                "current_state": current_state,
                "source_state": source_state,
            },
        }

    def transform_training_targets(
        self,
        data: Mapping[str, Any],
        *,
        observation: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Normalize canonical action supervision with the policy statistics."""

        actions = np.asarray(data["actions"], dtype=np.float32)
        action_mask = np.asarray(data["action_mask"], dtype=bool)
        if actions.ndim != 2 or action_mask.shape != actions.shape:
            raise ValueError("Training actions and action_mask must have shape [T, D].")
        if actions.shape[0] != self.config.action_horizon:
            raise ValueError(
                "SPPRO action chunks must match action_horizon: "
                f"{actions.shape[0]} != {self.config.action_horizon}."
            )
        context = dict((observation or {}).get("_sppro_context", {}))
        active_arm = str(context.get("active_arm", data.get("active_arm", "left")))
        action_reference = str(data.get("action_reference", "anchored_relative"))
        source_rotation = str(data.get("rotation_representation", "rmat6d"))
        if action_reference == "absolute":
            source_state = context.get("source_state")
            if source_state is None:
                raise ValueError("Absolute action conversion requires the source observation state.")
            source_action_mask = action_mask.copy()
            actions, canonical_mask = canonicalize_sppro_actions(
                current_state=np.asarray(source_state),
                future_actions=actions,
                is_bimanual=self.config.is_bimanual,
                active_arm=active_arm,
            )
            source_arm_dim = source_action_mask.shape[-1] // (
                2 if source_action_mask.shape[-1] == 16 else 1
            )
            source_arm_mask = source_action_mask.reshape(
                source_action_mask.shape[0], -1, source_arm_dim
            ).all(axis=-1)
            if source_arm_mask.shape[1] == 1:
                source_arm_mask, _ = _pad_single_arm(
                    source_arm_mask,
                    active_arm=active_arm,
                    per_arm_dim=1,
                )
            action_mask = (
                canonical_mask.reshape(canonical_mask.shape[0], 2, 10)
                & np.repeat(source_arm_mask[:, :, None], 10, axis=2)
            ).reshape(canonical_mask.shape)
        elif action_reference != "anchored_relative" or source_rotation != "rmat6d":
            raise ValueError(
                "Training actions must be anchored_relative rmat6d or explicitly absolute."
            )
        if self.config.action_style == "eef_pose":
            if self.config.rotation_representation == "rmat6d":
                feature_dim = 20
                rotation_indices = list(range(3, 9))
                rotation_indices += list(range(13, 19))
            else:
                feature_dim = 16 if self.config.is_bimanual else 8
                rotation_indices = list(range(3, 7))
                if self.config.is_bimanual:
                    rotation_indices += list(range(11, 15))
        else:
            feature_dim = 16 if self.config.is_bimanual else 8
            rotation_indices = []
        input_dim = int(actions.shape[-1])
        if input_dim == 10:
            actions, arm_mask = _pad_single_arm(
                actions,
                active_arm=active_arm,
                per_arm_dim=10,
            )
            action_mask, _ = _pad_single_arm(
                action_mask,
                active_arm=active_arm,
                per_arm_dim=10,
            )
            action_mask = action_mask.astype(bool)
        elif input_dim != feature_dim:
            raise ValueError(
                f"SPPRO training actions require {feature_dim} values, got {input_dim}."
            )
        coordinate_mask = np.zeros_like(actions, dtype=bool)
        for start in (0, 10):
            coordinate_mask[:, start : start + 3] = True
            coordinate_mask[:, start + 9] = True
        normalized = normalize_values(
            actions,
            self.norm_stats["action"],
            coordinate_mask=coordinate_mask,
        )
        normalized[:, rotation_indices] = actions[:, rotation_indices]
        statistics_mask = np.asarray(
            self.norm_stats["action"].get("mask", np.ones_like(action_mask)),
            dtype=bool,
        )
        action_mask &= statistics_mask
        normalized[~action_mask] = 0.0
        return {
            **data,
            "actions": normalized.astype(np.float32),
            "action_mask": action_mask,
            "action_reference": "anchored_relative",
            "rotation_representation": "rmat6d",
        }


@dataclass(frozen=True)
class SPPROOutputs:
    """Convert canonical action chunks into SPPRO controller commands."""

    config: SPPROPolicyConfig
    norm_stats: Mapping[str, Any]

    def __post_init__(self) -> None:
        self.config.validate()

    def __call__(self, data: Mapping[str, Any]) -> dict[str, Any]:
        predicted = np.asarray(data["predicted_actions"])
        if predicted.ndim == 3:
            predicted = predicted[0]
        context = data["_sppro_context"]
        active_arm = str(context.get("active_arm", "left"))
        current_state = np.asarray(context["current_state"])
        relative = self.config.control_reference in {"relative", "anchored_relative"}
        if self.config.action_style == "eef_pose" and self.config.rotation_representation == "rmat6d":
            feature_dim = 20 if self.config.is_bimanual else 10
            if self.config.is_bimanual:
                feature_start = 0
                actions = predicted[:, :feature_dim]
            else:
                feature_start = 0
                if predicted.shape[-1] >= 20:
                    feature_start = 0 if active_arm == "left" else 10
                actions = predicted[:, feature_start : feature_start + 10]
            stats = select_feature_stats(
                self.norm_stats,
                field_name="action",
                feature_dim=feature_dim,
                feature_start=feature_start,
            )
            rotation_indices = list(range(3, 9))
            if self.config.is_bimanual:
                rotation_indices += list(range(13, 19))
            actions = denormalize_actions(
                actions,
                stats,
                rotation_indices=rotation_indices,
            )
            if not self.config.is_bimanual and current_state.size == 20:
                arm_start = 0 if active_arm == "left" else 10
                current_state = current_state[arm_start : arm_start + 10]
            canonical_state = _pose_state_to_rmat6d(current_state, self.config.is_bimanual)
            left = _recover_rmat_arm_action(
                actions[:, :10],
                canonical_state[:10],
                relative_pose=relative,
            )
            if self.config.is_bimanual:
                right = _recover_rmat_arm_action(
                    actions[:, 10:20],
                    canonical_state[10:20],
                    relative_pose=relative,
                )
                actions = np.concatenate((left, right), axis=-1)
            else:
                actions = left
        elif self.config.action_style == "joint":
            feature_dim = 16 if self.config.is_bimanual else 8
            if not self.config.is_bimanual and predicted.shape[-1] >= 2 * feature_dim:
                arm_start = 0 if active_arm == "left" else feature_dim
                predicted = predicted[:, arm_start : arm_start + feature_dim]
            else:
                arm_start = 0
            stats = select_feature_stats(
                self.norm_stats,
                field_name="action",
                feature_dim=feature_dim,
                feature_start=arm_start,
            )
            actions = denormalize_actions(
                predicted[:, :feature_dim],
                stats,
                rotation_indices=None,
            )
            if relative:
                actions[:, :7] += current_state[:7]
        else:
            feature_dim = 16 if self.config.is_bimanual else 8
            if not self.config.is_bimanual and predicted.shape[-1] >= 2 * feature_dim:
                arm_start = 0 if active_arm == "left" else feature_dim
                predicted = predicted[:, arm_start : arm_start + feature_dim]
            else:
                arm_start = 0
            actions = predicted[:, :feature_dim]
            stats = select_feature_stats(
                self.norm_stats,
                field_name="action",
                feature_dim=feature_dim,
                feature_start=arm_start,
            )
            rotation_indices = list(range(3, 7))
            if self.config.is_bimanual:
                rotation_indices += list(range(11, 15))
            actions = denormalize_actions(
                actions,
                stats,
                rotation_indices=rotation_indices,
            )
            if not self.config.is_bimanual and current_state.size == 2 * 8:
                arm_start = 0 if active_arm == "left" else 8
                current_state = current_state[arm_start : arm_start + 8]
            left = _recover_quat_arm_action(
                actions[:, :8],
                current_state[:8],
                relative_pose=relative,
            )
            if self.config.is_bimanual:
                right = _recover_quat_arm_action(
                    actions[:, 8:16],
                    current_state[8:16],
                    relative_pose=relative,
                )
                actions = np.concatenate((left, right), axis=-1)
            else:
                actions = left
        return {"actions": actions, "state": current_state}


__all__ = [
    "SPPROInputs",
    "SPPROOutputs",
    "SPPROPolicyConfig",
    "SPPRO_FREQUENCY_HZ",
    "canonicalize_sppro_actions",
    "canonicalize_sppro_state",
]
