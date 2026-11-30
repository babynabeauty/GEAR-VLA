from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal, Mapping

import numpy as np
from scipy.spatial.transform import Rotation

from .canonical import (
    CAMERA_ORDER,
    normalize_values,
    parse_policy_image,
)


LIBERO_CAMERA_KEYS = ("cam_head", "cam_left", "cam_right")
LIBERO_EEF_REQUEST_FORMAT = "libero_eef_site_rmat6d_v1"
LIBERO_EEF_STATE_REFERENCE = "osc_grip_site"
LIBERO_EEF_TRAINING_IMAGE_SIZE = 448
_ARM_WIDTH = 10
_RMAT_EPS = 1e-8
_IDENTITY_ARM = np.asarray(
    [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0],
    dtype=np.float32,
)


def _float_vector(value: Any, *, name: str, width: int) -> np.ndarray:
    vector = np.asarray(value, dtype=np.float32).reshape(-1)
    if vector.shape != (width,):
        raise ValueError(f"{name} must have shape [{width}], got {vector.shape}.")
    if not np.all(np.isfinite(vector)):
        raise ValueError(f"{name} must contain only finite values.")
    return vector


def _rmat6d_to_matrix(value: Any, *, name: str, strict: bool) -> np.ndarray:
    rmat6d = np.asarray(value, dtype=np.float64)
    if rmat6d.shape[-1:] != (6,) or not np.all(np.isfinite(rmat6d)):
        raise ValueError(f"{name} must end in six finite RMat6D coordinates.")
    first = np.array(rmat6d[..., :3], copy=True)
    second = np.array(rmat6d[..., 3:6], copy=True)
    first_norm = np.linalg.norm(first, axis=-1, keepdims=True)
    if strict and np.any(first_norm < _RMAT_EPS):
        raise ValueError(f"{name} has a degenerate first rotation column.")
    first /= np.maximum(first_norm, _RMAT_EPS)
    second -= first * np.sum(first * second, axis=-1, keepdims=True)
    second_norm = np.linalg.norm(second, axis=-1, keepdims=True)
    if strict and np.any(second_norm < _RMAT_EPS):
        raise ValueError(f"{name} has collinear RMat6D rotation columns.")
    second /= np.maximum(second_norm, _RMAT_EPS)
    return np.stack((first, second, np.cross(first, second, axis=-1)), axis=-1)


def _training_image(value: Any, *, name: str, image_size: int) -> np.ndarray:
    image = np.asarray(value)
    if image.dtype != np.uint8:
        raise TypeError(f"{name} must be HWC uint8 training-order image bytes.")
    expected_shape = (image_size, image_size, 3)
    if image.shape != expected_shape:
        raise ValueError(f"{name} must have shape {expected_shape}, got {image.shape}.")
    return np.ascontiguousarray(image)


@dataclass(frozen=True)
class LiberoPolicyConfig:
    """Inference contract used by the LIBERO data in base pretraining."""

    kind: Literal["libero"] = "libero"
    image_size: int = 448
    state_horizon: int = 1
    state_projector_name: str = "default"
    state_projector_input_dim: int = 34
    action_horizon: int = 30
    model_action_frequency_hz: float = 30.0
    action_duration_seconds: float | None = None

    @property
    def effective_action_duration_seconds(self) -> float:
        if self.action_duration_seconds is not None:
            return float(self.action_duration_seconds)
        return float(self.action_horizon) / float(self.model_action_frequency_hz)

    @property
    def has_rmat6d_action_layout(self) -> bool:
        return True

    def validate(self) -> None:
        if self.kind != "libero":
            raise ValueError("LiberoPolicyConfig kind must be 'libero'.")
        if self.image_size <= 0:
            raise ValueError("LIBERO image_size must be positive.")
        if self.state_horizon != 1:
            raise ValueError("The pretrained LIBERO contract requires state_horizon=1.")
        if not self.state_projector_name:
            raise ValueError("LIBERO state_projector_name must be non-empty.")
        if self.state_projector_input_dim < 20:
            raise ValueError("LIBERO state_projector_input_dim must be at least 20.")
        if self.action_horizon <= 0:
            raise ValueError("LIBERO action_horizon must be positive.")
        if self.model_action_frequency_hz <= 0.0:
            raise ValueError("LIBERO model_action_frequency_hz must be positive.")
        duration = self.effective_action_duration_seconds
        if duration <= 0.0:
            raise ValueError("LIBERO action_duration_seconds must be positive.")
        expected_horizon = self.model_action_frequency_hz * duration
        if not np.isclose(expected_horizon, self.action_horizon, atol=1e-6):
            raise ValueError(
                "LIBERO action_horizon must equal model_action_frequency_hz * "
                f"action_duration_seconds, got {self.action_horizon} != "
                f"{expected_horizon}."
            )


def _canonical_training_state(
    state: np.ndarray,
    *,
    active_arm: str,
) -> tuple[np.ndarray, np.ndarray]:
    value = np.asarray(state, dtype=np.float32).reshape(-1)
    if active_arm not in {"left", "right"}:
        raise ValueError("LIBERO active_arm must be 'left' or 'right'.")
    arm_mask = np.array(
        [active_arm == "left", active_arm == "right"],
        dtype=bool,
    )
    if value.size == 20:
        return value, arm_mask
    if value.size != 10:
        raise ValueError("Canonical LIBERO state must contain 10 or 20 values.")
    padded = np.tile(_IDENTITY_ARM, 2)
    start = 0 if active_arm == "left" else 10
    padded[start : start + 10] = value
    return padded, arm_mask


def _pose_from_canonical_arm(state: np.ndarray) -> np.ndarray:
    pose = np.eye(4, dtype=np.float64)
    pose[:3, :3] = _rmat6d_to_matrix(state[3:9], name="state", strict=True)
    pose[:3, 3] = state[:3]
    return pose


def _parse_evaluation_request(
    data: Mapping[str, Any],
    *,
    image_size: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, np.ndarray], str]:
    if data.get("request_format") != LIBERO_EEF_REQUEST_FORMAT:
        raise ValueError(f"LIBERO requests must set request_format={LIBERO_EEF_REQUEST_FORMAT!r}.")
    if data.get("state_reference") != LIBERO_EEF_STATE_REFERENCE:
        raise ValueError(f"LIBERO requests must set state_reference={LIBERO_EEF_STATE_REFERENCE!r}.")
    if data.get("active_arm") != "left":
        raise ValueError("LIBERO requests must set active_arm='left'.")
    expected_state_mask = np.asarray([True, False], dtype=bool)
    state_mask = np.asarray(data.get("state_valid_mask", expected_state_mask))
    if state_mask.dtype != np.bool_ or state_mask.shape != (2,) or not np.array_equal(state_mask, expected_state_mask):
        raise ValueError("LIBERO requests must set state_valid_mask=[True, False].")
    state = _float_vector(data.get("state"), name="state", width=_ARM_WIDTH)
    if state[9] < 0.0 or state[9] > 1.0:
        raise ValueError("state gripper_open must lie in [0,1].")
    _rmat6d_to_matrix(state[3:9], name="state", strict=True)
    if image_size != LIBERO_EEF_TRAINING_IMAGE_SIZE:
        raise ValueError(
            "LIBERO EEF serving requires image_size="
            f"{LIBERO_EEF_TRAINING_IMAGE_SIZE}, got {image_size}."
        )
    images = data.get("images")
    if not isinstance(images, Mapping):
        raise TypeError("LIBERO request images must be a mapping.")
    try:
        parsed_images = {
            "cam_head": _training_image(images["cam_head"], name="images.cam_head", image_size=image_size),
            "cam_left": _training_image(images["cam_left"], name="images.cam_left", image_size=image_size),
        }
    except KeyError as error:
        raise KeyError("LIBERO requests require images.cam_head and images.cam_left.") from error
    if "prompt" not in data:
        raise KeyError("LIBERO requests require prompt.")
    prompt = data["prompt"]
    if isinstance(prompt, bytes):
        prompt = prompt.decode("utf-8", errors="strict")
    canonical_state, canonical_mask = _canonical_training_state(state, active_arm="left")
    return canonical_state, canonical_mask, _pose_from_canonical_arm(state), parsed_images, str(prompt).lower()


def _projector_state(
    projector_input: np.ndarray,
    *,
    input_dim: int,
    norm_stats: Mapping[str, Any],
    valid_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    statistics = norm_stats.get("projector_state", norm_stats["proprio"])
    high = np.asarray(statistics["q99"])
    statistics_dim = int(high.shape[-1])
    if statistics_dim not in {20, input_dim}:
        raise ValueError(
            "LIBERO projector statistics must describe the canonical 20D state "
            f"or the full {input_dim}D projector input, got {statistics_dim}."
        )
    state = np.asarray(projector_input, dtype=np.float32).reshape(1, input_dim)
    mask = np.asarray(valid_mask, dtype=bool).reshape(1, input_dim).copy()
    if statistics_dim == 20:
        normalized = np.pad(
            normalize_values(state[:, :20], statistics),
            ((0, 0), (0, input_dim - 20)),
        )
        mask[:, 20:] = False
    else:
        normalized = normalize_values(state, statistics)
    statistics_mask = np.asarray(
        statistics.get("mask", np.ones(statistics_dim, dtype=bool)),
        dtype=bool,
    ).reshape(1, statistics_dim)
    if statistics_dim == 20:
        statistics_mask = np.pad(
            statistics_mask,
            ((0, 0), (0, input_dim - 20)),
            constant_values=False,
        )
    mask &= statistics_mask
    normalized[~mask] = 0.0
    return normalized.astype(np.float32), mask


@dataclass(frozen=True)
class LiberoInputs:
    config: LiberoPolicyConfig
    norm_stats: Mapping[str, Any]

    def __post_init__(self) -> None:
        self.config.validate()

    def reset(self) -> None:
        return None

    def __call__(self, data: Mapping[str, Any]) -> dict[str, Any]:
        is_training_record = data.get("state_representation") == "rmat6d"
        if is_training_record:
            active_arm = str(data.get("active_arm", "left"))
            if active_arm != "left":
                raise ValueError(
                    "The published LIBERO normalization contract uses the left "
                    "canonical arm slot."
                )
            canonical_state, state_mask = _canonical_training_state(
                np.asarray(data["state"]),
                active_arm=active_arm,
            )
            arm_offset = 0 if active_arm == "left" else 10
            anchor = _pose_from_canonical_arm(
                canonical_state[arm_offset : arm_offset + 10]
            )
            explicit_state_mask = data.get("state_valid_mask")
            if explicit_state_mask is not None:
                explicit_state_mask = np.asarray(explicit_state_mask, dtype=bool).reshape(-1)
                if not np.array_equal(explicit_state_mask, state_mask):
                    raise ValueError("state_valid_mask must match the canonical LIBERO arm slot.")
                state_mask = explicit_state_mask
            images = data["images"]
            parsed = {
                name: parse_policy_image(images[name], self.config.image_size)
                for name in LIBERO_CAMERA_KEYS
                if images.get(name) is not None
            }
            if not parsed:
                raise ValueError("LIBERO observations require an agent-view or wrist image.")
            prompt = data.get("prompt", "")
            if isinstance(prompt, bytes):
                prompt = prompt.decode("utf-8")
            prompt = str(prompt)
            explicit_projector = data.get("state_projector_inputs")
        else:
            active_arm = "left"
            canonical_state, state_mask, anchor, parsed, prompt = _parse_evaluation_request(
                data,
                image_size=self.config.image_size,
            )
            explicit_projector = None
        input_dim = self.config.state_projector_input_dim
        arm_coordinate_mask = np.repeat(state_mask, 10)
        if explicit_projector is None:
            projector_input = np.pad(
                canonical_state,
                (0, input_dim - 20),
            )
            projector_mask = np.pad(
                arm_coordinate_mask,
                (0, input_dim - 20),
                constant_values=False,
            )
        else:
            projector_input = np.asarray(
                explicit_projector,
                dtype=np.float32,
            ).reshape(-1)
            if projector_input.shape != (input_dim,):
                raise ValueError(
                    "state_projector_inputs must contain exactly "
                    f"{input_dim} values."
                )
            if not np.allclose(projector_input[:20], canonical_state, atol=1e-6):
                raise ValueError(
                    "state_projector_inputs must begin with canonical LIBERO state."
                )
            explicit_projector_mask = data.get(
                "state_projector_valid_mask"
            )
            if explicit_projector_mask is None:
                projector_mask = np.concatenate(
                    (
                        arm_coordinate_mask,
                        np.ones(input_dim - 20, dtype=bool),
                    )
                )
            else:
                projector_mask = np.asarray(
                    explicit_projector_mask,
                    dtype=bool,
                ).reshape(-1)
                if projector_mask.shape != (input_dim,):
                    raise ValueError(
                        "state_projector_valid_mask must match "
                        "state_projector_inputs."
                    )
                if not np.array_equal(
                    projector_mask[:20],
                    arm_coordinate_mask,
                ):
                    raise ValueError(
                        "state_projector_valid_mask must preserve canonical "
                        "LIBERO arm validity."
                    )
        projector_state, projector_mask = _projector_state(
            projector_input,
            input_dim=input_dim,
            norm_stats=self.norm_stats,
            valid_mask=projector_mask,
        )
        placeholder = np.zeros_like(next(iter(parsed.values())))
        ordered = [parsed.get(name, placeholder.copy()) for name in LIBERO_CAMERA_KEYS]
        return {
            "images": dict(zip(CAMERA_ORDER, ordered, strict=True)),
            "image_masks": np.asarray(
                [name in parsed for name in LIBERO_CAMERA_KEYS],
                dtype=bool,
            ),
            "state": projector_state,
            "state_mask": state_mask,
            "state_projector_valid_mask": projector_mask,
            "instruction": prompt,
            "state_projector_name": self.config.state_projector_name,
            "_libero_context": {
                "active_arm": active_arm,
                "anchor_pose": anchor,
            },
        }

    def transform_training_targets(
        self,
        data: Mapping[str, Any],
        *,
        observation: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        actions = np.asarray(data["actions"], dtype=np.float32)
        action_mask = np.asarray(data["action_mask"], dtype=bool)
        expected = (self.config.action_horizon, 10)
        if actions.shape not in {expected, (expected[0], 20)}:
            raise ValueError(
                "LIBERO training actions must have shape "
                f"[{expected[0]}, 10] or [{expected[0]}, 20], got {actions.shape}."
            )
        if action_mask.shape != actions.shape:
            raise ValueError("LIBERO action_mask must match actions.")
        action_reference = data.get("action_reference", "anchored_relative")
        if action_reference != "anchored_relative":
            raise ValueError("LIBERO training actions must be anchored_relative.")
        if data.get("rotation_representation", "rmat6d") != "rmat6d":
            raise ValueError("LIBERO training actions must use rmat6d rotation.")

        context = dict((observation or {}).get("_libero_context", {}))
        active_arm = str(context.get("active_arm", data.get("active_arm", "left")))
        if active_arm != "left":
            raise ValueError(
                "The published LIBERO normalization contract uses the left "
                "canonical arm slot."
            )
        if actions.shape[-1] == 10:
            padded = np.zeros((self.config.action_horizon, 20), dtype=np.float32)
            padded_mask = np.zeros_like(padded, dtype=bool)
            start = 0 if active_arm == "left" else 10
            padded[:, start : start + 10] = actions
            padded_mask[:, start : start + 10] = action_mask
            actions, action_mask = padded, padded_mask

        coordinate_mask = np.zeros_like(actions, dtype=bool)
        for start in (0, 10):
            coordinate_mask[:, start : start + 3] = True
            coordinate_mask[:, start + 9] = True
        normalized = normalize_values(
            actions,
            self.norm_stats["action"],
            coordinate_mask=coordinate_mask,
        )
        rotation_indices = list(range(3, 9)) + list(range(13, 19))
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
class LiberoOutputs:
    config: LiberoPolicyConfig
    norm_stats: Mapping[str, Any]

    def __post_init__(self) -> None:
        self.config.validate()

    def __call__(self, data: Mapping[str, Any]) -> dict[str, Any]:
        predicted = np.asarray(data["predicted_actions"], dtype=np.float32)
        if predicted.ndim == 3:
            if predicted.shape[0] != 1:
                raise ValueError("LIBERO predictions must have batch size one.")
            predicted = predicted[0]
        expected_shape = (self.config.action_horizon, 20)
        if predicted.shape != expected_shape or not np.all(np.isfinite(predicted)):
            raise ValueError(f"LIBERO predictions must be finite with shape {expected_shape}, got {predicted.shape}.")
        statistics = self.norm_stats["action"]
        low = np.asarray(statistics["q01"], dtype=np.float32)
        high = np.asarray(statistics["q99"], dtype=np.float32)
        statistics_mask = np.asarray(statistics.get("mask", np.ones(expected_shape, dtype=bool)), dtype=bool)
        if low.shape != expected_shape or high.shape != expected_shape or statistics_mask.shape != expected_shape:
            raise ValueError(f"LIBERO action normalization statistics must have shape {expected_shape}.")
        coordinate_mask = np.zeros(expected_shape, dtype=bool)
        for arm_start in (0, _ARM_WIDTH):
            coordinate_mask[:, arm_start : arm_start + 3] = True
            coordinate_mask[:, arm_start + 9] = True
        valid = statistics_mask & coordinate_mask
        actions = predicted.copy()
        varying = valid & (high != low)
        # Match training's normalized coordinate range; leave raw rmat6d unchanged.
        actions[varying] = np.clip(actions[varying], -1.5, 1.5)
        actions[varying] = 0.5 * (actions[varying] + 1.0) * (high[varying] - low[varying]) + low[varying]
        actions[valid & ~varying] = low[valid & ~varying]

        anchor = np.asarray(data["_libero_context"]["anchor_pose"], dtype=np.float64)
        if anchor.shape != (4, 4) or not np.all(np.isfinite(anchor)):
            raise ValueError("LIBERO anchor_pose must be one finite [4,4] transform.")
        anchor_rotation = anchor[:3, :3]
        relative_rotation = _rmat6d_to_matrix(actions[:, 3:9], name="predicted action", strict=True)
        absolute_position = anchor[:3, 3][None, :] + np.einsum("ij,tj->ti", anchor_rotation, actions[:, :3])
        absolute_rotation = np.einsum("ij,tjk->tik", anchor_rotation, relative_rotation)
        gripper = 1.0 - 2.0 * np.clip(actions[:, 9:10], 0.0, 1.0)
        return {
            "actions": np.concatenate(
                (
                    absolute_position,
                    Rotation.from_matrix(absolute_rotation).as_rotvec(),
                    gripper,
                ),
                axis=-1,
            ).astype(np.float32),
            "action_reference": "absolute_target_pose",
            "active_arm": "left",
        }


__all__ = [
    "LiberoInputs",
    "LiberoOutputs",
    "LiberoPolicyConfig",
]
