from __future__ import annotations

import hashlib
import os
import random
from typing import Any, Callable, Iterator, Mapping, Sequence

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence
from torch.utils.data import DataLoader, IterableDataset, get_worker_info

from gear_vla.models.action_tokenizer.fast_tokenizer import (
    OfficialFastActionTokenizer,
)
from gear_vla.models.action_tokenizer.latent_action_tokenizer import (
    LatentActionTokenConfig,
)
from gear_vla.policies.robot_adapters import (
    RobotInputs,
    create_robot_inputs,
)
from gear_vla.shared.types import Observation, TrainingBatch, TrainingTargets

from .config import DataConfig, TrainConfig
from .rlds_data_source import RldsDataset, create_rlds_dataset


# Keep the seed domain identical to the reference data bridge so a fixed
# (seed, rank, worker) tuple produces the same active-arm stream.
_ARM_SLOT_RNG_PERSON = b"iflybot-arm-v1"


def _arm_slot_rng_seed(base_seed: int, rank: int, worker_id: int) -> int:
    if base_seed < 0 or rank < 0 or worker_id < -1:
        raise ValueError("arm-slot seed/rank/worker must be non-negative except worker_id=-1.")
    payload = f"{base_seed}:{rank}:{worker_id}".encode("ascii")
    digest = hashlib.blake2b(payload, digest_size=16, person=_ARM_SLOT_RNG_PERSON).digest()
    return int.from_bytes(digest, byteorder="big", signed=False)


def _rank_worker_context() -> tuple[int, int]:
    if torch.distributed.is_available() and torch.distributed.is_initialized():
        rank = int(torch.distributed.get_rank())
    else:
        raw_rank = os.environ.get("RANK")
        raw_world_size = os.environ.get("WORLD_SIZE", "1")
        try:
            world_size = int(raw_world_size)
        except ValueError as error:
            raise ValueError(f"WORLD_SIZE must be an integer, got {raw_world_size!r}.") from error
        if raw_rank is None:
            if world_size > 1:
                raise RuntimeError("Global RANK is required for distributed arm-slot sampling.")
            rank = 0
        else:
            try:
                rank = int(raw_rank)
            except ValueError as error:
                raise ValueError(f"Distributed rank must be an integer, got {raw_rank!r}.") from error
    worker = get_worker_info()
    return rank, -1 if worker is None else int(worker.id)


def _swap_arm_blocks(value: Any, *, width: int, name: str):
    array = value if torch.is_tensor(value) else np.asarray(value)
    if array.ndim == 0 or array.shape[-1] != 2 * width:
        raise ValueError(f"{name} must end in two {width}D arm slots, got {array.shape}.")
    if torch.is_tensor(array):
        return torch.cat((array[..., width:], array[..., :width]), dim=-1)
    return np.concatenate((array[..., width:], array[..., :width]), axis=-1)


def _swap_projector_arm_slots(value: Any, *, name: str):
    array = value if torch.is_tensor(value) else np.asarray(value)
    if array.ndim == 0 or array.shape[-1] != 34:
        raise ValueError(f"{name} must use the canonical 34D state layout.")
    proprio = _swap_arm_blocks(array[..., :20], width=10, name=name)
    joints = _swap_arm_blocks(array[..., 20:], width=7, name=name)
    if torch.is_tensor(array):
        return torch.cat((proprio, joints), dim=-1)
    return np.concatenate((proprio, joints), axis=-1)


def _swap_state_arm_slots(value: Any, *, name: str):
    shape = value.shape if hasattr(value, "shape") else np.shape(value)
    if not shape:
        raise ValueError(f"{name} must use the canonical 20D or 34D state layout.")
    if shape[-1] == 34:
        return _swap_projector_arm_slots(value, name=name)
    if shape[-1] == 20:
        return _swap_arm_blocks(value, width=10, name=name)
    raise ValueError(f"{name} must use the canonical 20D or 34D state layout, got {shape}.")


def _swap_fields(payload: dict[str, Any], names: Sequence[str], *, width: int) -> None:
    for name in names:
        value = payload.get(name)
        if value is not None:
            payload[name] = _swap_arm_blocks(value, width=width, name=name)


def _swap_state_fields(payload: dict[str, Any], names: Sequence[str]) -> None:
    for name in names:
        value = payload.get(name)
        if value is not None:
            payload[name] = _swap_state_arm_slots(value, name=name)


def _swap_camera_slots(value: Any, *, name: str):
    if isinstance(value, Mapping):
        swapped = dict(value)
        left, right = value.get("left_wrist"), value.get("right_wrist")
        swapped.pop("left_wrist", None)
        swapped.pop("right_wrist", None)
        if right is not None:
            swapped["left_wrist"] = right
        if left is not None:
            swapped["right_wrist"] = left
        return swapped
    if name == "images":
        swapped = list(value)
        if len(swapped) != 3:
            raise ValueError(f"images must use [head, left_wrist, right_wrist], got {len(swapped)}.")
        swapped[1], swapped[2] = swapped[2], swapped[1]
        return swapped
    array = value if torch.is_tensor(value) else np.asarray(value)
    if array.ndim == 0 or array.shape[-1] != 3:
        raise ValueError(f"{name} must use [head, left_wrist, right_wrist].")
    return array[..., [0, 2, 1]]


def _remap_arm_slot(
    observation: Mapping[str, Any],
    targets: Mapping[str, Any],
    *,
    active_arm: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    if active_arm not in {"left", "right"}:
        raise ValueError("active_arm must be 'left' or 'right'.")
    state_mask = np.asarray(observation.get("state_mask"), dtype=bool)
    if state_mask.shape != (2,) or int(state_mask.sum()) != 1:
        return dict(observation), dict(targets)
    current_arm = "right" if state_mask.tolist() == [False, True] else "left"
    remapped_observation = dict(observation)
    remapped_targets = dict(targets)
    remapped_observation["active_arm"] = active_arm
    remapped_targets["active_arm"] = active_arm
    if current_arm == active_arm:
        return remapped_observation, remapped_targets

    _swap_state_fields(
        remapped_observation,
        ("state", "state_projector_valid_mask", "state_projector_inputs", "projector_state", "projector_state_valid_mask"),
    )
    _swap_fields(remapped_observation, ("proprios", "proprio_valid_mask"), width=10)
    _swap_fields(remapped_observation, ("joint_positions", "joint_valid_mask"), width=7)
    remapped_observation["state_mask"] = _swap_arm_blocks(state_mask, width=1, name="state_mask")
    state_valid_mask = remapped_observation.get("state_valid_mask")
    if state_valid_mask is not None:
        state_valid_width = int(np.shape(state_valid_mask)[-1])
        if state_valid_width == 34:
            remapped_observation["state_valid_mask"] = _swap_projector_arm_slots(state_valid_mask, name="state_valid_mask")
        elif state_valid_width in {2, 20}:
            remapped_observation["state_valid_mask"] = _swap_arm_blocks(state_valid_mask, width=state_valid_width // 2, name="state_valid_mask")
        else:
            raise ValueError(f"state_valid_mask has unsupported shape {np.shape(state_valid_mask)}.")

    images = remapped_observation.get("images")
    if images is not None:
        remapped_observation["images"] = _swap_camera_slots(images, name="images")
    for name in ("image_masks", "camera_valid_mask"):
        value = remapped_observation.get(name)
        if value is not None:
            remapped_observation[name] = _swap_camera_slots(value, name=name)

    for context_name in ("_sppro_context", "_libero_context"):
        context = remapped_observation.get(context_name)
        if isinstance(context, Mapping):
            remapped_observation[context_name] = {
                **context,
                "active_arm": active_arm,
            }

    _swap_fields(
        remapped_targets,
        ("actions", "action_mask", "action_valid_mask", "proprios", "proprio_valid_mask"),
        width=10,
    )
    _swap_state_fields(
        remapped_targets,
        ("state_projector_inputs", "projector_state", "projector_state_valid_mask"),
    )
    _swap_fields(remapped_targets, ("joint_positions", "joint_valid_mask"), width=7)
    _swap_fields(remapped_targets, ("arm_action_mask", "arm_action_valid_mask"), width=1)
    return remapped_observation, remapped_targets


def _online_latent_placeholders(
    config: LatentActionTokenConfig,
) -> tuple[list[list[int]], list[list[bool]]]:
    """Allocate stable teacher-forcing slots before device-local ID inference."""

    slot_groups = (
        torch.arange(config.codes_per_transition, dtype=torch.long)
        % config.codebook_groups
    )
    raw_ids = (
        slot_groups * config.codebook_size_per_group
    ).unsqueeze(0).expand(config.transitions_per_window, -1)
    return raw_ids.tolist(), torch.ones_like(raw_ids, dtype=torch.bool).tolist()


def _latent_video_tensor(value: Any) -> torch.Tensor:
    video = torch.from_numpy(np.asarray(value)).to(dtype=torch.float32)
    if video.ndim != 4:
        raise ValueError(
            "latent_action_video must have shape [F,H,W,3] or [F,3,H,W]."
        )
    if video.shape[-1] == 3:
        video = video.permute(0, 3, 1, 2)
    elif video.shape[1] != 3:
        raise ValueError("latent_action_video must contain RGB frames.")
    if video.numel() and float(video.max()) > 1.0:
        video = video / 255.0
    return video.contiguous().unsqueeze(0)


def _optional_target_tensor(
    targets: Mapping[str, Any],
    name: str,
    dtype: torch.dtype,
) -> torch.Tensor | None:
    value = targets.get(name)
    if value is None:
        return None
    tensor = torch.as_tensor(value, dtype=dtype)
    return tensor.unsqueeze(0) if tensor.ndim > 0 else tensor.reshape(1)


def _should_randomize_single_arm(data_config: DataConfig) -> bool:
    return bool(getattr(data_config, "bimanual", True) and getattr(data_config, "single_to_bimanual_random_pad", False))


class _TrainingRecordTransformer:
    def __init__(
        self,
        robot_inputs: RobotInputs,
        model_transform: Callable[
            [Mapping[str, Any], Mapping[str, Any] | None], Observation
        ],
        *,
        data_config: DataConfig,
        latent_action_config: LatentActionTokenConfig | None,
        fast_action_tokenizer: OfficialFastActionTokenizer | None = None,
        arm_slot_seed: int = 0,
    ) -> None:
        self.robot_inputs = robot_inputs
        self.model_transform = model_transform
        self.data_config = data_config
        self.latent_action_config = latent_action_config
        self.fast_action_tokenizer = fast_action_tokenizer
        self.arm_slot_seed = int(arm_slot_seed)
        self._arm_slot_rng: random.Random | None = None
        self._arm_slot_rng_context: tuple[int, int] | None = None

    def _sample_active_arm(self) -> str:
        context = _rank_worker_context()
        if self._arm_slot_rng is None or self._arm_slot_rng_context != context:
            self._arm_slot_rng = random.Random(_arm_slot_rng_seed(self.arm_slot_seed, *context))
            self._arm_slot_rng_context = context
        return "left" if self._arm_slot_rng.random() < 0.5 else "right"

    def __call__(self, record: Mapping[str, Any]) -> TrainingBatch:
        canonical = self.robot_inputs(record["observation"])
        target_payload = self.robot_inputs.transform_training_targets(
            record["targets"],
            observation=canonical,
        )
        state_mask = np.asarray(canonical.get("state_mask"), dtype=bool)
        if (
            state_mask.shape == (2,)
            and int(state_mask.sum()) == 1
            and _should_randomize_single_arm(self.data_config)
        ):
            canonical, target_payload = _remap_arm_slot(
                canonical,
                target_payload,
                active_arm=self._sample_active_arm(),
            )
        if self.data_config.latent_action_target_source == "online":
            if self.latent_action_config is None:
                raise ValueError("Online latent-action targets require a model token config.")
            if target_payload.get("latent_action_video") is None:
                raise KeyError("Online latent-action targets require targets.latent_action_video.")
            if target_payload.get("latent_action_frame_mask") is None:
                raise KeyError("Online latent-action targets require targets.latent_action_frame_mask.")
            latent_ids, latent_mask = _online_latent_placeholders(
                self.latent_action_config
            )
            target_payload = {
                **target_payload,
                "latent_action_ids": latent_ids,
                "latent_action_id_mask": latent_mask,
            }
        if self.fast_action_tokenizer is not None:
            fast_encoding = self.fast_action_tokenizer.encode(
                target_payload["actions"]
            )
            target_payload = {
                **target_payload,
                "fast_token_ids": fast_encoding.token_ids.tolist(),
            }
        observation = self.model_transform(canonical, target_payload)
        actions = torch.as_tensor(target_payload["actions"], dtype=torch.float32)
        action_mask = torch.as_tensor(target_payload["action_mask"], dtype=torch.bool)
        if actions.ndim == 2:
            actions = actions.unsqueeze(0)
            action_mask = action_mask.unsqueeze(0)

        latent_video_value = target_payload.get("latent_action_video")
        latent_video = (
            _latent_video_tensor(latent_video_value)
            if latent_video_value is not None
            else None
        )

        targets = TrainingTargets(
            actions=actions,
            action_mask=action_mask,
            fast_token_ids=_optional_target_tensor(
                target_payload, "fast_token_ids", torch.long
            ),
            latent_action_ids=_optional_target_tensor(
                target_payload, "latent_action_ids", torch.long
            ),
            latent_action_mask=_optional_target_tensor(
                target_payload, "latent_action_id_mask", torch.bool
            ),
            latent_action_video=latent_video,
            latent_action_frame_mask=_optional_target_tensor(
                target_payload, "latent_action_frame_mask", torch.bool
            ),
            language_labels=_optional_target_tensor(
                target_payload, "language_labels", torch.long
            ),
        )
        batch = TrainingBatch(observation=observation, targets=targets)
        batch.validate()
        return batch


class _TransformedIterableDataset(IterableDataset[TrainingBatch]):
    def __init__(
        self,
        source: RldsDataset,
        transform: _TrainingRecordTransformer,
    ) -> None:
        self.source = source
        self.transform = transform

    def __iter__(self) -> Iterator[TrainingBatch]:
        return (self.transform(record) for record in self.source)

    def set_epoch(self, epoch: int) -> None:
        self.source.set_epoch(epoch)


def _optional_cat(values: Sequence[torch.Tensor | None]) -> torch.Tensor | None:
    present = [value for value in values if value is not None]
    if not present:
        return None
    if len(present) != len(values):
        raise ValueError("Optional target fields must be present for the full batch.")
    return torch.cat(present, dim=0)


def _optional_pad(
    values: Sequence[torch.Tensor | None],
    *,
    padding_value: int,
) -> torch.Tensor | None:
    present = [value for value in values if value is not None]
    if not present:
        return None
    if len(present) != len(values):
        raise ValueError("Optional target fields must be present for the full batch.")
    return pad_sequence(
        [value[0] for value in present],
        batch_first=True,
        padding_value=padding_value,
    )


def _collate_model_inputs(
    values: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if not values or not values[0]:
        return {}
    keys = tuple(values[0])
    if any(tuple(value) != keys for value in values):
        raise ValueError("All model inputs in a batch must have the same fields.")
    collated: dict[str, Any] = {}
    padded_tensor_keys = {
        "labels": -100,
        "fast_token_label_mask": False,
        "latent_action_id_token_label_mask": False,
        "state_context_positions": -1,
        "state_context_mask": False,
        "latent_action_id_token_positions": -1,
        "latent_action_id_token_mask": False,
    }
    for key in keys:
        items = [value[key] for value in values]
        if key == "token_span_info":
            span_names = tuple(items[0])
            collated[key] = {
                name: {
                    field: pad_sequence(
                        [item[name][field][0] for item in items],
                        batch_first=True,
                        padding_value=-1 if field == "positions" else False,
                    )
                    for field in ("positions", "mask")
                }
                for name in span_names
            }
        elif key in padded_tensor_keys:
            collated[key] = pad_sequence(
                [item[0] for item in items],
                batch_first=True,
                padding_value=padded_tensor_keys[key],
            )
        elif torch.is_tensor(items[0]):
            collated[key] = torch.cat(items, dim=0)
        else:
            collated[key] = items
    return collated


def _collate_training_batches(items: Sequence[TrainingBatch]) -> TrainingBatch:
    observations = [item.observation for item in items]
    targets = [item.targets for item in items]
    image_names = tuple(observations[0].images)
    if any(tuple(observation.images) != image_names for observation in observations):
        raise ValueError("All observations in a batch must have the same camera layout.")
    token_padding_id = observations[0].token_padding_id
    if any(
        observation.token_padding_id != token_padding_id
        for observation in observations[1:]
    ):
        raise ValueError("All observations in a batch must use the same token padding ID.")
    tokenized = [observation.tokenized_prompt[0] for observation in observations]
    prompts = pad_sequence(
        tokenized,
        batch_first=True,
        padding_value=token_padding_id,
    )
    prompt_masks = pad_sequence(
        [observation.prompt_mask[0] for observation in observations],
        batch_first=True,
        padding_value=False,
    )
    validity_masks = [item.state_valid_mask for item in observations]
    if any(mask is None for mask in validity_masks) and not all(
        mask is None for mask in validity_masks
    ):
        raise ValueError(
            "All observations in a batch must use the same state mask contract."
        )
    present_validity_masks = [
        mask for mask in validity_masks if mask is not None
    ]
    observation = Observation(
        images={
            name: torch.cat([item.images[name] for item in observations], dim=0)
            for name in image_names
        },
        image_masks={
            name: torch.cat([item.image_masks[name] for item in observations], dim=0)
            for name in image_names
        },
        state=torch.cat([item.state for item in observations], dim=0),
        tokenized_prompt=prompts,
        prompt_mask=prompt_masks,
        state_projector_id=torch.cat(
            [item.state_projector_id for item in observations],
            dim=0,
        ),
        state_valid_mask=(
            torch.cat(present_validity_masks, dim=0)
            if present_validity_masks
            else None
        ),
        token_padding_id=token_padding_id,
        model_inputs=_collate_model_inputs(
            [item.model_inputs for item in observations]
        ),
    )
    target = TrainingTargets(
        actions=torch.cat([item.actions for item in targets], dim=0),
        action_mask=torch.cat([item.action_mask for item in targets], dim=0),
        fast_token_ids=_optional_pad(
            [item.fast_token_ids for item in targets],
            padding_value=-1,
        ),
        latent_action_ids=_optional_cat([item.latent_action_ids for item in targets]),
        latent_action_mask=_optional_cat([item.latent_action_mask for item in targets]),
        latent_action_video=_optional_cat(
            [item.latent_action_video for item in targets]
        ),
        latent_action_frame_mask=_optional_cat(
            [item.latent_action_frame_mask for item in targets]
        ),
        language_labels=_optional_cat([item.language_labels for item in targets]),
    )
    batch = TrainingBatch(observation=observation, targets=target)
    batch.validate()
    return batch


class TrainingDataLoader:
    def __init__(
        self,
        loader: DataLoader[TrainingBatch],
        *,
        dataset: _TransformedIterableDataset,
        robot_inputs: RobotInputs,
        norm_stats: Mapping[str, Any],
    ) -> None:
        self.loader = loader
        self.dataset = dataset
        self.robot_inputs = robot_inputs
        self.norm_stats = norm_stats

    def __iter__(self) -> Iterator[TrainingBatch]:
        return iter(self.loader)

    def set_epoch(self, epoch: int) -> None:
        self.dataset.set_epoch(epoch)


def create_data_loader(
    config: TrainConfig,
) -> TrainingDataLoader:
    from gear_vla.models.model import create_model_transform

    config.validate()
    data_config = config.data
    robot_inputs = create_robot_inputs(
        data_config.robot,
        data_config.norm_stats,
    )
    model_transform = create_model_transform(config.model)
    latent_action_config = (
        config.model.latent_action_tokens
        if data_config.latent_action_target_source == "online"
        else None
    )
    fast_action_tokenizer = (
        OfficialFastActionTokenizer.from_pretrained(
            action_chunk_size=config.model.action_horizon,
            action_dim=config.model.action_dim,
        )
        if (
            config.model.objective.fast_ce_weight > 0.0
            or config.model.teacher_force_fast_action_tokens
        )
        else None
    )
    transform = _TrainingRecordTransformer(
        robot_inputs,
        model_transform,
        data_config=data_config,
        latent_action_config=latent_action_config,
        fast_action_tokenizer=fast_action_tokenizer,
        arm_slot_seed=config.seed,
    )
    source = create_rlds_dataset(
        data_config,
        latent_action_config=latent_action_config,
        seed=config.seed,
    )
    dataset = _TransformedIterableDataset(source, transform)
    loader = DataLoader(
        dataset,
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=data_config.loader.num_workers,
        collate_fn=_collate_training_batches,
    )
    return TrainingDataLoader(
        loader,
        dataset=dataset,
        robot_inputs=robot_inputs,
        norm_stats=data_config.norm_stats,
    )


__all__ = [
    "RobotInputs",
    "TrainingDataLoader",
    "create_data_loader",
]
