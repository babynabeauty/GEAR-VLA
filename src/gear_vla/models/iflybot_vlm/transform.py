from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from PIL import Image
from torchvision import transforms
from torchvision.transforms import functional as vision_functional
from torchvision.transforms.functional import InterpolationMode
from transformers import AutoTokenizer

from gear_vla.models.action_tokenizer.fast_tokenizer import (
    FAST_ACTION_END_TOKEN,
    FAST_ACTION_START_TOKEN,
    FAST_ACTION_TASK_TOKEN,
    FAST_ACTION_TOKEN_ID_OFFSET,
    OfficialFastActionTokenizerConfig,
    ensure_action_tokenizer_tokens,
)
from gear_vla.models.action_tokenizer.latent_action_tokenizer import (
    LATENT_ACTION_END_TOKEN,
    LATENT_ACTION_START_TOKEN,
    LATENT_ACTION_TASK_TOKEN,
    ensure_latent_action_tokens,
)
from gear_vla.models.gear_vla_config import GearVLAConfig
from gear_vla.shared.types import Observation

from .modeling.conversation import get_conv_template
from .state_context import STATE_CONTEXT_TOKEN, ensure_state_context_token


IGNORE_INDEX = -100
CAMERA_NAMES = ("head", "left_wrist", "right_wrist")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


@dataclass(frozen=True)
class _ViewResult:
    pixel_values: torch.Tensor
    vggt_image: torch.Tensor


@dataclass(frozen=True)
class _PretrainAugmentationParameters:
    top_fraction: float
    left_fraction: float
    brightness_delta: float
    contrast_factor: float
    saturation_factor: float
    hue_delta: float


class _PretrainImageAugmentation:
    """Apply one pretraining transform consistently across valid views."""

    @staticmethod
    def _uniform(low: float, high: float) -> float:
        return float(torch.empty(()).uniform_(low, high))

    @classmethod
    def _sample(cls) -> _PretrainAugmentationParameters:
        return _PretrainAugmentationParameters(
            top_fraction=cls._uniform(0.0, 1.0),
            left_fraction=cls._uniform(0.0, 1.0),
            brightness_delta=cls._uniform(-0.2, 0.2),
            contrast_factor=cls._uniform(0.8, 1.2),
            saturation_factor=cls._uniform(0.8, 1.2),
            hue_delta=cls._uniform(-0.05, 0.05),
        )

    @staticmethod
    def _rgb_to_hsv(image: torch.Tensor) -> torch.Tensor:
        red, green, blue = image.unbind(dim=0)
        maximum = image.max(dim=0).values
        minimum = image.min(dim=0).values
        chroma = maximum - minimum
        achromatic = chroma == 0
        ones = torch.ones_like(maximum)
        saturation = torch.where(
            maximum > 0,
            chroma / torch.where(maximum == 0, ones, maximum),
            torch.zeros_like(maximum),
        )
        divisor = torch.where(achromatic, ones, chroma)
        red_distance = (maximum - red) / divisor
        green_distance = (maximum - green) / divisor
        blue_distance = (maximum - blue) / divisor
        hue = (
            (maximum == red) * (blue_distance - green_distance)
            + ((maximum == green) & (maximum != red))
            * (2.0 + red_distance - blue_distance)
            + ((maximum != green) & (maximum != red))
            * (4.0 + green_distance - red_distance)
        )
        hue = torch.fmod(hue / 6.0 + 1.0, 1.0)
        return torch.stack((hue, saturation, maximum), dim=0)

    @staticmethod
    def _hsv_to_rgb(image: torch.Tensor) -> torch.Tensor:
        hue, saturation, value = image.unbind(dim=0)
        sector = torch.floor(hue * 6.0)
        fraction = hue * 6.0 - sector
        sector = sector.to(dtype=torch.int64) % 6
        low = value * (1.0 - saturation)
        falling = value * (1.0 - saturation * fraction)
        rising = value * (1.0 - saturation * (1.0 - fraction))
        choices = torch.stack(
            (
                torch.stack((value, rising, low), dim=0),
                torch.stack((falling, value, low), dim=0),
                torch.stack((low, value, rising), dim=0),
                torch.stack((low, falling, value), dim=0),
                torch.stack((rising, low, value), dim=0),
                torch.stack((value, low, falling), dim=0),
            ),
            dim=0,
        )
        index = sector.unsqueeze(0).unsqueeze(0).expand(1, 3, -1, -1)
        return choices.gather(0, index).squeeze(0)

    @classmethod
    def _adjust_color(
        cls,
        image: torch.Tensor,
        parameters: _PretrainAugmentationParameters,
    ) -> torch.Tensor:
        image = image + parameters.brightness_delta
        channel_mean = image.mean(dim=(-2, -1), keepdim=True)
        image = (
            image - channel_mean
        ) * parameters.contrast_factor + channel_mean
        hue, saturation, value = cls._rgb_to_hsv(image).unbind(dim=0)
        saturation = (saturation * parameters.saturation_factor).clamp(0.0, 1.0)
        image = cls._hsv_to_rgb(torch.stack((hue, saturation, value), dim=0))
        hue, saturation, value = cls._rgb_to_hsv(image).unbind(dim=0)
        hue = (hue + parameters.hue_delta) % 1.0
        return cls._hsv_to_rgb(torch.stack((hue, saturation, value), dim=0))

    @classmethod
    def _apply(
        cls,
        image: Image.Image,
        parameters: _PretrainAugmentationParameters,
    ) -> Image.Image:
        width, height = image.size
        crop_scale = 0.9**0.5
        crop_height = min(height, max(1, round(height * crop_scale)))
        crop_width = min(width, max(1, round(width * crop_scale)))
        top = round(parameters.top_fraction * (height - crop_height))
        left = round(parameters.left_fraction * (width - crop_width))
        tensor = vision_functional.pil_to_tensor(image).float() / 255.0
        tensor = vision_functional.resized_crop(
            tensor,
            top,
            left,
            crop_height,
            crop_width,
            [height, width],
            interpolation=InterpolationMode.BILINEAR,
            antialias=True,
        )
        tensor = cls._adjust_color(tensor, parameters)
        return vision_functional.to_pil_image(tensor.clamp(0.0, 1.0))

    @classmethod
    def apply_batch(
        cls,
        images: Sequence[Image.Image],
        valid_mask: Sequence[bool],
    ) -> list[Image.Image]:
        if len(images) != len(valid_mask):
            raise ValueError("Images and valid_mask must have equal length.")
        parameters = cls._sample()
        return [
            cls._apply(image, parameters) if valid else image
            for image, valid in zip(images, valid_mask, strict=True)
        ]


class _DualImageProcessor:
    """Create one full-view VLM image and one VGGT image per camera."""

    def __init__(
        self,
        *,
        image_size: int = 448,
        vggt_size: int = 518,
        augmentation: str = "none",
    ) -> None:
        self.image_size = image_size
        self.vggt_size = vggt_size
        self.augmentation = (
            _PretrainImageAugmentation()
            if augmentation == "pretrain"
            else None
        )
        self.vlm_transform = transforms.Compose(
            [
                transforms.Resize(
                    (image_size, image_size),
                    interpolation=InterpolationMode.BICUBIC,
                    antialias=True,
                ),
                transforms.ToTensor(),
                transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
            ]
        )
        self.vggt_transform = transforms.Compose(
            [
                transforms.Resize(
                    (vggt_size, vggt_size),
                    interpolation=InterpolationMode.BICUBIC,
                    antialias=True,
                ),
                transforms.ToTensor(),
            ]
        )

    def _process_view(self, image: Any, view_index: int) -> _ViewResult:
        del view_index
        if not isinstance(image, Image.Image):
            image = Image.fromarray(np.asarray(image, dtype=np.uint8)).convert("RGB")
        return _ViewResult(
            pixel_values=self.vlm_transform(image).unsqueeze(0),
            vggt_image=self.vggt_transform(image),
        )

    def __call__(
        self,
        images: Sequence[Any],
        *,
        valid_mask: Sequence[bool],
    ) -> dict[str, Any]:
        if len(images) != len(valid_mask):
            raise ValueError("Image values and valid_mask must have equal length.")
        pil_images = [
            Image.fromarray(np.asarray(value, dtype=np.uint8)).convert("RGB")
            for value in images
        ]
        if self.augmentation is not None:
            pil_images = self.augmentation.apply_batch(pil_images, valid_mask)
        results = [
            self._process_view(image, index)
            for index, image in enumerate(pil_images)
        ]
        pixel_values = torch.cat([result.pixel_values for result in results])
        return {
            "pixel_values": pixel_values,
            "vggt_images": torch.stack(
                [result.vggt_image for result in results]
            ).unsqueeze(0),
        }


class InternVLVGGTTransform:
    """Convert canonical robot data into the Expanded VLM input contract."""

    def __init__(self, config: GearVLAConfig) -> None:
        config.validate()
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(config.base_model_path),
            trust_remote_code=True,
            local_files_only=True,
            use_fast=False,
        )
        ensure_state_context_token(self.tokenizer)
        self.fast_tokenizer_info: Mapping[str, Any] | None = None
        if config.enable_fast_action_tokens:
            fast_config = OfficialFastActionTokenizerConfig(
                action_chunk_size=config.action_horizon,
                action_dim=config.action_dim,
                normalization_mode="none",
            )
            self.fast_tokenizer_info = ensure_action_tokenizer_tokens(
                self.tokenizer,
                config=fast_config,
            )
        self.latent_tokenizer_info: Mapping[str, Any] | None = None
        if config.enable_latent_action_tokens:
            self.latent_tokenizer_info = ensure_latent_action_tokens(
                self.tokenizer,
                config=config.latent_action_tokens,
            )
        self.image_processor = _DualImageProcessor(
            image_size=448,
            augmentation=config.image_augmentation,
        )
        self.num_image_token = 256

    def _expand_images(self, question: str, patch_counts: Sequence[int]) -> str:
        for count in patch_counts:
            tokens = "<img>" + "<IMG_CONTEXT>" * self.num_image_token * count + "</img>"
            question = question.replace("<image>", tokens, 1)
        if "<image>" in question:
            raise RuntimeError("Not all image placeholders were expanded.")
        return question

    @staticmethod
    def _positions(input_ids: torch.Tensor, token_ids: Sequence[int]) -> torch.Tensor:
        if not token_ids:
            return torch.empty((0,), dtype=torch.long)
        expected = torch.tensor(token_ids, dtype=input_ids.dtype)
        matches = [
            start
            for start in range(input_ids.numel() - expected.numel() + 1)
            if torch.equal(input_ids[start : start + expected.numel()], expected)
        ]
        if len(matches) != 1:
            raise RuntimeError(
                f"Expected one action token span, found {len(matches)}."
            )
        return torch.arange(matches[0], matches[0] + expected.numel())

    def _text_inputs(
        self,
        *,
        instruction: str,
        patch_counts: Sequence[int],
        targets: Mapping[str, Any] | None,
    ) -> tuple[torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
        include_fast_context = bool(
            getattr(self.config, "enable_fast_action_tokens", False)
        )
        objective = getattr(self.config, "objective", None)
        require_fast_targets = bool(
            getattr(objective, "fast_ce_weight", 0.0) > 0
            or getattr(
                self.config,
                "teacher_force_fast_action_tokens",
                False,
            )
        )
        if (
            targets is not None
            and not include_fast_context
            and targets.get("fast_token_ids") is not None
        ):
            raise ValueError(
                "FAST targets require FAST context; FAST context is disabled."
            )
        if (
            targets is not None
            and require_fast_targets
            and targets.get("fast_token_ids") is None
        ):
            raise ValueError("Teacher-forced FAST context requires targets.fast_token_ids.")
        if (
            targets is not None
            and self.config.objective.latent_action_ce_weight > 0
            and targets.get("latent_action_ids") is None
        ):
            raise ValueError(
                "Latent action supervision requires targets.latent_action_ids."
            )
        include_latent_task = bool(
            getattr(self.config, "enable_latent_action_tokens", False)
        )
        include_fast_task = include_fast_context
        question = (
            "".join("<image>\n" for _ in patch_counts)
            + f"What action should the robot take to {instruction}?"
        )
        if include_latent_task:
            question += LATENT_ACTION_TASK_TOKEN
        question += STATE_CONTEXT_TOKEN
        if include_fast_task:
            question += FAST_ACTION_TASK_TOKEN
        question = self._expand_images(question, patch_counts)
        prefix = get_conv_template("internvl2_5")
        prefix.system_message = ""
        prefix.append_message(prefix.roles[0], question)
        prefix.append_message(prefix.roles[1], None)
        prefix_text = prefix.get_prompt()

        answer_parts: list[str] = []
        raw_fast_ids = torch.empty((0,), dtype=torch.long)
        mapped_latent_ids = torch.empty((0,), dtype=torch.long)
        latent_supervision_mask = np.zeros(0, dtype=bool)
        if targets is not None and targets.get("latent_action_ids") is not None:
            latent_ids = np.asarray(targets["latent_action_ids"]).reshape(-1)
            latent_supervision_mask = np.asarray(
                targets.get("latent_action_id_mask", np.ones_like(latent_ids)),
                dtype=bool,
            ).reshape(-1)
            if latent_supervision_mask.shape != latent_ids.shape:
                raise ValueError("latent_action_id_mask must match latent_action_ids.")
            if self.latent_tokenizer_info is None:
                raise RuntimeError("Latent-action targets require enabled latent tokens.")
            raw_to_tokenizer_id = self.latent_tokenizer_info["raw_to_tokenizer_id"]
            try:
                mapped_latent_ids = torch.tensor(
                    [raw_to_tokenizer_id[int(index)] for index in latent_ids],
                    dtype=torch.long,
                )
            except KeyError as exc:
                raise ValueError("Latent-action ID is outside the codebook.") from exc
            answer_parts.extend([LATENT_ACTION_START_TOKEN, LATENT_ACTION_END_TOKEN])
        if targets is not None and targets.get("fast_token_ids") is not None:
            raw_fast_ids = torch.as_tensor(
                np.asarray(targets["fast_token_ids"]).reshape(-1),
                dtype=torch.long,
            )
            if self.fast_tokenizer_info is None:
                raise RuntimeError("FAST targets require enabled FAST tokens.")
            vocab_size = int(
                self.fast_tokenizer_info["action_token_id_end"]
                - self.fast_tokenizer_info["action_token_id_start"]
                + 1
            )
            if raw_fast_ids.numel() == 0 or bool(
                ((raw_fast_ids < 0) | (raw_fast_ids >= vocab_size)).any().item()
            ):
                raise ValueError(
                    f"Official FAST raw token IDs must be in [0, {vocab_size})."
                )
            answer_parts.extend([FAST_ACTION_START_TOKEN, FAST_ACTION_END_TOKEN])
        full = get_conv_template("internvl2_5")
        full.system_message = ""
        full.append_message(full.roles[0], question)
        full.append_message(full.roles[1], "".join(answer_parts))
        full_text = full.get_prompt()
        input_ids = self.tokenizer(full_text, return_tensors="pt")["input_ids"][0]
        prefix_length = self.tokenizer(prefix_text, return_tensors="pt")[
            "input_ids"
        ].shape[1]
        latent_span: tuple[int, int] | None = None
        if mapped_latent_ids.numel():
            start_id = int(self.tokenizer.convert_tokens_to_ids(LATENT_ACTION_START_TOKEN))
            end_id = int(self.tokenizer.convert_tokens_to_ids(LATENT_ACTION_END_TOKEN))
            starts = torch.nonzero(input_ids.eq(start_id), as_tuple=False).flatten()
            ends = torch.nonzero(input_ids.eq(end_id), as_tuple=False).flatten()
            if (
                starts.numel() != 1
                or ends.numel() != 1
                or int(ends.item()) != int(starts.item()) + 1
            ):
                raise RuntimeError("Expected one adjacent latent-action boundary pair.")
            start = int(starts.item())
            input_ids = torch.cat(
                [input_ids[: start + 1], mapped_latent_ids, input_ids[start + 1 :]]
            )
            latent_span = (start, start + mapped_latent_ids.numel() + 2)

        fast_span: tuple[int, int] | None = None
        if raw_fast_ids.numel():
            start_id = int(self.tokenizer.convert_tokens_to_ids(FAST_ACTION_START_TOKEN))
            end_id = int(self.tokenizer.convert_tokens_to_ids(FAST_ACTION_END_TOKEN))
            starts = torch.nonzero(input_ids.eq(start_id), as_tuple=False).flatten()
            ends = torch.nonzero(input_ids.eq(end_id), as_tuple=False).flatten()
            if (
                starts.numel() != 1
                or ends.numel() != 1
                or int(ends.item()) != int(starts.item()) + 1
            ):
                raise RuntimeError("Expected one adjacent FAST action boundary pair.")
            start = int(starts.item())
            mapped_fast_ids = raw_fast_ids + FAST_ACTION_TOKEN_ID_OFFSET
            input_ids = torch.cat(
                [input_ids[: start + 1], mapped_fast_ids, input_ids[start + 1 :]]
            )
            fast_span = (start, start + mapped_fast_ids.numel() + 2)

        labels = input_ids.clone()
        labels[:prefix_length] = IGNORE_INDEX
        state_id = int(self.tokenizer.convert_tokens_to_ids(STATE_CONTEXT_TOKEN))
        state_positions = torch.nonzero(
            input_ids.eq(state_id),
            as_tuple=False,
        ).flatten()
        labels[state_positions] = IGNORE_INDEX
        fast_positions = torch.empty((0,), dtype=torch.long)
        latent_positions = torch.empty((0,), dtype=torch.long)
        fast_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        latent_mask = torch.zeros_like(input_ids, dtype=torch.bool)
        if latent_span is not None:
            start, end = latent_span
            latent_positions = torch.arange(start + 1, end - 1, dtype=torch.long)
            latent_mask[start:end] = True
            supervision_mask = torch.as_tensor(
                latent_supervision_mask,
                dtype=torch.bool,
            )
            labels[latent_positions[~supervision_mask]] = IGNORE_INDEX
            latent_mask[latent_positions[~supervision_mask]] = False
        if fast_span is not None:
            start, end = fast_span
            fast_positions = torch.arange(start, end, dtype=torch.long)
            fast_mask[start:end] = True
        return input_ids, labels, {
            "state": state_positions,
            "fast": fast_positions,
            "latent_action": latent_positions,
            "fast_label_mask": fast_mask,
            "latent_action_label_mask": latent_mask,
        }

    def __call__(
        self,
        canonical: Mapping[str, Any],
        targets: Mapping[str, Any] | None = None,
    ) -> Observation:
        images = [canonical["images"][name] for name in CAMERA_NAMES]
        camera_mask = torch.as_tensor(canonical["image_masks"], dtype=torch.bool)
        processed = self.image_processor(
            images,
            valid_mask=camera_mask.tolist(),
        )
        vggt_input_mask = camera_mask.clone()
        left_wrist_valid = bool(camera_mask[1])
        right_wrist_valid = bool(camera_mask[2])
        if left_wrist_valid != right_wrist_valid:
            source_index = 1 if left_wrist_valid else 2
            missing_index = 2 if left_wrist_valid else 1
            processed = dict(processed)
            processed["vggt_images"] = processed["vggt_images"].clone()
            processed["vggt_images"][:, missing_index] = processed["vggt_images"][
                :, source_index
            ]
            vggt_input_mask[missing_index] = True
        input_ids, labels, spans = self._text_inputs(
            instruction=str(canonical.get("instruction", "")),
            patch_counts=[1] * len(CAMERA_NAMES),
            targets=targets,
        )
        image_context_id = int(self.tokenizer.convert_tokens_to_ids("<IMG_CONTEXT>"))
        image_positions = torch.nonzero(
            input_ids.eq(image_context_id), as_tuple=False
        ).flatten()
        offset = 0
        token_spans: dict[str, dict[str, torch.Tensor]] = {}
        for name in CAMERA_NAMES:
            length = self.num_image_token
            positions = image_positions[offset : offset + length]
            token_spans[f"{name}_image"] = {
                "positions": positions.unsqueeze(0),
                "mask": torch.ones(1, length, dtype=torch.bool),
            }
            offset += length
        for name in ("state", "latent_action"):
            positions = spans[name]
            span_mask = torch.ones(positions.numel(), dtype=torch.bool)
            if name == "latent_action" and positions.numel():
                span_mask = spans["latent_action_label_mask"][positions]
            token_spans[name] = {
                "positions": positions.unsqueeze(0),
                "mask": span_mask.unsqueeze(0),
            }
        prompt_mask = torch.ones_like(input_ids, dtype=torch.bool)
        for index, name in enumerate(CAMERA_NAMES):
            if not bool(camera_mask[index]):
                prompt_mask[token_spans[f"{name}_image"]["positions"][0]] = False
        image_tensors = {
            name: torch.from_numpy(np.asarray(value).copy())
            .permute(2, 0, 1)
            .unsqueeze(0)
            for name, value in canonical["images"].items()
        }
        state = torch.as_tensor(canonical["state"], dtype=torch.float32)
        if state.ndim == 2:
            state = state.unsqueeze(0)
        state_valid_mask = torch.as_tensor(
            canonical.get(
                "state_projector_valid_mask",
                np.ones(np.asarray(canonical["state"]).shape, dtype=bool),
            ),
            dtype=torch.bool,
        )
        if state_valid_mask.ndim == 2:
            state_valid_mask = state_valid_mask.unsqueeze(0)
        projector_name = str(
            canonical.get(
                "state_projector_name",
                self.config.state_projector_names[0],
            )
        )
        return Observation(
            images=image_tensors,
            image_masks={
                name: camera_mask[index].reshape(1)
                for index, name in enumerate(CAMERA_NAMES)
            },
            state=state,
            tokenized_prompt=input_ids.unsqueeze(0),
            prompt_mask=prompt_mask.unsqueeze(0),
            state_projector_id=torch.tensor(
                [self.config.state_projector_index(projector_name)],
                dtype=torch.long,
            ),
            state_valid_mask=state_valid_mask,
            token_padding_id=int(self.tokenizer.pad_token_id),
            model_inputs={
                **processed,
                "camera_valid_mask": camera_mask.unsqueeze(0),
                "vggt_input_mask": vggt_input_mask.unsqueeze(0),
                "labels": labels.unsqueeze(0),
                "fast_token_label_mask": spans["fast_label_mask"].unsqueeze(0),
                "latent_action_id_token_label_mask": spans[
                    "latent_action_label_mask"
                ].unsqueeze(0),
                "state_context_positions": spans["state"].unsqueeze(0),
                "state_context_mask": torch.ones(
                    1, spans["state"].numel(), dtype=torch.bool
                ),
                "latent_action_id_token_positions": spans[
                    "latent_action"
                ].unsqueeze(0),
                "latent_action_id_token_mask": token_spans["latent_action"]["mask"],
                "token_span_info": token_spans,
            },
        )


__all__ = ["InternVLVGGTTransform"]
