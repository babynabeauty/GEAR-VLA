from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gear_vla.models.iflybot_vlm.modeling.modeling_internvl_vggt import (
    InternVLVGGTChatModel,
    _validate_visual_token_grid_contract,
)
from gear_vla.models.iflybot_vlm.transform import (
    _DualImageProcessor,
    _PretrainAugmentationParameters,
    _PretrainImageAugmentation,
)
from gear_vla.training.data_loader import _collate_model_inputs


def _visual_config(*, ps_version: str = "v2", image_size: int = 448):
    return SimpleNamespace(
        ps_version=ps_version,
        force_image_size=image_size,
        downsample_ratio=0.5,
        vision_config=SimpleNamespace(image_size=image_size, patch_size=14),
    )


def test_visual_grid_contract_requires_non_transposed_pixel_shuffle() -> None:
    assert _validate_visual_token_grid_contract(_visual_config()) == 16

    with pytest.raises(ValueError, match="ps_version='v2'"):
        _validate_visual_token_grid_contract(_visual_config(ps_version="v1"))


def test_visual_grid_contract_requires_16_by_16_tokens() -> None:
    with pytest.raises(ValueError, match="16x16"):
        _validate_visual_token_grid_contract(_visual_config(image_size=224))


def test_vit_and_vggt_receive_the_same_complete_view() -> None:
    image = np.zeros((4, 8, 3), dtype=np.uint8)
    image[:, :4, 0] = 255
    image[:, 4:, 2] = 255
    processor = _DualImageProcessor(
        image_size=4,
        vggt_size=4,
    )

    result = processor._process_view(image, view_index=0)

    mean = torch.tensor((0.485, 0.456, 0.406))[:, None, None]
    std = torch.tensor((0.229, 0.224, 0.225))[:, None, None]
    vit_pixels = result.pixel_values * std + mean
    assert float(vit_pixels[0, 0, :, 0].mean()) > 0.8
    assert float(vit_pixels[0, 2, :, -1].mean()) > 0.8
    assert float(result.vggt_image[0, :, :2].mean()) > 0.8
    assert float(result.vggt_image[2, :, 2:].mean()) > 0.8


def test_invalid_physical_view_geometry_is_zeroed_after_vggt_copy() -> None:
    model = object.__new__(InternVLVGGTChatModel)
    geometry = torch.ones(3, 4, 2)

    masked = model._mask_invalid_geometry_tokens(
        geometry,
        torch.tensor([[True, False, True]]),
    )

    torch.testing.assert_close(masked[0], geometry[0])
    torch.testing.assert_close(masked[1], torch.zeros_like(geometry[1]))
    torch.testing.assert_close(masked[2], geometry[2])


def test_collate_concatenates_fixed_physical_views_without_tile_metadata() -> None:
    def sample() -> dict[str, torch.Tensor]:
        return {
            "pixel_values": torch.zeros(3, 3, 2, 2),
            "vggt_images": torch.zeros(1, 3, 3, 2, 2),
        }

    collated = _collate_model_inputs([sample(), sample()])

    assert collated["pixel_values"].shape == (6, 3, 2, 2)
    assert collated["vggt_images"].shape == (2, 3, 3, 2, 2)
    assert set(collated).isdisjoint(
        {"tile_boxes", "tile_to_view", "tile_to_sample", "sample_tile_counts"}
    )


def test_pretrain_augmentation_is_shared_across_camera_views() -> None:
    image = np.arange(8 * 8 * 3, dtype=np.uint8).reshape(8, 8, 3)
    processor = _DualImageProcessor(
        image_size=8,
        vggt_size=8,
        augmentation="pretrain",
    )

    torch.manual_seed(5)
    result = processor([image, image], valid_mask=[True, True])

    torch.testing.assert_close(
        result["vggt_images"][0, 0],
        result["vggt_images"][0, 1],
    )


def test_pretrain_color_augmentation_matches_tensorflow_math() -> None:
    image = torch.tensor(
        [
            [[0.0, 0.9], [0.4, 1.0]],
            [[0.2, 0.1], [0.6, 0.7]],
            [[0.8, 0.3], [0.2, 0.0]],
        ],
        dtype=torch.float32,
    )
    parameters = _PretrainAugmentationParameters(
        top_fraction=0.0,
        left_fraction=0.0,
        brightness_delta=-0.14,
        contrast_factor=1.17,
        saturation_factor=0.86,
        hue_delta=0.04,
    )

    actual = _PretrainImageAugmentation._adjust_color(image, parameters)

    expected = torch.tensor(
        [
            [[0.0, 0.81524998], [0.17321132, 0.93225002]],
            [[0.02188551, 0.03587496], [0.49400002, 0.89037102]],
            [[0.74075001, 0.06103019], [0.10248497, 0.0]],
        ],
        dtype=torch.float32,
    )
    torch.testing.assert_close(actual.clamp(0.0, 1.0), expected)


def test_pretrain_augmentation_keeps_missing_camera_black() -> None:
    image = np.zeros((8, 8, 3), dtype=np.uint8)
    processor = _DualImageProcessor(
        image_size=8,
        vggt_size=8,
        augmentation="pretrain",
    )

    torch.manual_seed(1)
    result = processor([image], valid_mask=[False])

    assert torch.count_nonzero(result["vggt_images"]) == 0
