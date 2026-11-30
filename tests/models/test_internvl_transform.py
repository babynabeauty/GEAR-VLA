from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import torch

from gear_vla.models.action_tokenizer.fast_tokenizer import (
    FAST_ACTION_END_TOKEN,
    FAST_ACTION_START_TOKEN,
    FAST_ACTION_TASK_TOKEN,
    FAST_ACTION_TOKEN_ID_OFFSET,
)
from gear_vla.models.action_tokenizer.latent_action_tokenizer import (
    LATENT_ACTION_END_TOKEN,
    LATENT_ACTION_START_TOKEN,
    LATENT_ACTION_TASK_TOKEN,
)
from gear_vla.models.iflybot_vlm.state_context import STATE_CONTEXT_TOKEN
from gear_vla.models.iflybot_vlm.transform import InternVLVGGTTransform


class _ReversibleTokenizer:
    pad_token_id = 151643
    _special_tokens = {
        STATE_CONTEXT_TOKEN: 1,
        "<IMG_CONTEXT>": 2,
        LATENT_ACTION_TASK_TOKEN: 151360,
        LATENT_ACTION_START_TOKEN: 151348,
        LATENT_ACTION_END_TOKEN: 151349,
        FAST_ACTION_START_TOKEN: 151377,
        FAST_ACTION_END_TOKEN: 151378,
        FAST_ACTION_TASK_TOKEN: 151380,
    }

    def __call__(self, text: str, *, return_tensors: str) -> dict[str, torch.Tensor]:
        assert return_tensors == "pt"
        token_ids: list[int] = []
        offset = 0
        while offset < len(text):
            for token, token_id in self._special_tokens.items():
                if text.startswith(token, offset):
                    token_ids.append(token_id)
                    offset += len(token)
                    break
            else:
                token_ids.append(ord(text[offset]) + 100)
                offset += 1
        return {"input_ids": torch.tensor([token_ids], dtype=torch.long)}

    def convert_tokens_to_ids(self, tokens: str | list[str]) -> int | list[int]:
        if isinstance(tokens, list):
            return [int(self.convert_tokens_to_ids(token)) for token in tokens]
        return self._special_tokens[tokens]

    def decode(self, token_ids: torch.Tensor) -> str:
        inverse = {value: key for key, value in self._special_tokens.items()}
        decoded: list[str] = []
        for token_id in token_ids:
            value = int(token_id)
            decoded.append(inverse[value] if value in inverse else chr(value - 100))
        return "".join(decoded)


def test_robot_transform_uses_pretraining_action_prompt() -> None:
    tokenizer = _ReversibleTokenizer()
    transform = InternVLVGGTTransform.__new__(InternVLVGGTTransform)
    transform.config = SimpleNamespace(
        state_projector_names=("default",),
        state_projector_index=lambda _: 0,
    )
    transform.tokenizer = tokenizer
    transform.fast_tokens = []
    transform.latent_tokens = []
    transform.num_image_token = 256
    transform.image_processor = lambda images, *, valid_mask: {
        "pixel_values": torch.zeros(3, 3, 1, 1),
        "vggt_images": torch.zeros(1, 3, 3, 1, 1),
    }
    canonical = {
        "images": {
            name: np.zeros((4, 4, 3), dtype=np.uint8)
            for name in ("head", "left_wrist", "right_wrist")
        },
        "image_masks": np.ones(3, dtype=bool),
        "state": np.zeros((1, 34), dtype=np.float32),
        "instruction": "pick up the mug",
        "state_projector_name": "default",
    }

    observation = transform(canonical)
    prompt = tokenizer.decode(observation.tokenized_prompt[0])

    assert set(observation.model_inputs).isdisjoint(
        {"tile_boxes", "tile_to_view", "image_flags", "num_patches_list"}
    )
    assert prompt.startswith("<|im_start|>system\n<|im_end|>\n")
    assert "You are a helpful assistant." not in prompt
    assert observation.token_padding_id == tokenizer.pad_token_id
    assert (
        "</img>\nWhat action should the robot take to pick up the mug?"
        in prompt
    )


def test_robot_transform_materializes_bounded_action_token_spans() -> None:
    tokenizer = _ReversibleTokenizer()
    transform = InternVLVGGTTransform.__new__(InternVLVGGTTransform)
    transform.config = SimpleNamespace(
        state_projector_names=("default",),
        state_projector_index=lambda _: 0,
        enable_fast_action_tokens=True,
        teacher_force_fast_action_tokens=True,
        enable_latent_action_tokens=True,
        objective=SimpleNamespace(
            fast_ce_weight=0.0,
            latent_action_ce_weight=1.0,
        ),
    )
    transform.tokenizer = tokenizer
    transform.fast_tokenizer_info = {
        "action_token_id_start": FAST_ACTION_TOKEN_ID_OFFSET,
        "action_token_id_end": FAST_ACTION_TOKEN_ID_OFFSET + 31,
    }
    transform.latent_tokenizer_info = {
        "raw_to_tokenizer_id": {index: 151387 + index for index in range(32)},
    }
    transform.num_image_token = 1

    input_ids, labels, spans = transform._text_inputs(
        instruction="pick up the mug",
        patch_counts=[1, 1, 1],
        targets={
            "latent_action_ids": np.array([0, 1]),
            "latent_action_id_mask": np.array([True, False]),
            "fast_token_ids": np.array([2, 3]),
        },
    )

    expected_latent = torch.tensor(
        [151348, 151387, 151388, 151349], dtype=torch.long
    )
    expected_fast = torch.tensor(
        [151377, 100002, 100003, 151378], dtype=torch.long
    )
    latent_start = int(torch.nonzero(input_ids.eq(151348), as_tuple=False)[0])
    fast_start = int(torch.nonzero(input_ids.eq(151377), as_tuple=False)[0])
    torch.testing.assert_close(input_ids[latent_start : latent_start + 4], expected_latent)
    torch.testing.assert_close(input_ids[fast_start : fast_start + 4], expected_fast)
    assert spans["latent_action"].tolist() == [latent_start + 1, latent_start + 2]
    assert spans["fast"].tolist() == list(range(fast_start, fast_start + 4))
    assert labels[latent_start + 1].item() == 151387
    assert labels[latent_start + 2].item() == -100


def test_robot_transform_rejects_fast_targets_when_fast_context_is_disabled() -> None:
    transform = InternVLVGGTTransform.__new__(InternVLVGGTTransform)
    transform.config = SimpleNamespace(
        enable_fast_action_tokens=False,
        enable_latent_action_tokens=False,
        objective=SimpleNamespace(
            fast_ce_weight=0.0,
            latent_action_ce_weight=0.0,
        ),
    )
    transform.tokenizer = _ReversibleTokenizer()
    with pytest.raises(ValueError, match="FAST context is disabled"):
        transform._text_inputs(instruction="pick", patch_counts=[1, 1, 1], targets={"fast_token_ids": np.array([1])})
