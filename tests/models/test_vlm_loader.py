from __future__ import annotations

from contextlib import contextmanager
from types import SimpleNamespace

import pytest
import torch

from gear_vla.models.iflybot_vlm.loader import (
    IFLYBOT_FIXED_TOKEN_IDS,
    IFLYBOT_VOCAB_SIZE,
    InternVLVGGTBackboneAdapter,
    validate_fixed_iflybot_tokenizer,
)


def _loaded_adapter() -> InternVLVGGTBackboneAdapter:
    adapter = InternVLVGGTBackboneAdapter("unused")
    adapter.model = object()
    adapter.tokenizer = object()
    return adapter


def _batch() -> dict[str, torch.Tensor]:
    return {
        "input_ids": torch.zeros(1, 2, dtype=torch.long),
        "attention_mask": torch.ones(1, 2, dtype=torch.bool),
        "pixel_values": torch.zeros(3, 3, 4, 4),
        "vggt_images": torch.zeros(1, 3, 3, 4, 4),
        "labels": torch.zeros(1, 2, dtype=torch.long),
        "camera_valid_mask": torch.ones(1, 3, dtype=torch.bool),
    }


def test_vlm_loader_builds_only_the_static_forward_contract() -> None:
    adapter = _loaded_adapter()
    gate = torch.ones(1, 1, 2, 2, dtype=torch.bool)
    kwargs = adapter.build_forward_kwargs(
        _batch(),
        extra_kwargs={"post_softmax_attention_weight_gate": gate},
    )
    assert set(kwargs) == {
        "input_ids",
        "attention_mask",
        "pixel_values",
        "vggt_images",
        "labels",
        "camera_valid_mask",
        "post_softmax_attention_weight_gate",
        "use_cache",
        "return_dict",
    }
    assert kwargs["post_softmax_attention_weight_gate"] is gate


def test_vlm_loader_rejects_foreign_visual_fields_and_extras() -> None:
    adapter = _loaded_adapter()
    with pytest.raises(RuntimeError, match="Qwen-VL visual fields"):
        adapter.build_forward_kwargs({**_batch(), "image_grid_thw": torch.zeros(1, 3)})
    with pytest.raises(RuntimeError, match=r"Unsupported InternVL\+VGGT forward fields"):
        adapter.build_forward_kwargs(_batch(), extra_kwargs={"tile_boxes": torch.zeros(1, 4)})


def test_vlm_loader_rejects_flash_attention() -> None:
    with pytest.raises(ValueError, match="eager attention"):
        InternVLVGGTBackboneAdapter("unused", use_flash_attn=True)


def test_vlm_loader_rejects_tokenizer_vocab_drift() -> None:
    class Tokenizer:
        def __len__(self) -> int:
            return IFLYBOT_VOCAB_SIZE - 1

    with pytest.raises(RuntimeError, match="tokenizer vocabulary is incompatible"):
        validate_fixed_iflybot_tokenizer(Tokenizer())


def test_vlm_loader_accepts_fixed_tokenizer_without_vocab_growth() -> None:
    class Tokenizer:
        pad_token_id = 0

        def __len__(self) -> int:
            return IFLYBOT_VOCAB_SIZE

        def get_vocab(self) -> dict[str, int]:
            return dict(IFLYBOT_FIXED_TOKEN_IDS)

        def convert_tokens_to_ids(self, token: str) -> int:
            return IFLYBOT_FIXED_TOKEN_IDS[token]

        def add_special_tokens(self, _tokens, **_kwargs) -> int:
            return 0

        def __call__(self, token: str, **_kwargs) -> dict[str, list[int]]:
            return {"input_ids": [IFLYBOT_FIXED_TOKEN_IDS[token]]}

    validate_fixed_iflybot_tokenizer(Tokenizer())


def test_vlm_loader_rejects_model_vocab_drift() -> None:
    input_embeddings = SimpleNamespace(
        weight=SimpleNamespace(shape=(IFLYBOT_VOCAB_SIZE - 1, 8))
    )
    output_embeddings = SimpleNamespace(
        weight=SimpleNamespace(shape=(IFLYBOT_VOCAB_SIZE, 8))
    )
    language_model = SimpleNamespace(
        get_input_embeddings=lambda: input_embeddings,
        get_output_embeddings=lambda: output_embeddings,
    )
    model = SimpleNamespace(
        language_model=language_model,
        config=SimpleNamespace(
            llm_config=SimpleNamespace(vocab_size=IFLYBOT_VOCAB_SIZE)
        ),
    )

    with pytest.raises(RuntimeError, match="model violates the fixed vocabulary"):
        InternVLVGGTBackboneAdapter._validate_fixed_model_vocab(model)


def test_vlm_loader_rejects_foreign_generation_fields() -> None:
    adapter = _loaded_adapter()
    adapter.model = SimpleNamespace(generate=lambda **kwargs: None)
    with pytest.raises(RuntimeError, match="Qwen-VL generation fields"):
        adapter.generate(_batch(), image_grid_thw=torch.zeros(1, 3))


def test_vlm_loader_generates_inside_model_autocast() -> None:
    adapter = _loaded_adapter()
    events = []

    @contextmanager
    def autocast_context():
        events.append("enter")
        yield
        events.append("exit")

    def generate(**kwargs):
        assert events == ["enter"]
        return {"past_key_values": None, "kwargs": kwargs}

    adapter.model = SimpleNamespace(generate=generate)
    adapter._autocast_context = autocast_context
    output = adapter.generate(_batch())
    assert events == ["enter", "exit"]
    assert output["kwargs"]["input_ids"].shape == (1, 2)
