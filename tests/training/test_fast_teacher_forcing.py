from __future__ import annotations

from dataclasses import replace
from types import SimpleNamespace
from typing import Any, Mapping

import numpy as np
import torch

from gear_vla.models.model import create_observation
from gear_vla.shared.types import Observation, TrainingBatch
from gear_vla.training.data_loader import (
    _TrainingRecordTransformer,
    _collate_training_batches,
)


class _IdentityRobotInputs:
    def __call__(self, data: Mapping[str, Any]) -> Mapping[str, Any]:
        return data

    def transform_training_targets(
        self,
        data: Mapping[str, Any],
        *,
        observation: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Any]:
        del observation
        return data


class _FastTokenizer:
    def __init__(self, token_ids: tuple[int, ...] = (7, 11, 13)) -> None:
        self.actions: np.ndarray | None = None
        self.token_ids = token_ids

    def encode(self, actions: Any) -> SimpleNamespace:
        self.actions = np.asarray(actions)
        return SimpleNamespace(token_ids=torch.tensor(self.token_ids))


def _record(actions: np.ndarray) -> dict[str, Any]:
    return {
        "observation": {
            "images": {"head": np.zeros((4, 4, 3), dtype=np.uint8)},
            "image_masks": np.ones(1, dtype=bool),
            "state": np.zeros((1, 20), dtype=np.float32),
            "instruction": "pick up the mug",
        },
        "targets": {
            "actions": actions,
            "action_mask": np.ones_like(actions, dtype=bool),
        },
    }


def _transform_record(
    actions: np.ndarray,
    fast_tokenizer: _FastTokenizer,
    *,
    model_targets: dict[str, Any] | None = None,
    token_padding_id: int = 0,
) -> TrainingBatch:
    def model_transform(
        canonical: Mapping[str, Any],
        targets: Mapping[str, Any] | None,
    ) -> Observation:
        assert targets is not None
        if model_targets is not None:
            model_targets.update(targets)
        observation = create_observation(canonical)
        fast_ids = torch.as_tensor(targets["fast_token_ids"], dtype=torch.long)
        return replace(
            observation,
            tokenized_prompt=fast_ids.unsqueeze(0),
            prompt_mask=torch.ones(1, fast_ids.numel(), dtype=torch.bool),
            token_padding_id=token_padding_id,
        )

    transform = _TrainingRecordTransformer(
        _IdentityRobotInputs(),
        model_transform,
        data_config=SimpleNamespace(latent_action_target_source="offline"),
        latent_action_config=None,
        fast_action_tokenizer=fast_tokenizer,
    )
    return transform(_record(actions))


def test_training_record_generates_fast_teacher_forcing_ids() -> None:
    actions = np.arange(30 * 20, dtype=np.float32).reshape(30, 20) / 100.0
    fast_tokenizer = _FastTokenizer()
    model_targets: dict[str, Any] = {}

    batch = _transform_record(
        actions,
        fast_tokenizer,
        model_targets=model_targets,
    )

    np.testing.assert_array_equal(fast_tokenizer.actions, actions)
    assert model_targets["fast_token_ids"] == [7, 11, 13]
    torch.testing.assert_close(
        batch.targets.fast_token_ids,
        torch.tensor([[7, 11, 13]]),
    )


def test_training_batch_pads_variable_length_fast_ids() -> None:
    actions = np.zeros((30, 20), dtype=np.float32)
    pad_token_id = 151643
    first = _transform_record(
        actions,
        _FastTokenizer((7, 11, 13)),
        token_padding_id=pad_token_id,
    )
    second = _transform_record(
        actions,
        _FastTokenizer((17,)),
        token_padding_id=pad_token_id,
    )

    batch = _collate_training_batches([first, second])

    torch.testing.assert_close(
        batch.observation.tokenized_prompt,
        torch.tensor([[7, 11, 13], [17, pad_token_id, pad_token_id]]),
    )
    assert batch.observation.token_padding_id == pad_token_id
    torch.testing.assert_close(
        batch.targets.fast_token_ids,
        torch.tensor([[7, 11, 13], [17, -1, -1]]),
    )
