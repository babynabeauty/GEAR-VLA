"""Discrete latent-action token conditioning and generation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Tuple

import torch
from transformers.generation.logits_process import LogitsProcessor, LogitsProcessorList


CAUSAL_VQ_TOKEN_PREFIX = "<GEAR_VQ_ACTION_"
LAPA_TOKEN_PREFIX = "<act_bin_"
LATENT_ACTION_TOKEN_SUFFIX = ">"
LAPA_ACTION_TOKEN_ID_OFFSET = 151387
LAPA_ACTION_CODEBOOK_SIZE = 32
LATENT_ACTION_TASK_TOKEN = "<lam_act>"
LATENT_ACTION_TASK_TOKEN_ID = 151360
LATENT_ACTION_START_TOKEN = "<|traj_start|>"
LATENT_ACTION_START_TOKEN_ID = 151348
LATENT_ACTION_END_TOKEN = "<|traj_end|>"
LATENT_ACTION_END_TOKEN_ID = 151349
SUPPORTED_LATENT_ACTION_CODECS = frozenset(("gear_causal_vq", "lapa_dual"))


def register_fixed_tokens(
    tokenizer: Any,
    expected_ids: Mapping[str, int],
    *,
    contract: str,
) -> int:
    """Register existing atomic tokens without changing the vocabulary."""

    vocabulary = tokenizer.get_vocab()
    mismatches = {
        token: (vocabulary.get(token), tokenizer.convert_tokens_to_ids(token), expected_id)
        for token, expected_id in expected_ids.items()
        if vocabulary.get(token) != expected_id
        or tokenizer.convert_tokens_to_ids(token) != expected_id
    }
    if mismatches:
        raise RuntimeError(
            f"{contract} requires exact existing VLM token IDs; "
            f"mismatches={dict(list(mismatches.items())[:8])}."
        )

    original_size = len(tokenizer)
    added_count = tokenizer.add_special_tokens(
        {"additional_special_tokens": list(expected_ids)},
        replace_additional_special_tokens=False,
    )
    if int(added_count) != 0 or len(tokenizer) != original_size:
        raise RuntimeError(
            f"{contract} attempted to expand the tokenizer: "
            f"added_count={int(added_count)}, size={original_size}->{len(tokenizer)}."
        )

    non_atomic = {
        token: tokenizer(token, add_special_tokens=False)["input_ids"]
        for token, expected_id in expected_ids.items()
        if list(tokenizer(token, add_special_tokens=False)["input_ids"])
        != [expected_id]
    }
    if non_atomic:
        raise RuntimeError(
            f"{contract} tokens are not atomic at their required VLM IDs: "
            f"{dict(list(non_atomic.items())[:8])}."
        )
    return int(added_count)


@dataclass(frozen=True)
class LatentActionTokenConfig:
    codec: str = "gear_causal_vq"
    codebook_size: int = 16
    frame_count: int = 5
    codes_per_transition: int = 4
    codebook_groups: int = 2
    codebook_size_per_group: int = 8
    fps: float = 5.0
    frame_stride: int = 1

    def validate(self) -> None:
        if self.codec not in SUPPORTED_LATENT_ACTION_CODECS:
            raise ValueError(f"Unsupported latent-action codec: {self.codec!r}.")
        if self.codebook_size <= 1:
            raise ValueError("Latent action codebook_size must be greater than 1.")
        if self.codebook_groups * self.codebook_size_per_group != self.codebook_size:
            raise ValueError("Latent action codebook dimensions are inconsistent.")
        if self.frame_count < 2 or self.codes_per_transition <= 0:
            raise ValueError("Latent action window dimensions are invalid.")
        if self.fps <= 0 or self.frame_stride <= 0:
            raise ValueError("Latent action fps and frame_stride must be positive.")

    @property
    def token_prefix(self) -> str:
        return LAPA_TOKEN_PREFIX if self.codec == "lapa_dual" else CAUSAL_VQ_TOKEN_PREFIX

    @property
    def ids_per_window(self) -> int:
        return (self.frame_count - 1) * self.codes_per_transition

    @property
    def transitions_per_window(self) -> int:
        return self.frame_count - 1


def latent_action_token_strings(config: LatentActionTokenConfig) -> list[str]:
    config.validate()
    if config.codec == "lapa_dual":
        return [
            f"{config.token_prefix}{raw_id}{LATENT_ACTION_TOKEN_SUFFIX}"
            for raw_id in range(config.codebook_size)
        ]
    return [
        f"{config.token_prefix}{raw_id:04d}{LATENT_ACTION_TOKEN_SUFFIX}"
        for raw_id in range(config.codebook_size)
    ]


def ensure_latent_action_tokens(
    tokenizer,
    *,
    config: LatentActionTokenConfig,
) -> Dict[str, Any]:
    config.validate()
    tokens = latent_action_token_strings(config)
    if config.codec == "lapa_dual":
        if config.codebook_size != LAPA_ACTION_CODEBOOK_SIZE:
            raise ValueError(
                "lapa_dual requires the fixed 32-row VLM act-bin contract: "
                f"codebook_size={config.codebook_size}."
            )
        token_ids = [
            LAPA_ACTION_TOKEN_ID_OFFSET + raw_id
            for raw_id in range(config.codebook_size)
        ]
        expected_token_ids = {
            LATENT_ACTION_TASK_TOKEN: LATENT_ACTION_TASK_TOKEN_ID,
            LATENT_ACTION_START_TOKEN: LATENT_ACTION_START_TOKEN_ID,
            LATENT_ACTION_END_TOKEN: LATENT_ACTION_END_TOKEN_ID,
            **dict(zip(tokens, token_ids)),
        }
        added_count = register_fixed_tokens(
            tokenizer,
            expected_token_ids,
            contract="LAPA existing-vocabulary contract",
        )
        raw_to_tokenizer_id = dict(enumerate(token_ids))
        return {
            "added_count": added_count,
            "token_count": len(tokens),
            "total_token_count": len(expected_token_ids),
            "raw_codebook_size": config.codebook_size,
            "task_token": LATENT_ACTION_TASK_TOKEN,
            "task_token_id": LATENT_ACTION_TASK_TOKEN_ID,
            "tokens": tokens,
            "token_ids": token_ids,
            "start_token": LATENT_ACTION_START_TOKEN,
            "start_token_id": LATENT_ACTION_START_TOKEN_ID,
            "end_token": LATENT_ACTION_END_TOKEN,
            "end_token_id": LATENT_ACTION_END_TOKEN_ID,
            "trainable_token_ids": [
                LATENT_ACTION_START_TOKEN_ID,
                LATENT_ACTION_END_TOKEN_ID,
                *token_ids,
            ],
            "raw_to_tokenizer_id": raw_to_tokenizer_id,
            "tokenizer_to_raw_id": {
                token_id: raw_id
                for raw_id, token_id in raw_to_tokenizer_id.items()
            },
        }
    vocab = tokenizer.get_vocab()
    added_vocab = tokenizer.get_added_vocab()
    conflicts = [
        token for token in tokens if token in vocab and token not in added_vocab
    ]
    if conflicts:
        raise RuntimeError(
            "Latent action tokens conflict with the base tokenizer vocabulary: "
            f"{conflicts[:8]}"
        )
    missing = [token for token in tokens if token not in vocab]
    added_count = 0
    if missing:
        added_count = tokenizer.add_special_tokens(
            {"additional_special_tokens": missing},
            replace_additional_special_tokens=False,
        )
    token_ids = [int(value) for value in tokenizer.convert_tokens_to_ids(tokens)]
    if len(set(token_ids)) != len(token_ids) or any(value < 0 for value in token_ids):
        raise RuntimeError("Failed to create unique latent action token IDs.")
    return {
        "tokens": tokens,
        "token_ids": token_ids,
        "added_count": int(added_count),
        "tokenizer_to_raw_id": {
            int(token_id): raw_id for raw_id, token_id in enumerate(token_ids)
        },
    }


class GroupedGearVQLogitsProcessor(LogitsProcessor):
    def __init__(
        self,
        *,
        token_ids: List[int],
        token_config: LatentActionTokenConfig,
        start_token_id: int,
        end_token_id: int,
    ) -> None:
        self._token_ids = tuple(int(token_id) for token_id in token_ids)
        self._token_config = token_config
        self._start_token_id = int(start_token_id)
        self._end_token_id = int(end_token_id)
        self._step = 0

    def __call__(
        self,
        input_ids: torch.LongTensor,
        scores: torch.FloatTensor,
    ) -> torch.FloatTensor:
        del input_ids
        if self._step == 0:
            allowed_ids = [self._start_token_id]
        elif self._step == self._token_config.ids_per_window + 1:
            allowed_ids = [self._end_token_id]
        else:
            slot = (self._step - 1) % self._token_config.codes_per_transition
            group = slot % self._token_config.codebook_groups
            start = group * self._token_config.codebook_size_per_group
            end = start + self._token_config.codebook_size_per_group
            allowed_ids = self._token_ids[start:end]
        allowed = torch.tensor(
            allowed_ids,
            device=scores.device,
            dtype=torch.long,
        )
        constrained = scores.new_full(scores.shape, float("-inf"))
        constrained.index_copy_(
            dim=-1,
            index=allowed,
            source=scores.index_select(dim=-1, index=allowed),
        )
        self._step += 1
        return constrained


class LatentActionGenerator:
    def __init__(
        self,
        *,
        config: LatentActionTokenConfig,
        backbone_adapter: Any,
        tokenizer: Any,
        project_state: Callable[[Dict[str, torch.Tensor]], torch.Tensor | None],
    ) -> None:
        self.config = config
        self.backbone_adapter = backbone_adapter
        self.tokenizer = tokenizer
        self.project_state = project_state

    def _gear_vq_tokenizer_mappings(self) -> Tuple[List[int], Dict[int, int]]:
        info = getattr(self.backbone_adapter, "gear_vq_tokenizer_info", None) or {}
        token_ids = [int(token_id) for token_id in info.get("token_ids", [])]
        raw_by_token = {
            int(token_id): int(raw_id)
            for token_id, raw_id in info.get("tokenizer_to_raw_id", {}).items()
        }
        if len(token_ids) != self.config.codebook_size or not raw_by_token:
            raise RuntimeError("GEAR VQ tokenizer mappings are missing or inconsistent.")
        return token_ids, raw_by_token

    def _latent_action_boundary_token_ids(self) -> tuple[int, int]:
        info = getattr(self.backbone_adapter, "gear_vq_tokenizer_info", None) or {}
        start_token_id = info.get("start_token_id")
        end_token_id = info.get("end_token_id")
        if start_token_id is None or end_token_id is None:
            raise RuntimeError("Latent-action tokenizer boundaries are missing.")
        return int(start_token_id), int(end_token_id)

    def _append_generated_gear_vq_ids(
        self,
        batch: Dict[str, Any],
        generated_token_ids: torch.Tensor,
    ) -> Dict[str, Any]:
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        if input_ids.ndim != 2 or attention_mask.ndim != 2:
            raise ValueError("GEAR VQ deployment prompt must use [B, S] input_ids and attention_mask.")
        expected_count = self.config.ids_per_window
        if tuple(generated_token_ids.shape) != (input_ids.shape[0], expected_count):
            raise ValueError(
                "Generated GEAR VQ token ids must have shape "
                f"[{input_ids.shape[0]}, {expected_count}], got {tuple(generated_token_ids.shape)}"
            )
        _, raw_by_token = self._gear_vq_tokenizer_mappings()
        start_token_id, end_token_id = self._latent_action_boundary_token_ids()
        generated_token_ids = generated_token_ids.to(device=input_ids.device, dtype=input_ids.dtype)
        unknown = [
            int(token_id)
            for token_id in torch.unique(generated_token_ids).tolist()
            if int(token_id) not in raw_by_token
        ]
        if unknown:
            raise RuntimeError(f"VLM generated non-GEAR-VQ token ids: {unknown[:8]}")
        generated_raw = torch.tensor(
            [[raw_by_token[int(token_id)] for token_id in row.tolist()] for row in generated_token_ids],
            dtype=torch.long,
            device=input_ids.device,
        )
        slot_groups = (
            torch.arange(expected_count, device=input_ids.device)
            % self.config.codes_per_transition
            % self.config.codebook_groups
        )
        lower = slot_groups * self.config.codebook_size_per_group
        upper = lower + self.config.codebook_size_per_group
        if torch.any((generated_raw < lower) | (generated_raw >= upper)):
            raise RuntimeError("VLM generated IDs incompatible with the grouped VQ codebook slot layout.")

        pad_token_id = int(self.tokenizer.pad_token_id)
        rows, attention_rows, visual_rows, position_rows = [], [], [], []
        visual_mask = batch.get("visual_token_attention_mask", attention_mask)
        for sample_index in range(input_ids.shape[0]):
            valid_length = int(input_ids[sample_index].ne(pad_token_id).sum().item())
            if valid_length <= 0:
                raise ValueError("Cannot append GEAR VQ tokens to an empty prompt.")
            bounded_ids = torch.cat(
                [
                    generated_token_ids.new_tensor([start_token_id]),
                    generated_token_ids[sample_index],
                    generated_token_ids.new_tensor([end_token_id]),
                ]
            )
            rows.append(torch.cat([input_ids[sample_index, :valid_length], bounded_ids]))
            attention_rows.append(
                torch.cat(
                    [
                        attention_mask[sample_index, :valid_length].to(dtype=torch.bool),
                        torch.ones(expected_count + 2, device=input_ids.device, dtype=torch.bool),
                    ]
                )
            )
            visual_rows.append(
                torch.cat(
                    [
                        visual_mask[sample_index, :valid_length].to(dtype=torch.bool),
                        torch.ones(expected_count + 2, device=input_ids.device, dtype=torch.bool),
                    ]
                )
            )
            position_rows.append(
                torch.arange(
                    valid_length + 1,
                    valid_length + 1 + expected_count,
                    device=input_ids.device,
                    dtype=torch.long,
                )
            )
        max_length = max(int(row.numel()) for row in rows)
        conditioned = dict(batch)
        conditioned["input_ids"] = torch.full(
            (len(rows), max_length),
            pad_token_id,
            dtype=input_ids.dtype,
            device=input_ids.device,
        )
        conditioned["attention_mask"] = torch.zeros(
            (len(rows), max_length), dtype=torch.bool, device=input_ids.device
        )
        conditioned["visual_token_attention_mask"] = torch.zeros(
            (len(rows), max_length), dtype=torch.bool, device=input_ids.device
        )
        for sample_index, (row, row_attention, row_visual) in enumerate(
            zip(rows, attention_rows, visual_rows)
        ):
            conditioned["input_ids"][sample_index, : row.numel()] = row
            conditioned["attention_mask"][sample_index, : row.numel()] = row_attention
            conditioned["visual_token_attention_mask"][sample_index, : row.numel()] = row_visual
        conditioned["latent_action_id_token_positions"] = torch.stack(position_rows, dim=0)
        conditioned["latent_action_id_token_mask"] = torch.ones(
            (input_ids.shape[0], expected_count),
            dtype=torch.bool,
            device=input_ids.device,
        )
        raw_ids = generated_raw.reshape(
            input_ids.shape[0],
            self.config.transitions_per_window,
            self.config.codes_per_transition,
        )
        conditioned["latent_action_ids"] = raw_ids
        conditioned["latent_action_id_mask"] = torch.ones_like(raw_ids, dtype=torch.bool)
        return conditioned

    @torch.no_grad()
    def generate(self, batch: Dict[str, Any]) -> Dict[str, Any]:
        """Generate real VQ IDs from the current prompt, never future video/action IDs."""
        allowed_token_ids, _ = self._gear_vq_tokenizer_mappings()
        start_token_id, end_token_id = self._latent_action_boundary_token_ids()

        generated = self.backbone_adapter.generate(
            batch,
            state_context_embeddings=self.project_state(batch),
            max_new_tokens=self.config.ids_per_window + 2,
            do_sample=False,
            use_cache=True,
            eos_token_id=end_token_id,
            logits_processor=LogitsProcessorList(
                [
                    GroupedGearVQLogitsProcessor(
                        token_ids=allowed_token_ids,
                        token_config=self.config,
                        start_token_id=start_token_id,
                        end_token_id=end_token_id,
                    )
                ]
            ),
        )
        sequences = generated.sequences if hasattr(generated, "sequences") else generated
        if not torch.is_tensor(sequences) or sequences.ndim != 2:
            raise RuntimeError("InternVL generation did not return token sequences [B, S].")
        generated_span = sequences[:, -(self.config.ids_per_window + 2) :]
        if not bool(generated_span[:, 0].eq(start_token_id).all().item()):
            raise RuntimeError("VLM generation did not start with LAP_START.")
        if not bool(generated_span[:, -1].eq(end_token_id).all().item()):
            raise RuntimeError("VLM generation did not end with LAP_END.")
        generated_ids = generated_span[:, 1:-1]
        return self._append_generated_gear_vq_ids(batch, generated_ids)


__all__ = [
    "GroupedGearVQLogitsProcessor",
    "LatentActionGenerator",
    "LatentActionTokenConfig",
    "ensure_latent_action_tokens",
    "latent_action_token_strings",
    "register_fixed_tokens",
]
