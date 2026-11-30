"""VLM conditioning for state, action tokens, modality dropout, and K/V caches."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from gear_vla.models.action_tokenizer.fast_tokenizer import FAST_ACTION_START_TOKEN
from gear_vla.models.action_tokenizer.latent_action_tokenizer import (
    LATENT_ACTION_END_TOKEN_ID,
    LatentActionGenerator,
)
from gear_vla.models.gear_vla_config import ExecutionPlan, GearVLAConfig
from gear_vla.models.iflybot_vlm.loader import (
    InternVLVGGTBackboneAdapter,
    flatten_cache,
    normalize_cache,
)
from gear_vla.models.iflybot_vlm.token_spans import TokenSpans
from gear_vla.models.state_projector import GearStateProjector


_MEANINGLESS_TOKEN_ID = 152064


@dataclass(frozen=True)
class ActionCondition:
    keys: torch.Tensor
    values: torch.Tensor
    kv_mask: torch.Tensor
    model_output: Any
    batch: dict[str, Any]


@dataclass(frozen=True)
class EncodedContext:
    keys: torch.Tensor
    values: torch.Tensor
    model_output: Any


def _mask_through_last_true(mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    positions = torch.argmax(mask.float(), dim=1)
    max_length = torch.max(positions)
    columns = torch.arange(mask.size(1), device=mask.device)
    propagated = columns <= positions.unsqueeze(1)
    return propagated[None, :, :, None], max_length


def _mask_before_first_true(mask: torch.Tensor) -> tuple[torch.Tensor, int]:
    positions = torch.argmax(mask.float(), dim=1)
    max_length = int(torch.max(positions).item())
    columns = torch.arange(mask.size(1), device=mask.device)
    prefix = columns < positions.unsqueeze(1)
    return prefix[None, :, :, None], max_length


def _gather_token_kv(
    cache: Any,
    positions: torch.Tensor,
    mask: torch.Tensor,
    *,
    detach: bool,
    allow_masked_positions: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    normalized = normalize_cache(cache)
    if normalized is None:
        raise RuntimeError("past_key_values is None.")
    if positions.ndim != 2 or mask.shape != positions.shape:
        raise ValueError("Token positions and mask must have matching shape [B, N].")
    positions = positions.to(dtype=torch.long)
    mask = mask.to(dtype=torch.bool)
    if not bool(mask.all().item()) and not allow_masked_positions:
        raise ValueError("Latent action token positions must all be valid for DiT KV.")

    gathered_keys = []
    gathered_values = []
    for layer_index, layer_cache in enumerate(normalized):
        key, value = layer_cache[:2]
        if key.ndim != 4 or value.ndim != 4:
            raise RuntimeError(
                "KV cache layers must be [B, kv_heads, seq_len, head_dim], "
                f"got key={tuple(key.shape)}, value={tuple(value.shape)} "
                f"at layer {layer_index}."
            )
        batch_size, num_heads, sequence_length, head_dim = key.shape
        if positions.shape[0] != batch_size:
            raise ValueError("Token positions batch dimension does not match KV cache.")
        active_positions = positions[mask]
        if active_positions.numel() and (
            int(active_positions.min().item()) < 0
            or int(active_positions.max().item()) >= sequence_length
        ):
            raise ValueError("Token position falls outside the KV sequence.")
        gather_index = positions.to(device=key.device)
        if allow_masked_positions:
            gather_index = gather_index.masked_fill(~mask.to(gather_index.device), 0)
        gather_index = gather_index[:, None, :, None].expand(
            batch_size,
            num_heads,
            gather_index.shape[1],
            head_dim,
        )
        selected_key = torch.gather(key, dim=2, index=gather_index)
        selected_value = torch.gather(value, dim=2, index=gather_index)
        selected_key = selected_key.permute(0, 2, 1, 3).reshape(
            batch_size, gather_index.shape[2], -1
        )
        selected_value = selected_value.permute(0, 2, 1, 3).reshape(
            batch_size, gather_index.shape[2], -1
        )
        if detach:
            selected_key = selected_key.detach()
            selected_value = selected_value.detach()
        if allow_masked_positions:
            valid = mask.to(device=key.device, dtype=key.dtype).unsqueeze(-1)
            selected_key = selected_key * valid
            selected_value = selected_value * valid
        gathered_keys.append(selected_key)
        gathered_values.append(selected_value)
    return torch.stack(gathered_keys), torch.stack(gathered_values)


def crop_kv_to_latent_prefix(
    keys: torch.Tensor,
    values: torch.Tensor,
    *,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    latent_end_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Keep the causal prefix before each sample's unique latent end token."""

    if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
        raise ValueError("input_ids and attention_mask must both have shape [B, S].")
    if keys.ndim != 4 or values.shape != keys.shape:
        raise ValueError("VLM keys and values must have matching [L, B, S, K] shapes.")
    if keys.shape[1:3] != input_ids.shape:
        raise ValueError("VLM K/V batch and sequence dimensions must match input_ids.")
    end_matches = input_ids.eq(int(latent_end_token_id))
    end_counts = end_matches.sum(dim=1)
    if not bool(end_counts.eq(1).all().item()):
        raise ValueError(
            "Full-prefix DiT conditioning requires exactly one latent end token "
            f"per sample; counts={end_counts.tolist()}."
        )
    end_positions = end_matches.to(dtype=torch.int64).argmax(dim=1)
    max_prefix_length = int(end_positions.max().item())
    if max_prefix_length <= 0:
        raise ValueError("The latent end token must follow a non-empty prefix.")
    columns = torch.arange(max_prefix_length, device=input_ids.device)
    prefix_mask = columns.unsqueeze(0) < end_positions.unsqueeze(1)
    prefix_mask &= attention_mask[:, :max_prefix_length].to(dtype=torch.bool)
    kv_mask = prefix_mask.to(device=keys.device, dtype=keys.dtype)
    keys = keys[:, :, :max_prefix_length] * kv_mask[None, :, :, None]
    values = values[:, :, :max_prefix_length] * kv_mask[None, :, :, None]
    return keys, values, prefix_mask


def crop_kv_before_latent_start(
    keys: torch.Tensor,
    values: torch.Tensor,
    *,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    latent_start_token_id: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Keep only tokens causally preceding the teacher-forced latent span."""

    if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape:
        raise ValueError("input_ids and attention_mask must both have shape [B, S].")
    if keys.ndim != 4 or values.shape != keys.shape:
        raise ValueError("VLM keys and values must have matching [L, B, S, K] shapes.")
    if keys.shape[1:3] != input_ids.shape:
        raise ValueError("VLM K/V batch and sequence dimensions must match input_ids.")
    start_matches = input_ids.eq(int(latent_start_token_id))
    start_counts = start_matches.sum(dim=1)
    if not bool(start_counts.eq(1).all().item()):
        raise ValueError(
            "Prefix-only DiT conditioning requires exactly one latent start token "
            f"per sample; counts={start_counts.tolist()}."
        )
    start_positions = start_matches.to(dtype=torch.int64).argmax(dim=1)
    max_prefix_length = int(start_positions.max().item())
    if max_prefix_length <= 0:
        raise ValueError("The latent start token must follow a non-empty prefix.")
    columns = torch.arange(max_prefix_length, device=input_ids.device)
    prefix_mask = columns.unsqueeze(0) < start_positions.unsqueeze(1)
    prefix_mask &= attention_mask[:, :max_prefix_length].to(dtype=torch.bool)
    kv_mask = prefix_mask.to(device=keys.device, dtype=keys.dtype)
    keys = keys[:, :, :max_prefix_length] * kv_mask[None, :, :, None]
    values = values[:, :, :max_prefix_length] * kv_mask[None, :, :, None]
    return keys, values, prefix_mask


def crop_kv_to_attention_prefix(
    keys: torch.Tensor,
    values: torch.Tensor,
    *,
    attention_mask: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Keep the valid tokens from an inference prompt with no action suffix."""

    if attention_mask.ndim != 2:
        raise ValueError("attention_mask must have shape [B, S].")
    if keys.ndim != 4 or values.shape != keys.shape:
        raise ValueError("VLM keys and values must have matching [L, B, S, K] shapes.")
    if keys.shape[1:3] != attention_mask.shape:
        raise ValueError("VLM K/V batch and sequence dimensions must match attention_mask.")
    mask = attention_mask.to(dtype=torch.bool)
    if not bool(mask.any(dim=1).all().item()):
        raise ValueError("Inference prompts must contain at least one valid token.")
    columns_all = torch.arange(mask.shape[1], device=mask.device)
    last_positions = torch.where(mask, columns_all[None, :], -1).max(dim=1).values
    max_prefix_length = int(last_positions.max().item()) + 1
    columns = torch.arange(max_prefix_length, device=mask.device)
    prefix_mask = columns.unsqueeze(0) <= last_positions.unsqueeze(1)
    prefix_mask &= mask[:, :max_prefix_length]
    kv_mask = prefix_mask.to(device=keys.device, dtype=keys.dtype)
    keys = keys[:, :, :max_prefix_length] * kv_mask[None, :, :, None]
    values = values[:, :, :max_prefix_length] * kv_mask[None, :, :, None]
    return keys, values, prefix_mask


class ActionConditioner:
    """Own the complete state and VLM condition consumed by the action expert."""

    def __init__(
        self,
        *,
        config: GearVLAConfig,
        backbone_adapter: InternVLVGGTBackboneAdapter,
        state_projector: GearStateProjector | None,
        tokenizer: Any,
    ) -> None:
        self.config = config
        self.backbone_adapter = backbone_adapter
        self.state_projector = state_projector
        self.tokenizer = tokenizer
        self.spans = TokenSpans(config)
        self.generator = LatentActionGenerator(
            config=config.latent_action_tokens,
            backbone_adapter=backbone_adapter,
            tokenizer=tokenizer,
            project_state=self.project_state,
        )
        self.last_state_embeddings: torch.Tensor | None = None
        self.last_latent_kv_mask: torch.Tensor | None = None

    @property
    def use_latent_only_kv(self) -> bool:
        return self.config.latent_action_kv_only and not self.config.full_prompt_kv

    @property
    def last_dropout_mask(self) -> torch.Tensor | None:
        return self.spans.last_dropout_mask

    def project_state(self, batch: dict[str, torch.Tensor]) -> torch.Tensor | None:
        state_inputs = batch.get("state_projector_inputs")
        if state_inputs is None:
            self.last_state_embeddings = None
            return None
        projector = self.state_projector
        if projector is None or projector.latent_hidden_dim is None:
            raise RuntimeError("Robot state tokens require a state projector token projection.")
        if state_inputs.ndim != 3:
            raise ValueError("state_projector_inputs must have shape [B, N_state, state_dim].")
        input_ids = batch.get("input_ids")
        if input_ids is not None and input_ids.shape[0] != state_inputs.shape[0]:
            raise ValueError("Robot-state and input_ids batch sizes must match.")
        state_mask = batch.get("state_context_mask")
        if state_mask is not None:
            if tuple(state_mask.shape) != tuple(state_inputs.shape[:2]):
                raise ValueError("state_context_mask must match [B, N_state].")
            if not bool(state_mask.all().item()):
                raise ValueError("Robot batches require every state token to be valid.")

        parameter = next(projector.parameters())
        embeddings = projector.project_token_embeddings(
            state_inputs.to(device=parameter.device, dtype=parameter.dtype),
            batch.get("state_projector_ids"),
        )
        if embeddings.ndim != 3 or int(embeddings.shape[1]) != 1:
            raise ValueError("Projected state must have shape [B, 1, hidden_size].")
        if int(embeddings.shape[-1]) != int(projector.latent_hidden_dim):
            raise ValueError("Projected state hidden size does not match the projector contract.")
        if not bool(torch.isfinite(embeddings).all().item()):
            raise FloatingPointError("Projected state embeddings contain NaN or Inf.")
        self.last_state_embeddings = embeddings.detach()
        return embeddings

    def generate_vq_ids(self, batch: dict[str, Any]) -> dict[str, Any]:
        if not self.config.enable_latent_action_tokens:
            raise RuntimeError("Real GEAR VQ generation was requested outside VQ-ID mode.")
        return self.generator.generate(batch)

    def _forward_vlm(
        self,
        batch: dict[str, Any],
        *,
        detach: bool,
    ) -> Any:
        extra_kwargs = {}
        gate = batch.get("post_softmax_attention_weight_gate")
        if gate is not None:
            extra_kwargs["post_softmax_attention_weight_gate"] = gate
        state_embeddings = self.project_state(batch)
        if state_embeddings is not None:
            extra_kwargs["state_context_embeddings"] = state_embeddings

        backbone = self.backbone_adapter.unwrap_model()
        language_model = getattr(backbone, "language_model", None)
        had_detach = language_model is not None and hasattr(
            language_model, "_gear_vla_detach_action_cache"
        )
        previous_detach = (
            getattr(language_model, "_gear_vla_detach_action_cache", None)
            if language_model is not None
            else None
        )
        if language_model is not None:
            language_model._gear_vla_detach_action_cache = detach
        try:
            return self.backbone_adapter.forward(
                batch=batch,
                labels=False,
                use_cache=True,
                extra_kwargs=extra_kwargs,
            )
        finally:
            if language_model is not None:
                if had_detach:
                    language_model._gear_vla_detach_action_cache = previous_detach
                else:
                    delattr(language_model, "_gear_vla_detach_action_cache")

    def build_action_condition(
        self,
        batch: dict[str, Any],
        *,
        training: bool,
        detach: bool,
        use_latent_only: bool,
        prompt_only: bool = False,
    ) -> ActionCondition:
        if prompt_only and (training or use_latent_only):
            raise ValueError("prompt_only requires full-prompt inference.")
        if not use_latent_only and not training and not self.config.full_kv_for_inference:
            raise RuntimeError(
                "Full prompt KV inference is disabled. Set "
                "model.full_kv_for_inference=true explicitly to use it."
            )
        if use_latent_only:
            if not self.config.enable_latent_action_tokens:
                raise RuntimeError("Latent-only DiT conditioning requires real VQ-ID tokens.")
            condition_batch = self.spans.ensure_action_spans(batch)
        else:
            condition_batch = batch
        condition_batch = self.spans.apply_dropout(condition_batch, training=training)
        output = self._forward_vlm(condition_batch, detach=detach)

        if prompt_only:
            keys, values = flatten_cache(output["past_key_values"], detach=detach)
            keys, values, kv_mask = crop_kv_to_attention_prefix(
                keys,
                values,
                attention_mask=condition_batch["attention_mask"],
            )
        elif use_latent_only:
            positions, mask = self.spans.latent_positions(condition_batch)
            keys, values = _gather_token_kv(
                output["past_key_values"],
                positions,
                mask,
                detach=detach,
                allow_masked_positions=True,
            )
            kv_mask = mask
        else:
            keys, values = flatten_cache(output["past_key_values"], detach=detach)
            info = getattr(self.backbone_adapter, "gear_vq_tokenizer_info", None)
            if not isinstance(info, dict):
                raise RuntimeError("Full-prefix DiT conditioning requires latent token IDs.")
            if training:
                start_token_id = info.get("start_token_id")
                if start_token_id is None:
                    raise RuntimeError(
                        "Prefix-only DiT conditioning requires a latent start token ID."
                    )
                keys, values, kv_mask = crop_kv_before_latent_start(
                    keys,
                    values,
                    input_ids=condition_batch["input_ids"],
                    attention_mask=condition_batch["attention_mask"],
                    latent_start_token_id=int(start_token_id),
                )
            else:
                end_token_id = info.get("end_token_id")
                if end_token_id is None:
                    raise RuntimeError(
                        "Full-prefix DiT conditioning requires a latent end token ID."
                    )
                keys, values, kv_mask = crop_kv_to_latent_prefix(
                    keys,
                    values,
                    input_ids=condition_batch["input_ids"],
                    attention_mask=condition_batch["attention_mask"],
                    latent_end_token_id=int(end_token_id),
                )
        if detach:
            keys = keys.detach()
            values = values.detach()
        return ActionCondition(
            keys=keys,
            values=values,
            kv_mask=kv_mask,
            model_output=output,
            batch=condition_batch,
        )

    def encode(
        self,
        batch: dict[str, Any],
        *,
        training: bool,
        plan: ExecutionPlan,
    ) -> EncodedContext:
        if not plan.run_vlm:
            raise RuntimeError("ExecutionPlan.run_vlm=false cannot encode VLA context.")
        self.spans.last_dropout_mask = None
        needs_action_condition = (
            plan.run_action_expert
            and "actions" in batch
            and self.config.latent_action_kv_only
        )
        if needs_action_condition:
            condition = self.build_action_condition(
                batch,
                training=training,
                detach=plan.detach_action_condition,
                use_latent_only=self.use_latent_only_kv,
            )
            output = condition.model_output
            keys = condition.keys
            values = condition.values
            self.last_latent_kv_mask = condition.kv_mask
        else:
            vlm_batch = self.spans.apply_dropout(batch, training=training)
            output = self._forward_vlm(vlm_batch, detach=plan.detach_action_condition)
            keys, values = flatten_cache(
                output["past_key_values"],
                detach=plan.detach_action_condition,
            )
            self.last_latent_kv_mask = vlm_batch["attention_mask"].to(dtype=torch.bool)

        if not needs_action_condition and self.config.enable_latent_action_tokens:
            auxiliary_mask = batch["labels"] == LATENT_ACTION_END_TOKEN_ID
            if bool(torch.any(auxiliary_mask).item()):
                auxiliary_mask, max_length = _mask_through_last_true(auxiliary_mask)
                keys = (keys * auxiliary_mask)[:, :, :max_length]
                values = (values * auxiliary_mask)[:, :, :max_length]
        elif not needs_action_condition and self.config.enable_fast_action_tokens:
            token_id = self.tokenizer.convert_tokens_to_ids(FAST_ACTION_START_TOKEN)
            if token_id is None or int(token_id) < 0:
                raise RuntimeError("The fixed tokenizer has no FAST action start token.")
            auxiliary_mask = batch["labels"] == int(token_id)
            if bool(torch.any(auxiliary_mask).item()):
                auxiliary_mask, max_length = _mask_before_first_true(auxiliary_mask)
                keys = (keys * auxiliary_mask)[:, :, :max_length]
                values = (values * auxiliary_mask)[:, :, :max_length]
        elif not needs_action_condition:
            auxiliary_mask = batch["labels"] == _MEANINGLESS_TOKEN_ID
            if bool(torch.any(auxiliary_mask).item()):
                auxiliary_mask, max_length = _mask_through_last_true(auxiliary_mask)
                keys = (keys * auxiliary_mask)[:, :, :max_length]
                values = (values * auxiliary_mask)[:, :, :max_length]
        if self.last_latent_kv_mask is not None:
            self.last_latent_kv_mask = self.last_latent_kv_mask[:, : keys.shape[2]]
        return EncodedContext(keys=keys, values=values, model_output=output)


__all__ = [
    "ActionCondition",
    "ActionConditioner",
    "EncodedContext",
    "crop_kv_before_latent_start",
    "crop_kv_to_attention_prefix",
    "crop_kv_to_latent_prefix",
]
