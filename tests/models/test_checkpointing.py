from __future__ import annotations

import inspect
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers.modeling_outputs import CausalLMOutputWithPast

from gear_vla.models.iflybot_vlm.modeling.checkpointing import (
    install_qwen_checkpointed_kv_forward,
)


class _FakeQwenLanguageModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(use_cache=True)
        self.model = SimpleNamespace(
            gradient_checkpointing=False,
            _gradient_checkpointing_func=lambda function, *args, **kwargs: function(
                *args, **kwargs
            ),
        )
        self.calls: list[dict[str, object]] = []

    def gradient_checkpointing_enable(self, **kwargs) -> None:
        self.gradient_checkpointing_kwargs = kwargs

    def forward(self, *args, num_logits_to_keep: int = 0, **kwargs):
        del args
        kwargs["num_logits_to_keep"] = num_logits_to_keep
        self.calls.append(dict(kwargs))
        inputs = kwargs["inputs_embeds"]
        cache_value = inputs.sum()
        return CausalLMOutputWithPast(
            loss=inputs.sum() * 0.0,
            logits=inputs.sum(dim=-1, keepdim=True),
            past_key_values=((cache_value,),) if kwargs.get("use_cache") else None,
        )


@pytest.mark.parametrize("detach_action_cache", [True, False])
def test_checkpoint_cache_pass_is_minimal_and_respects_gradient_mode(
    detach_action_cache: bool,
) -> None:
    language_model = _FakeQwenLanguageModel()
    install_qwen_checkpointed_kv_forward(language_model)
    language_model.train()
    language_model._gear_vla_detach_action_cache = detach_action_cache
    inputs = torch.ones(1, 2, 3, requires_grad=True)

    outputs = language_model(
        inputs_embeds=inputs,
        labels=torch.ones(1, 2, dtype=torch.long),
        use_cache=None,
        output_attentions=True,
        output_hidden_states=True,
        return_dict=True,
    )

    assert len(language_model.calls) == 2
    assert language_model.calls[0]["use_cache"] is False
    cache_call = language_model.calls[1]
    assert cache_call["use_cache"] is True
    assert cache_call["labels"] is None
    assert cache_call["output_attentions"] is False
    assert cache_call["output_hidden_states"] is False
    assert cache_call["num_logits_to_keep"] == 1

    cache_value = outputs.past_key_values[0][0]
    assert cache_value.requires_grad is (not detach_action_cache)
    if not detach_action_cache:
        cache_value.backward()
        torch.testing.assert_close(inputs.grad, torch.ones_like(inputs))


def test_checkpoint_forward_preserves_generation_signature() -> None:
    language_model = _FakeQwenLanguageModel()
    original_signature = inspect.signature(language_model.forward)

    install_qwen_checkpointed_kv_forward(language_model)

    assert inspect.signature(language_model.forward) == original_signature
    assert "num_logits_to_keep" in inspect.signature(language_model.forward).parameters
