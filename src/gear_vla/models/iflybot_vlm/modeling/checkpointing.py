"""Training-only gradient checkpointing for the Qwen language backbone."""

from __future__ import annotations

import inspect
from contextlib import nullcontext
from functools import partial
from types import MethodType
from typing import Any

import torch
from transformers.modeling_outputs import CausalLMOutputWithPast


def install_qwen_checkpointed_kv_forward(language_model: torch.nn.Module) -> None:
    """Checkpoint Qwen logits and build the action K/V cache by policy.

    Hugging Face disables ``use_cache`` during gradient checkpointing and omits
    custom attention kwargs from its checkpoint closure. Stage 2 needs both the
    Appendix attention gate and an explicit action-condition gradient boundary,
    so the training pass and cache pass are intentionally separated here.
    """

    if bool(getattr(language_model, "_gear_vla_checkpointing_installed", False)):
        return
    qwen_model = getattr(language_model, "model", None)
    if qwen_model is None or not hasattr(qwen_model, "gradient_checkpointing"):
        raise TypeError("GEAR-VLA checkpointing requires a Qwen-style language model.")

    language_model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    qwen_model.gradient_checkpointing = False
    original_forward = language_model.forward

    def checkpointed_forward(self: torch.nn.Module, *args: Any, **kwargs: Any):
        requested_cache = kwargs.get("use_cache")
        if requested_cache is None:
            requested_cache = self.config.use_cache
        requested_cache = bool(requested_cache)
        if not self.training:
            return original_forward(*args, **kwargs)

        attention_gate = kwargs.get("gear_vla_attention_weight_gate")
        checkpoint_function = qwen_model._gradient_checkpointing_func

        def checkpoint_with_attention_gate(function, *function_args, **function_kwargs):
            if attention_gate is not None:
                function = partial(
                    function,
                    gear_vla_attention_weight_gate=attention_gate,
                )
            return checkpoint_function(function, *function_args, **function_kwargs)

        gradient_kwargs = dict(kwargs)
        gradient_kwargs["use_cache"] = False
        qwen_model._gradient_checkpointing_func = checkpoint_with_attention_gate
        qwen_model.gradient_checkpointing = True
        try:
            outputs = original_forward(*args, **gradient_kwargs)
        finally:
            qwen_model.gradient_checkpointing = False
            qwen_model._gradient_checkpointing_func = checkpoint_function

        if not requested_cache:
            return outputs
        if not isinstance(outputs, CausalLMOutputWithPast):
            raise TypeError(
                "Checkpointed Qwen training requires return_dict=True to merge its K/V cache."
            )

        detach_action_cache = bool(
            getattr(self, "_gear_vla_detach_action_cache", True)
        )
        cache_kwargs = dict(kwargs)
        cache_kwargs["use_cache"] = True
        cache_kwargs["labels"] = None
        cache_kwargs["output_attentions"] = False
        cache_kwargs["output_hidden_states"] = False
        cache_kwargs["num_logits_to_keep"] = 1
        cache_inputs = cache_kwargs.get("inputs_embeds")
        if detach_action_cache and torch.is_tensor(cache_inputs):
            cache_kwargs["inputs_embeds"] = cache_inputs.detach()
        cache_context = torch.no_grad() if detach_action_cache else nullcontext()
        with cache_context:
            cache_outputs = original_forward(*args, **cache_kwargs)
        if not isinstance(cache_outputs, CausalLMOutputWithPast):
            raise TypeError("Qwen cache pass requires return_dict=True.")
        if cache_outputs.past_key_values is None:
            raise RuntimeError("Qwen cache pass did not return past_key_values.")

        outputs.past_key_values = cache_outputs.past_key_values
        return outputs

    original_signature = inspect.signature(original_forward)
    checkpointed_forward.__signature__ = original_signature.replace(
        parameters=(
            inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD),
            *original_signature.parameters.values(),
        )
    )
    language_model.forward = MethodType(checkpointed_forward, language_model)
    language_model._gear_vla_checkpointing_installed = True


__all__ = ("install_qwen_checkpointed_kv_forward",)
