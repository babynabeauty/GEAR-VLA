"""Qwen attention implementation for Appendix modality dropping."""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
from transformers.models.qwen2.modeling_qwen2 import repeat_kv

POST_SOFTMAX_ATTENTION_IMPLEMENTATION = "gear_vla_post_softmax"


def gear_vla_post_softmax_attention_forward(
    module: nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: Optional[torch.Tensor],
    scaling: float,
    dropout: float = 0.0,
    **kwargs,
):
    """Qwen eager attention with an optional non-renormalized weight gate."""

    gate = kwargs.pop("gear_vla_attention_weight_gate", None)
    key_states = repeat_kv(key, module.num_key_value_groups)
    value_states = repeat_kv(value, module.num_key_value_groups)
    attention_weights = torch.matmul(query, key_states.transpose(2, 3)) * scaling
    if attention_mask is not None:
        attention_weights = attention_weights + attention_mask[
            :, :, :, : key_states.shape[-2]
        ]
    attention_weights = F.softmax(
        attention_weights,
        dim=-1,
        dtype=torch.float32,
    ).to(query.dtype)
    attention_weights = F.dropout(
        attention_weights,
        p=dropout,
        training=module.training,
    )

    if gate is not None:
        if gate.dtype != torch.bool:
            raise ValueError("post-softmax attention gate must have bool dtype.")
        gate = gate.to(device=query.device, dtype=attention_weights.dtype)
        if gate.ndim != 4 or int(gate.shape[0]) != int(query.shape[0]):
            raise ValueError(
                "post-softmax attention gate must have shape [B, 1, Q, K], "
                f"got {tuple(gate.shape)}."
            )
        if gate.shape[-2] != attention_weights.shape[-2]:
            raise ValueError(
                "post-softmax attention gate query length does not match attention: "
                f"{gate.shape[-2]} != {attention_weights.shape[-2]}."
            )
        if gate.shape[-1] < attention_weights.shape[-1]:
            raise ValueError(
                "post-softmax attention gate has fewer keys than attention: "
                f"{gate.shape[-1]} < {attention_weights.shape[-1]}."
            )
        attention_weights = attention_weights * gate[
            :, :, :, : attention_weights.shape[-1]
        ]

    attention_output = torch.matmul(attention_weights, value_states)
    attention_output = attention_output.transpose(1, 2).contiguous()
    return attention_output, attention_weights


ALL_ATTENTION_FUNCTIONS[POST_SOFTMAX_ATTENTION_IMPLEMENTATION] = (
    gear_vla_post_softmax_attention_forward
)


__all__ = (
    "POST_SOFTMAX_ATTENTION_IMPLEMENTATION",
    "gear_vla_post_softmax_attention_forward",
)
