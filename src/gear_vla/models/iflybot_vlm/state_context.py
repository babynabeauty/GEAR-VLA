"""STATE_CONTEXT projection and backbone replacement inputs."""

from __future__ import annotations

from typing import Dict

from gear_vla.models.action_tokenizer.latent_action_tokenizer import (
    register_fixed_tokens,
)

NUM_STATE_TOKENS = 1
STATE_CONTEXT_TOKEN = "<eef_sp0>"
STATE_CONTEXT_TOKEN_ID = 151383


def ensure_state_context_token(tokenizer) -> Dict[str, object]:
    added_count = register_fixed_tokens(
        tokenizer,
        {STATE_CONTEXT_TOKEN: STATE_CONTEXT_TOKEN_ID},
        contract="State context",
    )
    token_id = tokenizer.convert_tokens_to_ids(STATE_CONTEXT_TOKEN)
    return {
        "token": STATE_CONTEXT_TOKEN,
        "token_id": int(token_id),
        "token_count": NUM_STATE_TOKENS,
        "added_count": added_count,
    }


__all__ = [
    "NUM_STATE_TOKENS",
    "STATE_CONTEXT_TOKEN",
    "STATE_CONTEXT_TOKEN_ID",
    "ensure_state_context_token",
]
