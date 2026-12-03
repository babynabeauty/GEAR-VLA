# --------------------------------------------------------
# Expanded InternVL + VGGT configuration
# --------------------------------------------------------
from __future__ import annotations

from .configuration_internvl_chat import InternVLChatConfig

# Explicit transitive dependencies for Transformers dynamic-module loading.
# These imports are parsed by transformers when copying trusted remote code.
if False:
    from .configuration_intern_vit import InternVisionConfig  # noqa: F401


class InternVLVGGTConfig(InternVLChatConfig):
    """Configuration for the structurally expanded InternVL + VGGT model."""

    model_type = "internvl_vggt_chat"

    def __init__(
        self,
        geometry_dim: int = 2048,
        vggt_input_size: int = 518,
        vggt_patch_size: int = 14,
        vggt_embed_dim: int = 1024,
        vggt_patch_start_idx: int = 5,
        vggt_enabled: bool = True,
        require_one_vlm_image_per_vggt_view: bool = True,
        state_context_token: str = "<eef_sp0>",
        state_context_token_id: int | None = None,
        num_state_tokens: int = 1,
        **kwargs,
    ):
        if not vggt_enabled:
            raise ValueError("InternVLVGGTConfig requires vggt_enabled=true.")
        if not require_one_vlm_image_per_vggt_view:
            raise ValueError(
                "InternVLVGGTConfig requires one complete VLM image per VGGT view."
            )
        super().__init__(**kwargs)
        self.geometry_dim = int(geometry_dim)
        self.vggt_input_size = int(vggt_input_size)
        self.vggt_patch_size = int(vggt_patch_size)
        self.vggt_embed_dim = int(vggt_embed_dim)
        self.vggt_patch_start_idx = int(vggt_patch_start_idx)
        self.vggt_enabled = bool(vggt_enabled)
        self.require_one_vlm_image_per_vggt_view = bool(
            require_one_vlm_image_per_vggt_view
        )
        self.state_context_token = str(state_context_token)
        self.state_context_token_id = (
            None if state_context_token_id is None else int(state_context_token_id)
        )
        self.num_state_tokens = int(num_state_tokens)
