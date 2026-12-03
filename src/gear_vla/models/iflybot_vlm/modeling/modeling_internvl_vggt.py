# --------------------------------------------------------
# Structurally expanded InternVL + VGGT model
#
# The original visual projection is changed from:
#   Linear(4096 -> 3584)
# to:
#   Linear(4096 + 2048 -> 3584)
#
# The first 4096 columns retain the base VLM projection.
# The final 2048 geometry columns are initialized to exactly zero.
# --------------------------------------------------------
from __future__ import annotations

import math
from contextlib import contextmanager
from typing import List, Optional, Tuple, Union

import torch
import torch.nn.functional as F  # noqa: N812
from torch import nn
from torch.nn import CrossEntropyLoss
from transformers import GenerationConfig
from transformers.modeling_outputs import CausalLMOutputWithPast

from .attention import POST_SOFTMAX_ATTENTION_IMPLEMENTATION
from .configuration_internvl_vggt import InternVLVGGTConfig
from .modeling_internvl_chat import InternVLChatModel

EXPECTED_VISUAL_TOKEN_GRID_SIZE = 16


def _validate_visual_token_grid_contract(
    config: InternVLVGGTConfig,
) -> int:
    if config.ps_version != "v2":
        raise ValueError(
            "InternVL+VGGT spatial alignment requires ps_version='v2'; "
            f"got {config.ps_version!r}. PixelShuffle v1 transposes the "
            "semantic token grid relative to VGGT."
        )

    image_size = int(config.force_image_size or config.vision_config.image_size)
    patch_size = int(config.vision_config.patch_size)
    if image_size % patch_size != 0:
        raise ValueError(
            "InternVL image size must be divisible by its patch size: "
            f"{image_size} % {patch_size} != 0."
        )

    source_grid_size = image_size // patch_size
    target_grid_size = source_grid_size * float(config.downsample_ratio)
    if not target_grid_size.is_integer():
        raise ValueError(
            "InternVL PixelShuffle must produce an integral token grid: "
            f"{source_grid_size} * {config.downsample_ratio} = "
            f"{target_grid_size}."
        )

    target_grid_size = int(target_grid_size)
    if target_grid_size != EXPECTED_VISUAL_TOKEN_GRID_SIZE:
        raise ValueError(
            "InternVL+VGGT requires a 16x16 visual token grid per tile; "
            f"configured grid is {target_grid_size}x{target_grid_size}."
        )
    return target_grid_size

# Explicit transitive dependencies for Transformers dynamic-module loading.
# modeling_internvl_chat.py depends on these sibling modules.
if False:
    from .configuration_intern_vit import InternVisionConfig  # noqa: F401
    from .configuration_internvl_chat import InternVLChatConfig  # noqa: F401
    from .conversation import Conversation  # noqa: F401
    from .modeling_intern_vit import InternVisionModel  # noqa: F401


# VGGT LayerScale checkpoint compatibility.
# The fused checkpoint stores these parameters as:
#   ls1.weight
#   ls2.weight
#
# Some Transformers low-memory construction paths may reconstruct the
# corresponding modules as Identity or with a differently named parameter.
# Enforce the exact structure expected by the saved checkpoint.
class _WeightLayerScale(nn.Module):
    def __init__(
        self,
        dim: int,
        init_value: float,
    ) -> None:
        super().__init__()

        self.weight = nn.Parameter(
            torch.full(
                (int(dim),),
                float(init_value),
            )
        )

    def forward(
        self,
        x: torch.Tensor,
    ) -> torch.Tensor:
        return x * self.weight


def _ensure_weight_named_vggt_layerscales(
    aggregator: nn.Module,
) -> int:
    """
    Ensure every VGGT LayerScale parameter uses the checkpoint names:

        ls1.weight
        ls2.weight

    Returns:
        Number of replaced LayerScale modules.
    """
    replaced = 0

    for module_name, block in aggregator.named_modules():
        required = (
            "norm1",
            "norm2",
            "ls1",
            "ls2",
        )

        if not all(
            hasattr(block, name)
            for name in required
        ):
            continue

        # Patch-embed DINOv2 blocks use 1.0.
        # Frame/global attention blocks use 0.01.
        #
        # These values are fallbacks only. During from_pretrained(),
        # the saved checkpoint values overwrite them.
        init_value = (
            1.0
            if module_name.startswith("patch_embed.blocks.")
            else 0.01
        )

        for layer_name, norm_name in (
            ("ls1", "norm1"),
            ("ls2", "norm2"),
        ):
            layer = getattr(block, layer_name)

            existing_weight = getattr(
                layer,
                "weight",
                None,
            )

            if isinstance(
                existing_weight,
                nn.Parameter,
            ):
                continue

            norm = getattr(block, norm_name)
            normalized_shape = getattr(
                norm,
                "normalized_shape",
                None,
            )

            if not normalized_shape:
                raise RuntimeError(
                    "Cannot infer LayerScale dimension for "
                    f"{module_name}.{layer_name}"
                )

            dim = int(normalized_shape[0])

            replacement = _WeightLayerScale(
                dim=dim,
                init_value=init_value,
            )

            # Compatibility with VGGT versions using `gamma`.
            gamma = getattr(layer, "gamma", None)

            if (
                isinstance(gamma, nn.Parameter)
                and not gamma.is_meta
                and not replacement.weight.is_meta
            ):
                with torch.no_grad():
                    replacement.weight.copy_(gamma)

            setattr(
                block,
                layer_name,
                replacement,
            )

            replaced += 1

    return replaced


class InternVLVGGTChatModel(InternVLChatModel):
    """
    Expanded VLM whose existing visual projection weight is structurally expanded
    to accept aligned VGGT geometry features.

    Input contract for the initial implementation:
      pixel_values: [B * V, 3, 448, 448]
      vggt_images:  [B, V, 3, 518, 518], values in [0, 1]

    Dynamic tiling must be disabled: one VLM image corresponds to one VGGT view.
    """

    config_class = InternVLVGGTConfig
    _no_split_modules = InternVLChatModel._no_split_modules + ["Aggregator"]

    def __init__(
        self,
        config: InternVLVGGTConfig,
        vision_model=None,
        language_model=None,
        use_flash_attn=False,
    ):
        if use_flash_attn:
            raise ValueError(
                "Post-softmax attention gating requires eager attention; "
                "set use_flash_attn=false."
            )
        visual_token_grid_size = _validate_visual_token_grid_contract(config)
        from .vggt import VGGT

        super().__init__(
            config=config,
            vision_model=vision_model,
            language_model=language_model,
            use_flash_attn=False,
        )
        self.visual_token_grid_size = visual_token_grid_size
        self.language_model.config._attn_implementation = (
            POST_SOFTMAX_ATTENTION_IMPLEMENTATION
        )

        semantic_dim = self.mlp1[1].in_features
        hidden_dim = self.mlp1[1].out_features
        geometry_dim = config.geometry_dim

        self.semantic_dim = semantic_dim
        self.geometry_dim = geometry_dim
        self.visual_hidden_dim = hidden_dim
        self.state_context_token_id = config.state_context_token_id

        # Direct structural modification of the existing first projection.
        # Its state-dict key remains mlp1.1.weight.
        old_fc = self.mlp1[1]
        factory_kwargs = {
            "device": old_fc.weight.device,
            "dtype": old_fc.weight.dtype,
        }
        self.geometry_norm = nn.LayerNorm(geometry_dim, **factory_kwargs)
        expanded_fc = nn.Linear(
            semantic_dim + geometry_dim,
            hidden_dim,
            bias=old_fc.bias is not None,
            **factory_kwargs,
        )
        if not old_fc.weight.is_meta:
            with torch.no_grad():
                expanded_fc.weight.zero_()
                expanded_fc.weight[:, :semantic_dim].copy_(old_fc.weight)
                if old_fc.bias is not None:
                    expanded_fc.bias.copy_(old_fc.bias)
        self.mlp1[1] = expanded_fc

        # Only the pretrained aggregator is used by the expanded VLM.
        self.vggt_model = VGGT(
            img_size=config.vggt_input_size,
            patch_size=config.vggt_patch_size,
            embed_dim=config.vggt_embed_dim,
            enable_camera=False,
            enable_point=False,
            enable_depth=False,
            enable_track=False,
        )


        self._vggt_layerscale_replacements = (
            _ensure_weight_named_vggt_layerscales(
                self.vggt_model.aggregator
            )
        )

        self._runtime_vggt_images = None
        self._runtime_camera_valid_mask = None
        self._runtime_vggt_input_mask = None

    @property
    def geometry_weight(self) -> torch.Tensor:
        """The appended zero-initialized columns of mlp1.1.weight."""
        return self.mlp1[1].weight[:, self.semantic_dim :]

    def zero_geometry_columns_(self) -> None:
        """Set only the appended geometry columns to exactly zero."""
        with torch.no_grad():
            self.geometry_weight.zero_()

    @staticmethod
    def _last_valid_vggt_tokens(token_list):
        for token in reversed(token_list):
            if torch.is_tensor(token):
                return token
        raise RuntimeError("VGGT Aggregator returned no valid tensor.")

    @staticmethod
    def _normalize_camera_valid_mask(
        camera_valid_mask: Optional[torch.Tensor],
        *,
        batch_size: int,
        num_views: int,
        device: torch.device,
    ) -> Optional[torch.Tensor]:
        if camera_valid_mask is None:
            return None
        if not torch.is_tensor(camera_valid_mask):
            raise TypeError("camera_valid_mask must be a tensor with shape [B,V].")
        mask = camera_valid_mask.to(device=device, dtype=torch.bool)
        if tuple(mask.shape) != (batch_size, num_views):
            raise ValueError(
                "camera_valid_mask must match VGGT images [B,V]: "
                f"expected={(batch_size, num_views)}, got={tuple(mask.shape)}"
            )
        invalid_samples = torch.nonzero(~mask.any(dim=1), as_tuple=False).flatten()
        if invalid_samples.numel():
            raise ValueError(
                "Every sample must retain at least one valid VGGT camera; "
                f"invalid sample indices={invalid_samples.tolist()}"
            )
        return mask

    @staticmethod
    def _mask_invalid_geometry_tokens(
        geometry_tokens: torch.Tensor,
        camera_valid_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if camera_valid_mask is None:
            return geometry_tokens
        if not torch.is_tensor(camera_valid_mask) or camera_valid_mask.ndim != 2:
            raise ValueError("camera_valid_mask must have shape [B,V].")

        mask = camera_valid_mask.to(device=geometry_tokens.device, dtype=torch.bool)
        token_mask = mask.reshape(-1)
        if token_mask.numel() != geometry_tokens.shape[0]:
            raise RuntimeError(
                "One geometry token grid is required per physical view: "
                f"{token_mask.numel()} != {geometry_tokens.shape[0]}"
            )
        return geometry_tokens * token_mask[:, None, None].to(
            dtype=geometry_tokens.dtype
        )

    def _extract_semantic_tokens(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Original InternViT + Pixel Shuffle path before mlp1."""
        outputs = self.vision_model(
            pixel_values=pixel_values,
            output_hidden_states=self.select_layer != -1,
            return_dict=True,
        )
        vit_embeds = (
            outputs.last_hidden_state
            if self.select_layer == -1
            else outputs.hidden_states[self.select_layer]
        )

        # Remove InternViT CLS token.
        vit_embeds = vit_embeds[:, 1:, :]
        patch_count = vit_embeds.shape[1]
        grid = math.isqrt(patch_count)
        if grid * grid != patch_count:
            raise RuntimeError(
                f"InternViT patch count is not square: {patch_count}"
            )

        vit_embeds = vit_embeds.reshape(
            vit_embeds.shape[0], grid, grid, vit_embeds.shape[-1]
        )
        vit_embeds = self.pixel_shuffle(
            vit_embeds, scale_factor=self.downsample_ratio
        )
        vit_embeds = vit_embeds.reshape(
            vit_embeds.shape[0], -1, vit_embeds.shape[-1]
        )
        return vit_embeds

    def _extract_geometry_tokens(
        self,
        vggt_images: torch.Tensor,
        target_grid: Tuple[int, int],
        target_dtype: torch.dtype,
        target_device: torch.device,
        camera_valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """VGGT 37x37 patch tokens -> VLM 16x16 token grid."""
        if vggt_images.ndim == 4:
            vggt_images = vggt_images.unsqueeze(0)
        if vggt_images.ndim != 5:
            raise ValueError(
                "vggt_images must have shape [B,V,3,H,W] or [V,3,H,W], "
                f"got {tuple(vggt_images.shape)}"
            )
        if vggt_images.shape[2] != 3:
            raise ValueError("vggt_images channel dimension must be 3.")

        batch_size, num_views = vggt_images.shape[:2]
        camera_valid_mask = self._normalize_camera_valid_mask(
            camera_valid_mask,
            batch_size=batch_size,
            num_views=num_views,
            device=vggt_images.device,
        )

        if not torch.is_floating_point(vggt_images):
            raise TypeError("vggt_images must be floating point in [0,1].")

        # The installed VGGT implementation expects images in [0,1].
        # Do not silently renormalize InternVL-normalized tensors.
        min_value = float(vggt_images.detach().amin().cpu())
        max_value = float(vggt_images.detach().amax().cpu())
        if min_value < -1e-4 or max_value > 1.0001:
            raise ValueError(
                "vggt_images must be independently preprocessed to [0,1]; "
                f"observed range [{min_value:.6f}, {max_value:.6f}]"
            )

        if camera_valid_mask is not None and not bool(camera_valid_mask.all().item()):
            restored_samples = []
            for sample_index in range(batch_size):
                valid_views = torch.nonzero(
                    camera_valid_mask[sample_index],
                    as_tuple=False,
                ).flatten()
                selected_images = vggt_images[sample_index : sample_index + 1].index_select(
                    1,
                    valid_views,
                )
                selected_tokens = self._extract_geometry_tokens(
                    vggt_images=selected_images,
                    target_grid=target_grid,
                    target_dtype=target_dtype,
                    target_device=target_device,
                    camera_valid_mask=None,
                )
                restored = selected_tokens.new_zeros(
                    num_views,
                    selected_tokens.shape[1],
                    selected_tokens.shape[2],
                )
                restored.index_copy_(
                    0,
                    valid_views.to(device=restored.device),
                    selected_tokens,
                )
                restored_samples.append(restored)
            return torch.cat(restored_samples, dim=0)

        # Use the exact convolution reached first by VGGT forward:
        # aggregator.patch_embed -> DINOv2.patch_embed -> Conv2d proj.
        first_vggt_conv = (
            self.vggt_model
            .aggregator
            .patch_embed
            .patch_embed
            .proj
        )

        if not isinstance(first_vggt_conv, torch.nn.Conv2d):
            raise RuntimeError(
                "Expected VGGT patch_embed.proj to be Conv2d, "
                f"got {type(first_vggt_conv)}"
            )

        conv_weight = first_vggt_conv.weight
        conv_bias = first_vggt_conv.bias

        if (
            conv_bias is not None
            and conv_bias.dtype != conv_weight.dtype
        ):
            raise RuntimeError(
                "VGGT first convolution has inconsistent parameter dtypes: "
                f"weight={conv_weight.dtype}, "
                f"bias={conv_bias.dtype}"
            )

        vggt_images = vggt_images.to(
            device=conv_weight.device,
            dtype=conv_weight.dtype,
            non_blocking=True,
        )

        # Explicit autocast also handles mixed-precision operations deeper
        # inside VGGT, while preserving processor-style [0, 1] input values.
        if (
            vggt_images.is_cuda
            and conv_weight.dtype
            in (torch.float16, torch.bfloat16)
        ):
            with torch.autocast(
                device_type="cuda",
                dtype=conv_weight.dtype,
            ):
                token_list, patch_start_idx = (
                    self.vggt_model.aggregator(vggt_images)
                )
        else:
            token_list, patch_start_idx = (
                self.vggt_model.aggregator(vggt_images)
            )

        all_tokens = self._last_valid_vggt_tokens(token_list)

        if patch_start_idx != self.config.vggt_patch_start_idx:
            raise RuntimeError(
                "Unexpected VGGT patch_start_idx: "
                f"{patch_start_idx} != {self.config.vggt_patch_start_idx}"
            )

        patch_tokens = all_tokens[:, :, patch_start_idx:, :]
        batch_size, num_views, patch_count, feature_dim = patch_tokens.shape
        source_grid = math.isqrt(patch_count)
        if source_grid * source_grid != patch_count:
            raise RuntimeError(
                f"VGGT patch count is not square: {patch_count}"
            )
        if feature_dim != self.geometry_dim:
            raise RuntimeError(
                f"VGGT geometry dim mismatch: {feature_dim} != {self.geometry_dim}"
            )

        geometry_grid = patch_tokens.reshape(
            batch_size * num_views,
            source_grid,
            source_grid,
            feature_dim,
        ).permute(0, 3, 1, 2).contiguous()

        # Keep interpolation in FP32, then cast to the semantic branch dtype.
        geometry_grid = F.interpolate(
            geometry_grid.float(),
            size=target_grid,
            mode="bilinear",
            align_corners=False,
        )
        geometry_tokens = geometry_grid.flatten(2).transpose(1, 2).contiguous()
        return geometry_tokens.to(device=target_device, dtype=target_dtype)


    def extract_feature(
        self,
        pixel_values: torch.Tensor,
        vggt_images: Optional[torch.Tensor] = None,
        camera_valid_mask: Optional[torch.Tensor] = None,
        vggt_input_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        semantic_tokens = self._extract_semantic_tokens(pixel_values)
        token_count = semantic_tokens.shape[1]
        target_grid_size = math.isqrt(token_count)
        if target_grid_size * target_grid_size != token_count:
            raise RuntimeError(f"Final VLM token count is not square: {token_count}")
        if target_grid_size != self.visual_token_grid_size:
            raise RuntimeError(
                "InternVL runtime visual grid violates the aligned 16x16 "
                "contract: "
                f"got {target_grid_size}x{target_grid_size}."
            )

        if vggt_input_mask is not None:
            if camera_valid_mask is None:
                raise ValueError(
                    "vggt_input_mask requires the original camera_valid_mask."
                )
            if not torch.is_tensor(vggt_input_mask):
                raise TypeError("vggt_input_mask must be a tensor with shape [B,V].")
            if tuple(vggt_input_mask.shape) != tuple(camera_valid_mask.shape):
                raise ValueError(
                    "vggt_input_mask must match camera_valid_mask: "
                    f"{tuple(vggt_input_mask.shape)} != "
                    f"{tuple(camera_valid_mask.shape)}"
                )
            missing_required_inputs = camera_valid_mask.to(dtype=torch.bool) & ~(
                vggt_input_mask.to(
                    device=camera_valid_mask.device,
                    dtype=torch.bool,
                )
            )
            if bool(missing_required_inputs.any().item()):
                raise ValueError(
                    "vggt_input_mask cannot disable a valid physical camera."
                )

        semantic_norm = self.mlp1[0](semantic_tokens)
        if vggt_images is None:
            geometry_norm = semantic_norm.new_zeros(
                *semantic_norm.shape[:2],
                self.geometry_dim,
            )
        else:
            geometry_input_mask = (
                camera_valid_mask if vggt_input_mask is None else vggt_input_mask
            )
            geometry_tokens = self._extract_geometry_tokens(
                vggt_images=vggt_images,
                target_grid=(target_grid_size, target_grid_size),
                target_dtype=semantic_norm.dtype,
                target_device=semantic_norm.device,
                camera_valid_mask=geometry_input_mask,
            )
            geometry_tokens = self._mask_invalid_geometry_tokens(
                geometry_tokens,
                camera_valid_mask,
            )
            if tuple(geometry_tokens.shape[:2]) != tuple(semantic_norm.shape[:2]):
                raise RuntimeError(
                    "Aligned 2D/3D token shapes do not match: "
                    f"2D={tuple(semantic_norm.shape)}, "
                    f"3D={tuple(geometry_tokens.shape)}"
                )
            geometry_norm = self.geometry_norm(geometry_tokens)
            geometry_norm = self._mask_invalid_geometry_tokens(
                geometry_norm,
                camera_valid_mask,
            )

        joint_tokens = torch.cat((semantic_norm, geometry_norm), dim=-1)
        return self.mlp1[3](self.mlp1[2](self.mlp1[1](joint_tokens)))

    def _replace_visual_embeddings(
        self,
        input_ids: torch.LongTensor,
        input_embeds: torch.FloatTensor,
        visual_features: torch.Tensor,
    ) -> torch.FloatTensor:
        if visual_features.ndim != 3:
            raise ValueError(
                "visual_features must have shape [N, image_tokens, hidden_size]."
            )

        batch_size, seq_len, hidden_size = input_embeds.shape
        if visual_features.shape[-1] != hidden_size:
            raise ValueError(
                "Visual and language hidden sizes must match: "
                f"{visual_features.shape[-1]} != {hidden_size}"
            )
        selected = input_ids.eq(self.img_context_token_id)
        expected = int(selected.sum())
        actual = int(visual_features.shape[0] * visual_features.shape[1])
        if expected != actual:
            raise RuntimeError(
                "IMG_CONTEXT count does not match fixed visual features: "
                f"input_ids={expected}, visual={actual}"
            )

        flat_embeds = input_embeds.reshape(batch_size * seq_len, hidden_size).clone()
        flat_embeds[selected.reshape(-1)] = visual_features.reshape(
            -1, hidden_size
        ).to(device=flat_embeds.device, dtype=flat_embeds.dtype)
        return flat_embeds.reshape(batch_size, seq_len, hidden_size)

    def _replace_state_context_embeddings(
        self,
        *,
        input_ids: torch.LongTensor,
        input_embeds: torch.FloatTensor,
        state_context_embeddings: Optional[torch.FloatTensor],
    ) -> torch.FloatTensor:
        if input_ids is None:
            if state_context_embeddings is not None:
                raise ValueError("state_context_embeddings require input_ids.")
            return input_embeds
        if self.state_context_token_id is None:
            if state_context_embeddings is not None:
                raise ValueError("Model config is missing state_context_token_id.")
            return input_embeds

        state_context_mask = input_ids.eq(int(self.state_context_token_id))
        contains_state_context = bool(state_context_mask.any().item())
        if not contains_state_context:
            if state_context_embeddings is not None:
                raise ValueError(
                    "state_context_embeddings were provided without STATE_CONTEXT tokens."
                )
            return input_embeds
        if state_context_embeddings is None:
            raise ValueError("STATE_CONTEXT tokens require state_context_embeddings.")
        if state_context_embeddings.ndim != 3:
            raise ValueError(
                "state_context_embeddings must have shape [B, N_state, hidden_size], "
                f"got {tuple(state_context_embeddings.shape)}"
            )
        batch_size, _, hidden_size = input_embeds.shape
        if int(state_context_embeddings.shape[0]) != batch_size:
            raise ValueError(
                "STATE_CONTEXT batch mismatch: "
                f"{int(state_context_embeddings.shape[0])} != {batch_size}."
            )
        if int(state_context_embeddings.shape[-1]) != hidden_size:
            raise ValueError(
                "STATE_CONTEXT hidden-size mismatch: "
                f"{int(state_context_embeddings.shape[-1])} != {hidden_size}."
            )
        if not bool(torch.isfinite(state_context_embeddings).all().item()):
            raise FloatingPointError("state_context_embeddings contain NaN or Inf.")

        projected = state_context_embeddings.to(
            device=input_embeds.device,
            dtype=input_embeds.dtype,
        )
        expected_tokens = int(projected.shape[1])
        counts = state_context_mask.sum(dim=1)
        if not bool(torch.all(counts == expected_tokens).item()):
            raise ValueError(f"STATE_CONTEXT count mismatch: expected {expected_tokens} per batch, got {counts.tolist()}.")
        replaced = input_embeds.clone()
        replaced[state_context_mask] += projected.reshape(-1, hidden_size)
        return replaced

    def forward(
        self,
        pixel_values: torch.FloatTensor,
        input_ids: torch.LongTensor = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_values: Optional[List[torch.FloatTensor]] = None,
        labels: Optional[torch.LongTensor] = None,
        use_cache: Optional[bool] = None,
        output_attentions: Optional[bool] = None,
        output_hidden_states: Optional[bool] = None,
        return_dict: Optional[bool] = None,
        vggt_images: Optional[torch.FloatTensor] = None,
        camera_valid_mask: Optional[torch.BoolTensor] = None,
        vggt_input_mask: Optional[torch.BoolTensor] = None,
        state_context_embeddings: Optional[torch.FloatTensor] = None,
        post_softmax_attention_weight_gate: Optional[torch.BoolTensor] = None,
    ) -> Union[Tuple, CausalLMOutputWithPast]:
        return_dict = (
            return_dict if return_dict is not None else self.config.use_return_dict
        )
        input_embeds = self.language_model.get_input_embeddings()(input_ids)
        vit_embeds = self.extract_feature(
            pixel_values=pixel_values,
            vggt_images=vggt_images,
            camera_valid_mask=camera_valid_mask,
            vggt_input_mask=vggt_input_mask,
        )
        input_embeds = self._replace_visual_embeddings(
            input_ids=input_ids,
            input_embeds=input_embeds,
            visual_features=vit_embeds,
        )

        input_embeds = self._replace_state_context_embeddings(
            input_ids=input_ids,
            input_embeds=input_embeds,
            state_context_embeddings=state_context_embeddings,
        )

        if post_softmax_attention_weight_gate is not None and (
            post_softmax_attention_weight_gate.ndim != 4
            or post_softmax_attention_weight_gate.dtype != torch.bool
        ):
            raise ValueError(
                "post_softmax_attention_weight_gate must be bool [B, 1, Q, K]."
            )
        if (
            post_softmax_attention_weight_gate is not None
            and self.training
            and self.language_model.model.gradient_checkpointing
        ):
            raise RuntimeError(
                "Qwen gradient checkpointing drops custom attention kwargs; disable "
                "it when Appendix modality dropout is enabled."
            )
        outputs = self.language_model(
            inputs_embeds=input_embeds,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            use_cache=use_cache,
            output_attentions=output_attentions,
            output_hidden_states=output_hidden_states,
            return_dict=True,
            gear_vla_attention_weight_gate=post_softmax_attention_weight_gate,
        )
        logits = outputs.logits
        loss = None

        if labels is not None:
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss_fct = CrossEntropyLoss()
            shift_logits = shift_logits.view(
                -1, self.language_model.config.vocab_size
            )
            shift_labels = shift_labels.view(-1).to(shift_logits.device)
            loss = loss_fct(shift_logits, shift_labels)

        if not return_dict:
            output = (logits,) + outputs[1:]
            return (loss,) + output if loss is not None else output

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )

    @torch.no_grad()
    def generate(
        self,
        pixel_values: Optional[torch.FloatTensor] = None,
        input_ids: Optional[torch.LongTensor] = None,
        attention_mask: Optional[torch.LongTensor] = None,
        visual_features: Optional[torch.FloatTensor] = None,
        generation_config: Optional[GenerationConfig] = None,
        output_hidden_states: Optional[bool] = None,
        vggt_images: Optional[torch.FloatTensor] = None,
        camera_valid_mask: Optional[torch.BoolTensor] = None,
        vggt_input_mask: Optional[torch.BoolTensor] = None,
        state_context_embeddings: Optional[torch.FloatTensor] = None,
        **generate_kwargs,
    ) -> torch.LongTensor:
        assert self.img_context_token_id is not None

        if vggt_images is None:
            vggt_images = getattr(
                self,
                "_runtime_vggt_images",
                None,
            )

        if camera_valid_mask is None:
            camera_valid_mask = getattr(
                self,
                "_runtime_camera_valid_mask",
                None,
            )

        if vggt_input_mask is None:
            vggt_input_mask = getattr(
                self,
                "_runtime_vggt_input_mask",
                None,
            )

        if pixel_values is not None:
            if visual_features is not None:
                vit_embeds = visual_features
            else:
                vit_embeds = self.extract_feature(
                    pixel_values=pixel_values,
                    vggt_images=vggt_images,
                    camera_valid_mask=camera_valid_mask,
                    vggt_input_mask=vggt_input_mask,
                )

            input_embeds = self._replace_visual_embeddings(
                input_ids=input_ids,
                input_embeds=self.language_model.get_input_embeddings()(input_ids),
                visual_features=vit_embeds,
            )
        else:
            input_embeds = self.language_model.get_input_embeddings()(input_ids)

        input_embeds = self._replace_state_context_embeddings(
            input_ids=input_ids,
            input_embeds=input_embeds,
            state_context_embeddings=state_context_embeddings,
        )

        return self.language_model.generate(
            inputs_embeds=input_embeds,
            attention_mask=attention_mask,
            generation_config=generation_config,
            output_hidden_states=output_hidden_states,
            use_cache=True,
            **generate_kwargs,
        )

    @contextmanager
    def _visual_runtime_inputs(
        self,
        vggt_images,
        camera_valid_mask,
        vggt_input_mask,
    ):
        previous = (
            self._runtime_vggt_images,
            self._runtime_camera_valid_mask,
            self._runtime_vggt_input_mask,
        )
        self._runtime_vggt_images = vggt_images
        self._runtime_camera_valid_mask = camera_valid_mask
        self._runtime_vggt_input_mask = vggt_input_mask
        try:
            yield
        finally:
            (
                self._runtime_vggt_images,
                self._runtime_camera_valid_mask,
                self._runtime_vggt_input_mask,
            ) = previous

    def chat(
        self,
        *args,
        vggt_images=None,
        camera_valid_mask=None,
        vggt_input_mask=None,
        **kwargs,
    ):
        with self._visual_runtime_inputs(
            vggt_images,
            camera_valid_mask,
            vggt_input_mask,
        ):
            return super().chat(*args, **kwargs)

    def batch_chat(
        self,
        *args,
        vggt_images=None,
        camera_valid_mask=None,
        vggt_input_mask=None,
        **kwargs,
    ):
        with self._visual_runtime_inputs(
            vggt_images,
            camera_valid_mask,
            vggt_input_mask,
        ):
            return super().batch_chat(*args, **kwargs)
