from __future__ import annotations

from abc import ABC, abstractmethod
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, Optional

import torch
from torch import nn
from transformers import AutoTokenizer

from gear_vla.models.action_tokenizer.fast_tokenizer import (
    DEFAULT_OFFICIAL_FAST_ACTION_TOKENIZER_CONFIG,
    OfficialFastActionTokenizerConfig,
    ensure_action_tokenizer_tokens,
)
from gear_vla.models.action_tokenizer.latent_action_tokenizer import (
    LatentActionTokenConfig,
    ensure_latent_action_tokens,
    register_fixed_tokens,
)
from gear_vla.models.iflybot_vlm.state_context import (
    NUM_STATE_TOKENS,
    STATE_CONTEXT_TOKEN,
    ensure_state_context_token,
)


IFLYBOT_VOCAB_SIZE = 151674
IFLYBOT_FIXED_TOKEN_IDS = {
    "<|im_start|>": 151644,
    "<|im_end|>": 151645,
    "<img>": 151665,
    "</img>": 151666,
    "<IMG_CONTEXT>": 151667,
}


def normalize_cache(cache: Any) -> Any:
    if cache is None:
        return None
    if hasattr(cache, "to_legacy_cache"):
        return cache.to_legacy_cache()
    if hasattr(cache, "key_cache") and hasattr(cache, "value_cache"):
        return tuple(zip(cache.key_cache, cache.value_cache))
    return cache


def flatten_cache(
    cache: Any,
    *,
    detach: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Stack a legacy cache as [layers, batch, sequence, key/value width]."""

    normalized = normalize_cache(cache)
    if normalized is None:
        raise RuntimeError("VLM forward did not return past_key_values.")
    keys = torch.stack([layer[0] for layer in normalized])
    values = torch.stack([layer[1] for layer in normalized])
    if keys.ndim != 5 or values.shape != keys.shape:
        raise RuntimeError(
            "VLM K/V layers must have matching [B, heads, sequence, width] shapes."
        )
    layers, batch_size, _, sequence_length, _ = keys.shape
    keys = keys.permute(0, 1, 3, 2, 4).reshape(
        layers, batch_size, sequence_length, -1
    )
    values = values.permute(0, 1, 3, 2, 4).reshape(
        layers, batch_size, sequence_length, -1
    )
    if detach:
        keys = keys.detach()
        values = values.detach()
    return keys, values


def validate_fixed_iflybot_tokenizer(tokenizer: Any) -> None:
    """Validate the fixed tokenizer without growing its vocabulary."""

    original_size = len(tokenizer)
    if original_size != IFLYBOT_VOCAB_SIZE:
        raise RuntimeError(
            "GEAR-VLA VLM tokenizer vocabulary is incompatible: "
            f"expected {IFLYBOT_VOCAB_SIZE}, got {original_size}."
        )

    register_fixed_tokens(
        tokenizer,
        IFLYBOT_FIXED_TOKEN_IDS,
        contract="GEAR-VLA VLM tokenizer",
    )
    if tokenizer.pad_token_id is None:
        raise RuntimeError("GEAR-VLA VLM tokenizer must define pad_token_id.")


def unwrap_model(model: Any) -> Any:
    """Return the underlying module from common DDP/Accelerate wrappers."""
    unwrapped = model
    seen = set()
    while unwrapped is not None and id(unwrapped) not in seen:
        seen.add(id(unwrapped))
        if hasattr(unwrapped, "module"):
            unwrapped = unwrapped.module
            continue
        if hasattr(unwrapped, "_orig_mod"):
            unwrapped = unwrapped._orig_mod
            continue
        break
    return unwrapped


def load_versioned_internvl_vggt_model(
    model_path: str,
    *,
    cache_dir: Optional[str],
    local_files_only: bool,
    torch_dtype: Optional[torch.dtype],
    low_cpu_mem_usage: bool,
    use_flash_attn: bool,
) -> nn.Module:
    """Load checkpoint weights into the repository-owned remote-code class."""

    from gear_vla.models.iflybot_vlm.modeling.configuration_internvl_vggt import (
        InternVLVGGTConfig,
    )
    from gear_vla.models.iflybot_vlm.modeling.modeling_internvl_vggt import (
        InternVLVGGTChatModel,
    )

    config = InternVLVGGTConfig.from_pretrained(
        model_path,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
    )
    configured_vocab_size = getattr(
        getattr(config, "llm_config", None),
        "vocab_size",
        None,
    )
    if configured_vocab_size != IFLYBOT_VOCAB_SIZE:
        raise RuntimeError(
            "GEAR-VLA VLM checkpoint has an incompatible language vocabulary: "
            f"expected {IFLYBOT_VOCAB_SIZE}, got {configured_vocab_size}."
        )
    return InternVLVGGTChatModel.from_pretrained(
        model_path,
        config=config,
        cache_dir=cache_dir,
        local_files_only=local_files_only,
        torch_dtype=torch_dtype,
        low_cpu_mem_usage=low_cpu_mem_usage,
        use_flash_attn=use_flash_attn,
    )


class VLMBackboneAdapter(ABC):
    @abstractmethod
    def load_model(self):
        raise NotImplementedError

    @abstractmethod
    def build_forward_kwargs(self, batch, labels: bool = True, use_cache: bool = True):
        raise NotImplementedError

    @abstractmethod
    def forward(self, batch, labels: bool = True, use_cache: bool = True):
        raise NotImplementedError

    @abstractmethod
    def generate(self, batch, **generate_kwargs):
        raise NotImplementedError

    @abstractmethod
    def get_num_layers(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def get_kv_projection_dim(self) -> int:
        raise NotImplementedError

    @abstractmethod
    def get_language_layers(self):
        raise NotImplementedError

    @abstractmethod
    def get_tokenizer(self):
        raise NotImplementedError


class InternVLVGGTBackboneAdapter(VLMBackboneAdapter):
    FORBIDDEN_FORWARD_KEYS = {
        "image_grid_thw",
        "position_ids",
        "pixel_values_videos",
    }

    BASE_FORWARD_KEYS = (
        "input_ids",
        "attention_mask",
        "pixel_values",
        "vggt_images",
    )
    OPTIONAL_FORWARD_KEYS = (
        "camera_valid_mask",
        "vggt_input_mask",
        "state_context_embeddings",
    )
    EXTRA_FORWARD_KEYS = frozenset(
        {"state_context_embeddings", "post_softmax_attention_weight_gate"}
    )

    def __init__(
        self,
        model_path: str,
        cache_dir: Optional[str] = None,
        torch_dtype: Optional[torch.dtype] = None,
        low_cpu_mem_usage: bool = True,
        local_files_only: bool = True,
        trust_remote_code: bool = True,
        use_flash_attn: bool = False,
        enable_fast_action_tokens: bool = False,
        fast_action_vocab_size: int = 2048,
        fast_action_tokenizer_version: str = "physical-intelligence/fast",
        enable_gear_vq_action_tokens: bool = False,
        gear_vq_action_token_config: Optional[LatentActionTokenConfig] = None,
        enable_gradient_checkpointing: bool = False,
    ) -> None:
        self.model_path = str(Path(model_path))
        self.cache_dir = cache_dir
        self.torch_dtype = torch_dtype
        self.low_cpu_mem_usage = low_cpu_mem_usage
        self.local_files_only = local_files_only
        self.trust_remote_code = trust_remote_code
        if use_flash_attn:
            raise ValueError(
                "Post-softmax attention gating requires eager attention; "
                "set use_flash_attn=false."
            )
        self.use_flash_attn = False
        self.enable_fast_action_tokens = bool(enable_fast_action_tokens)
        self.enable_gear_vq_action_tokens = bool(enable_gear_vq_action_tokens)
        self.enable_gradient_checkpointing = bool(enable_gradient_checkpointing)
        self.gear_vq_action_token_config = (
            gear_vq_action_token_config or LatentActionTokenConfig()
        )
        self.fast_action_tokenizer_config = OfficialFastActionTokenizerConfig(
            version=fast_action_tokenizer_version,
            tokenizer_path=DEFAULT_OFFICIAL_FAST_ACTION_TOKENIZER_CONFIG.tokenizer_path,
            normalization_mode="none",
            vocab_size=int(fast_action_vocab_size),
        )
        self.fast_tokenizer_info = None
        self.gear_vq_tokenizer_info = None
        self.state_context_token_info = None
        self.model = None
        self.tokenizer = None
        self.img_context_token_id = None

    def load_model(self):
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.model_path,
            trust_remote_code=self.trust_remote_code,
            local_files_only=self.local_files_only,
            cache_dir=self.cache_dir,
            use_fast=False,
        )
        validate_fixed_iflybot_tokenizer(self.tokenizer)
        self.state_context_token_info = ensure_state_context_token(self.tokenizer)
        if self.enable_fast_action_tokens:
            self.fast_tokenizer_info = ensure_action_tokenizer_tokens(
                self.tokenizer,
                config=self.fast_action_tokenizer_config,
            )
        if self.enable_gear_vq_action_tokens:
            if self.gear_vq_action_token_config.codec != "lapa_dual":
                raise ValueError(
                    "The fixed GEAR-VLA VLM vocabulary supports lapa_dual latent tokens."
                )
            self.gear_vq_tokenizer_info = ensure_latent_action_tokens(
                self.tokenizer,
                config=self.gear_vq_action_token_config,
            )
        validate_fixed_iflybot_tokenizer(self.tokenizer)

        self.model = load_versioned_internvl_vggt_model(
            self.model_path,
            local_files_only=self.local_files_only,
            cache_dir=self.cache_dir,
            torch_dtype=self.torch_dtype,
            low_cpu_mem_usage=self.low_cpu_mem_usage,
            use_flash_attn=self.use_flash_attn,
        )
        self._validate_fixed_model_vocab(self.model)
        self._configure_state_context(self.model)

        self.img_context_token_id = self.tokenizer.convert_tokens_to_ids(
            "<IMG_CONTEXT>"
        )
        if self.img_context_token_id is None or self.img_context_token_id < 0:
            raise RuntimeError("Cannot resolve <IMG_CONTEXT> token id.")

        model = self.unwrap_model()
        model.img_context_token_id = self.img_context_token_id
        if hasattr(model, "config"):
            model.config.use_cache = True
        language_model = getattr(model, "language_model", None)
        if language_model is None:
            raise AttributeError(
                "InternVL+VGGT model does not expose language_model."
            )
        if hasattr(language_model, "config"):
            language_model.config.use_cache = True
        language_model_type = str(
            getattr(getattr(language_model, "config", None), "model_type", "")
        ).lower()
        if self.enable_gradient_checkpointing and language_model_type == "qwen2":
            from .modeling.checkpointing import install_qwen_checkpointed_kv_forward

            install_qwen_checkpointed_kv_forward(language_model)
        return self.model

    def _configure_state_context(self, model: nn.Module) -> None:
        if self.state_context_token_info is None:
            raise RuntimeError("STATE_CONTEXT tokenizer info is unavailable.")
        token_id = int(self.state_context_token_info["token_id"])
        unwrapped = unwrap_model(model)
        unwrapped.state_context_token_id = token_id
        config = getattr(unwrapped, "config", None)
        if config is not None:
            config.state_context_token = STATE_CONTEXT_TOKEN
            config.state_context_token_id = token_id
            config.num_state_tokens = NUM_STATE_TOKENS

    @staticmethod
    def _validate_fixed_model_vocab(model: nn.Module) -> None:
        unwrapped = unwrap_model(model)
        language_model = getattr(unwrapped, "language_model", None)
        if language_model is None:
            raise AttributeError("InternVL+VGGT model does not expose language_model.")

        input_size = int(language_model.get_input_embeddings().weight.shape[0])
        output_embeddings = language_model.get_output_embeddings()
        output_size = (
            None
            if output_embeddings is None
            else int(output_embeddings.weight.shape[0])
        )
        config_size = getattr(
            getattr(getattr(unwrapped, "config", None), "llm_config", None),
            "vocab_size",
            None,
        )
        observed = {
            "input_embeddings": input_size,
            "output_embeddings": output_size,
            "llm_config": config_size,
        }
        mismatches = {
            name: size
            for name, size in observed.items()
            if size is not None and size != IFLYBOT_VOCAB_SIZE
        }
        if mismatches:
            raise RuntimeError(
                "GEAR-VLA VLM model violates the fixed vocabulary contract: "
                f"expected {IFLYBOT_VOCAB_SIZE}, got {mismatches}."
            )

    def unwrap_model(self, model: Any = None) -> Any:
        return unwrap_model(self.model if model is None else model)

    def build_forward_kwargs(
        self,
        batch,
        labels: bool = True,
        use_cache: bool = True,
        extra_kwargs: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        self._require_loaded()
        forbidden = self.FORBIDDEN_FORWARD_KEYS.intersection(batch)
        if forbidden:
            raise RuntimeError(
                "Qwen-VL visual fields are not supported by InternVL+VGGT: "
                f"{sorted(forbidden)}"
            )
        kwargs = {}
        for key in self.BASE_FORWARD_KEYS:
            if key not in batch:
                raise KeyError(f"InternVL+VGGT batch is missing {key}.")
            kwargs[key] = batch[key]

        if labels:
            if "labels" not in batch:
                raise KeyError("InternVL+VGGT batch is missing labels.")
            kwargs["labels"] = batch["labels"]

        for key in self.OPTIONAL_FORWARD_KEYS:
            if key in batch:
                kwargs[key] = batch[key]

        extras = extra_kwargs or {}
        unsupported = set(extras).difference(self.EXTRA_FORWARD_KEYS)
        if unsupported:
            raise RuntimeError(
                "Unsupported InternVL+VGGT forward fields: "
                f"{sorted(unsupported)}."
            )
        kwargs.update(extras)

        kwargs["use_cache"] = bool(use_cache)
        kwargs["return_dict"] = True
        forbidden = self.FORBIDDEN_FORWARD_KEYS.intersection(kwargs)
        if forbidden:
            raise RuntimeError(
                "Unsupported visual fields leaked into InternVL+VGGT forward: "
                f"{sorted(forbidden)}"
            )
        return kwargs

    def forward(
        self,
        batch,
        labels: bool = True,
        use_cache: bool = True,
        extra_kwargs: Optional[Dict[str, Any]] = None,
    ):
        self._require_loaded()
        kwargs = self.build_forward_kwargs(
            batch=batch,
            labels=labels,
            use_cache=use_cache,
            extra_kwargs=extra_kwargs,
        )
        with self._autocast_context():
            outputs = self.model(**kwargs)
        self._normalize_output_cache(outputs)
        return outputs

    def generate(self, batch, **generate_kwargs):
        """Generate from the same multimodal prompt contract used by forward."""
        self._require_loaded()
        if not hasattr(self.model, "generate"):
            raise AttributeError("InternVL+VGGT model does not expose generate().")
        forbidden = self.FORBIDDEN_FORWARD_KEYS.intersection(generate_kwargs)
        if forbidden:
            raise RuntimeError(
                "Qwen-VL generation fields are not supported by InternVL+VGGT: "
                f"{sorted(forbidden)}"
            )
        kwargs = self.build_forward_kwargs(batch, labels=False, use_cache=True)
        kwargs.update(generate_kwargs)
        # These are accepted by the multimodal forward path but are not part of
        # the third-party generate signature.  Passing them through would make
        # Qwen reject otherwise valid VQ-token generation requests.
        for forward_only_key in (
            "return_dict",
            "use_cache",
        ):
            kwargs.pop(forward_only_key, None)
        with self._autocast_context():
            outputs = self.model.generate(**kwargs)
        self._normalize_output_cache(outputs)
        return outputs

    def get_num_layers(self) -> int:
        return len(self.get_language_layers())

    def get_kv_projection_dim(self) -> int:
        layers = self.get_language_layers()
        if not layers:
            raise RuntimeError("InternVL+VGGT language model has no layers.")
        k_proj = getattr(layers[0].self_attn, "k_proj", None)
        if k_proj is None or not hasattr(k_proj, "weight"):
            raise AttributeError(
                "Cannot resolve language self_attn.k_proj.weight."
        )
        return int(k_proj.weight.shape[0])

    def get_language_hidden_dim(self) -> int:
        self._require_loaded()
        model = self.unwrap_model()
        language_model = getattr(model, "language_model", None)
        if language_model is None:
            raise AttributeError("InternVL+VGGT model does not expose language_model.")
        input_embeddings = language_model.get_input_embeddings()
        embedding_dim = getattr(input_embeddings, "embedding_dim", None)
        if embedding_dim is not None:
            return int(embedding_dim)
        weight = getattr(input_embeddings, "weight", None)
        if weight is None:
            raise AttributeError("Cannot resolve language input embedding dimension.")
        return int(weight.shape[1])

    def get_language_layers(self):
        self._require_loaded()
        model = self.unwrap_model()
        language_model = getattr(model, "language_model", None)
        if language_model is None:
            raise AttributeError(
                "InternVL+VGGT model does not expose language_model."
            )
        layers = getattr(getattr(language_model, "model", None), "layers", None)
        if layers is None:
            raise AttributeError(
                "Cannot resolve language_model.model.layers for InternVL+VGGT."
            )
        return layers

    def get_tokenizer(self):
        self._require_loaded()
        return self.tokenizer

    def get_model_dtype_device(self):
        self._require_loaded()
        parameter = next(self.unwrap_model().parameters())
        return parameter.dtype, parameter.device

    def _autocast_context(self):
        model_dtype, model_device = self.get_model_dtype_device()
        if model_device.type == "cuda" and model_dtype in {
            torch.float16,
            torch.bfloat16,
        }:
            return torch.autocast(device_type="cuda", dtype=model_dtype)
        return nullcontext()

    def _normalize_output_cache(self, outputs) -> None:
        past_key_values = getattr(outputs, "past_key_values", None)
        if past_key_values is None and isinstance(outputs, dict):
            past_key_values = outputs.get("past_key_values")
        normalized = normalize_cache(past_key_values)
        if normalized is past_key_values:
            return
        if hasattr(outputs, "past_key_values"):
            outputs.past_key_values = normalized
        elif isinstance(outputs, dict):
            outputs["past_key_values"] = normalized

    def _require_loaded(self) -> None:
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("InternVL+VGGT backbone is not loaded.")
