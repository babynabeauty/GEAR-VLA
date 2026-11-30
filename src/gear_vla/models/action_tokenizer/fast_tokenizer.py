from __future__ import annotations

from dataclasses import asdict, dataclass
import importlib.util
from pathlib import Path
import sysconfig
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

_CHECKOUT_FAST_PATH = (
    Path(__file__).resolve().parents[4]
    / "third_party"
    / "physical_intelligence_fast"
)
_INSTALLED_FAST_PATH = (
    Path(sysconfig.get_path("data"))
    / "share"
    / "gear-vla"
    / "physical_intelligence_fast"
)
DEFAULT_OFFICIAL_FAST_TOKENIZER_PATH = str(
    _CHECKOUT_FAST_PATH if _CHECKOUT_FAST_PATH.is_dir() else _INSTALLED_FAST_PATH
)


def load_official_fast_processor(
    tokenizer_path: str = DEFAULT_OFFICIAL_FAST_TOKENIZER_PATH,
):
    path = Path(tokenizer_path)
    if not path.exists():
        raise FileNotFoundError(f"Official FAST tokenizer path does not exist: {path}")
    module_path = path / "processing_action_tokenizer.py"
    if not module_path.is_file():
        raise FileNotFoundError(
            f"Official FAST processor module does not exist: {module_path}"
        )
    spec = importlib.util.spec_from_file_location(
        "_gear_vla_official_fast_processor",
        module_path,
    )
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load the bundled FAST processor: {module_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    processor_class = getattr(module, "UniversalActionProcessor", None)
    if processor_class is None:
        raise ImportError(
            f"Bundled FAST module has no UniversalActionProcessor: {module_path}"
        )
    return processor_class.from_pretrained(
        str(path),
        local_files_only=True,
    )


def compute_fast_token_objective(
    *,
    loss_per_token: torch.Tensor,
    predictions: torch.Tensor,
    labels: torch.Tensor,
    mask: torch.Tensor,
) -> dict[str, torch.Tensor]:
    count = mask.sum()
    if count.item() == 0:
        loss = loss_per_token.sum() * 0.0
    else:
        mask_f = mask.to(dtype=loss_per_token.dtype, device=loss_per_token.device)
        loss = (loss_per_token * mask_f).sum() / mask_f.sum()
    correct = ((predictions == labels) & mask).sum()
    accuracy = correct.float() / count.clamp_min(1).float()
    return {
        "loss": loss,
        "accuracy": accuracy,
        "count": count.to(dtype=torch.float32),
        "correct": correct.to(dtype=torch.float32),
    }


FAST_ACTION_TOKEN_ID_OFFSET = 100000
FAST_ACTION_TASK_TOKEN = "<robot_eef>"
FAST_ACTION_TASK_TOKEN_ID = 151380
FAST_ACTION_START_TOKEN = "<eef_pose_start>"
FAST_ACTION_START_TOKEN_ID = 151377
FAST_ACTION_END_TOKEN = "<eef_pose_end>"
FAST_ACTION_END_TOKEN_ID = 151378
FAST_ACTION_TOKEN_PREFIX = "<FAST_ACTION_"
FAST_ACTION_TOKEN_SUFFIX = ">"
LATENT_ACTION_TOKEN_PREFIX = "<LATENT_ACTION_"
LATENT_ACTION_TOKEN_SUFFIX = ">"
@dataclass(frozen=True)
class FastActionTokenizerConfig:
    version: str = "gear-vla-canonical-fast-v1"
    vocab_size: int = 2048
    min_value: float = -1.0
    max_value: float = 1.0
    action_chunk_size: int = 30
    action_dim: int = 20
    arm_dim: int = 10
    num_arms: int = 2

    def validate(self) -> None:
        if self.vocab_size <= 1:
            raise ValueError("FAST vocab_size must be greater than 1.")
        if self.min_value >= self.max_value:
            raise ValueError("FAST min_value must be smaller than max_value.")
        if self.action_dim != self.arm_dim * self.num_arms:
            raise ValueError(
                "FAST action_dim must equal arm_dim * num_arms: "
                f"{self.action_dim} != {self.arm_dim} * {self.num_arms}"
            )


DEFAULT_FAST_ACTION_TOKENIZER_CONFIG = FastActionTokenizerConfig()


@dataclass(frozen=True)
class OfficialFastActionTokenizerConfig:
    version: str = "physical-intelligence/fast"
    tokenizer_path: str = DEFAULT_OFFICIAL_FAST_TOKENIZER_PATH
    normalization_mode: str = "none"
    action_chunk_size: int = 30
    action_dim: int = 20
    arm_dim: int = 10
    num_arms: int = 2
    vocab_size: int = 2048

    def validate(self) -> None:
        if self.version != "physical-intelligence/fast":
            raise ValueError(
                "Only the official physical-intelligence/fast tokenizer is supported."
            )
        if not str(self.tokenizer_path).strip():
            raise ValueError("Official FAST tokenizer_path must be non-empty.")
        if self.action_dim != self.arm_dim * self.num_arms:
            raise ValueError(
                "Official FAST action_dim must equal arm_dim * num_arms: "
                f"{self.action_dim} != {self.arm_dim} * {self.num_arms}"
            )
        if self.normalization_mode != "none":
            raise ValueError(
                "official FAST consumes the already quantile-normalized fixed "
                "30x20 action matrix, so normalization_mode must be 'none', "
                f"got {self.normalization_mode!r}"
            )
        if self.vocab_size <= 1:
            raise ValueError("official FAST vocab_size must be greater than 1.")


DEFAULT_OFFICIAL_FAST_ACTION_TOKENIZER_CONFIG = OfficialFastActionTokenizerConfig()


@dataclass(frozen=True)
class OfficialFastEncoding:
    token_ids: torch.Tensor
    valid_action_shape: Tuple[int, int]
    valid_dim_indices: Tuple[int, ...]
    normalization_stats: Dict[str, Any]
    token_distribution: Dict[str, Any]
    decode_reconstruction_error: Dict[str, float]
    tokenizer_metadata: Dict[str, Any]


def fast_action_token_string(index: int) -> str:
    if index < 0 or index >= DEFAULT_FAST_ACTION_TOKENIZER_CONFIG.vocab_size:
        raise ValueError(f"FAST action token index out of range: {index}")
    return f"{FAST_ACTION_TOKEN_PREFIX}{index:04d}{FAST_ACTION_TOKEN_SUFFIX}"


def fast_action_token_strings(
    config: FastActionTokenizerConfig = DEFAULT_FAST_ACTION_TOKENIZER_CONFIG,
) -> List[str]:
    config.validate()
    return [
        f"{FAST_ACTION_TOKEN_PREFIX}{index:04d}{FAST_ACTION_TOKEN_SUFFIX}"
        for index in range(config.vocab_size)
    ]


def fast_special_tokens(
    config: OfficialFastActionTokenizerConfig = DEFAULT_OFFICIAL_FAST_ACTION_TOKENIZER_CONFIG,
) -> List[str]:
    config.validate()
    return [
        FAST_ACTION_TASK_TOKEN,
        FAST_ACTION_START_TOKEN,
        FAST_ACTION_END_TOKEN,
    ]


def action_special_tokens(
    config: OfficialFastActionTokenizerConfig = DEFAULT_OFFICIAL_FAST_ACTION_TOKENIZER_CONFIG,
) -> List[str]:
    return fast_special_tokens(config)


def ensure_fast_action_tokenizer_tokens(
    tokenizer,
    *,
    config: OfficialFastActionTokenizerConfig = DEFAULT_OFFICIAL_FAST_ACTION_TOKENIZER_CONFIG,
) -> Dict[str, Any]:
    """Register FAST markers while reusing pretrained vocabulary rows for codes."""

    config.validate()
    expected_marker_ids = {
        FAST_ACTION_TASK_TOKEN: FAST_ACTION_TASK_TOKEN_ID,
        FAST_ACTION_START_TOKEN: FAST_ACTION_START_TOKEN_ID,
        FAST_ACTION_END_TOKEN: FAST_ACTION_END_TOKEN_ID,
    }
    vocab = tokenizer.get_vocab()
    mismatches = {
        token: (vocab.get(token), expected_id)
        for token, expected_id in expected_marker_ids.items()
        if vocab.get(token) != expected_id
    }
    if mismatches:
        raise RuntimeError(
            "FAST requires exact existing VLM marker IDs; "
            f"mismatches={mismatches}."
        )
    original_size = len(tokenizer)
    tokens = list(expected_marker_ids)
    try:
        added_count = tokenizer.add_special_tokens(
            {"additional_special_tokens": tokens},
            replace_additional_special_tokens=False,
        )
    except TypeError:
        existing = list(getattr(tokenizer, "additional_special_tokens", []))
        merged = list(dict.fromkeys([*existing, *tokens]))
        added_count = tokenizer.add_special_tokens(
            {"additional_special_tokens": merged}
        )
    if int(added_count) != 0 or len(tokenizer) != original_size:
        raise RuntimeError(
            "FAST marker registration must not expand the tokenizer: "
            f"added_count={int(added_count)}, size={original_size}->{len(tokenizer)}."
        )
    for token, expected_id in expected_marker_ids.items():
        actual_id = tokenizer.convert_tokens_to_ids(token)
        encoded = tokenizer(token, add_special_tokens=False)["input_ids"]
        if int(actual_id) != expected_id or list(encoded) != [expected_id]:
            raise RuntimeError(
                "FAST marker is not atomic at its required VLM ID: "
                f"{token} expected={expected_id}, converted={actual_id}, "
                f"encoded={encoded}."
            )

    action_token_ids = list(
        range(
            FAST_ACTION_TOKEN_ID_OFFSET,
            FAST_ACTION_TOKEN_ID_OFFSET + int(config.vocab_size),
        )
    )
    vocab_ids = {int(token_id) for token_id in vocab.values()}
    missing_action_ids = [
        token_id for token_id in action_token_ids if token_id not in vocab_ids
    ]
    if missing_action_ids:
        raise RuntimeError(
            "FAST pretrained vocabulary range is unavailable: expected every ID in "
            f"[{action_token_ids[0]}, {action_token_ids[-1]}], missing "
            f"{missing_action_ids[:8]}."
        )
    marker_token_ids = list(expected_marker_ids.values())
    if set(marker_token_ids).intersection(action_token_ids):
        raise RuntimeError("FAST markers overlap the pretrained FAST vocabulary range.")

    setattr(tokenizer, "_iflybot_fast_action_tokens_ready", True)
    return {
        "added_count": int(added_count),
        "token_count": len(tokens),
        "fast_token_count": len(tokens),
        "marker_token_count": len(tokens),
        "task_token_id": FAST_ACTION_TASK_TOKEN_ID,
        "start_token_id": FAST_ACTION_START_TOKEN_ID,
        "end_token_id": FAST_ACTION_END_TOKEN_ID,
        "action_token_id_offset": FAST_ACTION_TOKEN_ID_OFFSET,
        "action_token_id_start": action_token_ids[0],
        "action_token_id_end": action_token_ids[-1],
        "action_token_ids": action_token_ids,
        "token_ids": marker_token_ids,
        "trainable_token_ids": marker_token_ids,
        "metadata": fast_tokenizer_metadata(config),
    }


def ensure_action_tokenizer_tokens(
    tokenizer,
    *,
    config: OfficialFastActionTokenizerConfig = DEFAULT_OFFICIAL_FAST_ACTION_TOKENIZER_CONFIG,
) -> Dict[str, Any]:
    """Install the strict existing-VLM FAST token contract."""

    info = ensure_fast_action_tokenizer_tokens(tokenizer, config=config)
    setattr(tokenizer, "_iflybot_fast_action_tokens_ready", True)
    setattr(tokenizer, "_iflybot_action_tokens_ready", True)
    return info


def fast_tokenizer_metadata(
    config: OfficialFastActionTokenizerConfig = DEFAULT_OFFICIAL_FAST_ACTION_TOKENIZER_CONFIG,
) -> Dict[str, Any]:
    return official_fast_tokenizer_metadata(config)


def official_fast_tokenizer_metadata(
    config: OfficialFastActionTokenizerConfig = DEFAULT_OFFICIAL_FAST_ACTION_TOKENIZER_CONFIG,
) -> Dict[str, Any]:
    return {
        **asdict(config),
        "task_token": FAST_ACTION_TASK_TOKEN,
        "start_token": FAST_ACTION_START_TOKEN,
        "end_token": FAST_ACTION_END_TOKEN,
        "action_token_id_offset": FAST_ACTION_TOKEN_ID_OFFSET,
        "action_token_id_end": FAST_ACTION_TOKEN_ID_OFFSET + int(config.vocab_size) - 1,
        "raw_id_contract": "language_model_token_id = 100000 + official_FAST_raw_id",
        "input_action_layout": "[T=30, D=20], arms=[left 0:10, right 10:20], per-arm=[xyz3,rmat6d6,gripper1]",
        "processor_input_contract": "fixed_30x20_quantile_normalized",
        "mask_contract": "action masks are not applied to the FAST processor input; they remain available for flow loss only.",
    }


def _as_float_tensor(value: Any, *, name: str) -> torch.Tensor:
    if torch.is_tensor(value):
        tensor = value.detach().clone().to(dtype=torch.float32, device="cpu")
    else:
        tensor = torch.as_tensor(value, dtype=torch.float32, device="cpu")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} contains NaN or Inf.")
    return tensor


def _as_bool_tensor(value: Any, *, name: str) -> torch.Tensor:
    if torch.is_tensor(value):
        return value.detach().clone().to(dtype=torch.bool, device="cpu")
    return torch.as_tensor(value, dtype=torch.bool, device="cpu")


def validate_fast_action_inputs(
    actions: Any,
    action_valid_mask: Any,
    arm_action_valid_mask: Any,
    *,
    config: FastActionTokenizerConfig = DEFAULT_FAST_ACTION_TOKENIZER_CONFIG,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    config.validate()
    actions_t = _as_float_tensor(actions, name="actions")
    action_mask_t = _as_bool_tensor(action_valid_mask, name="action_valid_mask")
    arm_mask_t = _as_bool_tensor(arm_action_valid_mask, name="arm_action_valid_mask")

    expected_action_shape = (config.action_chunk_size, config.action_dim)
    expected_arm_shape = (config.action_chunk_size, config.num_arms)
    if tuple(actions_t.shape) != expected_action_shape:
        raise ValueError(
            f"actions must have shape {expected_action_shape}, got {tuple(actions_t.shape)}"
        )
    if tuple(action_mask_t.shape) != expected_action_shape:
        raise ValueError(
            "action_valid_mask must match actions shape: "
            f"{tuple(action_mask_t.shape)} != {expected_action_shape}"
        )
    if tuple(arm_mask_t.shape) != expected_arm_shape:
        raise ValueError(
            f"arm_action_valid_mask must have shape {expected_arm_shape}, got {tuple(arm_mask_t.shape)}"
        )
    return actions_t, action_mask_t, arm_mask_t


def _expanded_arm_mask(
    arm_mask_t: torch.Tensor,
    *,
    config: OfficialFastActionTokenizerConfig,
) -> torch.Tensor:
    expanded = torch.zeros(
        (config.action_chunk_size, config.action_dim),
        dtype=torch.bool,
    )
    for arm_index in range(config.num_arms):
        start = arm_index * config.arm_dim
        end = start + config.arm_dim
        expanded[:, start:end] = arm_mask_t[:, arm_index : arm_index + 1]
    return expanded


def _select_official_fast_action_matrix(
    actions_t: torch.Tensor,
    action_mask_t: torch.Tensor,
    arm_mask_t: torch.Tensor,
    *,
    config: OfficialFastActionTokenizerConfig,
) -> Tuple[torch.Tensor, Tuple[int, ...]]:
    timestep_mask = arm_mask_t.any(dim=-1) & action_mask_t.any(dim=-1)
    if not bool(timestep_mask.any()):
        raise ValueError("official FAST encoding received no valid action timesteps.")

    expanded_arm_mask = _expanded_arm_mask(arm_mask_t, config=config)
    dim_masks = action_mask_t & expanded_arm_mask
    valid_dim_masks = dim_masks[timestep_mask]
    reference = valid_dim_masks[0]
    if not bool(reference.any()):
        raise ValueError("official FAST encoding received no valid action dimensions.")
    if not torch.equal(valid_dim_masks, reference.expand_as(valid_dim_masks)):
        raise ValueError(
            "official FAST encoding requires a stable valid action dimension set "
            "within one action chunk. This prevents padded arms from being encoded "
            "as real action semantics."
        )
    valid_dim_indices = tuple(int(index) for index in reference.nonzero(as_tuple=True)[0].tolist())
    matrix = actions_t[timestep_mask][:, reference]
    return matrix, valid_dim_indices


def _normalization_stats(raw: torch.Tensor, normalized: torch.Tensor, mode: str) -> Dict[str, Any]:
    raw_f = raw.detach().float()
    norm_f = normalized.detach().float()
    clipped = (raw_f < -1.0) | (raw_f > 1.0)
    return {
        "mode": mode,
        "raw_min": float(raw_f.min().item()),
        "raw_max": float(raw_f.max().item()),
        "raw_mean": float(raw_f.mean().item()),
        "raw_std": float(raw_f.std(unbiased=False).item()) if raw_f.numel() > 1 else 0.0,
        "normalized_min": float(norm_f.min().item()),
        "normalized_max": float(norm_f.max().item()),
        "normalized_mean": float(norm_f.mean().item()),
        "normalized_std": float(norm_f.std(unbiased=False).item()) if norm_f.numel() > 1 else 0.0,
        "clipped_count": int(clipped.sum().item()) if mode == "clip_unit" else 0,
        "clipped_fraction": (
            float(clipped.float().mean().item())
            if mode == "clip_unit" and raw_f.numel() > 0
            else 0.0
        ),
    }


def normalize_for_official_fast(
    values: torch.Tensor,
    *,
    mode: str = "none",
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    if mode != "none":
        raise ValueError(
            "Official FAST must receive the upstream quantile-normalized matrix "
            "without additional clipping."
        )
    normalized = values.clone()
    return normalized, _normalization_stats(values, normalized, mode)


def _token_distribution(token_ids: torch.Tensor, vocab_size: int) -> Dict[str, Any]:
    if token_ids.numel() == 0:
        return {
            "num_tokens": 0,
            "num_unique_tokens": 0,
            "min_token_id": None,
            "max_token_id": None,
            "top_tokens": [],
        }
    ids = token_ids.detach().cpu().to(dtype=torch.long)
    counts = torch.bincount(ids, minlength=int(vocab_size))
    nonzero = counts.nonzero(as_tuple=True)[0]
    top_counts, top_indices = torch.topk(counts, k=min(8, int(nonzero.numel())))
    return {
        "num_tokens": int(ids.numel()),
        "num_unique_tokens": int(nonzero.numel()),
        "min_token_id": int(ids.min().item()),
        "max_token_id": int(ids.max().item()),
        "top_tokens": [
            {"token_id": int(index.item()), "count": int(count.item())}
            for count, index in zip(top_counts, top_indices)
            if int(count.item()) > 0
        ],
    }


class OfficialFastActionTokenizer:
    """Adapter around physical-intelligence/fast for canonical robot actions."""

    def __init__(
        self,
        *,
        processor: Any,
        config: OfficialFastActionTokenizerConfig = DEFAULT_OFFICIAL_FAST_ACTION_TOKENIZER_CONFIG,
    ) -> None:
        config.validate()
        self.processor = processor
        self.config = config
        processor_vocab_size = getattr(processor, "vocab_size", None)
        if processor_vocab_size is not None and int(processor_vocab_size) != int(config.vocab_size):
            raise ValueError(
                "official FAST processor vocab_size mismatch: "
                f"{processor_vocab_size} != {config.vocab_size}"
            )

    @classmethod
    def from_pretrained(
        cls,
        tokenizer_path: str = DEFAULT_OFFICIAL_FAST_TOKENIZER_PATH,
        *,
        normalization_mode: str = "none",
        action_chunk_size: int = 30,
        action_dim: int = 20,
        arm_dim: int = 10,
        num_arms: int = 2,
        vocab_size: int = 2048,
    ) -> "OfficialFastActionTokenizer":
        config = OfficialFastActionTokenizerConfig(
            tokenizer_path=str(tokenizer_path),
            normalization_mode=normalization_mode,
            action_chunk_size=int(action_chunk_size),
            action_dim=int(action_dim),
            arm_dim=int(arm_dim),
            num_arms=int(num_arms),
            vocab_size=int(vocab_size),
        )
        processor = load_official_fast_processor(str(tokenizer_path))
        return cls(processor=processor, config=config)

    def encode(
        self,
        actions: Any,
    ) -> OfficialFastEncoding:
        actions_t = _as_float_tensor(actions, name="actions")
        expected_action_shape = (self.config.action_chunk_size, self.config.action_dim)
        if tuple(actions_t.shape) != expected_action_shape:
            raise ValueError(
                f"actions must have shape {expected_action_shape}, got {tuple(actions_t.shape)}"
            )
        normalized, stats = normalize_for_official_fast(
            actions_t,
            mode=self.config.normalization_mode,
        )
        token_lists = self.processor(normalized.unsqueeze(0).numpy().astype(np.float32))
        if len(token_lists) != 1:
            raise RuntimeError(
                "official FAST processor returned an unexpected batch size: "
                f"{len(token_lists)}"
            )
        token_ids = torch.as_tensor(token_lists[0], dtype=torch.long)
        if token_ids.numel() == 0:
            raise ValueError("official FAST processor produced zero tokens.")
        if token_ids.min().item() < 0 or token_ids.max().item() >= self.config.vocab_size:
            raise ValueError(
                "official FAST token id out of configured vocab range: "
                f"min={int(token_ids.min().item())}, max={int(token_ids.max().item())}, "
                f"vocab_size={self.config.vocab_size}"
            )

        reconstruction = self.processor.decode(
            [token_ids.tolist()],
            time_horizon=int(normalized.shape[0]),
            action_dim=int(normalized.shape[1]),
        )[0]
        reconstruction_t = torch.as_tensor(reconstruction, dtype=torch.float32)
        error = reconstruction_t - normalized
        decode_error = {
            "mae": float(error.abs().mean().item()),
            "rmse": float(torch.sqrt(torch.mean(error.pow(2))).item()),
            "max_abs": float(error.abs().max().item()),
        }
        return OfficialFastEncoding(
            token_ids=token_ids,
            valid_action_shape=(int(normalized.shape[0]), int(normalized.shape[1])),
            valid_dim_indices=tuple(range(self.config.action_dim)),
            normalization_stats=stats,
            token_distribution=_token_distribution(token_ids, self.config.vocab_size),
            decode_reconstruction_error=decode_error,
            tokenizer_metadata=official_fast_tokenizer_metadata(self.config),
        )


def scalar_values_to_fast_bins(
    values: torch.Tensor,
    *,
    config: FastActionTokenizerConfig = DEFAULT_FAST_ACTION_TOKENIZER_CONFIG,
) -> torch.Tensor:
    config.validate()
    clipped = values.clamp(config.min_value, config.max_value)
    normalized = (clipped - config.min_value) / (config.max_value - config.min_value)
    bins = torch.round(normalized * (config.vocab_size - 1)).to(dtype=torch.long)
    return bins.clamp(0, config.vocab_size - 1)


def encode_fast_action(
    actions: Any,
    action_valid_mask: Any,
    arm_action_valid_mask: Any,
    *,
    config: FastActionTokenizerConfig = DEFAULT_FAST_ACTION_TOKENIZER_CONFIG,
) -> torch.Tensor:
    """Encode canonical [30, 20] actions as reproducible FAST-style token indices.

    The output token ids are local FAST-bin ids in [0, vocab_size). They are not
    model tokenizer ids until mapped through special tokens by the collator.
    """

    actions_t, action_mask_t, arm_mask_t = validate_fast_action_inputs(
        actions,
        action_valid_mask,
        arm_action_valid_mask,
        config=config,
    )

    token_ids: List[int] = []
    for timestep in range(config.action_chunk_size):
        for arm_index in range(config.num_arms):
            if not bool(arm_mask_t[timestep, arm_index]):
                continue
            start = arm_index * config.arm_dim
            end = start + config.arm_dim
            dim_mask = action_mask_t[timestep, start:end]
            if not bool(dim_mask.any()):
                continue
            values = actions_t[timestep, start:end][dim_mask]
            token_ids.extend(
                int(token_id)
                for token_id in scalar_values_to_fast_bins(values, config=config).tolist()
            )
    return torch.tensor(token_ids, dtype=torch.long)


def encode_fast_action_strings(
    actions: Any,
    action_valid_mask: Any,
    arm_action_valid_mask: Any,
    *,
    config: FastActionTokenizerConfig = DEFAULT_FAST_ACTION_TOKENIZER_CONFIG,
) -> List[str]:
    return [
        f"{FAST_ACTION_TOKEN_PREFIX}{int(token_id):04d}{FAST_ACTION_TOKEN_SUFFIX}"
        for token_id in encode_fast_action(
            actions,
            action_valid_mask,
            arm_action_valid_mask,
            config=config,
        ).tolist()
    ]
