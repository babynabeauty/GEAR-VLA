"""Load the frozen dual-frame LAPA encoder for latent-action targets."""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Mapping

import numpy as np
import torch
from PIL import Image
from safetensors import safe_open
from torch import nn

from gear_vla.models.action_tokenizer.latent_action_tokenizer import LatentActionTokenConfig

from .model import LatentActionQuantization

LAPA_DUAL_CHECKPOINT_FORMAT = "lapa-dual-lightning-v1"
_ENCODER_FORMAT = "lapa-dual-encoder-v1"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tensor_hash(tensor: torch.Tensor) -> str:
    value = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tuple(value.shape)).encode("utf-8"))
    digest.update(str(value.dtype).encode("utf-8"))
    digest.update(value.numpy().tobytes())
    return digest.hexdigest()


class LapaDualTokenizer(nn.Module):
    """Frozen LAPA encoder/NSVQ exposing the existing ``extract_ids`` interface."""

    config = LatentActionTokenConfig(
        codec="lapa_dual",
        codebook_size=32,
        codebook_groups=1,
        codebook_size_per_group=32,
        fps=5.0,
        frame_count=2,
        codes_per_transition=8,
        frame_stride=4,
    )

    def __init__(
        self,
        *,
        checkpoint_path: Path,
        payload: Mapping[str, Any],
    ) -> None:
        super().__init__()
        state_dict = payload.get("state_dict")
        if not isinstance(state_dict, Mapping):
            raise ValueError("LAPA dual checkpoint is missing state_dict.")
        encoder_only = payload.get("format") == _ENCODER_FORMAT
        if encoder_only:
            weights = state_dict
        else:
            weights = {
                str(name).removeprefix("lam."): value
                for name, value in state_dict.items()
                if str(name).startswith("lam.")
            }
        codebooks = weights.get("vq.codebooks")
        if not torch.is_tensor(codebooks) or tuple(codebooks.shape) != (32, 32):
            raise ValueError(
                "LAPA dual checkpoint requires a codebook with shape [32, 32]."
            )
        global_step = int(payload.get("global_step", 0))
        if global_step <= 0:
            raise ValueError("LAPA dual checkpoint requires global_step > 0.")

        with torch.device("meta"):
            model = LatentActionQuantization(
                dim=1024,
                quant_dim=32,
                codebook_size=32,
                image_size=224,
                patch_size=32,
                spatial_depth=8,
                temporal_depth=8,
                dim_head=64,
                heads=16,
                code_seq_len=8,
                device="meta",
            )
        # Lightning checkpoints include the reconstruction decoder. Validate those
        # weights against the full model before dropping the decoder for inference.
        if not encoder_only:
            incompatible = model.load_state_dict(weights, strict=False, assign=True)
            missing = [k for k in incompatible.missing_keys if k != "vq.codebooks_used"]
            if missing or incompatible.unexpected_keys:
                raise RuntimeError(
                    "LAPA dual checkpoint does not match LatentActionQuantization: "
                    f"missing={missing[:8]}, unexpected={incompatible.unexpected_keys[:8]}"
                )
        model.dec_spatial_transformer = None
        model.to_pixels_first_frame = None
        if encoder_only:
            model.load_state_dict(weights, strict=True, assign=True)
        model.vq.codebooks_used = torch.zeros(32, dtype=torch.int32)
        self.model = model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

        self.metadata = {
            "format": _ENCODER_FORMAT if encoder_only else LAPA_DUAL_CHECKPOINT_FORMAT,
            "codec": self.config.codec,
            "global_step": global_step,
            "artifact_hash": _sha256_file(checkpoint_path),
            "codebook_hash": _tensor_hash(codebooks),
            "source_codebook_size": 32,
            "source_code_seq_len": 8,
            "fps": self.config.fps,
            "frame_count": self.config.frame_count,
            "frame_stride": self.config.frame_stride,
            "transitions_per_window": self.config.transitions_per_window,
            "codes_per_transition": self.config.codes_per_transition,
            "raw_codebook_size": self.config.codebook_size,
            "codebook": {
                "groups": self.config.codebook_groups,
                "size_per_group": self.config.codebook_size_per_group,
            },
            "input_resolution": 224,
            "resize_policy": "pil_bicubic_uint8_v1",
            "frame_selection": [0, 4],
        }

    @torch.inference_mode()
    def extract_ids(
        self,
        videos: torch.Tensor,
        *,
        frame_valid_mask: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        if videos.ndim != 5 or tuple(videos.shape[1:3]) != (2, 3):
            raise ValueError(
                "LAPA dual videos must have shape [B, 2, 3, H, W], got "
                f"{tuple(videos.shape)}"
            )
        batch_size = videos.shape[0]
        frames = _resize_lapa_frames(videos)
        ids = self.model.inference(
            frames.permute(0, 2, 1, 3, 4).contiguous(),
            return_only_codebook_ids=True,
        ).to(dtype=torch.long)
        if tuple(ids.shape) != (batch_size, 8):
            raise RuntimeError(
                f"LAPA dual tokenizer returned {tuple(ids.shape)}, expected [{batch_size}, 8]."
            )
        if ids.numel() and (int(ids.min()) < 0 or int(ids.max()) >= 32):
            raise RuntimeError("LAPA dual tokenizer returned an ID outside [0, 32).")
        if frame_valid_mask is None:
            valid = torch.ones((batch_size, 2), dtype=torch.bool, device=ids.device)
        else:
            valid = frame_valid_mask.to(device=ids.device, dtype=torch.bool)
            if tuple(valid.shape) != (batch_size, 2):
                raise ValueError("LAPA dual frame_valid_mask must have shape [B, 2].")
        id_mask = valid.all(dim=1, keepdim=True).expand(-1, 8)
        return {
            "latent_action_ids": ids.reshape(batch_size, 1, 8),
            "latent_action_id_mask": id_mask.reshape(batch_size, 1, 8),
        }


def _resize_lapa_frames(videos: torch.Tensor) -> torch.Tensor:
    """Apply the reference PIL uint8+BICUBIC preprocessing before LAPA."""

    if videos.ndim != 5 or tuple(videos.shape[1:3]) != (2, 3):
        raise ValueError(
            "LAPA dual videos must have shape [B, 2, 3, H, W], got "
            f"{tuple(videos.shape)}"
        )
    device = videos.device
    values = videos.detach().to(device="cpu", dtype=torch.float32)
    if values.numel() and float(values.max()) > 1.0:
        values = values / 255.0
    values = (values.clamp(0.0, 1.0) * 255.0).round().to(dtype=torch.uint8)
    resized: list[np.ndarray] = []
    for batch_index in range(values.shape[0]):
        batch_frames: list[np.ndarray] = []
        for frame_index in range(values.shape[1]):
            image = values[batch_index, frame_index].permute(1, 2, 0).numpy()
            image = np.asarray(
                Image.fromarray(image).resize(
                    (224, 224),
                    Image.Resampling.BICUBIC,
                ),
                dtype=np.uint8,
            )
            batch_frames.append(image)
        resized.append(np.stack(batch_frames, axis=0))
    output = torch.from_numpy(np.stack(resized, axis=0)).permute(0, 1, 4, 2, 3)
    return (output.to(dtype=torch.float32) / 255.0).to(device=device)


def load_lapa_dual_tokenizer(
    path: str | Path,
    *,
    payload: Mapping[str, Any] | None = None,
) -> LapaDualTokenizer:
    checkpoint_path = Path(path)
    if payload is None and checkpoint_path.suffix == ".safetensors":
        with safe_open(checkpoint_path, framework="pt", device="cpu") as reader:
            header = reader.metadata() or {}
            if header.get("format") != _ENCODER_FORMAT:
                raise ValueError(f"Expected a {_ENCODER_FORMAT} Safetensors file.")
            payload = {
                "format": _ENCODER_FORMAT,
                "global_step": header.get("global_step", 0),
                "state_dict": {name: reader.get_tensor(name) for name in reader.keys()},
            }
    elif payload is None:
        payload = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
    if not isinstance(payload, Mapping):
        raise ValueError("LAPA dual checkpoint must contain a mapping payload.")
    return LapaDualTokenizer(checkpoint_path=checkpoint_path, payload=payload)


__all__ = ("LapaDualTokenizer", "load_lapa_dual_tokenizer")
