from __future__ import annotations

from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from gear_vla.models.action_tokenizer.lapa import codec
from gear_vla.models.action_tokenizer.lapa.model import LatentActionQuantization


def test_released_encoder_preserves_lightning_targets(tmp_path: Path, monkeypatch) -> None:
    def small_model(*, device="cpu", **kwargs):
        kwargs.update(dim=32, spatial_depth=1, temporal_depth=1, dim_head=8, heads=4)
        return LatentActionQuantization(device=device, **kwargs)

    monkeypatch.setattr(codec, "LatentActionQuantization", small_model)
    original = small_model(
        quant_dim=32, codebook_size=32, image_size=224, patch_size=32, code_seq_len=8
    )
    legacy_path = tmp_path / "tokenizer.ckpt"
    torch.save(
        {"global_step": 10, "state_dict": {f"lam.{k}": v for k, v in original.state_dict().items()}},
        legacy_path,
    )
    legacy = codec.load_lapa_dual_tokenizer(legacy_path)
    public_path = tmp_path / "tokenizer.safetensors"
    weights = legacy.model.state_dict()
    header = {"format": "lapa-dual-encoder-v1", "global_step": "10"}
    save_file(weights, str(public_path), metadata=header)
    released = codec.load_lapa_dual_tokenizer(public_path)
    assert released.metadata["global_step"] == legacy.metadata["global_step"] == 10
    assert released.metadata["codebook_hash"] == legacy.metadata["codebook_hash"]

    frames = torch.randint(256, (1, 2, 3, 32, 32), generator=torch.Generator().manual_seed(5))
    before, after = legacy.extract_ids(frames), released.extract_ids(frames)
    assert after["latent_action_ids"].shape == (1, 1, 8)
    torch.testing.assert_close(after["latent_action_ids"], before["latent_action_ids"])
    torch.testing.assert_close(after["latent_action_id_mask"], before["latent_action_id_mask"])

    del weights["to_patch_emb_first_frame.2.weight"]
    incomplete = tmp_path / "incomplete.safetensors"
    save_file(weights, str(incomplete), metadata=header)
    with pytest.raises(RuntimeError, match="to_patch_emb_first_frame"):
        codec.load_lapa_dual_tokenizer(incomplete)


def test_lapa_rejects_an_unrelated_safetensors_file(tmp_path: Path) -> None:
    path = tmp_path / "model.safetensors"
    save_file({"weight": torch.ones(1)}, str(path), metadata={"format": "pt"})
    with pytest.raises(ValueError, match="lapa-dual-encoder-v1"):
        codec.load_lapa_dual_tokenizer(path)
