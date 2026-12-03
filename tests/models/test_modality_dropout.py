from __future__ import annotations

import copy
from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from torch import nn
from transformers import Qwen2Config, Qwen2ForCausalLM

from gear_vla.models.action_expert import DiT
from gear_vla.models.action_tokenizer.latent_action_tokenizer import (
    LatentActionTokenConfig,
)
from gear_vla.models.conditioning import ActionConditioner
from gear_vla.models.gear_vla_config import ExecutionPlan, GearVLAConfig
from gear_vla.models.iflybot_vlm import token_spans
from gear_vla.models.iflybot_vlm.modeling.attention import (
    POST_SOFTMAX_ATTENTION_IMPLEMENTATION,
)
from gear_vla.models.state_projector import GearStateProjector


class _TinyBackboneAdapter:
    """Real causal attention with small, differentiable visual inputs."""

    gear_vq_tokenizer_info = {"start_token_id": 90, "end_token_id": 99}

    def __init__(self) -> None:
        config = Qwen2Config(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=3,
            num_attention_heads=4,
            num_key_value_heads=4,
            attention_dropout=0.0,
        )
        config._attn_implementation = POST_SOFTMAX_ATTENTION_IMPLEMENTATION
        self.model = SimpleNamespace(language_model=Qwen2ForCausalLM(config).eval())
        self.visual_projection = nn.Linear(3, 32)

    def unwrap_model(self):
        return self.model

    def forward(self, *, batch, labels, use_cache, extra_kwargs):
        del labels
        model = self.model.language_model
        embeddings = model.get_input_embeddings()(batch["input_ids"]).clone()
        batch_size = embeddings.shape[0]
        semantic = batch["pixel_values"].mean(dim=(-2, -1)).reshape(batch_size, 3, 3)
        geometry = batch["vggt_images"].mean(dim=(-2, -1))
        valid = batch["vggt_input_mask"][:, :, None]
        # Cross-view fusion deliberately lets wrist input reach the head view.
        geometry = (geometry * valid).sum(dim=1, keepdim=True) / valid.sum(dim=1, keepdim=True)
        embeddings[:, 1:4] = self.visual_projection(semantic + geometry)
        embeddings[:, 4:5] += extra_kwargs["state_context_embeddings"]
        return model(
            inputs_embeds=embeddings,
            attention_mask=batch["attention_mask"],
            use_cache=use_cache,
            gear_vla_attention_weight_gate=extra_kwargs.get("post_softmax_attention_weight_gate"),
        )


def _batch() -> dict:
    def span(positions, valid=None):
        positions = torch.tensor([positions] * 2, dtype=torch.long)
        mask = torch.ones_like(positions, dtype=torch.bool)
        if valid is not None:
            mask[:] = torch.tensor(valid)
        return {"positions": positions, "mask": mask}

    latent = span(list(range(8, 16)))
    state = span([4])
    result = {
        "input_ids": torch.tensor([[1, 2, 2, 2, 4, 5, 6, 90, 91, 92, 93, 94, 95, 96, 97, 98, 99, 0]] * 2),
        "attention_mask": torch.ones(2, 18, dtype=torch.bool),
        "labels": torch.full((2, 18), -100),
        "pixel_values": torch.rand(6, 3, 2, 2),
        "vggt_images": torch.rand(2, 3, 3, 2, 2),
        "camera_valid_mask": torch.tensor([[True, True, False]] * 2),
        "vggt_input_mask": torch.ones(2, 3, dtype=torch.bool),
        "state_projector_inputs": torch.randn(2, 1, 34),
        "state_context_positions": state["positions"],
        "state_context_mask": state["mask"],
        "latent_action_id_token_positions": latent["positions"],
        "latent_action_id_token_mask": latent["mask"],
        "proprios": torch.randn(2, 1, 20),
        "actions": torch.randn(2, 4, 20),
        "token_span_info": {
            "head_image": span([1]),
            "left_wrist_image": span([2, -1], [True, False]),
            "right_wrist_image": span([3, -1], [True, False]),
            "state": state,
            "latent_action": latent,
        },
    }
    result["attention_mask"][:, [3, 17]] = False
    # Match LIBERO's duplicated geometry input for its absent physical wrist.
    result["vggt_images"][:, 2] = result["vggt_images"][:, 1]
    return result


@pytest.fixture
def model_parts():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        config = GearVLAConfig(
            architecture="iflybot_vlm",
            execution=ExecutionPlan(run_action_expert=True, detach_action_condition=False),
            enable_latent_action_tokens=True,
            latent_action_tokens=LatentActionTokenConfig(frame_count=2, codes_per_transition=8),
            latent_action_kv_only=True,
            full_prompt_kv=True,
            full_kv_for_inference=True,
            modality_dropout_enabled=True,
        )
        projector = GearStateProjector(
            input_dim=34, hidden_dim=16, projector_names=("default",), latent_hidden_dim=32
        )
        # Real checkpoints have learned state projections; zero initialization
        # would conceal state leakage in this regression.
        for parameter in projector.parameters():
            nn.init.normal_(parameter, std=0.1)
        conditioner = ActionConditioner(
            config=config, backbone_adapter=_TinyBackboneAdapter(), state_projector=projector, tokenizer=None
        )
        expert = DiT(
            SimpleNamespace(hidden_size=32, num_heads=4, action_dim=20, proprio_dim=20, gated=False, dropout=0.0),
            num_layers=3,
            llm_emb_dim=32,
        ).eval()
        return config, conditioner, expert, _batch()


def _force_flags(monkeypatch, flags):
    def sample(*, batch_size, device, **kwargs):
        del kwargs
        assert batch_size == len(flags)
        return torch.tensor(flags, device=device, dtype=torch.bool)

    monkeypatch.setattr(token_spans, "_sample_dropout", sample)


@pytest.mark.parametrize("path", ["full_prompt", "latent_only", "legacy"])
@pytest.mark.parametrize("modality", ["wrist", "state", "both"])
def test_dropped_inputs_cannot_change_flow_predictions(monkeypatch, model_parts, path, modality) -> None:
    config, conditioner, expert, batch = model_parts
    config = replace(config, full_prompt_kv=path != "latent_only", latent_action_kv_only=path != "legacy")
    conditioner.config = config
    conditioner.spans.config = config
    drop_wrist = modality in {"wrist", "both"}
    drop_state = modality in {"state", "both"}
    _force_flags(monkeypatch, [[drop_wrist, drop_state], [False, False]])

    def predict(inputs):
        context = conditioner.encode(inputs, training=True, plan=config.execution)
        return expert(
            inputs["proprios"], inputs["actions"], torch.tensor([0.4, 0.8]), context.keys, context.values,
            modality_dropout_mask=conditioner.last_dropout_mask,
            vlm_kv_mask=conditioner.last_latent_kv_mask,
        )

    changed = copy.deepcopy(batch)
    if drop_wrist:
        changed["pixel_values"].reshape(2, 3, 3, 2, 2)[:, 1:] += 1.0
        changed["vggt_images"][:, 1:] += 1.0
    if drop_state:
        changed["state_projector_inputs"] += 2.0
        changed["proprios"] -= 2.0
    with torch.no_grad():
        before = predict(batch)
        after = predict(changed)
    torch.testing.assert_close(before[0], after[0], rtol=0, atol=0)
    assert not torch.allclose(before[1], after[1])
    assert torch.isfinite(after).all()

    # Backpropagation must also have no route to the dropped input, while
    # keeping a real learning signal for the other sample in the same batch.
    for field in ["pixel_values", "vggt_images", "state_projector_inputs", "proprios"]:
        batch[field].requires_grad_()
    output = predict(batch)
    fields = ["pixel_values", "vggt_images"] if drop_wrist else []
    fields += ["state_projector_inputs", "proprios"] if drop_state else []
    gradients = torch.autograd.grad(output.square().sum(), [batch[field] for field in fields])
    for field, gradient in zip(fields, gradients, strict=True):
        if field == "pixel_values":
            gradient = gradient.reshape(2, 3, 3, 2, 2)
        if field in {"pixel_values", "vggt_images"}:
            gradient = gradient[:, 1:]
        assert torch.count_nonzero(gradient[0]) == 0
        assert torch.count_nonzero(gradient[1]) > 0


@pytest.mark.parametrize("domain_aware", [False, True])
def test_direct_proprio_dropout_removes_softmax_dependency(domain_aware) -> None:
    torch.manual_seed(7)
    expert = DiT(
        SimpleNamespace(hidden_size=16, num_heads=2, action_dim=4, proprio_dim=3, gated=False, dropout=0.0),
        num_layers=3, llm_emb_dim=8, domain_aware=domain_aware,
    ).eval()
    proprios = torch.randn(2, 1, 3, requires_grad=True)
    kwargs = {
        "noisy_actions": torch.randn(2, 5, 4),
        "t": torch.tensor([0.4, 0.8]),
        "llm_key": torch.randn(3, 2, 6, 8),
        "llm_value": torch.randn(3, 2, 6, 8),
        "modality_dropout_mask": torch.tensor([[False, True], [False, False]]),
        "domain_id": torch.tensor([0, 1]) if domain_aware else None,
    }
    output = expert(proprios, **kwargs)
    changed = expert(proprios + 3, **kwargs)
    torch.testing.assert_close(output[0], changed[0], rtol=0, atol=0)
    assert not torch.allclose(output[1], changed[1])
    gradient = torch.autograd.grad(output.square().sum(), proprios)[0]
    assert torch.count_nonzero(gradient[0]) == 0
    assert torch.count_nonzero(gradient[1]) > 0


def test_dropout_blanks_both_wrist_copies_without_changing_camera_layout(monkeypatch, model_parts) -> None:
    _, conditioner, _, batch = model_parts
    original = copy.deepcopy(batch)
    _force_flags(monkeypatch, [[True, True], [False, False]])
    conditioned = conditioner.spans.apply_dropout(batch, training=True)
    assert conditioned["camera_valid_mask"] is batch["camera_valid_mask"]
    assert conditioned["vggt_input_mask"] is batch["vggt_input_mask"]
    assert torch.count_nonzero(conditioned["pixel_values"][1:3]) == 0
    assert torch.count_nonzero(conditioned["vggt_images"][0, 1:]) == 0
    torch.testing.assert_close(conditioned["pixel_values"][0], batch["pixel_values"][0])
    torch.testing.assert_close(conditioned["vggt_images"][0, 0], batch["vggt_images"][0, 0])
    assert not conditioned["attention_mask"][0, 2:5].any()
    assert conditioned["attention_mask"][0, 5:7].all()
    assert not conditioned["attention_mask"][:, -1].any()
    for field, value in batch.items():
        if torch.is_tensor(value):
            torch.testing.assert_close(value, original[field], rtol=0, atol=0)


@pytest.mark.parametrize("training,enabled", [(False, True), (True, False)])
def test_inference_and_disabled_dropout_leave_inputs_and_rng_unchanged(model_parts, training, enabled) -> None:
    config, conditioner, _, batch = model_parts
    conditioner.spans.config = replace(config, modality_dropout_enabled=enabled)
    conditioner.spans.last_dropout_mask = torch.ones(2, 2, dtype=torch.bool)
    rng_state = torch.random.get_rng_state()
    assert conditioner.spans.apply_dropout(batch, training=training) is batch
    assert conditioner.last_dropout_mask is None
    assert torch.equal(rng_state, torch.random.get_rng_state())


def test_keep_mode_matches_disabled_dropout(model_parts) -> None:
    config, conditioner, _, batch = model_parts
    config = replace(
        config, modality_dropout_keep_probability=1.0, modality_dropout_wrist_probability=0.0,
        modality_dropout_state_probability=0.0, modality_dropout_both_probability=0.0,
    )
    conditioner.spans.config = config
    with torch.no_grad():
        kept = conditioner.encode(batch, training=True, plan=config.execution)
        assert not conditioner.last_dropout_mask.any()
        conditioner.spans.config = replace(config, modality_dropout_enabled=False)
        disabled = conditioner.encode(batch, training=True, plan=config.execution)
    torch.testing.assert_close(kept.keys, disabled.keys, rtol=0, atol=0)
    torch.testing.assert_close(kept.values, disabled.values, rtol=0, atol=0)


def test_latent_span_fallback_never_masks_latent_ids_as_state(model_parts) -> None:
    _, conditioner, _, batch = model_parts
    del batch["token_span_info"]["state"]
    completed = conditioner.spans.ensure_action_spans(batch)
    assert completed["token_span_info"]["state"]["positions"].tolist() == [[4], [4]]
