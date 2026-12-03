from __future__ import annotations

from collections import OrderedDict
from types import SimpleNamespace
from typing import Any, Mapping

import torch
from torch import nn

from gear_vla.shared.types import Observation, TrainingTargets

from .action_expert import DiT
from .conditioning import ActionConditioner, EncodedContext
from .flow_matching import FlowMatchingMixin
from .gear_vla_config import GearVLAConfig
from .iflybot_vlm.loader import InternVLVGGTBackboneAdapter
from .losses import compute_token_losses, weighted_token_loss
from .model import ActionPrediction, GearVLAModel
from .state_projector import GearStateProjector


class _EmbodimentModules(nn.Module):
    def __init__(self, state_projector: GearStateProjector | None) -> None:
        super().__init__()
        self.state_projector = state_projector


class _ActionModules(nn.Module):
    def __init__(self, expert: nn.Module) -> None:
        super().__init__()
        self.expert = expert


class GearVLA(
    FlowMatchingMixin,
    GearVLAModel,
):
    """Expanded VLM, state projector, and Flow DiT behind one public API."""

    def __init__(
        self,
        *,
        config: GearVLAConfig,
        backbone_adapter: InternVLVGGTBackboneAdapter,
        backbone: nn.Module,
        state_projector: GearStateProjector | None,
        action_expert: nn.Module,
    ) -> None:
        super().__init__()
        self.config = config
        self.backbone_adapter = backbone_adapter
        self.backbone = backbone
        self.embodiment = _EmbodimentModules(state_projector)
        self.action = _ActionModules(action_expert)
        self.tokenizer = backbone_adapter.get_tokenizer()
        self.conditioner = ActionConditioner(
            config=config,
            backbone_adapter=backbone_adapter,
            state_projector=state_projector,
            tokenizer=self.tokenizer,
        )

    @property
    def state_projector(self) -> GearStateProjector | None:
        return self.embodiment.state_projector

    @property
    def action_expert(self) -> nn.Module:
        return self.action.expert

    def get_checkpoint_weights(
        self,
        state_dict: Mapping[str, torch.Tensor] | None = None,
    ) -> dict[str, Mapping[str, torch.Tensor]]:
        flat_state = self.state_dict() if state_dict is None else state_dict
        prefixes = {
            "vlm": "backbone.",
            "action_head": "action.expert.",
            "state_projector": "embodiment.state_projector.",
        }
        sections = {name: OrderedDict() for name in prefixes}
        for parameter_name, value in flat_state.items():
            matches = [
                (section, prefix)
                for section, prefix in prefixes.items()
                if parameter_name.startswith(prefix)
            ]
            if len(matches) != 1:
                raise ValueError(
                    f"Model parameter has no checkpoint section: {parameter_name}"
                )
            section, prefix = matches[0]
            sections[section][parameter_name.removeprefix(prefix)] = value
        return sections

    def load_checkpoint_weights(
        self,
        state: Mapping[str, Mapping[str, torch.Tensor]],
    ) -> None:
        if self.state_projector is None:
            raise ValueError("VLA checkpoint loading requires a state projector.")
        self.backbone.load_state_dict(state["vlm"], strict=True)
        self.action_expert.load_state_dict(state["action_head"], strict=True)
        missing, _ = self.state_projector.load_state_dict(
            state["state_projector"],
            strict=False,
        )
        if missing:
            raise ValueError(
                "VLA checkpoint state_projector is missing model weights: "
                f"{missing[:5]}."
            )

    @staticmethod
    def _model_output_value(output: Any, name: str) -> Any:
        if isinstance(output, Mapping):
            return output[name]
        return getattr(output, name)

    def _payload(
        self,
        observation: Observation,
        targets: TrainingTargets | None = None,
    ) -> dict[str, Any]:
        observation.validate()
        payload = dict(observation.model_inputs)
        required = {
            "pixel_values",
            "vggt_images",
        }
        missing = sorted(required.difference(payload))
        if missing:
            raise KeyError(
                "gear_vla_vlm observations require transformed vision fields: "
                f"{missing}."
            )
        state_valid_mask = observation.state_valid_mask
        if state_valid_mask is None:
            state_valid_mask = torch.ones_like(
                observation.state,
                dtype=torch.bool,
            )
        state = observation.state.masked_fill(~state_valid_mask, 0.0)
        payload.update(
            {
                "input_ids": observation.tokenized_prompt,
                "attention_mask": observation.prompt_mask,
                "state_projector_inputs": state,
                "proprios": state[..., : self.config.state_dim],
                "proprio_valid_mask": state_valid_mask[..., : self.config.state_dim],
                "projector_state_valid_mask": state_valid_mask,
                "state_projector_ids": observation.state_projector_id,
            }
        )
        if targets is not None:
            targets.validate()
            payload["actions"] = targets.actions
            payload["action_valid_mask"] = targets.action_mask
            if targets.language_labels is not None:
                payload["labels"] = targets.language_labels
            if targets.fast_token_ids is not None:
                payload["fast_action_token_ids"] = targets.fast_token_ids
            if targets.latent_action_ids is not None:
                payload["latent_action_ids"] = targets.latent_action_ids
            if targets.latent_action_mask is not None:
                payload["latent_action_id_mask"] = targets.latent_action_mask
        return payload

    def _token_objective(
        self,
        payload: Mapping[str, Any],
        model_output: Any,
        *,
        include_diagnostics: bool,
    ) -> dict[str, torch.Tensor]:
        labels = payload.get("labels")
        if labels is None:
            parameter = next(self.parameters())
            zero = parameter.sum() * 0.0
            return {
                "vlm_loss": zero,
                "text_ce_loss": zero,
                "text_token_count": zero,
                "text_token_accuracy": zero,
                "fast_ce_loss": zero,
                "fast_token_count": zero,
                "fast_token_accuracy": zero,
                "latent_action_ce_loss": zero,
                "latent_action_token_count": zero,
                "latent_action_token_accuracy": zero,
            }
        return compute_token_losses(
            logits=self._model_output_value(model_output, "logits"),
            labels=labels,
            fast_token_mask=payload.get("fast_token_label_mask"),
            latent_action_token_mask=payload.get(
                "latent_action_id_token_label_mask"
            ),
            include_accuracy=include_diagnostics,
        )

    @staticmethod
    def _rms(value: torch.Tensor) -> torch.Tensor:
        return value.detach().float().square().mean().sqrt()

    def _training_diagnostics(
        self,
        *,
        payload: Mapping[str, Any],
        context: EncodedContext,
        token_metrics: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        keys = context.keys
        values = context.values
        key_norm = self._rms(keys)
        value_norm = self._rms(values)
        metrics = {
            "stage1/latent_action_k_norm": key_norm,
            "stage1/latent_action_v_norm": value_norm,
            "stage1/latent_action_kv_norm": (
                (key_norm.square() + value_norm.square()) / 2.0
            ).sqrt(),
            "stage2/condition_kv_norm": (
                (key_norm.square() + value_norm.square()) / 2.0
            ).sqrt(),
        }
        if payload.get("fast_token_label_mask") is not None:
            metrics.update(
                {
                    "stage1/fast_token_accuracy": token_metrics[
                        "fast_token_accuracy"
                    ].detach(),
                    "stage1/valid_fast_tokens": token_metrics[
                        "fast_token_count"
                    ].detach(),
                }
            )
        if payload.get("latent_action_id_token_label_mask") is not None:
            metrics.update(
                {
                    "stage1/latent_action_token_accuracy": token_metrics[
                        "latent_action_token_accuracy"
                    ].detach(),
                    "stage1/valid_latent_tokens": token_metrics[
                        "latent_action_token_count"
                    ].detach(),
                }
            )
        state_embeddings = self.conditioner.last_state_embeddings
        if state_embeddings is not None:
            metrics["stage1/state_feature_norm"] = self._rms(state_embeddings)
            metrics["stage1/state_context_count"] = torch.tensor(
                float(state_embeddings.shape[1]),
                device=state_embeddings.device,
            )
        elif payload.get("state_context_mask") is not None:
            metrics["stage1/state_context_count"] = (
                payload["state_context_mask"].detach().float().sum(dim=1).mean()
            )

        diagnostics = getattr(self, "_last_action_expert_diagnostics", None)
        if diagnostics:
            timestep = diagnostics["tau"].float()
            metrics.update(
                {
                    "stage2/flow_timestep_mean": timestep.mean(),
                    "stage2/flow_timestep_std": timestep.std(unbiased=False),
                    "stage2/noise_norm": self._rms(diagnostics["noise"]),
                    "stage2/target_velocity_norm": self._rms(
                        diagnostics["target_velocity"]
                    ),
                    "stage2/predicted_velocity_norm": self._rms(
                        diagnostics["predicted_velocity"]
                    ),
                    "stage2/action_target_norm": self._rms(
                        diagnostics["action_target"]
                    ),
                    "stage2/action_mask_ratio": diagnostics["action_mask"]
                    .float()
                    .mean(),
                }
            )
        return metrics

    def compute_loss(
        self,
        observation: Observation,
        targets: TrainingTargets,
    ) -> dict[str, torch.Tensor]:
        self._last_action_expert_diagnostics = None
        self.conditioner.last_state_embeddings = None
        payload = self._payload(observation, targets)
        context = self.conditioner.encode(
            payload,
            training=self.training,
            plan=self.config.execution,
        )
        diagnostics_enabled = getattr(self, "_diagnostics_enabled", False)
        token_losses = self._token_objective(
            payload,
            context.model_output,
            include_diagnostics=diagnostics_enabled,
        )
        objective = self.config.objective
        token_loss = weighted_token_loss(
            token_losses,
            text_weight=objective.text_ce_weight,
            fast_weight=objective.fast_ce_weight,
            latent_action_weight=objective.latent_action_ce_weight,
        )
        action_objective = token_loss.new_zeros(())
        flow_matching_loss = token_loss.new_zeros(())
        rotation_aux_loss = token_loss.new_zeros(())
        if self.config.execution.run_action_expert:
            _, action_objective = self.compute_flow_loss(
                payload,
                context.keys,
                context.values,
                training=self.training,
            )
            flow_matching_loss = self._last_flow_matching_loss
            rotation_aux_loss = self._last_rotation_aux_loss
        total = token_loss + action_objective * objective.flow_matching_weight
        return {
            "loss": total,
            "text_ce_loss": token_losses["text_ce_loss"],
            "fast_ce_loss": token_losses["fast_ce_loss"],
            "latent_action_ce_loss": token_losses["latent_action_ce_loss"],
            "flow_loss": flow_matching_loss,
            "rotation_aux_loss": rotation_aux_loss,
            **(
                self._training_diagnostics(
                    payload=payload,
                    context=context,
                    token_metrics=token_losses,
                )
                if diagnostics_enabled
                else {}
            ),
        }

    @torch.no_grad()
    def sample_actions(
        self,
        observation: Observation,
        *,
        noise: torch.Tensor | None = None,
        num_steps: int | None = None,
    ) -> ActionPrediction:
        if not self.config.execution.run_action_expert:
            raise RuntimeError("This model configuration has no active action expert.")
        parameter = next(self.parameters())
        actions = self._sample_flow_actions(
            self._payload(observation),
            device=parameter.device,
            bf16=parameter.dtype == torch.bfloat16,
            denoise_steps=num_steps or 5,
            noise=noise,
        )
        return ActionPrediction(actions=actions)


def create_gear_vla_model(
    config: GearVLAConfig,
    *,
    torch_dtype: torch.dtype | None = None,
) -> GearVLA:
    config.validate()
    adapter = InternVLVGGTBackboneAdapter(
        model_path=str(config.base_model_path),
        torch_dtype=torch_dtype,
        enable_fast_action_tokens=config.enable_fast_action_tokens,
        enable_gear_vq_action_tokens=config.enable_latent_action_tokens,
        gear_vq_action_token_config=config.latent_action_tokens,
        enable_gradient_checkpointing=config.gradient_checkpointing,
    )
    backbone = adapter.load_model()
    expert_config = SimpleNamespace(
        hidden_size=config.action_expert_hidden_size,
        action_dim=config.action_dim,
        proprio_dim=config.state_dim,
        num_heads=config.action_expert_num_heads,
        gated=config.action_expert_gated,
        dropout=config.action_expert_dropout,
    )
    action_expert = DiT(
        cfg=expert_config,
        num_layers=config.action_expert_num_layers or adapter.get_num_layers(),
        llm_emb_dim=adapter.get_kv_projection_dim(),
        domain_aware=config.domain_aware,
    )
    state_projector = None
    if config.state_projector_enabled:
        state_projector = GearStateProjector(
            input_dim=config.state_projector_input_dim,
            hidden_dim=config.state_projector_hidden_dim,
            projector_names=config.state_projector_names,
            latent_hidden_dim=adapter.get_language_hidden_dim(),
        )
    model = GearVLA(
        config=config,
        backbone_adapter=adapter,
        backbone=backbone,
        state_projector=state_projector,
        action_expert=action_expert,
    )
    if torch_dtype is not None:
        model.to(dtype=torch_dtype)
    return model


# Keep explicit imports from early releases working.
create_iflybot_model = create_gear_vla_model

__all__ = ["GearVLA", "create_gear_vla_model"]
