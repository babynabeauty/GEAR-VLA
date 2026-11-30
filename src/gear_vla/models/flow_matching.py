"""Flow-matching targets, loss, and action-head inputs."""

from __future__ import annotations

from contextlib import nullcontext
from typing import Any, Dict, Optional

import torch

from gear_vla.models.gear_vla_config import ExecutionPlan
from gear_vla.models.losses import rmat6d_to_rotation_matrix


def skewed_timestep_sample(num_samples: int, device: torch.device) -> torch.Tensor:
    normal = torch.randn((num_samples,), device=device)
    sigma = (normal * 1.2 - 1.2).exp()
    return torch.clip(1 / (1 + sigma), min=0.0001, max=1.0)


def sample_time(batch_size: int, device: torch.device) -> torch.Tensor:
    gamma1 = torch.rand((batch_size,), device=device).pow(1 / 1.5)
    gamma2 = torch.rand((batch_size,), device=device)
    time = gamma1 / (gamma1 + gamma2)
    return (time * 0.999 + 0.001).to(dtype=torch.float32, device=device)


def _reconstruct_clean_actions(
    noisy_actions: torch.Tensor,
    predicted_velocity: torch.Tensor,
    time: torch.Tensor,
) -> torch.Tensor:
    return noisy_actions - time[:, None, None] * predicted_velocity


class FlowMatchingMixin:
    def _sample_flow_actions(
        self,
        batch: Dict[str, Any],
        *,
        device: torch.device,
        bf16: bool,
        denoise_steps: int,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        plan = self.config.execution
        if not plan.run_vlm or not plan.run_action_expert:
            raise RuntimeError(
                "Action sampling requires both the VLM and action expert."
            )
        if denoise_steps <= 0:
            raise ValueError("denoise_steps must be positive.")

        precision = torch.bfloat16 if bf16 else torch.float32

        def move_value(value: Any) -> Any:
            if torch.is_tensor(value):
                return value.to(device)
            if isinstance(value, list):
                return [move_value(item) for item in value]
            if isinstance(value, tuple):
                return tuple(move_value(item) for item in value)
            if isinstance(value, dict):
                return {key: move_value(item) for key, item in value.items()}
            return value

        batch = {key: move_value(value) for key, value in batch.items()}
        batch["proprios"] = batch["proprios"].to(dtype=precision)
        use_latent_only_kv = not self.config.full_kv_for_inference
        # Full-prompt training crops before the teacher-forced latent span.
        # The unextended inference prompt supplies exactly that causal prefix.
        prompt_only = (
            not use_latent_only_kv
            and self.config.latent_action_kv_only
            and self.config.full_prompt_kv
        )
        if self.config.enable_latent_action_tokens and not prompt_only:
            batch = self.conditioner.generate_vq_ids(batch)
        condition = self.conditioner.build_action_condition(
            batch,
            training=False,
            detach=plan.detach_action_condition,
            use_latent_only=use_latent_only_kv,
            prompt_only=prompt_only,
        )
        batch_size = batch["input_ids"].shape[0]
        domain_ids = batch["domain_id"] if self.config.domain_aware else None
        proprios = self.project_proprios_for_action(batch).to(dtype=precision)

        time_step = torch.tensor(
            -1.0 / denoise_steps,
            dtype=precision,
            device=device,
        )
        expected_shape = (
            batch_size,
            self.config.action_horizon,
            self.config.action_dim,
        )
        if noise is None:
            actions = torch.randn(expected_shape, dtype=precision, device=device)
        else:
            if tuple(noise.shape) != expected_shape:
                raise ValueError(
                    f"noise must have shape {expected_shape}, got {tuple(noise.shape)}."
                )
            actions = noise.to(device=device, dtype=precision).clone()
        time = torch.tensor(1.0, dtype=precision, device=device)
        while time >= -time_step / 2:
            velocity = self.action_expert(
                proprios,
                actions,
                time.expand(batch_size),
                condition.keys.to(device),
                condition.values.to(device),
                bf16=bf16,
                domain_id=domain_ids,
                modality_dropout_mask=batch.get("modality_dropout_mask"),
                vlm_kv_mask=condition.kv_mask,
            )
            actions += time_step * velocity
            time += time_step
        return actions

    def project_proprios_for_action(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        if "proprios" not in batch:
            raise KeyError("Robot batch is missing the 20D DiT proprios.")
        proprios = batch["proprios"]
        if not torch.is_tensor(proprios):
            raise TypeError("batch['proprios'] must be a torch.Tensor.")

        squeeze_result = proprios.ndim == 2
        if squeeze_result:
            proprios = proprios.unsqueeze(1)
        if proprios.ndim != 3 or tuple(proprios.shape[-2:]) != (1, 20):
            raise ValueError(f"DiT proprios must have shape [B, 1, 20], got {tuple(proprios.shape)}")
        if "proprio_valid_mask" not in batch:
            raise KeyError("Robot batch is missing the DiT proprio_valid_mask.")
        proprio_valid_mask = batch["proprio_valid_mask"]
        if not torch.is_tensor(proprio_valid_mask):
            raise TypeError("proprio_valid_mask must be a torch.Tensor.")
        if proprio_valid_mask.ndim == 2:
            proprio_valid_mask = proprio_valid_mask.unsqueeze(1)
        if tuple(proprio_valid_mask.shape) != tuple(proprios.shape):
            raise ValueError(
                "proprio_valid_mask must match batch['proprios']: "
                f"{tuple(proprio_valid_mask.shape)} != {tuple(proprios.shape)}"
            )

        proprio_valid_mask = proprio_valid_mask.to(device=proprios.device, dtype=torch.bool)
        proprios = proprios.masked_fill(~proprio_valid_mask, 0.0)
        return proprios.squeeze(1) if squeeze_result else proprios

    def action_expert_forward(self, batch, vlm_keys, vlm_values, training=True):
        if self.config.skew_timesteps:
            t = skewed_timestep_sample(batch["actions"].shape[0], device=batch["actions"].device)
        else:
            t = sample_time(batch["actions"].shape[0], batch["actions"].device).to(batch["actions"].dtype)

        noise = torch.randn_like(batch["actions"]).to(batch["actions"].device)

        time_expanded = t[:, None, None]
        x_t = time_expanded * noise + (1 - time_expanded) * batch["actions"]
        u_t = noise - batch["actions"]
        self._last_action_expert_diagnostics = {
            "tau": t.detach(),
            "noise": noise.detach(),
            "target_velocity": u_t.detach(),
        }

        domain_ids = batch["domain_id"] if self.config.domain_aware else None
        target_device = batch["actions"].device
        proprios = self.project_proprios_for_action(batch)
        modality_dropout_mask = self.conditioner.last_dropout_mask
        if modality_dropout_mask is None:
            modality_dropout_mask = batch.get("modality_dropout_mask")
        action_expert_parameter = next(self.action_expert.parameters())
        autocast_context = (
            torch.autocast(device_type="cuda", dtype=action_expert_parameter.dtype)
            if action_expert_parameter.device.type == "cuda"
            and action_expert_parameter.dtype in {torch.float16, torch.bfloat16}
            else nullcontext()
        )
        with autocast_context:
            u_t_predicted = self.action_expert(
                proprios,
                x_t,
                t,
                vlm_keys.to(target_device),
                vlm_values.to(target_device),
                bf16=training,
                domain_id=domain_ids,
                modality_dropout_mask=modality_dropout_mask,
                vlm_kv_mask=self.conditioner.last_latent_kv_mask,
            )
        action_loss_mask = self._build_action_loss_mask(batch)
        self._last_action_expert_diagnostics.update(
            {
                "predicted_velocity": u_t_predicted.detach(),
                "action_target": batch["actions"].detach(),
                "action_mask": (
                    action_loss_mask.detach()
                    if action_loss_mask is not None
                    else torch.ones_like(batch["actions"], dtype=torch.bool)
                ),
            }
        )

        if self.config.action_mask_indices is not None:
            error = (u_t_predicted - u_t)[:, :, self.config.action_mask_indices]
            if action_loss_mask is not None:
                action_loss_mask = action_loss_mask[
                    :, :, self.config.action_mask_indices
                ]
            flow_matching_loss = self._masked_mse(error, action_loss_mask)
        else:
            flow_matching_loss = self._masked_mse(
                u_t_predicted - u_t,
                action_loss_mask,
            )

        rotation_aux_loss = flow_matching_loss.new_zeros(())
        rotation_aux_weight = float(self.config.rotation_aux_loss_weight)
        if rotation_aux_weight > 0.0:
            rotation_aux_loss = self._rotation_auxiliary_loss(
                predicted_actions=_reconstruct_clean_actions(
                    x_t,
                    u_t_predicted,
                    t,
                ),
                target_actions=batch["actions"],
                action_loss_mask=self._build_action_loss_mask(batch),
            )
        action_loss = flow_matching_loss + rotation_aux_weight * rotation_aux_loss
        self._last_flow_matching_loss = flow_matching_loss.detach()
        self._last_rotation_aux_loss = rotation_aux_loss.detach()
        return u_t_predicted, action_loss

    def compute_flow_loss(
        self,
        batch,
        latent_keys,
        latent_values,
        *,
        training: bool = True,
        execution_plan: Optional[ExecutionPlan] = None,
    ):
        """Compute the DiT flow objective through the explicit action path."""

        plan = execution_plan or self.config.execution
        if not plan.run_action_expert:
            raise RuntimeError("ExecutionPlan.run_action_expert=false cannot compute flow loss.")
        if "actions" not in batch:
            raise KeyError("compute_flow_loss requires target actions.")
        total_flow_loss = 0.0
        total_flow_matching_loss = 0.0
        total_rotation_aux_loss = 0.0
        predicted_actions = None
        sample_count = self.config.multi_noise_samples
        for _ in range(sample_count):
            predicted_actions, flow_loss = self.action_expert_forward(
                batch,
                latent_keys,
                latent_values,
                training=training,
            )
            total_flow_loss = total_flow_loss + flow_loss
            total_flow_matching_loss = (
                total_flow_matching_loss + self._last_flow_matching_loss
            )
            total_rotation_aux_loss = (
                total_rotation_aux_loss + self._last_rotation_aux_loss
            )
        self._last_flow_matching_loss = total_flow_matching_loss
        self._last_rotation_aux_loss = total_rotation_aux_loss
        return predicted_actions, total_flow_loss

    def _rotation_auxiliary_loss(
        self,
        *,
        predicted_actions: torch.Tensor,
        target_actions: torch.Tensor,
        action_loss_mask: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if predicted_actions.shape[-1] != 20 or target_actions.shape[-1] != 20:
            raise ValueError(
                "rotation_aux_loss_weight requires the canonical 20D "
                "two-arm-slot [xyz3, rmat6d6, gripper1] action layout."
            )
        rotation_errors = []
        rotation_masks = []
        for rotation_slice in (slice(3, 9), slice(13, 19)):
            predicted_rotation = rmat6d_to_rotation_matrix(
                predicted_actions[..., rotation_slice].float()
            )
            target_rotation = rmat6d_to_rotation_matrix(
                target_actions[..., rotation_slice].float()
            )
            rotation_errors.append(
                (predicted_rotation - target_rotation).flatten(start_dim=-2)
            )
            if action_loss_mask is not None:
                valid = action_loss_mask[..., rotation_slice].all(
                    dim=-1, keepdim=True
                )
                rotation_masks.append(valid.expand(-1, -1, 9))
        error = torch.cat(rotation_errors, dim=-1)
        mask = torch.cat(rotation_masks, dim=-1) if rotation_masks else None
        return self._masked_mse(error, mask)

    def _build_action_loss_mask(self, batch):
        mask = None
        if "action_valid_mask" in batch:
            mask = batch["action_valid_mask"].to(
                device=batch["actions"].device,
                dtype=torch.bool,
            )
            if mask.shape != batch["actions"].shape:
                raise ValueError(
                    "action_valid_mask must match actions shape: "
                    f"{tuple(mask.shape)} != {tuple(batch['actions'].shape)}"
                )

        if "arm_action_valid_mask" in batch:
            arm_mask = batch["arm_action_valid_mask"].to(
                device=batch["actions"].device,
                dtype=torch.bool,
            )
            expected_arm_shape = batch["actions"].shape[:2] + (2,)
            if tuple(arm_mask.shape) != tuple(expected_arm_shape):
                raise ValueError(
                    "arm_action_valid_mask must have shape [B, T, 2]: "
                    f"{tuple(arm_mask.shape)} != {tuple(expected_arm_shape)}"
                )
            if batch["actions"].shape[-1] == 20:
                expanded = torch.zeros_like(batch["actions"], dtype=torch.bool)
                expanded[:, :, 0:10] = arm_mask[:, :, 0:1]
                expanded[:, :, 10:20] = arm_mask[:, :, 1:2]
                mask = expanded if mask is None else (mask & expanded)

        return mask

    @staticmethod
    def _masked_mse(error: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        squared = torch.pow(error, 2)
        if mask is None:
            return squared.mean()
        mask = mask.to(device=squared.device, dtype=squared.dtype)
        denominator = mask.sum()
        if not bool((denominator > 0).item()):
            raise ValueError("Action loss received a batch with no valid targets.")
        return (squared * mask).sum() / denominator
