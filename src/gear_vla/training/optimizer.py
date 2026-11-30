from __future__ import annotations

import math

import torch
from torch import nn
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LambdaLR

from .config import OptimizerConfig


def create_optimizer(
    model: torch.nn.Module,
    config: OptimizerConfig,
) -> Optimizer:
    config.validate()
    if config.mode == "pretrain_stage_2":
        return _create_pretrain_stage2_optimizer(model, config)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not parameters:
        raise ValueError("No trainable parameters are available to the optimizer.")
    return torch.optim.AdamW(
        parameters,
        lr=config.learning_rate,
        betas=(config.beta1, config.beta2),
        weight_decay=config.weight_decay,
    )


def _uses_weight_decay(name: str, parameter: nn.Parameter) -> bool:
    """Match borrowed_core's bias/norm/connector no-decay rule."""

    return not (
        name.startswith(("backbone.mlp1.", "backbone.geometry_norm.")) or parameter.ndim <= 1 or name.endswith(".bias")
    )


def _create_pretrain_stage2_optimizer(
    model: nn.Module,
    config: OptimizerConfig,
) -> Optimizer:
    vlm_decay: list[nn.Parameter] = []
    vlm_no_decay: list[nn.Parameter] = []
    action_decay: list[nn.Parameter] = []
    action_no_decay: list[nn.Parameter] = []

    wrapped = getattr(model, "module", None)
    optimizer_model = wrapped if isinstance(wrapped, nn.Module) else model
    for name, parameter in optimizer_model.named_parameters():
        if not parameter.requires_grad:
            continue
        no_decay = not _uses_weight_decay(name, parameter)
        if name.startswith("action.expert."):
            (action_no_decay if no_decay else action_decay).append(parameter)
        else:
            (vlm_no_decay if no_decay else vlm_decay).append(parameter)

    if not action_decay and not action_no_decay:
        raise ValueError("optimizer.mode='pretrain_stage_2' requires trainable action.expert parameters.")
    if not any((vlm_decay, vlm_no_decay, action_decay, action_no_decay)):
        raise ValueError("No trainable parameters are available to the optimizer.")

    # Keep four stable groups, including empty groups, so the scheduler and
    # checkpointed optimizer state have the same ordering as the source run.
    groups: list[dict[str, object]] = [
        {
            "params": vlm_decay,
            "weight_decay": config.weight_decay,
            "lr": config.learning_rate / 10.0,
        },
        {
            "params": vlm_no_decay,
            "weight_decay": 0.0,
            "lr": config.learning_rate / 10.0,
        },
        {
            "params": action_decay,
            "weight_decay": config.weight_decay,
            "lr": config.learning_rate,
        },
        {
            "params": action_no_decay,
            "weight_decay": 0.0,
            "lr": config.learning_rate,
        },
    ]
    return torch.optim.AdamW(
        groups,
        betas=(config.beta1, config.beta2),
    )


def create_scheduler(
    optimizer: Optimizer,
    config: OptimizerConfig,
    *,
    num_train_steps: int,
) -> LambdaLR:
    if config.mode == "pretrain_stage_2":
        # LambdaLR evaluates step=0 during construction.  Returning zero for
        # the VLM groups therefore reproduces borrowed_core's explicit
        # initial lr=0, while action groups remain at base lr from step 0.
        warmup_steps = int(config.warmup_steps)

        def vlm_multiplier(step: int) -> float:
            if warmup_steps <= 0:
                return 1.0
            return min(1.0, float(step) / float(warmup_steps))

        return LambdaLR(
            optimizer,
            lr_lambda=[vlm_multiplier, vlm_multiplier, lambda _: 1.0, lambda _: 1.0],
        )

    def multiplier(step: int) -> float:
        if config.warmup_steps and step < config.warmup_steps:
            return float(step + 1) / float(config.warmup_steps)
        if config.scheduler == "constant":
            return 1.0
        decay_steps = max(1, num_train_steps - config.warmup_steps)
        progress = min(1.0, max(0.0, (step - config.warmup_steps) / decay_steps))
        if config.scheduler == "linear":
            return 1.0 - progress
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    return LambdaLR(optimizer, multiplier)


__all__ = ["create_optimizer", "create_scheduler"]
