"""Named robot state projectors with tensor-index routing."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F  # noqa: N812

from .gear_vla_config import canonical_projector_bank, canonical_projector_name


class _StateProjectionBranch(nn.Module):
    """One robot-specific state interface."""

    def __init__(
        self,
        *,
        input_dim: int,
        hidden_dim: int,
        latent_hidden_dim: int | None,
    ) -> None:
        super().__init__()
        self.input_fc = nn.Linear(input_dim, hidden_dim)
        self.output_projection = (
            nn.Linear(hidden_dim, latent_hidden_dim)
            if latent_hidden_dim is not None
            else None
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.input_fc.reset_parameters()
        if self.output_projection is not None:
            nn.init.zeros_(self.output_projection.weight)
            nn.init.zeros_(self.output_projection.bias)

    def encode_hidden(self, proprios: torch.Tensor) -> torch.Tensor:
        return self.input_fc(proprios)

    def project_token_embeddings(self, proprios: torch.Tensor) -> torch.Tensor:
        if self.output_projection is None:
            raise RuntimeError("State-token projection requires latent_hidden_dim.")
        return self.output_projection(F.silu(self.encode_hidden(proprios)))


class GearStateProjector(nn.Module):
    """Route robot state through independently named projectors."""

    def __init__(
        self,
        *,
        input_dim: int,
        hidden_dim: int,
        projector_names: tuple[str, ...],
        latent_hidden_dim: int | None = None,
    ) -> None:
        super().__init__()
        if input_dim <= 0:
            raise ValueError(f"input_dim must be positive, got {input_dim}")
        if hidden_dim <= 0:
            raise ValueError(f"hidden_dim must be positive, got {hidden_dim}")
        projector_names = canonical_projector_bank(projector_names)
        if not projector_names or len(set(projector_names)) != len(projector_names):
            raise ValueError("projector_names must be non-empty and unique.")

        self.input_dim = int(input_dim)
        self.hidden_dim = int(hidden_dim)
        self.projector_names = tuple(projector_names)
        self.num_projectors = len(self.projector_names)
        self.latent_hidden_dim = (
            int(latent_hidden_dim) if latent_hidden_dim is not None else None
        )
        self.projectors = nn.ModuleList(
            _StateProjectionBranch(
                input_dim=self.input_dim,
                hidden_dim=self.hidden_dim,
                latent_hidden_dim=self.latent_hidden_dim,
            )
            for _ in self.projector_names
        )

    def reset_parameters(
        self,
        projector_name: str | None = None,
        *,
        parameter_dtype: torch.dtype | None = None,
    ) -> None:
        """Reset one named projector, or all projectors when no name is given."""

        if projector_name is None:
            branches = self.projectors
        else:
            branches = (self.projectors[self.projector_index(projector_name)],)
        for branch in branches:
            branch.reset_parameters()
            if parameter_dtype is not None:
                branch.to(dtype=parameter_dtype)

    def projector_index(self, name: str) -> int:
        try:
            return self.projector_names.index(canonical_projector_name(name, self.projector_names))
        except ValueError as exc:
            raise ValueError(
                f"Unknown state projector {name!r}; configured names are "
                f"{self.projector_names}."
            ) from exc

    def parameter_prefix(self, name: str) -> str:
        return f"projectors.{self.projector_index(name)}."

    def _validate_inputs(
        self,
        proprios: torch.Tensor,
        state_projector_ids: torch.Tensor | None,
    ) -> torch.Tensor:
        if proprios.ndim != 3:
            raise ValueError(
                "proprios must have shape [B, proprio_len, proprio_dim], "
                f"got {tuple(proprios.shape)}"
            )
        if int(proprios.shape[-1]) != self.input_dim:
            raise ValueError(
                f"proprios last dim must be {self.input_dim}, got {proprios.shape[-1]}"
            )
        batch_size = int(proprios.shape[0])
        if state_projector_ids is None:
            if self.num_projectors != 1:
                raise ValueError(
                    "state_projector_ids is required when multiple state "
                    "projectors are configured."
                )
            return torch.zeros(batch_size, dtype=torch.long, device=proprios.device)
        ids = state_projector_ids.to(device=proprios.device, dtype=torch.long)
        if ids.ndim != 1 or int(ids.shape[0]) != batch_size:
            raise ValueError(
                "state_projector_ids must have shape [B], "
                f"got {tuple(ids.shape)} for B={batch_size}"
            )
        if ids.numel() and (
            int(ids.min().item()) < 0 or int(ids.max().item()) >= self.num_projectors
        ):
            raise ValueError(
                "state_projector_ids must index the configured projectors: "
                f"valid range is [0, {self.num_projectors})."
            )
        return ids

    def _route(
        self,
        proprios: torch.Tensor,
        state_projector_ids: torch.Tensor,
        operation,
    ) -> torch.Tensor:
        result = None
        batch_size = int(proprios.shape[0])
        if batch_size == 0:
            raise ValueError("StateProjector requires a non-empty batch.")
        active_indices = {
            int(projector_index): torch.nonzero(
                state_projector_ids == int(projector_index),
                as_tuple=False,
            ).flatten()
            for projector_index in torch.unique(
                state_projector_ids,
                sorted=True,
            ).tolist()
        }
        distributed_autograd = (
            self.training
            and torch.is_grad_enabled()
            and torch.distributed.is_available()
            and torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
            and any(parameter.requires_grad for parameter in self.parameters())
        )
        branch_indices = (
            range(self.num_projectors)
            if distributed_autograd
            else active_indices.keys()
        )
        empty_indices = state_projector_ids.new_empty((0,))

        # ZeRO reduces gradients as parameter hooks become ready. Every rank
        # must traverse trainable branches in the same order, including locally
        # empty branches, without adding a collective to the forward pass.
        for projector_index in branch_indices:
            sample_indices = active_indices.get(projector_index, empty_indices)
            branch_inputs = proprios.index_select(0, sample_indices)
            branch_output = operation(
                self.projectors[projector_index],
                branch_inputs,
                sample_indices,
            )
            if result is None:
                result = branch_output.new_zeros(
                    (batch_size, *branch_output.shape[1:])
                )
            result = result.index_copy(0, sample_indices, branch_output)
        if result is None:
            raise RuntimeError("StateProjector routing produced no output.")
        return result

    def project_token_embeddings(
        self,
        proprios: torch.Tensor,
        state_projector_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Project each state token through its configured projector."""

        if self.latent_hidden_dim is None:
            raise RuntimeError("State-token projection requires latent_hidden_dim.")
        ids = self._validate_inputs(proprios, state_projector_ids)
        return self._route(
            proprios,
            ids,
            lambda branch, branch_inputs, _sample_indices: (
                branch.project_token_embeddings(branch_inputs)
            ),
        )


__all__ = ["GearStateProjector"]
