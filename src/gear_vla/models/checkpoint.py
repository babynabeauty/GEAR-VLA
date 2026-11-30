"""Weight-only VLA checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, Mapping, Protocol

import torch

from .gear_vla_config import GearVLAConfig


VLA_CHECKPOINT_FORMAT = "gear-vla-policy-v3"
_LEGACY_CHECKPOINT_FORMAT = "iflybot-vla-target-v3"
VLA_CHECKPOINT_VERSION = 3
VLA_CHECKPOINT_SEMANTICS = "weight_only_warm_start"

_MODEL_SECTIONS = frozenset({"vlm", "action_head", "state_projector"})
_STEP_PATTERN = re.compile(r"step-(\d+)(?:-epoch-\d+-loss=.*)?\.pt")


class CheckpointModel(Protocol):
    config: GearVLAConfig
    checkpoint_contract: Mapping[str, Any] | None
    checkpoint_path: Path | None
    checkpoint_step: int | None

    def get_checkpoint_weights(
        self,
        state_dict: Mapping[str, torch.Tensor] | None = None,
    ) -> dict[str, Mapping[str, torch.Tensor]]: ...

    def load_checkpoint_weights(
        self,
        state: Mapping[str, Mapping[str, torch.Tensor]],
    ) -> None: ...


def build_checkpoint_header(*, step: int | None = None) -> dict[str, Any]:
    """Create metadata for a weight-only checkpoint."""

    header: dict[str, Any] = {
        "format": VLA_CHECKPOINT_FORMAT,
        "version": VLA_CHECKPOINT_VERSION,
        "checkpoint_semantics": VLA_CHECKPOINT_SEMANTICS,
    }
    if step is not None:
        header["global_step"] = step
    return header


def validate_checkpoint_header(contract: Mapping[str, Any]) -> None:
    """Check the fields needed to identify a model checkpoint."""

    required = {"format", "version", "checkpoint_semantics"}
    missing = sorted(required.difference(contract))
    if missing:
        raise ValueError(f"Checkpoint contract is missing fields: {missing}.")
    if contract["format"] not in (VLA_CHECKPOINT_FORMAT, _LEGACY_CHECKPOINT_FORMAT):
        raise ValueError(
            "Unsupported VLA checkpoint format: "
            f"{contract['format']!r}; expected {VLA_CHECKPOINT_FORMAT!r}."
        )
    if contract["version"] != VLA_CHECKPOINT_VERSION:
        raise ValueError(
            "Unsupported VLA checkpoint version: "
            f"{contract['version']!r}; expected {VLA_CHECKPOINT_VERSION}."
        )
    if contract["checkpoint_semantics"] != VLA_CHECKPOINT_SEMANTICS:
        raise ValueError(
            "Unsupported VLA checkpoint semantics: "
            f"{contract['checkpoint_semantics']!r}."
        )
    if "global_step" in contract:
        step = contract["global_step"]
        if type(step) is not int or step < 0:
            raise ValueError("Checkpoint global_step must be a nonnegative integer.")


def _check_sections(
    model_state: Mapping[str, object],
) -> dict[str, dict[str, torch.Tensor]]:
    invalid_names = [name for name in model_state if not isinstance(name, str)]
    if invalid_names:
        raise TypeError(
            f"VLA checkpoint model section names must be strings: {invalid_names[:5]}."
        )
    names = set(model_state)
    missing = sorted(_MODEL_SECTIONS.difference(names))
    if missing:
        raise ValueError(f"VLA checkpoint is missing model sections: {missing}.")
    unsupported = sorted(names.difference(_MODEL_SECTIONS))
    if unsupported:
        raise ValueError(
            f"VLA checkpoint has unsupported model sections: {unsupported}."
        )

    sections: dict[str, dict[str, torch.Tensor]] = {}
    for section_name in sorted(_MODEL_SECTIONS):
        section = model_state[section_name]
        if not isinstance(section, Mapping):
            raise TypeError(
                f"VLA checkpoint section {section_name!r} must be a mapping."
            )
        invalid = [
            name
            for name, value in section.items()
            if not isinstance(name, str) or not torch.is_tensor(value)
        ]
        if invalid:
            raise TypeError(
                f"VLA checkpoint section {section_name!r} contains non-tensor entries: "
                f"{invalid[:5]}."
            )
        sections[section_name] = dict(section)
    return sections


@dataclass(frozen=True)
class VlaCheckpoint:
    path: Path
    contract: Mapping[str, Any]
    model_state: Mapping[str, Mapping[str, torch.Tensor]]

    @property
    def step(self) -> int | None:
        match = _STEP_PATTERN.fullmatch(self.path.name)
        filename_step = int(match.group(1)) if match is not None else None
        stored = self.contract.get("global_step")
        if stored is None:
            return filename_step
        if filename_step is not None and stored != filename_step:
            raise ValueError("Checkpoint filename and stored steps do not match.")
        return stored

    @classmethod
    def open(cls, path: str | Path) -> "VlaCheckpoint":
        checkpoint_path = Path(path).expanduser().resolve()
        if checkpoint_path.suffix != ".pt":
            raise ValueError(f"VLA checkpoints must be .pt files: {checkpoint_path}")
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"VLA checkpoint does not exist: {checkpoint_path}")

        payload = torch.load(
            checkpoint_path,
            map_location="cpu",
            weights_only=True,
            mmap=True,
        )
        if not isinstance(payload, Mapping):
            raise TypeError("VLA checkpoint payload must be a mapping.")
        contract = payload.get("contract")
        model_state = payload.get("model")
        if not isinstance(contract, Mapping) or not isinstance(model_state, Mapping):
            raise ValueError("VLA checkpoint requires contract and model mappings.")
        validate_checkpoint_header(contract)

        return cls(
            path=checkpoint_path,
            contract=dict(contract),
            model_state=_check_sections(model_state),
        )

    @classmethod
    def save(
        cls,
        path: str | Path,
        *,
        contract: Mapping[str, Any],
        model_state: Mapping[str, Mapping[str, torch.Tensor]],
    ) -> "VlaCheckpoint":
        checkpoint_path = Path(path)
        if checkpoint_path.suffix != ".pt":
            raise ValueError(f"VLA checkpoints must be .pt files: {checkpoint_path}")
        validate_checkpoint_header(contract)
        sections = _check_sections(model_state)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        if checkpoint_path.exists():
            raise FileExistsError(f"VLA checkpoint already exists: {checkpoint_path}")

        temporary = checkpoint_path.with_name(f".{checkpoint_path.name}.tmp")
        temporary.unlink(missing_ok=True)
        try:
            torch.save({"contract": dict(contract), "model": sections}, temporary)
            temporary.replace(checkpoint_path)
        finally:
            temporary.unlink(missing_ok=True)
        return cls.open(checkpoint_path)

    def load_into(self, model: CheckpointModel) -> None:
        model.load_checkpoint_weights(self.model_state)
        model.checkpoint_contract = dict(self.contract)
        model.checkpoint_path = self.path
        model.checkpoint_step = self.step


__all__ = [
    "VLA_CHECKPOINT_FORMAT",
    "VLA_CHECKPOINT_SEMANTICS",
    "VLA_CHECKPOINT_VERSION",
    "CheckpointModel",
    "VlaCheckpoint",
    "build_checkpoint_header",
    "validate_checkpoint_header",
]
