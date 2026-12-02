"""Weight-only VLA checkpoints."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path, PureWindowsPath
import re
from typing import Any, Mapping, Protocol

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from gear_vla.shared.assets import content_hash, file_sha256
from gear_vla.shared.paths import checkpoint_file, is_weight_path

from .gear_vla_config import GearVLAConfig


VLA_CHECKPOINT_FORMAT = "gear-vla-policy-v3"
_LEGACY_CHECKPOINT_FORMAT = "iflybot-vla-target-v3"
VLA_CHECKPOINT_VERSION = 3
VLA_CHECKPOINT_SEMANTICS = "weight_only_warm_start"

_MODEL_SECTIONS = frozenset({"vlm", "action_head", "state_projector"})
_STEP_PATTERN = re.compile(r"step-(\d+)(?:-epoch-\d+-loss=.*)?\.(?:pt|safetensors(?:\.index\.json)?)")


class CheckpointModel(Protocol):
    config: GearVLAConfig
    checkpoint_contract: Mapping[str, Any] | None
    checkpoint_path: Path | None
    checkpoint_step: int | None
    checkpoint_sha256: str | None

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


def _safe_contract(metadata: Mapping[str, Any]) -> dict[str, Any]:
    contract = metadata.get("gear_vla_contract")
    if isinstance(contract, str):
        contract = json.loads(contract)
    if not isinstance(contract, dict):
        raise ValueError(
            "Missing GEAR-VLA checkpoint contract. For a sharded policy, "
            "open its directory or model.safetensors.index.json."
        )
    validate_checkpoint_header(contract)
    return contract


def _read_safe_weights(path: Path) -> VlaCheckpoint:
    sections: dict[str, dict[str, torch.Tensor]] = {name: {} for name in _MODEL_SECTIONS}

    def read_tensors(reader: safe_open) -> None:
        for key in reader.keys():
            section, _, name = key.partition(".")
            if section not in sections or not name:
                raise ValueError(f"Invalid GEAR-VLA tensor name: {key!r}.")
            sections[section][name] = reader.get_tensor(key)

    if path.suffix == ".safetensors":
        with safe_open(path, framework="pt", device="cpu") as reader:
            contract = _safe_contract(reader.metadata() or {})
            read_tensors(reader)
        return VlaCheckpoint(path, contract, sections)

    raw_index = path.read_bytes()
    index = json.loads(raw_index)
    if not isinstance(index, dict) or not isinstance(index.get("metadata"), dict):
        raise ValueError("Expected a Safetensors index with checkpoint metadata.")
    metadata = index["metadata"]
    contract = _safe_contract(metadata)
    weight_map = index.get("weight_map")
    if not isinstance(weight_map, dict) or not weight_map:
        raise ValueError("Safetensors index requires a nonempty weight_map.")
    shard_keys: dict[str, set[str]] = {}
    for key, shard in weight_map.items():
        if (
            not isinstance(shard, str)
            or PureWindowsPath(shard).name != shard
            or ":" in shard
            or not shard.endswith(".safetensors")
        ):
            raise ValueError(f"Invalid local Safetensors shard filename: {shard!r}.")
        shard_keys.setdefault(shard, set()).add(key)

    declared = metadata.get("shard_sha256")
    if declared is not None and (
        not isinstance(declared, dict) or declared.keys() != shard_keys.keys()
    ):
        raise ValueError("Safetensors shard_sha256 must cover every indexed shard.")
    actual = {}
    for name, keys in sorted(shard_keys.items()):
        shard_path = path.with_name(name)
        actual[name] = file_sha256(shard_path).removeprefix("sha256:")
        if declared is not None and actual[name] != declared[name]:
            raise ValueError(f"SHA-256 mismatch for Safetensors shard {name}.")
        with safe_open(shard_path, framework="pt", device="cpu") as reader:
            if set(reader.keys()) != keys:
                raise ValueError(f"Tensor names in {name} differ from the Safetensors index.")
            read_tensors(reader)
    index_hash = "sha256:" + hashlib.sha256(raw_index).hexdigest()
    identity = index_hash
    if declared is None:
        identity = content_hash({"index": index_hash, "shards": actual})
    return VlaCheckpoint(path, contract, sections, sha256=identity)


@dataclass(frozen=True)
class VlaCheckpoint:
    path: Path
    contract: Mapping[str, Any]
    model_state: Mapping[str, Mapping[str, torch.Tensor]]
    sha256: str | None = None

    @property
    def step(self) -> int | None:
        match = _STEP_PATTERN.fullmatch(self.path.name)
        filename_step = int(match.group(1)) if match is not None else None
        if self.path.name == "model.safetensors" and self.path.parent.name.isascii() and self.path.parent.name.isdigit():
            filename_step = int(self.path.parent.name)
        stored = self.contract.get("global_step")
        if stored is None:
            return filename_step
        if filename_step is not None and stored != filename_step:
            raise ValueError("Checkpoint filename and stored steps do not match.")
        return stored

    @classmethod
    def open(cls, path: str | Path) -> "VlaCheckpoint":
        checkpoint_path = checkpoint_file(path)
        if not is_weight_path(checkpoint_path):
            raise ValueError(f"Expected a .pt file, Safetensors file or shard index: {checkpoint_path}")
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"VLA checkpoint does not exist: {checkpoint_path}")
        if checkpoint_path.suffix != ".pt":
            return _read_safe_weights(checkpoint_path)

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
        if checkpoint_path.suffix not in {".pt", ".safetensors"}:
            raise ValueError(f"Expected a .pt or .safetensors checkpoint: {checkpoint_path}")
        validate_checkpoint_header(contract)
        sections = _check_sections(model_state)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
        if checkpoint_path.exists():
            raise FileExistsError(f"VLA checkpoint already exists: {checkpoint_path}")

        temporary = checkpoint_path.with_name(f".{checkpoint_path.name}.tmp")
        temporary.unlink(missing_ok=True)
        try:
            if checkpoint_path.suffix == ".safetensors":
                tensors = {}
                storages = set()
                for section, weights in sections.items():
                    for name, value in weights.items():
                        tensor = value.detach().cpu().contiguous()
                        storage = tensor.untyped_storage().data_ptr()
                        # Keep every parameter name, including tied weights.
                        tensors[f"{section}.{name}"] = tensor.clone() if storage in storages else tensor
                        storages.add(storage)
                save_file(
                    tensors, temporary,
                    metadata={"format": "pt", "gear_vla_contract": json.dumps(dict(contract))},
                )
            else:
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
        model.checkpoint_sha256 = self.sha256


__all__ = [
    "VLA_CHECKPOINT_FORMAT",
    "VLA_CHECKPOINT_SEMANTICS",
    "VLA_CHECKPOINT_VERSION",
    "CheckpointModel",
    "VlaCheckpoint",
    "build_checkpoint_header",
    "validate_checkpoint_header",
]
