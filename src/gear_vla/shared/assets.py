from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping

import numpy as np


LATEST_CHECKPOINT_NAME = "latest-checkpoint.pt"
NORM_STATS_NAME = "norm_stats.json"


def validate_asset_id(asset_id: str) -> None:
    if (
        not isinstance(asset_id, str)
        or not asset_id.strip()
        or asset_id in {".", ".."}
        or any(char in asset_id for char in "/\\:\0")
    ):
        raise ValueError(f"Invalid normalization asset name: {asset_id!r}")


def checkpoint_stem(step: int) -> str:
    return f"step-{step:06d}"


def _json_value(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _json_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_value(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def content_hash(payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        _json_value(payload),
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(encoded).hexdigest()


def file_sha256(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Return a stable SHA-256 identity for a file artifact."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(chunk_size), b""):
            digest.update(chunk)
    return "sha256:" + digest.hexdigest()


def save_norm_stats(stats: Mapping[str, Any], path: str | Path) -> Path:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = _json_value(stats)
    temporary = output.with_suffix(output.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(output)
    return output


def load_norm_stats(source: str | Path | Mapping[str, Any]) -> dict[str, Any]:
    if isinstance(source, Mapping):
        payload = dict(source)
    else:
        path = Path(source)
        if path.is_dir():
            path = path / NORM_STATS_NAME
        payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise TypeError("Normalization statistics must contain a JSON object.")
    canonical_format = payload.get("format")
    if canonical_format in {
        "gear-vla-canonical-norm-v1",
        "gear-vla-canonical-norm-v2",
    }:
        expected_hash = str(payload.get("artifact_hash", ""))
        hash_payload = dict(payload)
        hash_payload.pop("artifact_hash", None)
        if content_hash(hash_payload) != expected_hash:
            raise RuntimeError(
                "Canonical normalization artifact hash is invalid."
            )
        statistics = payload.get("statistics")
        if not isinstance(statistics, dict):
            raise ValueError("Canonical normalization artifact requires statistics.")
        payload = statistics
    if not {"action", "proprio"}.issubset(payload):
        raise ValueError("Normalization statistics require action and proprio entries.")
    return payload


__all__ = [
    "LATEST_CHECKPOINT_NAME",
    "NORM_STATS_NAME",
    "checkpoint_stem",
    "content_hash",
    "file_sha256",
    "load_norm_stats",
    "save_norm_stats",
    "validate_asset_id",
]
