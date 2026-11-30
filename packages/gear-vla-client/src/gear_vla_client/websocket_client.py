from __future__ import annotations

import time
from collections.abc import Sequence
from typing import Any, Mapping

import websockets.sync.client

from .serialization import Packer, unpackb


_METADATA_ALIASES = {
    "policy": {"iflybot_libero_eef_v1": "gear_vla_libero", "iflybot_vlm": "gear_vla_vlm"},
    "checkpoint_format": {"iflybot-vla-target-v3": "gear-vla-policy-v3"},
}


class WebSocketClient:
    """Robot-side client with no model or training dependencies."""

    def __init__(
        self,
        *,
        host: str,
        port: int,
        api_key: str | None = None,
        connect_timeout_s: float = 10.0,
        proxy: str | bool | None = None,
        expected_metadata: Mapping[str, Any] | None = None,
    ) -> None:
        self.uri = f"ws://{host}:{int(port)}"
        self._packer = Packer()
        deadline = time.monotonic() + connect_timeout_s
        while True:
            try:
                headers = {"Authorization": f"Api-Key {api_key}"} if api_key else None
                self._connection = websockets.sync.client.connect(
                    self.uri,
                    compression=None,
                    max_size=None,
                    additional_headers=headers,
                    proxy=proxy,
                )
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"Could not connect to {self.uri}.")
                time.sleep(0.05)
        self.server_metadata = unpackb(self._connection.recv())
        if expected_metadata is not None:
            self._validate_metadata(expected_metadata)

    def _validate_metadata(self, expected: Mapping[str, Any]) -> None:
        if not isinstance(self.server_metadata, Mapping):
            raise TypeError("Policy server metadata must be a mapping.")
        mismatches = {
            name: (self.server_metadata.get(name), value)
            for name, value in expected.items()
            if not _metadata_equal(self.server_metadata.get(name), value, name=name)
        }
        if mismatches:
            self.close()
            raise ValueError(
                "Policy server metadata does not match the requested contract: "
                f"{mismatches}"
            )

    def infer(self, observation: Mapping[str, Any]) -> dict[str, Any]:
        return self._request(dict(observation))

    def reset(self) -> None:
        response = self._request({"__gear_vla_command__": "reset"})
        if response.get("status") != "ok":
            raise RuntimeError(f"Policy reset failed: {response!r}")

    def _request(self, payload: Mapping[str, Any]) -> dict[str, Any]:
        self._connection.send(self._packer.pack(dict(payload)))
        response = self._connection.recv()
        if isinstance(response, str):
            raise RuntimeError(f"Policy server returned an error:\n{response}")
        unpacked = unpackb(response)
        if not isinstance(unpacked, dict):
            raise TypeError("Policy server response must be a mapping.")
        if "error" in unpacked:
            raise RuntimeError(
                f"{unpacked.get('error_type', 'PolicyServerError')}: "
                f"{unpacked['error']}"
            )
        return unpacked

    def close(self) -> None:
        self._connection.close()


def _metadata_equal(actual: Any, expected: Any, *, name: str = "") -> bool:
    """Compare msgpack metadata without numpy/tuple truth-value surprises."""

    if name in _METADATA_ALIASES and isinstance(actual, str) and isinstance(expected, str):
        aliases = _METADATA_ALIASES[name]
        return aliases.get(actual, actual) == aliases.get(expected, expected)
    if isinstance(expected, Mapping):
        return isinstance(actual, Mapping) and all(
            key in actual and _metadata_equal(actual[key], value)
            for key, value in expected.items()
        )
    if isinstance(expected, Sequence) and not isinstance(expected, (str, bytes)):
        return (
            isinstance(actual, Sequence)
            and not isinstance(actual, (str, bytes))
            and len(actual) == len(expected)
            and all(_metadata_equal(left, right) for left, right in zip(actual, expected, strict=True))
        )
    return type(actual) is type(expected) and actual == expected


__all__ = ["WebSocketClient"]
