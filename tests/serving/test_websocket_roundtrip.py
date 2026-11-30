from __future__ import annotations

from unittest.mock import Mock

import numpy as np
import pytest
from gear_vla_client.websocket_client import WebSocketClient

from gear_vla.serving.websocket_policy_server import WebSocketPolicyServer


class _Policy:
    def infer(self, observation):
        return {"actions": np.asarray(observation["state"]) + 1.0}


def test_websocket_server_and_lightweight_client_complete_one_request() -> None:
    server = WebSocketPolicyServer(
        policy=_Policy(),
        host="127.0.0.1",
        port=0,
        metadata={"policy": "test"},
    )

    with server.serve_in_background():
        client = WebSocketClient(
            host=server.host,
            port=server.port,
            connect_timeout_s=2.0,
        )
        response = client.infer({"state": np.array([1.0, 2.0], dtype=np.float32)})
        client.close()

    np.testing.assert_array_equal(response["actions"], np.array([2.0, 3.0]))
    assert client.server_metadata == {"policy": "test"}


def test_websocket_metadata_contract_compares_structured_values() -> None:
    client = object.__new__(WebSocketClient)
    client._connection = Mock()
    client.server_metadata = {
        "request_format": "libero_eef_site_rmat6d_v1",
        "state_valid_mask": [True, False],
        "shape": [30, 20],
    }
    client._validate_metadata(
        {
            "request_format": "libero_eef_site_rmat6d_v1",
            "state_valid_mask": [True, False],
            "shape": [30, 20],
        }
    )
    with pytest.raises(ValueError, match="metadata"):
        client._validate_metadata(
            {
                "request_format": "libero_eef_site_rmat6d_v1",
                "state_valid_mask": [True, True],
            }
        )
    client._connection.close.assert_called_once_with()


@pytest.mark.parametrize("legacy_server", [True, False])
def test_websocket_accepts_policy_and_format_aliases(legacy_server: bool) -> None:
    old = {"policy": "iflybot_libero_eef_v1", "checkpoint_format": "iflybot-vla-target-v3"}
    new = {"policy": "gear_vla_libero", "checkpoint_format": "gear-vla-policy-v3"}
    client = object.__new__(WebSocketClient)
    client._connection = Mock()
    client.server_metadata = old if legacy_server else new
    client._validate_metadata(new if legacy_server else old)
    with pytest.raises(ValueError, match="metadata"):
        client._validate_metadata({"policy": "other_robot"})
