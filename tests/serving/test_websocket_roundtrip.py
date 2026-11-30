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
