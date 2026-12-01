"""Send one LIBERO observation to a running policy server."""

import argparse

import numpy as np
from gear_vla_client import WebSocketClient


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7000)
    args = parser.parse_args()

    image = np.zeros((448, 448, 3), dtype=np.uint8)
    state = np.array([0.4, 0.0, 0.2, 1, 0, 0, 0, 1, 0, 1], dtype=np.float32)
    client = WebSocketClient(
        host=args.host, port=args.port, expected_metadata={"policy": "gear_vla_libero"}
    )
    try:
        reply = client.infer({
            "images": {"cam_head": image, "cam_left": image},
            "state": state,
            "prompt": "pick up the mug",
            "request_format": "libero_eef_site_rmat6d_v1",
            "state_reference": "osc_grip_site",
            "active_arm": "left",
            "state_valid_mask": [True, False],
        })
        print(client.server_metadata["checkpoint_sha256"])
        print(reply["actions"].shape, reply["action_reference"])
    finally:
        client.close()


if __name__ == "__main__":
    main()
