"""Send one observation to the single-arm policy example."""

import argparse

import numpy as np
from gear_vla_client import WebSocketClient


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7000)
    args = parser.parse_args()

    image = np.zeros((448, 448, 3), dtype=np.uint8)
    observation = {
        "images": {"cam_head": image, "cam_left": image},
        # TCP position, WXYZ quaternion, then gripper openness.
        "state": np.array([0.4, 0.0, 0.2, 1, 0, 0, 0, 1], dtype=np.float32),
        "joint_positions": np.zeros(7, dtype=np.float32),
        "prompt": "pick up the block",
    }
    client = WebSocketClient(host=args.host, port=args.port)
    try:
        reply = client.infer(observation)
        print(reply["actions"].shape)
    finally:
        client.close()


if __name__ == "__main__":
    main()
