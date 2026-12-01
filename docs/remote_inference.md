# Deploy a LIBERO policy

The model host runs PyTorch and holds the weights. The client sends camera images, end-effector state, and an instruction over WebSocket. You can run both processes in separate terminals on one machine or use two machines. Run shell commands from the GEAR-VLA repository root on each host.

On the model host, install the [model dependencies](../README.md#installation) and place the [9B backbone](../examples/libero/README.md#prepare-the-model) in `checkpoints/gear_vla_9b/`. Start one of the servers below, depending on which policy you have.

## Serve your training checkpoint

Serve step 5000 of the [general fine-tuning recipe](../examples/libero/README.md#fine-tune) on the default port, 7000.

```bash
python scripts/serve_policy.py --config gear_vla_libero_finetune --run-dir runs/gear_vla_libero_finetune --step 5000
```

The server reads the weights and normalization statistics from the same training directory. To deploy on another host, copy these two files with their relative paths intact.

```text
runs/gear_vla_libero_finetune/
├── checkpoints/step-005000.pt
└── norm_stats.json
```

Omit `--step 5000` to load `checkpoints/latest-checkpoint.pt` from that run.

## Serve the evaluated policy

If you have the evaluated LIBERO weights, place `model.pt` and the matching `norm_stats.json` in `checkpoints/gear_vla_libero/`. The `gear_vla_libero` serving preset uses the action-conditioning settings for evaluation. The public model download supplies the backbone. The policy weights and their statistics are separate project artifacts. [Artifact manifest](../configs/artifact_manifest.yaml)

```bash
python scripts/serve_policy.py --config gear_vla_libero --checkpoint checkpoints/gear_vla_libero/model.pt
```

## Send one observation

In a second terminal, install the lightweight client and check that the server responds with `OK`. For a remote server, replace `127.0.0.1` in both examples with the model host's name or IP address.

```bash
python -m pip install ./packages/gear-vla-client
curl -fsS http://127.0.0.1:7000/healthz
```

Run this Python example in the same client environment. It makes one inference request with two black RGB frames and a valid identity rotation, then prints the checkpoint digest and action shape.

```python
import numpy as np
from gear_vla_client import WebSocketClient

image = np.zeros((448, 448, 3), dtype=np.uint8)
state = np.array([0.4, 0.0, 0.2, 1, 0, 0, 0, 1, 0, 1], dtype=np.float32)
client = WebSocketClient(
    host="127.0.0.1", port=7000,
    expected_metadata={"policy": "gear_vla_libero"},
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
```

With either supplied preset, the second line reads `(15, 7) absolute_target_pose`. The model predicts 30 steps at 30 Hz. The server returns the first 15. Each row contains target XYZ, a rotation vector, and a gripper command. For a real observation, replace the two frames with external and wrist RGB images. The ten state values are the reached controller-site XYZ, the first two rotation-matrix columns in column order, and gripper openness in `[0, 1]`.

## Run in the simulator

On the simulator host, the LIBERO client builds observations from the controller and executes the returned actions. Start with the two-step rollout, then run the full suites in a separate directory. [LIBERO setup and evaluation commands](../examples/libero/README.md#run-the-evaluation)

For SPPRO recordings, use the [offline inference example](../examples/sppro/README.md). A live robot integration supplies its own environment adapter for the cameras, state, and controller commands. [Client runtime interface](../packages/gear-vla-client/README.md)
