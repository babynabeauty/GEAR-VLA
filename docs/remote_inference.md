# Deploy a LIBERO policy

The model host runs PyTorch and holds the weights. The client sends camera images, end-effector state, and an instruction over WebSocket. You can run both processes in separate terminals on one machine or use two machines. Run shell commands from the GEAR-VLA repository root on each host.

On the model host, install the [model dependencies](../README.md#installation) and place the [9B backbone](../examples/libero/README.md#prepare-the-model) in `checkpoints/gear_vla_9b/`. Start one of the servers below, depending on which policy you have.

## Serve your training checkpoint

Use a saved step and the `norm_stats.json` from the **same training run**. If you move them to a model host, keep the layout below. The example uses the first periodic checkpoint of the [general fine-tuning recipe](../examples/libero/README.md#fine-tune). Substitute a different saved step as needed.

```text
runs/gear_vla_libero_finetune/
├── checkpoints/step-005000.pt
└── norm_stats.json
```

Create a serving YAML for this run. The command changes `normalization_path` in a copy of the fine-tuning policy preset, so the server reads the statistics beside the checkpoint directory.

```bash
run=runs/gear_vla_libero_finetune
sed "s|^normalization_path:.*|normalization_path: $run/norm_stats.json|" \
  configs/policy/gear_vla_libero_finetune.yaml > "$run/serve.yaml"

python scripts/serve_policy.py --config "$run/serve.yaml" \
  --checkpoint "$run/checkpoints/step-005000.pt" --host 0.0.0.0 --port 7000
```

## Serve the evaluated policy

If you have the evaluated LIBERO weights, place `model.pt` and the matching `norm_stats.json` in `checkpoints/gear_vla_libero/`. The `gear_vla_libero` serving preset uses the action-conditioning settings for evaluation. The public model download supplies the backbone. The policy weights and their statistics are separate project artifacts. [Artifact manifest](../configs/artifact_manifest.yaml)

```bash
python scripts/serve_policy.py --config gear_vla_libero \
  --checkpoint checkpoints/gear_vla_libero/model.pt --host 0.0.0.0 --port 7000
```

## Send one observation

In a new terminal on the client machine, install the lightweight client. Set `POLICY_HOST` to the model machine's reachable hostname or IP address. Use `127.0.0.1` when the server is on the same machine. The health endpoint returns `OK` once the server is ready.

```bash
python -m pip install ./packages/gear-vla-client
export POLICY_HOST=127.0.0.1
curl -fsS "http://$POLICY_HOST:7000/healthz"
```

Run this Python example in the same client environment. It makes one inference request with two black RGB frames and a valid identity rotation, then prints the checkpoint digest and action shape.

```python
import os
import numpy as np
from gear_vla_client import WebSocketClient

image = np.zeros((448, 448, 3), dtype=np.uint8)
state = np.array([0.4, 0.0, 0.2, 1, 0, 0, 0, 1, 0, 1], dtype=np.float32)
client = WebSocketClient(
    host=os.environ["POLICY_HOST"], port=7000,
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
