# Deploy your fine-tuned policy

Run the model server on a machine with the [model dependencies and 9B backbone](../README.md#installation). The client can run on the same machine or a robot computer with the lightweight `gear-vla-client` package. Commands assume a GEAR-VLA checkout on each host.

## Serve your training checkpoint

For the [single-arm example](../examples/custom_robot/README.md), start the server on port 7000. It loads the latest saved step and the normalization statistics saved with it.

```bash
python scripts/serve_policy.py --config my_robot --run-dir runs/my_robot
```

Add `--step 5000` to select a specific training step. For a named training run, append the same `--exp-name` used during training. The server looks for the statistics under the configured dataset name. For a known legacy checkpoint that used the adapter name, append `--legacy-stats`. To move that checkpoint to another machine, copy both files under the same numbered directory. The destination model host also needs `checkpoints/gear_vla_9b/`.

```text
runs/my_robot/5000/
├── model.safetensors
└── assets/my_robot/norm_stats.json
```

Pass the copied directory to the server.

```bash
python scripts/serve_policy.py --config my_robot --checkpoint runs/my_robot/5000
```

## Send one observation

Run the matching client in a second terminal. Its sample observation contains two RGB images, a tool pose, gripper openness, seven joint positions, and a language instruction.

```bash
python -m pip install ./packages/gear-vla-client
python examples/custom_robot/client.py
```

The client prints `(30, 7)`. Each of the 30 predictions specifies target XYZ, a rotation vector, and a gripper command. The custom robot template returns **+1 for close** and **−1 for open** (0 at exactly half openness). To use a remote server, pass `--host` followed by its hostname or IP address. Replace the sample observation with your measurements to integrate a robot. [Client source](../examples/custom_robot/client.py) · [Robot-side runtime](../packages/gear-vla-client/README.md)

## Run in the simulator

Select the evaluation script for the suite you trained. With `--serve`, it loads the latest checkpoint from that suite’s run and the statistics under `assets/libero/norm_stats.json`. The server returns `(15, 7)` so the client can execute 15 actions before replanning. For Spatial, run this command on the model host. [Scripts for all five suites](../examples/libero/README.md#suite-scripts)

```bash
examples/libero/spatial/evaluate.sh --serve
```

From the prepared simulator, run `examples/libero/spatial/evaluate.sh` to evaluate Spatial. To check a single observation, run `python examples/libero/client.py`. [Simulator setup](../examples/libero/README.md#run-the-evaluation) · [SPPRO offline inference](../examples/sppro/README.md)
