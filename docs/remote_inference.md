# Deploy your fine-tuned policy

Run the model server on a machine with the [model dependencies and 9B backbone](../README.md#installation). The client can run on the same machine or a robot computer with the lightweight `gear-vla-client` package. Commands assume a GEAR-VLA checkout on each host.

## Serve your training checkpoint

For the [single-arm example](../examples/canonical_eef/README.md), start the server on port 7000. It loads the latest saved step and the normalization statistics saved with it.

```bash
python scripts/serve_policy.py --config gear_vla_single_arm --run-dir runs/gear_vla_single_arm
```

Add `--step 5000` to select a specific training step. To move that checkpoint to another machine, copy both files under the same numbered directory. The destination model host also needs `checkpoints/gear_vla_9b/`.

```text
runs/gear_vla_single_arm/5000/
├── model.safetensors
└── assets/sppro/norm_stats.json
```

Pass the copied directory to the server.

```bash
python scripts/serve_policy.py --config gear_vla_single_arm --checkpoint runs/gear_vla_single_arm/5000
```

## Send one observation

Run the matching client in a second terminal. Its sample observation contains two RGB images, a tool pose, gripper openness, seven joint positions, and a language instruction.

```bash
python -m pip install ./packages/gear-vla-client
python examples/canonical_eef/client.py
```

The client prints `(30, 7)`. Each of the 30 predictions specifies target XYZ, a rotation vector, and a gripper command. To use a remote server, pass `--host` followed by its hostname or IP address. Replace the sample observation with your measurements to integrate a robot. [Client source](../examples/canonical_eef/client.py) · [Robot-side runtime](../packages/gear-vla-client/README.md)

## Run in the simulator

For a checkpoint trained with the LIBERO recipe, select the matching LIBERO preset. The trainer stores the statistics under `assets/libero/norm_stats.json` in each checkpoint. The server returns `(15, 7)` so the client can execute 15 actions before replanning. [LIBERO training and evaluation scripts](../examples/libero/README.md#run-the-evaluation)

```bash
python scripts/serve_policy.py --config gear_vla_libero --run-dir runs/gear_vla_libero
```

From a second terminal, use `python examples/libero/client.py` to check one observation or `examples/libero/run_all_suites.sh` to run the prepared simulator. For SPPRO recordings, the [offline example](../examples/sppro/README.md) accepts a saved observation.
