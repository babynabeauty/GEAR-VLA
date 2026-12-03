# Fine-tune GEAR-VLA on your robot

Use `my_robot` to fine-tune GEAR-VLA Base and serve the resulting policy. The example uses demonstrations from a seven-joint arm with an external camera and a wrist camera. Run commands from the repository root. [Training config](train.yaml) · [Serving config](policy.yaml) · [中文指南](../../docs/finetuning_zh.md#使用自己的数据微调)

On a Linux CUDA training host, install the model and training dependencies, including the `rlds` and `distributed` extras, and download the pinned 9B backbone. [Installation](../../README.md#installation)

## 1. Prepare the demonstrations

If your demonstrations are already TFDS/RLDS, place the `train` split with its `dataset_info.json` and TFRecord shards under `data/my_robot/`. The sample adapter reads the following fields.

| Field | Expected value |
| --- | --- |
| `observation.eef_pose` | `4 × 4` reached tool pose in the robot base frame, with translation in metres |
| `observation.gripper_open` | Gripper openness from 0 (closed) to 1 (open) |
| `observation.joint_position` | Seven joint positions in a consistent order, in radians for revolute joints |
| `observation.image`, `observation.wrist_image` | External and wrist RGB images, `uint8` in height × width × 3 layout |
| `language_instruction` | A string or UTF-8 bytes, at step or episode level |

For raw recordings, the example converter accepts one `.npz` per episode in `recordings/`. Store arrays named `eef_pose`, `gripper_open`, `joint_position`, `image` and `wrist_image` with the same leading time dimension, and a scalar string `language_instruction`. After installing the training dependencies, run this command to write the `train` split to `data/my_robot/1.0.0/`. [Example converter](convert_data.py)

```bash
python examples/custom_robot/convert_data.py recordings
```

The sample uses the future reached poses as action targets. It reads a 20 Hz recording and constructs 30 target actions over one second. For a different recording rate or location, edit `data.source` in the training YAML before computing statistics. For different field names or separate controller commands, adapt `decode_eef_episode` and `decode_observation` and set `data.source.adapter` and `adapter_modules` to your registered implementation. [Training YAML](train.yaml) · [Sample decoder](../../src/gear_vla/examples/minimal_rlds_adapter.py) · [RLDS interface](../../docs/online_data_pipeline.md)

## 2. Train from Base

Supply the compatible frozen dual-frame LAPA tokenizer at `artifacts/lapa/tokenizer.ckpt`. The recipe uses it to generate training targets. Then download the Base weights, compute statistics, and start training. [Base weights](https://huggingface.co/yuanzhang/GEAR-VLA/tree/main/gear_vla_base)

```bash
hf download yuanzhang/GEAR-VLA gear_vla_base/model.safetensors gear_vla_base/config.json --local-dir checkpoints
python scripts/compute_norm_stats.py --config my_robot
torchrun --standalone --nproc-per-node=8 scripts/train.py --config my_robot
```

For a new experiment, append `--exp-name trial2` to the training command. Serve that run by appending the same option to the server command below. To continue the original run, use `--resume-step 5000`. [Recorded training hardware](../../README.md#installation)

The statistics command writes `artifacts/my_robot/norm_stats.json`. Training uses eight CUDA GPUs, bfloat16, and DeepSpeed ZeRO-1. The first saved step contains both files needed to serve your policy.

```text
runs/my_robot/5000/
├── model.safetensors
└── assets/my_robot/norm_stats.json
```

## 3. Serve your checkpoint

Start the server after a checkpoint has been saved. It loads the highest saved step and its statistics. To select a particular step, append `--step 5000`.

```bash
python scripts/serve_policy.py --config my_robot --run-dir runs/my_robot
```

From a second terminal, send one example observation. The client prints `(30, 7)`. Each row contains an absolute target XYZ, a rotation vector in radians, and a gripper command. For this template, **+1 closes** and **−1 opens** the gripper. The threshold value of exactly 0.5 produces 0.

```bash
python -m pip install ./packages/gear-vla-client
python examples/custom_robot/client.py
```

To connect your robot, replace the example's two RGB frames, measured TCP state (XYZ, WXYZ quaternion, gripper openness), seven joint positions and instruction with live values. The training adapter reads a pose matrix from disk and the serving adapter reads a quaternion from the client. Both describe the same tool in the same base frame. Match the gripper sign and control frame to your controller before executing the returned poses. [Client request](client.py) · [Serving preset](policy.yaml) · [Remote deployment](../../docs/remote_inference.md)

## Adapt the template

Copy `examples/custom_robot/` for your project and pass the copied `train.yaml` or `policy.yaml` to `--config`. Set the training `name` and the data, statistics, and run paths. Use the same `asset_id` in both YAML files so the server finds the statistics saved for that dataset. For a different TFDS directory name, pass `--dataset-name` to the converter and set `data.source.path` to that directory.

The bundled decoder expects the fields above. For a different robot schema, register your decoder and select it in the training config. The `sppro` entries select the state/action adapter and a pretrained projector in Base. A change to the dataset name alone keeps those settings. [Sample decoder](../../src/gear_vla/examples/minimal_rlds_adapter.py) · [RLDS adapter interface](../../docs/online_data_pipeline.md)
