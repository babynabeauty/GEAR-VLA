# LIBERO

Run a GEAR-VLA policy in the LIBERO simulator, or fine-tune a policy on absolute-pose RLDS demonstrations. Commands below run from the repository root. The simulator setup targets x86-64 Linux. [中文指南](../../docs/libero_tutorial_zh.md)

[Fine-tune on demonstrations](#fine-tune) · [Deploy a checkpoint](../../docs/remote_inference.md) · [Run the evaluation](#run-the-evaluation)

## Prepare the model

Install the [inference dependencies](../../README.md#installation). Download the public 9B backbone using the revision recorded in the [artifact manifest](../../configs/artifact_manifest.yaml):

```python
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="yuanzhang/GEAR-VLA",
    revision="fef3809caab42dd736515354b355495459768763",
    local_dir="checkpoints/gear_vla_9b",
    ignore_patterns=["images/*"],
)
```

The action expert and robot-state projector are supplied in a separate policy checkpoint. To use the policy from the [archived four-suite run](../../docs/libero_results.md#archived-four-suite-run), place its weight file and the normalization JSON from the same run here:

```text
checkpoints/
├── gear_vla_9b/
└── gear_vla_libero/
    ├── model.pt
    └── norm_stats.json
```

You can also pass an existing weight file directly to `--checkpoint`. Each weight file contains the `vlm`, `action_head`, and `state_projector` sections. The preset specifies the path to the paired normalization JSON.

## Run the evaluation

Start the server on the model machine:

```bash
python scripts/serve_policy.py --config gear_vla_libero --checkpoint checkpoints/gear_vla_libero/model.pt
```

On the simulator machine, prepare the environment from a [LIBERO checkout](https://github.com/Lifelong-Robot-Learning/LIBERO) and run a two-step rollout. The client connects to the local server by default. For a remote server, add `--host` followed by the model machine's hostname.

```bash
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git ../LIBERO
examples/libero/setup.sh ../LIBERO
examples/libero/run_evaluation.sh --suite libero_spatial --task-id 0 --max-steps 2 --no-video --output-dir runs/libero_smoke
```

To reproduce an existing run, pass its LIBERO checkout to `setup.sh` and compare the recorded source fingerprint. Rerun setup after moving the checkout to regenerate the simulator's local asset paths.

The two-step rollout checks the camera and control pipeline and writes `runs/libero_smoke/summary.json`. To evaluate all five suites at full length, keep the same server running and launch the five-suite evaluation on the simulator machine.

```bash
examples/libero/run_all_suites.sh
```

This runs one rollout per task with seed 7 and writes the combined results to `runs/libero_eval/summary.json`. For a remote model server, pass its hostname as the first argument to `run_all_suites.sh`.

The client reads the head and left-wrist cameras and the reached end-effector pose. The policy predicts 30 actions at 30 Hz, and the client executes 15 before replanning. The simulator uses absolute target poses.

For in-process inference, load the policy using the [Python quick start](../../README.md#run-a-policy) and pass one observation. The two camera images are 448 × 448 RGB arrays. The ten state values contain XYZ, the first two rotation-matrix columns, and gripper openness, in that order.

```python
actions = policy.infer({
    "images": {"cam_head": head_rgb, "cam_left": wrist_rgb},
    "state": eef_state,
    "prompt": instruction,
    "request_format": "libero_eef_site_rmat6d_v1",
    "state_reference": "osc_grip_site",
    "active_arm": "left",
    "state_valid_mask": [True, False],
})["actions"]
```

## Fine-tune

### 1. Prepare the training inputs

Install the [model dependencies](../../README.md#installation) and download the [9B backbone](#prepare-the-model) on the training host. The general recipe uses CUDA, bfloat16, and DeepSpeed ZeRO-1.

```bash
python -m pip install -e ".[rlds,distributed]"
```

| Input | Location | How to obtain it |
| --- | --- | --- |
| Base VLA warm start | `checkpoints/gear_vla_base/model.pt` | Supply the full policy checkpoint for the general recipe. |
| Frozen LAPA tokenizer | `artifacts/lapa/tokenizer.ckpt` | Supply the tokenizer used to generate latent-action targets. |
| Absolute-pose RLDS demonstrations | `data/libero_abs_rlds/` | Supply a TFDS/RLDS export with a `train` split for each selected suite. |
| Training normalization | `artifacts/libero/norm_stats.json` | Compute it from those demonstrations in step 2, or use the statistics paired with the reference training data. |

The release manifest has a public download for the 9B backbone. The full VLA warm start and LAPA weights are separate inputs. [Artifact manifest](../../configs/artifact_manifest.yaml)

The general preset selects `libero_spatial`, `libero_object`, `libero_goal`, `libero_10`, and `libero_90`. Each suite name must appear as a directory component above its `dataset_info.json` and TFRecord shards, for example `data/libero_abs_rlds/libero_spatial/1.0.0/`. The project's public [vision-language dataset](https://huggingface.co/datasets/yuanzhang/GEAR-VLA-Dataset) contains question-answering and grounding samples. The policy trainer reads the following fields from robot demonstrations.

| RLDS field | Meaning used by the LIBERO adapter |
| --- | --- |
| `observation.image`, `observation.wrist_image` | RGB frames from the external camera and left wrist |
| `observation.state` | Reached XYZ, rotation vector, and two finger positions (8 values) |
| `action` | Absolute target XYZ, rotation vector, and gripper command (7 values) |
| `language_instruction` | Task instruction as text or UTF-8 bytes. It can also be supplied in the episode metadata. |

If the source stores delta actions, convert them to absolute targets in the controller frame before using this adapter. For a robot with different fields or camera conventions, follow the [custom RLDS adapter example](../canonical_eef/README.md).

### 2. Compute normalization

The reference data contains 5,616 demonstrations across the five suites. The recipe resamples 20 Hz trajectories to 30 Hz and predicts a one-second chunk. From the repository root, compute statistics with those same settings.

```bash
python scripts/compute_norm_stats.py --source-root data/libero_abs_rlds --adapter libero --source-action-frequency-hz 20 --output artifacts/libero/norm_stats.json
```

The command prints `normalization_complete` and the artifact hash, and writes the JSON read by `data.norm_stats`. For a new dataset, copy the [training YAML](../../configs/stage2/gear_vla_libero_finetune.yaml) and set `data.source.path`, `data.source.subsets`, `data.norm_stats`, and `checkpoint_dir` for that run. To compute statistics just for Spatial, add `--subsets libero_spatial` and choose a separate output path.

### 3. Train and find the checkpoint

Launch the general five-suite recipe on eight GPUs. To train with an edited YAML, pass `stage2` and its path to the same launcher.

```bash
examples/libero/run_post_training.sh
```

The launcher checks the selected inputs before starting `torchrun`. With the default recipe the first periodic save is `runs/gear_vla_libero_finetune/checkpoints/step-005000.pt`. Its `.state/` directory holds the optimizer and resume state. The training run also writes `runs/gear_vla_libero_finetune/norm_stats.json`.

For a suite-specific run, supply the later full VLA warm start used by the suite presets. The example assumes you placed that file at `checkpoints/libero_warm_start/model.pt`. [All five presets and their objectives](../../configs/README.md#training)

```bash
export GEAR_VLA_WARM_START=checkpoints/libero_warm_start/model.pt
examples/libero/run_post_training.sh stage2 gear_vla_libero_spatial
```

## Use a training checkpoint

Serve step 5000 with the normalization statistics saved in its training run.

```bash
python scripts/serve_policy.py --config gear_vla_libero_finetune --run-dir runs/gear_vla_libero_finetune --step 5000
```

Omit `--step 5000` to serve the latest saved checkpoint. When deploying on another host, copy the weight file and `norm_stats.json` with their relative paths intact. [Deployment layout and first client request](../../docs/remote_inference.md#serve-your-training-checkpoint)

To resume training, use the immutable step file and keep its same-stem `.state/` directory next to it. Use the saved recipe, original world size, and optimizer layout.

```bash
torchrun --standalone --nproc-per-node=8 scripts/train.py --config gear_vla_libero_finetune --resume-from runs/gear_vla_libero_finetune/checkpoints/step-005000.pt
```

For older runs with epoch and loss suffixes in the weight filename, use `--checkpoint` with the original filename and a policy preset pointing to the matching statistics.

## Try training and inference on CPU

These tests use generated examples and a small model. They cover two steps of fine-tuning, saving and loading the policy, and a request through a real WebSocket connection.

```bash
python -m pip install -e ".[dev]" -e ./packages/gear-vla-client
python -m pytest -q tests/training/test_stage2_smoke.py tests/serving/test_websocket_roundtrip.py
```
