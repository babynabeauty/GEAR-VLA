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
python scripts/serve_policy.py --config gear_vla_libero \
  --checkpoint checkpoints/gear_vla_libero/model.pt
```

On the simulator machine, prepare the environment from a [LIBERO checkout](https://github.com/Lifelong-Robot-Learning/LIBERO). Set `POLICY_HOST` to the model machine's hostname for remote inference, or use the loopback address below when both processes share a machine.

```bash
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git ../LIBERO
examples/libero/setup.sh ../LIBERO
export POLICY_HOST=127.0.0.1
examples/libero/run_evaluation.sh --host "$POLICY_HOST" --port 7000 \
  --suite libero_spatial --task-id 0 --max-steps 2 --no-video \
  --output-dir runs/libero_smoke
```

To reproduce an existing run, pass its LIBERO checkout to `setup.sh` and compare the recorded source fingerprint. Rerun setup after moving the checkout to regenerate the simulator's local asset paths.

The two-step rollout checks the camera and control pipeline and writes `runs/libero_smoke/summary.json`. The following loop evaluates all five suites at full length and saves them in a separate directory.

```bash
for suite in libero_spatial libero_object libero_goal libero_10 libero_90; do
  examples/libero/run_evaluation.sh \
    --host "$POLICY_HOST" --port 7000 --suite "$suite" --seed 7 --trials-per-task 1 --no-video \
    --output-dir "runs/libero_eval/$suite"
done
python examples/libero/summarize_results.py --run-root runs/libero_eval --require-libero-90 --execute-steps 15
```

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
python scripts/compute_norm_stats.py \
  --source-root data/libero_abs_rlds --adapter libero \
  --source-action-frequency-hz 20 --target-action-frequency-hz 30 \
  --action-duration-seconds 1 --output artifacts/libero/norm_stats.json
```

The command prints `normalization_complete` and the artifact hash, and writes the JSON read by `data.norm_stats`. For a new dataset, copy the [training YAML](../../configs/stage2/gear_vla_libero_finetune.yaml) and set `data.source.path`, `data.source.subsets`, `data.norm_stats`, and `checkpoint_dir` for that run. To compute statistics just for Spatial, add `--subsets libero_spatial` and choose a separate output path.

### 3. Train and find the checkpoint

Launch the general five-suite recipe. The same launcher accepts the path to your edited YAML in place of the preset name.

```bash
STAGE2_GPUS=8 examples/libero/run_post_training.sh stage2 gear_vla_libero_finetune
```

The launcher checks the selected inputs before starting `torchrun`. With the default recipe the first periodic save is `runs/gear_vla_libero_finetune/checkpoints/step-005000.pt`. Its `.state/` directory holds the optimizer and resume state. The training run also writes `runs/gear_vla_libero_finetune/norm_stats.json`.

For a suite-specific run, supply the later full VLA warm start used by the suite presets. The example assumes you placed that file at `checkpoints/libero_warm_start/model.pt`. [All five presets and their objectives](../../configs/README.md#training)

```bash
export GEAR_VLA_WARM_START=checkpoints/libero_warm_start/model.pt
STAGE2_GPUS=8 examples/libero/run_post_training.sh stage2 gear_vla_libero_spatial
```

## Use a training checkpoint

On the training machine, the fine-tuning deployment preset reads `artifacts/libero/norm_stats.json`. If that is the file used to train the policy, serve a saved step directly.

```bash
python scripts/serve_policy.py --config gear_vla_libero_finetune \
  --checkpoint runs/gear_vla_libero_finetune/checkpoints/step-005000.pt
```

To deploy on another host or use run-specific statistics, take the saved `.pt` and the run's `norm_stats.json` together. The [deployment guide](../../docs/remote_inference.md#serve-your-training-checkpoint) shows how to select them, check the server, and send the first request.

To resume training, use the immutable step file and keep its same-stem `.state/` directory next to it. Use the saved recipe, original world size, and optimizer layout.

```bash
torchrun --standalone --nproc-per-node=8 scripts/train.py \
  --config gear_vla_libero_finetune --resume-from runs/gear_vla_libero_finetune/checkpoints/step-005000.pt
```

The `latest-checkpoint.pt` copy is convenient for inference. For old runs, the loader also accepts step files with their original epoch and loss suffixes.

## Try training and inference on CPU

These tests run from a fresh checkout with generated examples and a small model. The first fine-tunes for two steps, saves the policy, and loads it for inference. The second sends a request through a real WebSocket connection. Both work without downloading the 9B backbone or supplying policy weights.

```bash
python -m pip install -e ".[dev]" -e ./packages/gear-vla-client
python -m pytest -q \
  tests/training/test_stage2_smoke.py::test_full_policy_finetuning_trains_two_steps_and_serves_checkpoint \
  tests/serving/test_websocket_roundtrip.py::test_websocket_server_and_lightweight_client_complete_one_request
```
