# LIBERO

Run a GEAR-VLA policy in the LIBERO simulator, or fine-tune a policy on absolute-pose RLDS demonstrations. Commands below run from the repository root. The simulator setup targets x86-64 Linux. [中文指南](../../docs/libero_tutorial_zh.md)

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

On the simulator machine, prepare the environment from a [LIBERO checkout](https://github.com/Lifelong-Robot-Learning/LIBERO) and run one suite:

```bash
examples/libero/setup.sh /path/to/LIBERO
examples/libero/run_evaluation.sh --suite libero_spatial --host 127.0.0.1 --port 7000
```

After moving the checkout, rerun `setup.sh` with the same LIBERO source tree to regenerate the simulator's local asset paths. Published evaluation records identify the simulator source by its fingerprint.

For a remote policy server, set `--host` to the model machine's address. The server also exposes `/healthz`. To check the connection and camera pipeline, add `--task-id 0 --max-steps 2 --no-video`. For a complete five-suite run:

```bash
for suite in libero_spatial libero_object libero_goal libero_10 libero_90; do
  examples/libero/run_evaluation.sh \
    --suite "$suite" --seed 7 --trials-per-task 1 --no-video \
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

Install `.[rlds,distributed]` in the model environment. Prepare the following inputs alongside the backbone. The full VLA warm start, LAPA tokenizer, policy statistics, and converted RLDS data are supplied separately from the backbone.

| Input | Location |
| --- | --- |
| Base VLA warm start for the general recipe | `checkpoints/gear_vla_base/model.pt` |
| Frozen LAPA tokenizer | `artifacts/lapa/tokenizer.ckpt` |
| Training normalization | `artifacts/libero/norm_stats.json` |
| Absolute-pose RLDS dataset | `data/libero_abs_rlds/` |

The reference data contains 5,616 demonstrations across Spatial, Object, Goal, Long, and LIBERO-90. Training converts 20 Hz source trajectories to 30 Hz model targets. For a different dataset, compute statistics using the same adapter, sampling rates, and one-second action horizon:

```bash
python scripts/compute_norm_stats.py \
  --source-root data/libero_abs_rlds --adapter libero \
  --source-action-frequency-hz 20 --target-action-frequency-hz 30 \
  --action-duration-seconds 1 --output artifacts/libero/norm_stats.json
```

Use a separate output path when preparing statistics for another policy. To launch the general recipe or a suite-specific run:

```bash
STAGE2_GPUS=8 examples/libero/run_post_training.sh stage2 gear_vla_libero_finetune

# The suite recipes use the later pretrained VLA warm start.
export GEAR_VLA_WARM_START=/path/to/pretrained-policy.pt
STAGE2_GPUS=8 examples/libero/run_post_training.sh stage2 gear_vla_libero_spatial
```

The launcher checks the selected recipe's inputs, then starts `torchrun`. The [preset guide](../../configs/README.md) documents the losses, input weights, and suite choices.

## Use a training checkpoint

The training output contains `norm_stats.json` and `checkpoints/step-XXXXXX.pt`. For a newly trained policy, use the fine-tuning deployment preset and the same normalization used for that run:

```bash
python scripts/serve_policy.py --config gear_vla_libero_finetune \
  --checkpoint runs/gear_vla_libero_finetune/checkpoints/step-005000.pt
```

To resume training, use the immutable step file and keep its same-stem `.state/` directory next to it. Use the saved recipe, original world size, and optimizer layout:

```bash
torchrun --standalone --nproc-per-node=8 scripts/train.py \
  --config gear_vla_libero_finetune --resume-from runs/gear_vla_libero_finetune/checkpoints/step-005000.pt
```

The `latest-checkpoint.pt` copy is convenient for inference. For old runs, the loader also accepts step files with their original epoch and loss suffixes.
