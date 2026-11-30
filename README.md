# GearVLA

GearVLA is a PyTorch repository for post-training and deploying a
geometry-aware vision-language-action policy. It provides:

- an iFlyBotVLM/VGGT backbone with state-projector, FAST, LAPA, and
  flow-matching action conditioning;
- a two-stage RLDS post-training pipeline for state-projector alignment and
  full-policy fine-tuning;
- local and distributed training with DDP or DeepSpeed ZeRO;
- offline policy inference and a WebSocket server with a lightweight
  robot-side client; and
- an end-to-end LIBERO training and evaluation workflow.

Project paper: [iFlyBot-VLA Technical Report (arXiv:2511.01914)](https://arxiv.org/abs/2511.01914).
The repository also uses [VGGT](https://arxiv.org/abs/2503.11651) for geometric
features and follows the [LIBERO benchmark](https://arxiv.org/abs/2306.03310).

For the complete Chinese LIBERO walkthrough, including the verified historical
checkpoint, multi-GPU fine-tuning commands, serving, evaluation and result
aggregation, see [`docs/libero_tutorial_zh.md`](docs/libero_tutorial_zh.md).

GearVLA starts from an existing VLA checkpoint. Base VLM pretraining,
multi-source pretraining data repair, and historical checkpoint conversion are
outside this repository.

This source release includes the training and evaluation code and the licensed
FAST tokenizer assets. Full-model workflows install the pinned VGGT backend
from upstream. Weights, external tokenizer checkpoints, normalization artifacts
and datasets are supplied separately. The [third-party notices](THIRD_PARTY_NOTICES.md)
identify the terms for each included component. The [release audit](docs/release/third_party_audit.md)
records source comparisons and the StarVLA publication history.

## Requirements

| Workflow | Requirements |
| --- | --- |
| Core package | Python 3.10+, PyTorch 2.3+ |
| RLDS normalization and training | `rlds` dependencies (TensorFlow and TFDS) |
| Supplied Stage 2 recipe | NVIDIA GPUs, CUDA, `distributed` dependencies |
| Experiment tracking | Optional `tracking` dependencies |
| LIBERO evaluation | A LIBERO checkout and the Linux evaluation environment created by the bundled setup script |

The package pins Transformers to the validated 4.48 API line because the Qwen
cache and gradient-checkpointing adapter uses Transformers internals. The core
install also includes `accelerate`, which is required by the model loader when
`low_cpu_mem_usage=True` is enabled.

The full iFlyBotVLM/VGGT model is intended for NVIDIA GPU execution. Exact
memory requirements depend on batch size, image resolution, trainable modules,
and the selected DDP or ZeRO strategy. This repository does not yet publish a
validated VRAM matrix; measure the selected recipe before reserving production
hardware. The bundled LIBERO environment setup targets x86-64 Linux.

## Installation

Create a Python environment and install the model package with the extras used
by the complete training workflow:

```bash
python3.10 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[rlds,distributed,tracking]"
python -m pip install -r requirements/vggt.txt
```

For development and CI checks, install the development extra as well:

```bash
python -m pip install -c constraints/cpu.txt -e ".[dev]"
python -m pip install -c constraints/cpu.txt -e packages/gear-vla-client
python -m ruff check .
python -m pytest -q
```

The CPU tests need no model downloads or datasets. Supported recipes and
experimental variants are listed in [`configs/README.md`](configs/README.md).

Install the lightweight robot-side client separately. It has no PyTorch or
training dependency:

```bash
python -m pip install -e packages/gear-vla-client
```

For full-model inference from this checkout, install the core package and its
pinned geometry backend:

```bash
python -m pip install -e .
python -m pip install -r requirements/vggt.txt
```

Verify the core installation with:

```bash
python -c "import gear_vla; print(gear_vla.__version__)"
```

## Required Artifacts

Model weights and datasets are not bundled with this repository. The supplied
LIBERO recipes expect the following repository-local paths:

| Path | Purpose |
| --- | --- |
| `checkpoints/iflybot_vlm_vggt/` | Matching fixed-vocabulary iFlyBotVLM/VGGT base model and processors |
| `checkpoints/pretrained-vla.pt` | VLA warm-start weights with `vlm`, `action_head`, and `state_projector` sections |
| `artifacts/dual.ckpt` | Frozen LAPA tokenizer used to build online latent-action targets |
| `artifacts/libero_30hz_norm_v5_reference_tail/norm.json` | Normalization statistics matching the published LIBERO data contract |
| `data/libero_abs_rlds/` | Absolute-pose LIBERO dataset in RLDS/TFDS format |

There are currently no public download URLs encoded in this repository.
Obtain one mutually compatible artifact set from the checkpoint/data owner or
the corresponding pretraining run before starting the workflow. The
`/path/to/...` values below are placeholders for those local artifacts.
The complete path, purpose, and checksum fields are tracked in
[`configs/artifact_manifest.yaml`](configs/artifact_manifest.yaml); fill in
the external source and SHA-256 values when distributing those artifacts.

These may be real directories or symbolic links:

```bash
mkdir -p checkpoints artifacts/libero_30hz_norm_v5_reference_tail data
ln -s /path/to/iflybot-vlm-vggt checkpoints/iflybot_vlm_vggt
ln -s /path/to/pretrained-vla.pt checkpoints/pretrained-vla.pt
ln -s /path/to/dual.ckpt artifacts/dual.ckpt
ln -s /path/to/libero-norm.json \
  artifacts/libero_30hz_norm_v5_reference_tail/norm.json
ln -s /path/to/libero-rlds data/libero_abs_rlds
```

The experimental 270k recipes use a separately supplied warm start. Set its path
without editing the recipe:

```bash
export GEAR_VLA_PRETRAINED_270K=/path/to/pretrained-vla-270k.pt
```

The normalization JSON must come from the same adapter, source frequency,
target frequency, action horizon, and canonical coordinate convention as the
selected model weights. Do not silently replace the statistics for an existing
checkpoint.

## Running Inference

### Policy server

Select a policy recipe, its matching normalization JSON, and one explicit
weight-only checkpoint:

```bash
CHECKPOINT=/path/to/step-checkpoint.pt
python scripts/serve_policy.py \
  --config configs/policy/libero_policy.yaml \
  --checkpoint "${CHECKPOINT}" \
  --host 0.0.0.0 \
  --port 7000
```

The server exposes a WebSocket policy endpoint and an HTTP health check at
`/healthz`. Robot processes can install only
[`gear-vla-client`](packages/gear-vla-client/README.md) and keep the model
environment on a separate GPU machine.

### Embedded policy

The same policy can run in-process:

```python
import numpy as np

from gear_vla.policies.policy_config import get_policy_config
from gear_vla.policies.policy_factory import create_trained_policy

config = get_policy_config("configs/policy/libero_policy.yaml")
policy = create_trained_policy(
    config=config,
    checkpoint_path="/path/to/step-checkpoint.pt",
)

result = policy.infer(
    {
        # [xyz, first two rotation-matrix columns, gripper_open].
        "state": np.array(
            [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 1.0],
            dtype=np.float32,
        ),
        "request_format": "libero_eef_site_rmat6d_v1",
        "state_reference": "osc_grip_site",
        "active_arm": "left",
        "state_valid_mask": np.array([True, False]),
        "images": {
            "cam_head": np.zeros((448, 448, 3), dtype=np.uint8),
            "cam_left": np.zeros((448, 448, 3), dtype=np.uint8),
        },
        "prompt": "pick up the object",
    }
)
actions = result["actions"]
```

Robot adapters define the exact observation and output schema. See the
[SPPRO offline example](examples/sppro/README.md) and the
[LIBERO workflow](examples/libero/README.md) for concrete payloads.

## Post-Training on LIBERO

The checked-in LIBERO recipe directly fine-tunes a compatible pretrained VLA
checkpoint. It does not run the optional state-projector alignment stage:

| Stage | Config | Trainable components |
| --- | --- | --- |
| Full-policy fine-tuning | [`configs/stage2/libero_stage2.yaml`](configs/stage2/libero_stage2.yaml) | Action expert, selected state projector, language model, geometry connector, and VGGT |

Stage 2 streams complete RLDS episodes and builds canonical state and action
targets online. The default recipes use a one-second action chunk, converting
20 Hz source trajectories into 30 model steps with linear translation
interpolation, SO(3) rotation interpolation, and causal gripper hold.

The published full-policy recipes target CUDA multi-process DeepSpeed runs and
are documented with eight processes. They currently require at least two
processes; this release does not claim a single-GPU full-model fine-tuning
recipe. The debug configurations are suitable for CPU and single-process smoke
checks.

### 1. Prepare normalization

Use the supplied normalization artifact when reproducing the supplied LIBERO
recipe. For a new dataset or an intentionally new normalization contract,
compute statistics through the same adapter and canonicalizer used by training:

```bash
python scripts/compute_norm_stats.py \
  --source-root data/libero_abs_rlds \
  --output artifacts/libero_new_run_norm/norm.json \
  --adapter libero \
  --source-action-frequency-hz 20 \
  --target-action-frequency-hz 30 \
  --action-duration-seconds 1
```

Set `data.norm_stats` in the training config and `normalization_path` in the
policy config to the resulting JSON.

### 2. Run Stage 2

The bundled launcher checks the required files before starting:

```bash
GEAR_VLA_PYTHON=/path/to/env/bin/python \
  STAGE2_GPUS=8 examples/libero/run_post_training.sh stage2
```

The launcher defaults to `configs/stage2/libero_stage2.yaml`. To run another
recipe, pass its config as the second argument; 270k flow-only recipes check
`${GEAR_VLA_PRETRAINED_270K}` instead of `checkpoints/pretrained-vla.pt`:

```bash
export GEAR_VLA_PRETRAINED_270K=/path/to/pretrained-vla-270k.pt
STAGE2_GPUS=8 examples/libero/run_post_training.sh stage2 \
  configs/stage2/libero_stage2_flow_only_libero_spatial_drop40.yaml
```

The underlying entry point also works directly with `torchrun`:

```bash
torchrun --standalone --nproc-per-node=8 \
  scripts/train.py --config configs/stage2/libero_stage2.yaml
```

Stage 2 loads `checkpoints/pretrained-vla.pt` as the model-only warm start
selected by `weight_loader.path`. The recipe teacher-forces FAST tokens as
context but gives their CE positions zero weight, while retaining online LAPA
latent-ID supervision, text CE, and flow matching.

Stage 2 writes deployable model files to
`checkpoints/libero_stage2_safe12_fast_context_no_fast_ce/checkpoints/`. Pass one of those `.pt`
files to `scripts/serve_policy.py --checkpoint`; the public policy recipe
selects the reference normalization JSON under `artifacts/`.

The flow-only variants under `configs/stage2/` use
`${GEAR_VLA_PRETRAINED_270K}` and the same portable normalization path. They
fail early with a missing-environment-variable error if the external warm
start has not been configured.

### 3. Resume an interrupted run

Exact resume requires a model `.pt` file and its same-name `.state/` directory:

```bash
CHECKPOINT=/path/to/checkpoints/step-checkpoint.pt
torchrun --standalone --nproc-per-node=8 \
  scripts/train.py \
  --config configs/stage2/libero_stage2.yaml \
  --resume-from "${CHECKPOINT}"
```

The stage, optimizer mode, model configuration, world size, and parallel layout
must match the saved run. A standalone `.pt` file is still valid as a warm
start or policy input, but it is not an exact training resume.

For scheduler-managed jobs, set `GEAR_VLA_GRACEFUL_STOP_FILE` to a shared path.
Creating that file requests a synchronized stop at the next optimizer boundary
and saves both the immutable model checkpoint and its runtime sidecar.

## LIBERO Evaluation

Prepare an isolated LIBERO runtime from an existing checkout:

```bash
examples/libero/setup.sh /path/to/LIBERO
```

Start the policy server, then run a suite from another terminal:

```bash
examples/libero/run_evaluation.sh \
  --suite libero_spatial \
  --host 127.0.0.1 \
  --port 7000
```

Run a short smoke rollout with:

```bash
examples/libero/run_evaluation.sh \
  --suite libero_spatial \
  --task-id 0 \
  --trials-per-task 1 \
  --max-steps 2 \
  --no-video
```

The four standard suites are shown below. The code name `libero_10` is the
benchmark's Long suite; `libero_90` is an additional 90-task stress test.

| Benchmark name | Code name | Tasks | Dedicated checkpoint in this workspace |
| --- | --- | ---: | --- |
| Spatial | `libero_spatial` | 10 | available (25k) |
| Object | `libero_object` | 10 | available (20k) |
| Goal | `libero_goal` | 10 | waiting for RLDS data (50k target) |
| Long | `libero_10` | 10 | available (20k) |
| Average | mean of the four rows above | — | computed from evaluation results |

The current joint-checkpoint verification (one trial per task, 2026-09-15)
was Spatial 100%, Object 80%, Goal 90%, and Long 80%, giving an arithmetic
average of 87.5%. These are recorded evaluation results, not a claim that every
checkpoint or random seed reaches the same score. A dedicated Goal run is
prepared but currently waits for the missing RLDS data directory; it will
replace the provisional row after training and evaluation.

Detailed provenance and the calculation are in
[`docs/libero_results.md`](docs/libero_results.md); the per-task record is in
[`docs/libero_results.json`](docs/libero_results.json).

Evaluate each suite after starting the policy server:

```bash
for suite in libero_spatial libero_object libero_goal libero_10; do
  examples/libero/run_evaluation.sh \
    --suite "${suite}" \
    --host 127.0.0.1 --port 7000 \
    --trials-per-task 1 --no-video
done
```

The full setup, artifact contract, rollout settings, and dataset scope are
documented in [`docs/libero_tutorial_zh.md`](docs/libero_tutorial_zh.md) and
[`examples/libero/README.md`](examples/libero/README.md).

## Training API

Training is configured by YAML and launched with `torchrun`:

```bash
export GEAR_VLA_PRETRAINED_270K=/path/to/pretrained-vla-270k.pt
torchrun --standalone --nproc-per-node=8 \
  scripts/train.py \
  --config configs/stage2/libero_stage2_flow_only_libero_goal_drop40.yaml
```

Change `data.source.subsets` and `checkpoint_dir` for another suite. Resume an
interrupted run with its matching runtime sidecar:

```bash
torchrun --standalone --nproc-per-node=8 \
  scripts/train.py \
  --config configs/stage2/libero_stage2_flow_only_libero_goal_drop40.yaml \
  --resume-from checkpoints/libero_stage2_flow_only_libero_goal_drop40/checkpoints/step-XXXXX.pt
```

The training entry point is [`scripts/train.py`](scripts/train.py); the
trainer, data loader, optimizer, and checkpoint APIs live under
`gear_vla.training`.

## Testing API

Run the repository checks before a release:

```bash
python -m compileall -q src packages scripts examples
python -m ruff check .
python -m pytest -q
```

The CPU test suite does not download model weights or start MuJoCo. Use
`examples/libero/run_evaluation.sh` for the GPU simulator evaluation API above.

## Model Parameters

The published recipe uses the iFlyBotVLM/VGGT backbone and a flow-matching
action expert:

| Parameter | Value |
| --- | ---: |
| Total parameters | 9,063,308,180 |
| Trainable parameters in Stage 2 | 8,750,548,372 |
| Base checkpoint | 17.7 GB bf16, external artifact |
| Input image size | 448 px |
| Action horizon | 30 steps at 30 Hz |
| Action / state dimension | 20 / 20 |
| Action expert | hidden size 1,024; 16 heads; flow matching |
| Inference | 10 denoising steps; execute 15 actions, then replan |
| Modality dropout | wrist 0.4; state 0.4; keep 0.2 in per-suite recipes |

Parameter counts come from the checked training configuration and include the
backbone. Weight files and datasets are not committed to GitHub; see
[`configs/artifact_manifest.yaml`](configs/artifact_manifest.yaml).

## Extending GearVLA to Your Data

RLDS/TFDS is the training storage boundary. To add a dataset or robot:

1. Write complete episodes as RLDS/TFDS.
2. Implement and register an `RLDSDatasetAdapter` that decodes reached EEF
   state, optional absolute commands, joints, images, and language.
3. Compute normalization with the same adapter and temporal settings used by
   training.
4. Define Stage 1 and Stage 2 YAML recipes for the new source and robot.
5. Add a `RobotAdapter` when the controller coordinates differ from an
   existing policy adapter.

The published `iflybot_vlm` checkpoint has a fixed 13-branch state-projector
bank. A custom dataset must map to one of those existing branches; adding a new
projector name requires a newly trained checkpoint and is outside the published
checkpoint-loading contract. The [custom RLDS example](examples/canonical_eef/README.md)
uses `sppro_fold_v7` for this reason.

The minimal implementation is
[`gear_vla.examples.minimal_rlds_adapter`](src/gear_vla/examples/minimal_rlds_adapter.py).
See the [custom RLDS example](examples/canonical_eef/README.md) and
[`docs/online_data_pipeline.md`](docs/online_data_pipeline.md) for field
ownership and extension contracts.

The repository does not yet include a ready-to-run generic robot training
YAML. Start by validating the minimal adapter through the normalization path:

```bash
python scripts/compute_norm_stats.py \
  --source-root data/my_robot_rlds \
  --output artifacts/my_robot_norm.json \
  --adapter my_robot \
  --adapter-module gear_vla.examples.minimal_rlds_adapter \
  --source-action-frequency-hz 20 \
  --target-action-frequency-hz 30 \
  --action-duration-seconds 1
```

Then copy the LIBERO Stage 1 and Stage 2 recipes and explicitly replace
`data.source.path`, `data.source.adapter`, `data.source.adapter_modules`, the
source frequencies, `data.robot`, `data.norm_stats`, `weight_loader.path`, and
the selected state projector. The deployment YAML must use the same robot
adapter and set `normalization_path` to the generated artifact.

```text
RLDS episode
  -> RLDSDatasetAdapter
  -> canonical anchored-relative EEF conversion
  -> shared RobotAdapter normalization
  -> Observation + TrainingTargets
  -> GearVLA.compute_loss()

step-*.pt + policy config + normalization JSON
  -> create_trained_policy()
  -> GearVLAPolicy.infer()
  -> WebSocketPolicyServer
  -> gear-vla-client
```

Training and deployment use the same robot input/output transforms, preventing
the two paths from silently using different state or action coordinates.

## Checkpoint Format

Warm starts, training outputs, and inference exchange one weight-only
reference-style payload:

```text
{
  "contract": { ... },
  "model": {
    "vlm": { ... },
    "action_head": { ... },
    "state_projector": { ... }
  }
}
```

Normalization, optimizer, scheduler, RNG, tracker, and distributed runtime
state are intentionally excluded. Exact resume stores those values in an
independent same-step sidecar:

```text
OUTPUT/
├── norm_stats.json
└── checkpoints/
    ├── latest-checkpoint.pt
    ├── step-XXXXXX-epoch-00-loss=inf.pt
    └── step-XXXXXX-epoch-00-loss=inf.state/
        ├── trainer_state.pt
        ├── tracker_state.json
        └── accelerator-state/  # sharded training only
```

Do not publish a `.state/` directory as model weights. It is runtime state and
is only meaningful with its matching `.pt` file and training configuration.

## Repository Layout

| Path | Contents |
| --- | --- |
| `src/gear_vla/models/` | Model configuration, conditioning, VLM, action expert, state projector, and checkpoint mapping |
| `src/gear_vla/datasets/` | RLDS storage contracts, adapters, canonical EEF conversion, and normalization |
| `src/gear_vla/training/` | Training config, data loading, optimizer, distributed runtime, checkpoints, metrics, and trainer |
| `src/gear_vla/policies/` | Shared robot transforms and trained-policy construction |
| `src/gear_vla/serving/` | WebSocket serialization and policy server |
| `packages/gear-vla-client/` | NumPy/WebSocket robot-side client and runtime |
| `configs/` | Stage 1, Stage 2, and policy YAML recipes |
| `configs/artifact_manifest.yaml` | External artifact paths and release metadata |
| `examples/libero/` | Complete LIBERO post-training and evaluation workflow |
| `examples/sppro/` | SPPRO offline inference example |
| `docs/release/` | Third-party audit and release evidence |

The following directories are runtime outputs and are intentionally ignored by
Git: `checkpoints/`, `artifacts/`, `data/`, `logs/`, `runs/`, `.venv/`,
`build/`, and `dist/`. Do not include them when creating a source archive.

## Troubleshooting

| Problem | Resolution |
| --- | --- |
| Base-model files are missing | Set `model.base_model_path` to the matching iFlyBotVLM/VGGT directory and processors. |
| Normalization validation fails | Use an explicit JSON generated for the same adapter and canonical timebase; keep training and policy configs aligned. |
| Stage 2 cannot initialize DeepSpeed | Install `.[distributed]`, verify CUDA is available, and launch through `torchrun`. |
| Exact resume rejects a checkpoint | Restore the matching `.state/` sidecar and use the same stage, model config, optimizer mode, world size, and parallel strategy. |
| Policy checkpoint loading fails | Verify the checkpoint contract and the required `vlm`, `action_head`, and `state_projector` sections. |
| LIBERO imports or rendering fail | Run `examples/libero/setup.sh` and launch evaluation through `run_evaluation.sh` instead of invoking `evaluate.py` directly. |

## License

GearVLA's original contributions are Apache-2.0. Included third-party code and
FAST assets retain the terms in [Third-Party Notices](THIRD_PARTY_NOTICES.md).
The separately installed VGGT backend uses the agreement at the pinned revision.
