# LIBERO Post-Training and Evaluation

中文用户请先阅读 [`docs/libero_tutorial_zh.md`](../../docs/libero_tutorial_zh.md)。
它区分了历史 `step-061439` 评测配方、当前 per-suite 微调配置、短 rollout 和正式
四套评测，并给出资源与环境版本记录。

This is the complete LIBERO workflow from a reference iFlyBotVLA checkpoint to
a deployable post-trained policy. The checked-in recipes consume the native
reference-style `step-*.pt` format directly.

The workflow has one strict artifact boundary:

```text
20 Hz absolute-pose RLDS
  -> LIBERO RLDS adapter
  -> online canonical conversion
     - 1 second per action chunk
     - 20 source intervals -> 30 model intervals
     - translation: linear interpolation
     - rotation: SO(3) SLERP before rmat6d
     - gripper: causal zero-order hold
  -> matching canonical normalization
  -> Stage 2 full-policy finetuning (FAST context; FAST CE weight zero)
  -> step-*.pt policy weights + explicit normalization JSON
```

Training decodes each complete RLDS episode. Reached EEF state supplies the
current state and relative anchor; the 7D absolute action supplies future
command targets. Images, prompts, canonical actions and masks are assembled in
the same DataLoader iteration.

## 1. Install

Python 3.10 or newer and PyTorch 2.3 or newer are required.

```bash
python -m pip install -e ".[rlds,distributed,tracking]"
python -m pip install -r requirements/vggt.txt
python -m pip install -e packages/gear-vla-client
```

Set up a LIBERO checkout for evaluation. This copies LIBERO into the ignored
`.venv/libero-source` area and does not modify the source checkout:

```bash
examples/libero/setup.sh /path/to/LIBERO
```

## 2. Supply external artifacts and data

Weights and datasets are not included and have no public download URLs yet.
See [the artifact manifest](../../configs/artifact_manifest.yaml) for the
required set. Use the same normalization file for training and serving.

Create these repository-local links:

```text
checkpoints/
├── iflybot_vlm_vggt/       # fixed 151674-token InternVL + VGGT base
└── pretrained-vla.pt       # reference contract + three model sections

artifacts/
├── dual.ckpt              # frozen LAPA tokenizer
└── libero_30hz_norm_v5_reference_tail/
    └── norm.json          # matching LIBERO canonical normalization

data/
└── libero_abs_rlds/       # absolute-pose LIBERO RLDS root
```

Example setup:

```bash
mkdir -p checkpoints artifacts data
ln -s /path/to/iFlyBotVLM-VGGT-ZeroInit checkpoints/iflybot_vlm_vggt
ln -s /path/to/step-005000-epoch-00-loss=0.0000.pt checkpoints/pretrained-vla.pt
ln -s /path/to/dual.ckpt artifacts/dual.ckpt
mkdir -p artifacts/libero_30hz_norm_v5_reference_tail
ln -s /path/to/pretrain_eef_norm_30hz_v5_reference_tail/libero_abs_union/norm.json \
  artifacts/libero_30hz_norm_v5_reference_tail/norm.json
ln -s /path/to/libero-xvla-rlds-abspose data/libero_abs_rlds
```

The selected file must contain only the versioned `contract` and `model`
payload. The model mapping contains `vlm`, `action_head`, and `state_projector`.
`checkpoints/iflybot_vlm_vggt` supplies the matching fixed-vocabulary
architecture and processors. Direct Stage 2 fine-tuning requires all current
model weights, including the `libero_abs_union` projector branch.

## 3. Prepare normalization

The source dataset stores reached EEF state and one 7D absolute pose command at
20 Hz. Stage 2 uses the precomputed reference-tail statistics at
`artifacts/libero_30hz_norm_v5_reference_tail/norm.json`. The artifact is bound
to `libero_abs_union`, 20 Hz source actions, a 30-step one-second target, the
anchored-relative grouped-column rmat6d layout, source-row alignment, and
clamped supervised episode tails.

Do not recompute this artifact for the published weights. Only a new dataset or
a new training run with intentionally new statistics should run:

```bash
python scripts/compute_norm_stats.py \
  --source-root data/libero_abs_rlds \
  --output artifacts/libero_new_run_norm/norm.json \
  --adapter libero \
  --source-action-frequency-hz 20 \
  --target-action-frequency-hz 30 \
  --action-duration-seconds 1
```

The command iterates the same adapter and canonicalizer as training. Each
anchor produces 30 future commands. Targets past the episode end clamp to the
last command and remain valid hold supervision. Do not replace statistics for
an existing `step-*.pt` model file; training and deployment must use its matching
normalization JSON.

## 4. Understand the LAPA target

The LAPA input is an image pair spanning the same one-second action chunk. For
LIBERO at 20 Hz, the pair uses source offsets `[0, 20]`. One image pair produces
the configured eight spatial latent codes; eight codes do not imply eight
temporal transitions. Images remain in RLDS and are decoded only while training.

`source_action_frequency_hz` and `source_video_frequency_hz` are independent
configuration fields. A new adapter must map both clocks onto its stable source
row or timestamp identity; do not infer one clock from the other.

## 5. Run Stage 2 directly

The supplied local launcher verifies every required resource first:

```bash
GEAR_VLA_PYTHON=/path/to/env/bin/python \
  STAGE2_GPUS=8 examples/libero/run_post_training.sh stage2
```

The launcher defaults to `configs/stage2/libero_stage2.yaml`. Its `stage1`
subcommand remains available for experiments that intentionally need
projector-only alignment, but Stage 2 does not consume that output in this
direct-warm-start recipe. Pass a second argument to select another recipe; the
resource checks then follow that config, including `${GEAR_VLA_PRETRAINED_270K}`
for the 270k and per-suite flow-only recipes:

```bash
export GEAR_VLA_PRETRAINED_270K=/path/to/step-270000-epoch-00-loss=0.8113.pt
STAGE2_GPUS=8 examples/libero/run_post_training.sh stage2 \
  configs/stage2/libero_stage2_flow_only_libero_spatial_drop40.yaml
```

Stage 2:

- loads `checkpoints/pretrained-vla.pt` directly as a model-only warm start;
- trains the action expert, state projector, language model, geometry connector,
  and VGGT modules;
- supervises both flow matching and online LAPA latent-ID prediction;
- teacher-forces FAST prompt/payload tokens as context while assigning their CE
  positions zero objective weight;
- uses DeepSpeed ZeRO-1 and writes the same `step-*.pt` plus `.state/` layout
  under `checkpoints/libero_stage2_safe12_fast_context_no_fast_ce/checkpoints/`.

The checked-in recipe uses all five subsets. Remove `libero_90` from
`data.source.subsets` to train only on the four standard evaluation
suites.

For a same-stage exact resume, keep the config unchanged and select the
same-step model `.pt`. The trainer resolves its same-name `.state/` sidecar:

```bash
torchrun --standalone --nproc-per-node=8 \
  scripts/train.py \
  --config configs/stage2/libero_stage2.yaml \
  --resume-from checkpoints/libero_stage2_safe12_fast_context_no_fast_ce/checkpoints/step-005000-epoch-00-loss=inf.pt
```

Exact resume requires both the immutable model payload and its matching runtime
state directory. A standalone `.pt` remains valid for warm start and inference.

## 6. Serve and evaluate

The model file contains the three weight sections and small format metadata.
The policy config must set `normalization_path` to the normalization JSON used
for training.

Start the model server:

```bash
python scripts/serve_policy.py \
  --config configs/policy/libero_policy.yaml \
  --checkpoint checkpoints/libero_stage2_safe12_fast_context_no_fast_ce/checkpoints/step-100000-epoch-00-loss=inf.pt \
  --port 7000
```

Run a standard suite from a second terminal:

```bash
examples/libero/run_evaluation.sh \
  --suite libero_spatial \
  --host 127.0.0.1 \
  --port 7000
```

For a quick smoke rollout:

```bash
examples/libero/run_evaluation.sh \
  --suite libero_spatial \
  --task-id 0 \
  --trials-per-task 1 \
  --max-steps 2 \
  --no-video
```

The default policy uses 10 denoising steps and predicts a 30-step chunk.
Evaluation executes 15 actions in order and then replans. The policy disables
FAST tokens during prompt-only inference; the reference training recipe uses
them for teacher-forced context. Match the LIBERO environment control rate
to the model action rate; the client does not resample action chunks at runtime.

## 7. Use another dataset

LIBERO is one concrete `RLDSDatasetAdapter`; another robot uses the same
converter and training format. Only the adapter name and import module change:

```text
RLDS -> registered RLDSDatasetAdapter -> online canonical conversion -> model

model output -> RobotAdapter outputs
```

To add a dataset or robot:

1. Write the recordings as RLDS/TFDS.
2. Implement and register `RLDSDatasetSpec + RLDSDatasetAdapter` for reached
   EEF state, optional command trajectories and observation fields.
3. Compute normalization with `compute_norm_stats.py --adapter NAME`.
4. Train with the same `data.source.adapter` and module settings.
5. Add a `RobotAdapter` when controller coordinates differ from an existing
   policy adapter.

See `gear_vla.examples.minimal_rlds_adapter` for the complete minimal adapter
and `docs/online_data_pipeline.md` for the contracts.

## LIBERO data scope

The absolute-pose release used here contains 5,616 demonstrations:

| subset | episodes |
| --- | ---: |
| `libero_spatial` | 434 |
| `libero_object` | 451 |
| `libero_goal` | 428 |
| `libero_10` | 379 |
| `libero_90` | 3,924 |

The four evaluation suites contain 10 benchmark tasks each. The local
`libero_90` data contains 89 of its 90 scene-tasks; the missing demonstration
task is `pick up the butter and put it in the basket`.

The evaluation client uses the same head/wrist camera order as training,
converts canonical anchored-relative actions to absolute target poses, switches
LIBERO `OSC_POSE` into absolute mode, and executes the targets directly.
