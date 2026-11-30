# Recipes

Paths are relative to the repository root. Training and policy artifact paths
may contain `${VARIABLE}`; an unset or empty variable is rejected. Supply the
matching weights and normalization before launching a real model. See
[`artifact_manifest.yaml`](artifact_manifest.yaml) for the required files.

| Recipe | Purpose | Warm start | Objective / runtime |
| --- | --- | --- | --- |
| `stage1/debug_stage1.yaml`, `stage2/debug_stage2.yaml` | Small-model templates, requiring a user-supplied debug RLDS source | None / Stage 1 | Use the CPU tests for a data-free smoke run |
| `stage1/libero_stage1.yaml` | Optional state-projector alignment | `checkpoints/pretrained-vla.pt` | Flow objective |
| `stage2/libero_stage2.yaml` | Reference post-training recipe | `checkpoints/pretrained-vla.pt` | Text + LAPA + flow; FAST context with zero FAST CE; ZeRO-1 |
| `stage2/libero_stage2_flow_only.yaml` | Historical filename: **joint LAPA + flow**, not flow-only | `${GEAR_VLA_PRETRAINED_270K}` | LAPA weight 1, flow weight 1; ZeRO-3 |
| `stage2/libero_stage2_flow_only_libero90.yaml` | LIBERO-90 flow training | `${GEAR_VLA_PRETRAINED_270K}` | Flow only; ZeRO-3 |
| `stage2/libero_stage2_flow_only_libero_*_drop40.yaml` | Per-suite flow training | `${GEAR_VLA_PRETRAINED_270K}` | Flow only; ZeRO-3; mutually exclusive wrist/state dropout |
| `policy/libero_policy.yaml` | LIBERO deployment defaults | Explicit `--checkpoint` | Prompt-only inference, FAST disabled, 10 denoising / 15 executed steps |
| `policy/libero_policy_joint270k.yaml` | Recorded joint270k step-061439 deployment | Explicit `--checkpoint` | Historical norm file and detach-action conditioning |
| `policy/sppro_policy.yaml` | SPPRO deployment template | Explicit `--checkpoint` | Requires SPPRO normalization |

The experimental recipes record intended settings, not a validated benchmark
result. Copy a recipe and choose a new `checkpoint_dir` and tracking run name
for each new run. Use the original run's full config for exact resume.

All LIBERO recipes now use
`artifacts/libero_30hz_norm_v5_reference_tail/norm.json`. This is a stable path
for the matching artifact; it does not make an arbitrary normalization file
compatible with every checkpoint. Keep each historical run's saved statistics.

The default launcher selects `stage2/libero_stage2.yaml`. Launch alternative
recipes explicitly with `torchrun scripts/train.py --config ...`.
