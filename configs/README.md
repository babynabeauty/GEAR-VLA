# Model and training presets

Pass a preset name or a YAML file to `scripts/train.py --config` and `scripts/serve_policy.py --config`. Each command uses its own set of presets. The Python entry points are `get_config` for training and `get_policy_config` for serving.

## Policies

| Preset | Policy | Normalization |
| --- | --- | --- |
| [`gear_vla_single_arm`](policy/gear_vla_single_arm.yaml) | Single-arm policy from your demonstrations | `assets/sppro/norm_stats.json` in the checkpoint directory |
| [`gear_vla_libero`](policy/gear_vla_libero.yaml) | Your LIBERO training checkpoint | `assets/libero/norm_stats.json` in the checkpoint directory |
| [`gear_vla_sppro`](policy/gear_vla_sppro.yaml) | SPPRO offline inference | `artifacts/sppro/norm_stats.json` |

For a training run, `--run-dir` loads the highest saved step and its statistics. Add `--step 5000` to select a step. For a portable checkpoint, pass its directory to `--checkpoint`.

## Training

| Preset | Dataset and objective | Initialization |
| --- | --- | --- |
| [`gear_vla_single_arm`](stage2/gear_vla_single_arm.yaml) | Seven-joint, single-arm RLDS demonstrations with text, latent-action, and flow losses | GEAR-VLA Base |
| [`gear_vla_libero_align`](stage1/gear_vla_libero_align.yaml) | Optional state-projector alignment | GEAR-VLA Base |
| [`gear_vla_libero`](stage2/gear_vla_libero.yaml) | Multi-suite fine-tuning with text, latent-action, and flow losses | GEAR-VLA Base |
| [`gear_vla_libero_joint`](stage2/gear_vla_libero_joint.yaml) | Multi-suite latent-action and flow training | GEAR-VLA Base |
| [`gear_vla_libero_90`](stage2/gear_vla_libero_90.yaml) | Flow matching on LIBERO-90 | GEAR-VLA Base |
| [`gear_vla_libero_spatial`](stage2/gear_vla_libero_spatial.yaml) | Flow matching on Spatial | GEAR-VLA Base |
| [`gear_vla_libero_object`](stage2/gear_vla_libero_object.yaml) | Flow matching on Object | GEAR-VLA Base |
| [`gear_vla_libero_goal`](stage2/gear_vla_libero_goal.yaml) | Flow matching on Goal | GEAR-VLA Base |
| [`gear_vla_libero_long`](stage2/gear_vla_libero_long.yaml) | Flow matching on Long (`libero_10` in LIBERO) | GEAR-VLA Base |

All LIBERO recipes load `checkpoints/gear_vla_base/model.safetensors`. To select a different location, set `GEAR_VLA_BASE` to the checkpoint file or directory. [Artifact manifest](artifact_manifest.yaml)

All LIBERO training presets use `data/libero_abs_rlds/`, `artifacts/libero/norm_stats.json`, and the LAPA tokenizer at `artifacts/lapa/tokenizer.ckpt`. The per-suite presets apply wrist or state dropout with probability 0.4 each. The data subsets, losses, and dropout probabilities are specified in each YAML.

At each checkpoint interval, the trainer writes weights, the paired statistics, and the state for exact resume to `runs/<preset>/<step>/`. The single-arm example saves its statistics under `assets/sppro/` and the LIBERO recipes use `assets/libero/`. Older `.pt` checkpoints and their matching `.state/` directories can also be resumed.

When moving a run, set `model.base_model_path` in the recipe to the new backbone directory. Trainer state v3 verifies the model, tokenizer, and processor files by content. For v2 states, the loader compares the old and new directories when both are accessible. If the original directory is unavailable, it logs a warning and uses the supplied backbone.

The small-model templates [Stage 1](stage1/debug_stage1.yaml) and [Stage 2](stage2/debug_stage2.yaml) use a user-supplied RLDS source. The CPU test suite generates its own inputs.
