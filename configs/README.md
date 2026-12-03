# Model and training presets

Pass a preset name or a YAML file to `scripts/train.py --config` and `scripts/serve_policy.py --config`. Each of the five LIBERO suite names works for both commands. The Python entry points are `get_config` for training and `get_policy_config` for serving.

## Policies

| Preset | Policy | Normalization |
| --- | --- | --- |
| [`my_robot`](../examples/custom_robot/policy.yaml) | Single-arm policy from your demonstrations | `assets/my_robot/norm_stats.json` in the checkpoint directory |
| [`gear_vla_libero`](policy/gear_vla_libero.yaml) | Your LIBERO training checkpoint | `assets/libero/norm_stats.json` in the checkpoint directory |
| [`gear_vla_sppro`](policy/gear_vla_sppro.yaml) | SPPRO offline inference | `artifacts/sppro/norm_stats.json` |

For a training run, `--run-dir` loads the highest saved step and its statistics. Add `--step 5000` to select a step. For a portable checkpoint, pass its directory to `--checkpoint`.

## Training

| Preset | Dataset and objective | Initialization |
| --- | --- | --- |
| [`my_robot`](../examples/custom_robot/train.yaml) | Seven-joint, single-arm RLDS demonstrations with text, latent-action, and flow losses | GEAR-VLA Base |
| [`gear_vla_libero_align`](stage1/gear_vla_libero_align.yaml) | Optional state-projector alignment | GEAR-VLA Base |
| [`gear_vla_libero`](stage2/gear_vla_libero.yaml) | Multi-suite fine-tuning with text, latent-action, and flow losses | GEAR-VLA Base |
| [`gear_vla_libero_joint`](stage2/gear_vla_libero_joint.yaml) | Multi-suite latent-action and flow training | GEAR-VLA Base |
| [`gear_vla_libero_90`](stage2/gear_vla_libero_90.yaml) | Flow matching on LIBERO-90 | GEAR-VLA Base |
| [`gear_vla_libero_spatial`](stage2/gear_vla_libero_spatial.yaml) | Flow matching on Spatial | GEAR-VLA Base |
| [`gear_vla_libero_object`](stage2/gear_vla_libero_object.yaml) | Flow matching on Object | GEAR-VLA Base |
| [`gear_vla_libero_goal`](stage2/gear_vla_libero_goal.yaml) | Flow matching on Goal | GEAR-VLA Base |
| [`gear_vla_libero_long`](stage2/gear_vla_libero_long.yaml) | Flow matching on Long (`libero_10` in LIBERO) | GEAR-VLA Base |

All LIBERO recipes load `checkpoints/gear_vla_base/model.safetensors`. To select a different location, set `GEAR_VLA_BASE` to the checkpoint file or directory. [Artifact manifest](artifact_manifest.yaml)

All LIBERO training presets use `data/libero_abs_rlds/`, `artifacts/libero/norm_stats.json`, and the LAPA tokenizer at `artifacts/lapa/tokenizer.ckpt`. The five single-suite presets inherit the [shared settings](stage2/_libero_suite.yaml) and specify the differences in their own YAML. Spatial, Object, Goal and Long each drop the wrist view with probability 0.4 and the robot state with probability 0.4. LIBERO-90 uses 0.2 for each. [LIBERO-90 preset](stage2/gear_vla_libero_90.yaml)

At each checkpoint interval, the trainer writes weights, statistics, and the state for exact resume to `runs/<preset>/<step>/`. Set `data.asset_id` in the training YAML and `asset_id` in the serving YAML to the same name. The custom robot template uses `assets/my_robot/` and the LIBERO recipes use `assets/libero/`.

For existing `gear_vla_single_arm` runs, the original preset uses `data/my_robot_rlds/` and `runs/gear_vla_single_arm/`. A named `asset_id` selects the matching statistics directory. For a known older checkpoint saved under `assets/sppro/` or `assets/default/`, pass `--legacy-stats` when serving with `my_robot`. Older `.pt` checkpoints and their matching `.state/` directories can be resumed.

When moving a run, set `model.base_model_path` in the recipe to the new backbone directory. Trainer state v3 verifies the model, tokenizer, and processor files by content. For v2 states, the loader compares the old and new directories when both are accessible. If the original directory is unavailable, it logs a warning and uses the supplied backbone.

The small-model templates [Stage 1](stage1/debug_stage1.yaml) and [Stage 2](stage2/debug_stage2.yaml) use a user-supplied RLDS source. The CPU test suite generates its own inputs.
