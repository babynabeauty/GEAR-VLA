# Model and training presets

Pass a preset name or a YAML file to `scripts/train.py --config` and `scripts/serve_policy.py --config`. Each command uses its own set of presets. The Python entry points are `get_config` for training and `get_policy_config` for serving.

## Policies

| Preset | Policy | Normalization |
| --- | --- | --- |
| [`gear_vla_libero`](policy/gear_vla_libero.yaml) | The policy used in the recorded four-suite evaluation | `checkpoints/gear_vla_libero/norm_stats.json` supplied with the evaluated weights |
| [`gear_vla_libero_finetune`](policy/gear_vla_libero_finetune.yaml) | A policy produced by the supplied LIBERO training recipes | `artifacts/libero/norm_stats.json` matching the training data |
| [`gear_vla_sppro`](policy/gear_vla_sppro.yaml) | SPPRO offline inference | `artifacts/sppro/norm_stats.json` |

For a training run, `--run-dir` loads the latest checkpoint and the run's own `norm_stats.json`. Add `--step 5000` to select a particular save. For a standalone weight file, `--checkpoint` uses the normalization path in the policy preset. The evaluated preset preserves its original action-conditioning settings.

## Training

| Preset | Dataset and objective | Initialization |
| --- | --- | --- |
| [`gear_vla_libero_align`](stage1/gear_vla_libero_align.yaml) | Optional state-projector alignment | Base VLA |
| [`gear_vla_libero_finetune`](stage2/gear_vla_libero_finetune.yaml) | Multi-suite fine-tuning with text, latent-action, and flow losses | Base VLA |
| [`gear_vla_libero_joint`](stage2/gear_vla_libero_joint.yaml) | Multi-suite latent-action and flow training | Suite warm start |
| [`gear_vla_libero_90`](stage2/gear_vla_libero_90.yaml) | Flow matching on LIBERO-90 | Suite warm start |
| [`gear_vla_libero_spatial`](stage2/gear_vla_libero_spatial.yaml) | Flow matching on Spatial | Suite warm start |
| [`gear_vla_libero_object`](stage2/gear_vla_libero_object.yaml) | Flow matching on Object | Suite warm start |
| [`gear_vla_libero_goal`](stage2/gear_vla_libero_goal.yaml) | Flow matching on Goal | Suite warm start |
| [`gear_vla_libero_long`](stage2/gear_vla_libero_long.yaml) | Flow matching on Long (`libero_10` in LIBERO) | Suite warm start |

The base VLA at `checkpoints/gear_vla_base/model.pt` initializes alignment and general fine-tuning. Joint training and the five suite-specific recipes use the step-270000 policy. Place its Safetensors index and all 13 shards in `checkpoints/libero-warm-start/`. To use another directory or an existing `.pt` checkpoint, set `GEAR_VLA_WARM_START` to its path. [Artifact manifest](artifact_manifest.yaml)

All LIBERO training presets use `data/libero_abs_rlds/`, `artifacts/libero/norm_stats.json`, and the LAPA tokenizer at `artifacts/lapa/tokenizer.ckpt`. The per-suite presets apply wrist or state dropout with probability 0.4 each. The data subsets, losses, and dropout probabilities are specified in each YAML.

Training writes `runs/<preset>/norm_stats.json` and `runs/<preset>/checkpoints/step-XXXXXX.pt`. Each training checkpoint has a same-stem `.state/` directory for exact resume. To continue an existing run, use its saved configuration and matching checkpoint. The loaders accept older recipe paths and weight filenames.

When moving a run, set `model.base_model_path` in the recipe to the new backbone directory. Trainer state v3 verifies the model, tokenizer, and processor files by content. For v2 states, the loader compares the old and new directories when both are accessible. If the original directory is unavailable, it logs a warning and uses the supplied backbone.

The small-model templates [Stage 1](stage1/debug_stage1.yaml) and [Stage 2](stage2/debug_stage2.yaml) use a user-supplied RLDS source. The CPU test suite generates its own inputs.
