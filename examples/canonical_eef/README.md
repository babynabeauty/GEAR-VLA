# Custom Robot RLDS Example

RLDS is the production data boundary. Recordings must first be written as a
valid TFDS/RLDS dataset containing `dataset_info.json` and TFRecord shards.
Training reads images, language and robot fields from the same episode and
builds canonical supervision online.

`gear_vla.examples.minimal_rlds_adapter` is the only robot-specific dataset
code in this example. It defines:

- `RLDSDatasetSpec`: registry name, schema version, policy robot kind, primary
  camera, and optional default subsets;
- `decode_eef_episode()`: reached EEF pose, optional absolute commands,
  gripper and joints, with access to episode-level calibration;
- `decode_observation()`: images plus step- or episode-level language.

The framework owns TFDS discovery, stable episode/step ordinals, temporal
resampling, canonical 20D actions, masks, sharding, normalization, distributed
DataLoader iteration and record construction.

Compute normalization statistics for a 20 Hz custom RLDS dataset:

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

Use the matching `data_config.yaml` block in both training stages. The module
is imported before adapter lookup, so normalization and training use the same
decoder. Keep the source and target clocks, duration, subsets and adapter schema
identical between the statistics command and training config.

This example reuses the existing `sppro` policy transform. The supplied
`data_config.yaml` selects the existing `sppro_fold_v7` projector branch because
the published `iflybot_vlm` checkpoint has a fixed projector bank. A physically
different robot must map its data into that branch and register its own policy
config/input/output adapter so training and deployment share controller
coordinates. Adding a new projector name requires a newly trained checkpoint
and is not supported by the published checkpoint loader.
