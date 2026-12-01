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

Place a 20 Hz custom RLDS export in `data/my_robot_rlds/` and compute its normalization statistics with the supplied data configuration.

```bash
python scripts/compute_norm_stats.py --config examples/canonical_eef/data_config.yaml
```

Use the same `data` section in both training stages. It sets the decoder, clocks,
subsets, and output path for normalization. [Example data configuration](data_config.yaml)

This example reuses the existing `sppro` policy transform. The supplied
`data_config.yaml` selects the existing `sppro` projector branch because
the published `gear_vla_vlm` checkpoint has a fixed projector bank. A physically
different robot must map its data into that branch and register its own policy
config/input/output adapter so training and deployment share controller
coordinates. Adding a new projector name requires a newly trained checkpoint
and is not supported by the published checkpoint loader.
