# SPPRO Example

Write recordings as RLDS/TFDS, then use an SPPRO-schema
`RLDSDatasetAdapter`. The minimal reached-EEF schema in
`gear_vla.examples.minimal_rlds_adapter` is a starting point. Training decodes
each episode and constructs canonical targets online.

```bash
python scripts/compute_norm_stats.py --config examples/sppro/data_config.yaml
```

The same converter transforms reached EEF trajectories into 30-step
anchored-relative rmat6d actions, pads missing arm slots, and produces explicit
state/action masks during statistics and training.

The [sample data configuration](data_config.yaml) expects a 30 Hz export under
`data/sppro_rlds/` that follows the example adapter's schema. For a different
recording schema, configure its adapter before computing statistics. To run offline inference from the [single-arm example](../canonical_eef/README.md), use a saved checkpoint and a recorded observation.

```bash
python examples/sppro/run_policy.py --config gear_vla_single_arm --checkpoint runs/gear_vla_single_arm/5000 --observation observation.npz
```

The single-arm preset loads the weights and `assets/sppro/norm_stats.json` from that checkpoint directory. For a compatible bimanual checkpoint, select the `gear_vla_sppro` preset. It also supports legacy standalone weights with statistics at `artifacts/sppro/norm_stats.json`.
For exact resume, keep the complete numbered training directory. Older
`.pt` checkpoints use a matching `.state/` directory.

The observation NPZ contains `state`, `joint_positions`, `cam_head`, and
`cam_left`. Bimanual setups additionally provide `cam_right`. These presets use a 34D state-projector input, so `joint_positions` is required
unless the caller provides explicit unnormalized canonical
`state_projector_inputs`. The same statistics normalize all 34 coordinates.
