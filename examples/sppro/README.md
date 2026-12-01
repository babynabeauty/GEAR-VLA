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
recording schema, configure its adapter before computing statistics. To run
offline inference, use the weights and statistics from the same policy run.

```bash
python examples/sppro/run_policy.py --checkpoint checkpoints/gear_vla_sppro/model.pt --observation observation.npz
```

The default `gear_vla_sppro` preset reads `artifacts/sppro/norm_stats.json`.
Use `--config` to select another policy YAML. The selected `.pt` file contains the versioned
behavior contract and the `vlm`, `action_head`, and `state_projector` model
sections only.
Training exact resume selects the model `.pt` and requires its same-name
`step-*.state/` runtime sidecar; the sidecar is never a policy input.

The observation NPZ contains `state`, `joint_positions`, `cam_head`, and
`cam_left`; bimanual setups additionally provide `cam_right`. Published SPPRO
checkpoints use a 34D state-projector input, so `joint_positions` is required
unless the caller provides explicit unnormalized canonical
`state_projector_inputs`. The same statistics normalize all 34 coordinates.
