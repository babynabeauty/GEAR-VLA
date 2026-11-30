# SPPRO Example

Write recordings as RLDS/TFDS, then use an SPPRO-schema
`RLDSDatasetAdapter`. The minimal reached-EEF schema in
`gear_vla.examples.minimal_rlds_adapter` is a starting point. Training decodes
each episode and constructs canonical targets online.

```bash
python scripts/compute_norm_stats.py \
  --source-root data/sppro_rlds \
  --output artifacts/sppro_norm.json \
  --adapter my_robot \
  --adapter-module gear_vla.examples.minimal_rlds_adapter \
  --source-action-frequency-hz 30
```

The same converter transforms reached EEF trajectories into 30-step
anchored-relative rmat6d actions, pads missing arm slots, and produces explicit
state/action masks during statistics and training.

No SPPRO training YAML is bundled until its real RLDS schema adapter is
available. Offline inference uses the same `SPPROInputs` and `SPPROOutputs`
transforms as training and serving:

```bash
python examples/sppro/run_policy.py \
  --config configs/policy/sppro_policy.yaml \
  --checkpoint checkpoints/sppro_stage2/checkpoints/step-100000-epoch-00-loss=inf.pt \
  --observation observation.npz
```

The policy YAML must set `normalization_path` to a matching explicit
normalization JSON. The selected `step-*.pt` file contains the versioned
behavior contract and the `vlm`, `action_head`, and `state_projector` model
sections only.
Training exact resume selects the model `.pt` and requires its same-name
`step-*.state/` runtime sidecar; the sidecar is never a policy input.

The observation NPZ contains `state`, `joint_positions`, `cam_head`, and
`cam_left`; bimanual setups additionally provide `cam_right`. Published SPPRO
checkpoints use a 34D state-projector input, so `joint_positions` is required
unless the caller provides explicit unnormalized canonical
`state_projector_inputs`. The same statistics normalize all 34 coordinates.
