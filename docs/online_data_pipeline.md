# RLDS Online Data Pipeline

RLDS/TFDS is the only training data format. Each episode is decoded and
canonicalized while the DataLoader iterates it.

```text
RLDS/TFDS episode
  -> RLDSDatasetAdapter
  -> reached EEF state + optional absolute command + images/language
  -> canonicalize_eef_trajectory()
  -> canonical state, action chunks, joints and validity masks
  -> RobotAdapter normalization
  -> model
```

## Responsibilities

| Layer | Owns |
| --- | --- |
| `RldsStorage` | CPU-only TFDS opening, part discovery and stable episode enumeration |
| `RLDSDatasetSpec` | Adapter name, schema version, robot kind, split, cameras and default subsets |
| `RLDSDatasetAdapter` | Robot-specific EEF, command, joint, image and language decoding |
| `RldsDataSource` | Storage composition, stable episode IDs and adapter validation |
| `canonicalize_eef_trajectory` | Time resampling, anchored-relative 20D actions and masks |
| `RldsDataset` | Rank/worker sharding, episode streaming, shuffle and training records |
| `RobotAdapter` | Shared training and deployment normalization and controller transforms |

Adapters should only interpret source fields. They must not filter steps,
resample trajectories, normalize values, shard data or construct model inputs.

## Adapter Interface

```python
class RLDSDatasetAdapter(Protocol):
    spec: RLDSDatasetSpec

    def decode_eef_episode(
        self,
        *,
        episode_id: str,
        episode_metadata: Mapping[str, Any],
        steps: Iterable[Mapping[str, Any]],
    ) -> AbsoluteEEFSequence: ...

    def decode_observation(
        self,
        *,
        episode_metadata: Mapping[str, Any],
        step: Mapping[str, Any],
    ) -> RLDSObservation: ...
```

The framework owns episode IDs and `0..N-1` step IDs. An adapter must return
one EEF frame for every source step. `camera_valid_mask` must match the cameras
returned by every decoded observation.

## Canonical Contract

`AbsoluteEEFSequence.left` and `.right` contain reached EEF poses and gripper
state. Optional `.left_command` and `.right_command` contain absolute
controller commands. Reached poses always form the current state and relative
transform anchor; command trajectories only provide future action targets.

Each arm uses `xyz + rmat6d + gripper`, producing a fixed 20D bimanual layout.
Missing arms use identity-pose values with false masks. Translation is linearly
interpolated, rotation uses SO(3) SLERP, and gripper commands use causal hold.
Targets past an episode end clamp to the final row and remain supervised as
hold targets. Explicit segment boundaries stop a chunk and mask later targets.

## Configuration

```yaml
data:
  source:
    path: data/my_robot_rlds
    adapter: my_robot
    adapter_modules: [my_package.rlds_adapter]
    action_frequency_hz: 20.0
    video_frequency_hz: 20.0
  norm_stats: artifacts/my_robot_norm.json
```

Generate exact masked statistics through the same online converter:

```bash
python scripts/compute_norm_stats.py \
  --source-root data/my_robot_rlds \
  --output artifacts/my_robot_norm.json \
  --adapter my_robot \
  --adapter-module my_package.rlds_adapter \
  --source-action-frequency-hz 20 \
  --target-action-frequency-hz 30 \
  --action-duration-seconds 1
```

Training and normalization must use the same adapter, source action frequency,
target action frequency, duration and subset selection. New artifacts use the
`gear-vla-canonical-norm-v2` format and record the adapter name and schema
version. Their contract fixes `anchored_relative` control,
`rmat6d_grouped_column` rotations, source-row window alignment, and
`clamp_last_and_supervise` episode tails.
