# iFlyBotVLA / GearVLA Parity Matrix

This document is the behavior contract for the two repositories:

- The external pretraining implementation is the reference checkpoint producer.
- `gear-vla` is the public API, training, and deployment surface.

This is a historical comparison, not a claim that the current release matches
an unavailable pretraining checkout. Recipe defaults have changed; current
configuration files and tests take precedence.

The class/module names are intentionally different. A row is a parity issue
only when it changes tensors, gradients, sampling, action decoding, or the
accepted wire protocol.

## Contract

| Area | Pretraining repository | GearVLA | Status / decision |
| --- | --- | --- | --- |
| Flow time sampling | `sample_time` and `skewed_timestep_sample` | Same formulas in `models/flow_matching.py` | Aligned |
| Flow path | `x_t=t*noise+(1-t)*action`, `u_t=noise-action` | Same | Aligned |
| Multi-noise reduction | Configurable count, current default 5, losses summed | Configurable count, recipe must set 5, losses summed | Explicit recipe value required |
| Invalid action mask | Empty mask raises | Must raise, never silently return zero | Aligned by implementation |
| DiT proprio condition | Current core uses masked raw 20D state | Uses the same masked raw 20D state | Fixed behavior; no projector fallback |
| State projector context | 34D state projector feeds VLM context tokens | Same public context path | Aligned |
| Rotation objective | Legacy `use_rmat_loss` is velocity-space concat | Clean-action SO(3) auxiliary is a separate option | Do not call these equivalent; parity recipes use weight 0 until both use the same mode |
| Action-side modality dropout | Not part of the confirmed borrowed DiT path | Optional Gear feature | Disabled in parity recipes; enable only with a matching implementation in both repos |
| VLM/DiT KV boundary | Strict prefix mask before the selected auxiliary boundary | Same latent/full-prefix boundary contract | Aligned for valid sequences; Gear rejects/repairs invalid generated LAPA ids differently |
| Euler inference | Five steps, `t=1` to `t=0` | Same, with injectable noise for tests | Aligned |
| Images | Three fixed views, training resize/order | Canonical LIBERO client uses the same camera byte transforms and 448 resize | Aligned at the canonical EEF wire seam |
| LIBERO state/action | Left-slot 10D state, bimanual 20D anchored-relative RMat6D, live OSC site anchor | Same | Aligned |
| LIBERO wire protocol | `libero_eef_site_rmat6d_v1`, `osc_grip_site`, left arm, absolute target output | Same fields and metadata are required | Aligned; generic clients remain opt-in adapters |
| Optimizer | AdamW decay/no-decay groups; `pretrain_stage_2` uses VLM LR=`base/10`, action LR=`base`, VLM-only warmup | Generic single-group AdamW by default | Intentional training-engine gap; parity mode/recipe is required before claiming numerical equivalence |
| Accumulation | Accelerate/DeepSpeed boundary update, current launcher GA=4 | Trainer boundary update, recipe currently GA=1 | Same ordering; effective batch differs by recipe |
| Checkpoint semantics | Reference-style `step-*.pt` with `contract` plus `vlm`, `action_head`, and `state_projector`; normalization is an explicit JSON | Same model payload selected with CLI `--checkpoint` plus explicit normalization JSON; exact optimizer/RNG/data-loader resume lives in a separate `.state/` sidecar | Current model weights and shapes are required; extra projector tensors are ignored; exact resume also binds the model config and runtime state |
| RLDS inventory/sharding | Canonical union inventory, duplicate/corrupt shard checks, capacity assignment | Generic recursive discovery and offset sharding | Not numerically interchangeable for distributed union datasets |
| Active-arm RNG | `iflybot-arm-v1` seed domain with rank/worker-local streams | Same seed domain and stream; eligibility is derived from the canonical state mask | Aligned for valid single-arm records; source-adapter eligibility remains a comparison precondition |

## Required configuration

For a GearVLA run intended to reproduce the current pretraining algorithm, set
all behavior-changing fields explicitly in the YAML rather than relying on
dataclass defaults:

```yaml
model:
  multi_noise_samples: 5
  rotation_aux_loss_weight: 0.0
  modality_dropout_enabled: false
```

## Public comparison seams

Cross-repository tests should compare only these stable seams:

1. `iFlyBotVLA.forward` / `predict_action` and `GearVLA.compute_loss` /
   `sample_actions` with the same tensors, masks, random seed, and conditioning
   mode.
2. The canonical LIBERO request builder and policy output decoder.
3. The checkpoint model-weight mapping.

Internal helper names, import paths, and the training-process resume files are
not parity evidence by themselves.
