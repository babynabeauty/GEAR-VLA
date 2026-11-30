# Changelog

## Unreleased

- Training and serving accept named presets or explicit YAML files.
- Public recipes use `gear_vla_vlm` and the LIBERO server reports `gear_vla_libero`.
  New weight files use `gear-vla-policy-v3`. The loader accepts earlier names
  and maps `sppro_fold_v7` to the original `sppro` weight index.
- LIBERO summaries identify the shared policy by SHA-256 across machines and
  record its filename. New trainer states verify a relocated backbone by content.
- New training checkpoints use `step-XXXXXX.pt` and record the step inside the
  weight file. The loader accepts checkpoints from earlier versions.
- The model guide links the public GEAR-VLA-9B backbone and documents the
  weights and statistics required by the LIBERO policy.

## 0.1.0 source release

- Initial source release preparation for GEAR-VLA training, policy serving,
  LIBERO evaluation, and the lightweight robot-side client.
- Added artifact, third-party provenance, installation, and release checklists.
- Added LAPA, UniVLA, Phenaki and OpenPI/msgpack-numpy notices, including license
  copies in both packages that distribute the serializer.
- Moved the unchanged upstream VGGT implementation to a pinned external install.
- Retained the two latest StarVLA changes as separate attributed rebased commits and
  corrected the evaluator digest against the two supplied source snapshots.
- Model weights and datasets are external artifacts.
