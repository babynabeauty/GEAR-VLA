# Third-party release audit

This source snapshot starts from GearVLA `15fca587feb4c9f93487e6250e8b3f789359b183`. [The file inventory](provenance.json) records local SHA-256 values, upstream comparison commits, Git blob IDs and the locations of the license copies. The historical import commit and the comparison commit are distinct fields.

## Source comparisons

- LAPA's attention, latent action model and NSVQ files correspond to `laq/laq_model/attention.py`, `latent_action_quantization.py` and `nsvq.py`. The preview matches 235 of 236, 240 of 260 and 175 of 195 nonblank, non-comment lines respectively, after trimming surrounding whitespace and preserving order. NSVQ also retains the original [MHVali notice](https://github.com/MHVali/Noise-Substitution-in-Vector-Quantization/blob/7773db022304c1d2b789900244363a5726829964/LICENSE.txt). LAPA credits Phenaki for latent action quantization and the attention code retains matching sections.
- UniVLA's `blocks.py` and `lam.py` correspond to `lapa/blocks.py` and `lapa/univla.py`. The same comparison matched 338 of 338 and 229 of 257 preview lines. The adjacent GearVLA codec loader and package initializer handle checkpoint loading and public exports.
- The `pack_array` and `unpack_array` function bodies in both serialization modules match OpenPI after normalizing the input argument name. OpenPI's source credits msgpack-numpy. Both licenses accompany both the source and binary distributions. The model package also credits the OpenPI WebSocket serving conventions used in its response timing and error handling.
- The FAST processor, tokenizer JSON and three configuration/metadata JSON files match upstream Git blobs. The local README, package marker and license copy are identified separately. The InternVL model files and FastChat template retain their upstream notices. The inventory links the comparison revisions.
- The archived VGGT tree contained 41 upstream Python files and four local package initializers. All 41 compared equal as Python syntax trees at `a288dd0f14786c93483e45524328726ab7b1b4ce` after translating the import namespace. The release keeps GearVLA's public VGGT class import and obtains the implementation from that pinned upstream dependency. No VGGT model, tracker or third-party geometry source is distributed in the GearVLA source tree or wheels.

## StarVLA publication history

The supplied GearVLA previews credit StarVLA for two LIBERO evaluator files. The archive identifies the GearVLA snapshot, while the original development repository and historical import commit were unavailable.

The [StarVLA license](https://github.com/starVLA/starVLA/blob/fcb00759f3b0fcc02aae71cc67aa7a3306317d5a/LICENSE) permits rebases and requires attribution and separate upstream commits. The standalone public branch starts with a snapshot of the parent of the two retained commits. It replays both upstream changes in their original order before importing GearVLA. Export the source ZIP for readers and use the Git branch for publication.

| Role | Original upstream commit | Commit on the publication branch | Git tree shared by the two versions |
| --- | --- | --- | --- |
| Starting snapshot | [`13d8ad43eb41`](https://github.com/starVLA/starVLA/commit/13d8ad43eb4128554c57227507055ecf9c3a62a2) | `d47acb103a68b78267a8d58bacaba2464670180d` | `779083f4bcc787d1c6684a5f75a1022572a6b6cc` |
| Retained upstream change 1 | [`99764f57339d`](https://github.com/starVLA/starVLA/commit/99764f57339d2d5e1e74f075d32066c5edac78ef) | `42ee421ad9167be68e60ae830ebf1b6adcfa6cd4` | `b8b873e87b07a1d324546d3086c476839eeeafc8` |
| Retained upstream change 2 | [`fcb00759f3b0`](https://github.com/starVLA/starVLA/commit/fcb00759f3b0fcc02aae71cc67aa7a3306317d5a) | `bd08ffd68969073a8fade901cdfc4750961f521c` | `83f8e5b9c7753458c2b84ed36319705fb0e127ac` |

Each replay preserves the upstream author and author date, original commit message, full file tree and binary diff to its parent. An `Upstream-Commit` trailer identifies the original object. Each replay has a new commit ID because it has a new parent and committer. The standalone branch includes these three StarVLA trees and the GearVLA release tree.

Inspect the history from the Git checkout:

```bash
git log --first-parent -4 --format="%h %T %s"
git show -s --format=%B HEAD^
git show -s --format=%B HEAD~2
```

## Evaluator digest

The evaluator in source snapshot `304405a` has SHA-256 `5d8e0f3813fdb48e44aec483b0d8b4277aa3d9fd0737e1774aa105f8e7b8593b`. Preview `15fca58` added simulator package versions, the LIBERO source fingerprint and the action chunk execution length. Its evaluator has SHA-256 `e5e772e1c8e14672d0d70383a259dae035d99577e7b78799a278547733407f38`. The current evaluator also writes portable checkpoint and simulator metadata. Its source digest is recorded in the `files` entry for `examples/libero/evaluate.py` in [the provenance inventory](provenance.json).

Run `python scripts/check_wheels.py` to verify the source inventory. Passing both wheel paths also checks their Python sources, license texts and distribution notices against the source tree.
