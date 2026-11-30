# Release checklist

Use this checklist for every public tag.

## Source snapshot

- [ ] `git status --short` is empty after the release commit.
- [ ] No `checkpoints/`, `artifacts/`, `data/`, `logs/`, `runs/`, `.venv/`, or
      generated office documents are in the release archive.
- [ ] Recipes contain no machine-specific paths or private repository names.
- [ ] The release tag and changelog identify the canonical training and policy
      recipes.

## When distributing external artifacts

- [ ] `configs/artifact_manifest.yaml` has a source URL, revision, SHA-256, and
      license for every external artifact.
- [ ] Checkpoint, tokenizer, normalization, and dataset contracts match the
      selected recipe.
- [ ] Any Hugging Face runtime download is pinned to a revision and documented.

## Provenance

- [ ] `THIRD_PARTY_NOTICES.md` and
      [`docs/release/third_party_audit.md`](release/third_party_audit.md) have
      no unresolved release blockers.
- [ ] Run `python scripts/check_wheels.py` to verify the source and license hashes.
- [ ] Verify the StarVLA publication ancestry documented in the release audit.
- [ ] Check that each wheel includes its own notices and that VGGT is installed
      from the revision in `requirements/vggt.txt`.
- [ ] A source and dependency scan finds no credentials, private paths, W&B
      URLs, or local experiment logs.

## Verification

- [ ] Install with `python -m pip install -e ".[dev]"` in a clean Python 3.10
      or 3.11 environment.
- [ ] Run `python -m compileall -q src packages scripts examples`.
- [ ] Run `python -m pytest -q`.
- [ ] Run `python -m ruff check .`.
- [ ] Build and install both wheels with `python -m build` in a clean checkout.
- [ ] Run the public import and lightweight-client smoke tests after wheel
      installation.
