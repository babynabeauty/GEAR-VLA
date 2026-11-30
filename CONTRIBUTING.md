# Contributing to GEAR-VLA

Changes should preserve the public contracts documented in the README and the
data/normalization contracts validated by the configuration loader.

Before opening a pull request:

```bash
python -m pip install -c constraints/cpu.txt -e ".[dev]"
python -m pip install -c constraints/cpu.txt -e packages/gear-vla-client
python -m ruff check .
python -m pytest -q
```

The CPU tests use synthetic inputs and temporary artifacts; they do not need
published weights, RLDS datasets, or CUDA. Ruff currently checks syntax and
undefined-name correctness. Ruff excludes `third_party/` to preserve vendored source. Run
`python scripts/check_wheels.py` to verify the file and license inventory.
`constraints/cpu.txt` records tested direct versions, not a full dependency lock.

Keep model weights, datasets, logs, W&B output, and experiment checkpoints out
of Git. Do not add credentials or machine-specific paths to YAML, source, or
documentation. Changes that copy upstream code must include its source,
revision, copyright, and license in the same pull request.

Small behavior changes should include a focused regression test. Changes to a
training or serving recipe should update the README and artifact manifest when
the required inputs or output contract changes.
