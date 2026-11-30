from __future__ import annotations

import json
import os
from pathlib import Path
import socket
import subprocess
import sys

import pytest


REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def test_two_ranks_compute_one_sample_weighted_metric(tmp_path: Path) -> None:
    probe = None
    try:
        probe = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        probe.bind(("127.0.0.1", 0))
    except PermissionError:
        pytest.skip("The execution sandbox does not permit c10d loopback sockets.")
    finally:
        if probe is not None:
            probe.close()
    result_path = tmp_path / "metrics.json"
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--standalone",
            "--nproc-per-node=2",
            str(Path(__file__).with_name("distributed_metric_worker.py")),
            str(result_path),
        ],
        cwd=REPOSITORY_ROOT,
        env={
            **os.environ,
            "CUDA_VISIBLE_DEVICES": "",
            "PYTHONPATH": str(REPOSITORY_ROOT / "src"),
        },
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result_path.read_text()) == {"loss/total": 6.5}
