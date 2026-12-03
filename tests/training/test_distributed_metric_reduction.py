from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from pathlib import Path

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
    rendezvous = ["--standalone"]
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "PYTHONPATH": str(REPOSITORY_ROOT / "src")}
    if sys.platform == "win32":
        # The Windows PyTorch wheel has Gloo but no libuv rendezvous server.
        rendezvous = ["--rdzv-backend=c10d", "--rdzv-conf=store_type=file",
                      "--rdzv-endpoint", str(tmp_path / "rendezvous"), "--local-addr=127.0.0.1"]
        env.update(USE_LIBUV="0", TORCH_DISABLE_SHARE_RDZV_TCP_STORE="1")
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            *rendezvous,
            "--nproc-per-node=2",
            str(Path(__file__).with_name("distributed_metric_worker.py")),
            str(result_path),
        ],
        cwd=REPOSITORY_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert json.loads(result_path.read_text()) == {"loss/total": 6.5}
