from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

from gear_vla.training.metrics import MetricAccumulator, reduce_weighted_metrics
from gear_vla.training.parallel import barrier, initialize_distributed


def main() -> None:
    output_path = Path(sys.argv[1])
    runtime = initialize_distributed()
    accumulator = MetricAccumulator()
    if runtime.rank == 0:
        accumulator.update({"loss/total": 2.0}, weight=1)
    else:
        accumulator.update({"loss/total": 8.0}, weight=3)
    metrics = reduce_weighted_metrics(
        accumulator.tensor_state(device=torch.device("cpu")),
        distributed_runtime=runtime,
    )
    if runtime.is_primary:
        output_path.write_text(json.dumps(metrics), encoding="utf-8")
    barrier()


if __name__ == "__main__":
    main()
