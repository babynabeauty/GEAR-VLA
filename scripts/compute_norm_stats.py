#!/usr/bin/env python3
"""Compute normalization statistics through online RLDS conversion."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import sys


REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPOSITORY_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from gear_vla.datasets.rlds import RldsDataSource, RldsSourceConfig
from gear_vla.datasets.rlds_normalization import (
    write_rlds_normalization_artifact,
)
from gear_vla.shared.temporal import ActionTimebase


@dataclass(frozen=True)
class Args:
    source_root: Path
    output: Path
    adapter: str
    adapter_modules: tuple[str, ...]
    source_action_frequency_hz: float
    target_action_frequency_hz: float
    action_duration_seconds: float
    subsets: tuple[str, ...]
    private_threadpool_size: int
    max_samples: int | None


def parse_args(argv: Sequence[str] | None = None) -> Args:
    parser = argparse.ArgumentParser(
        description="Compute canonical normalization directly from RLDS."
    )
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--adapter", required=True)
    parser.add_argument("--adapter-module", action="append", default=[])
    parser.add_argument("--source-action-frequency-hz", type=float, required=True)
    parser.add_argument("--target-action-frequency-hz", type=float, default=30.0)
    parser.add_argument("--action-duration-seconds", type=float, default=1.0)
    parser.add_argument("--subsets", nargs="*", default=())
    parser.add_argument("--private-threadpool-size", type=int, default=2)
    parser.add_argument("--max-samples", type=int)
    values = parser.parse_args(argv)
    return Args(
        source_root=values.source_root,
        output=values.output,
        adapter=values.adapter,
        adapter_modules=tuple(values.adapter_module),
        source_action_frequency_hz=values.source_action_frequency_hz,
        target_action_frequency_hz=values.target_action_frequency_hz,
        action_duration_seconds=values.action_duration_seconds,
        subsets=tuple(values.subsets),
        private_threadpool_size=values.private_threadpool_size,
        max_samples=values.max_samples,
    )


def main(args: Args) -> dict[str, object]:
    source_config = RldsSourceConfig(
        path=args.source_root,
        adapter=args.adapter,
        adapter_modules=args.adapter_modules,
        action_frequency_hz=args.source_action_frequency_hz,
        subsets=args.subsets,
        private_threadpool_size=args.private_threadpool_size,
    )
    source_config.validate()
    source = RldsDataSource(
        source_config.path,
        adapter=source_config.resolve_adapter(),
        timebase=ActionTimebase(
            source_frequency_hz=source_config.action_frequency_hz,
            target_frequency_hz=args.target_action_frequency_hz,
            duration_seconds=args.action_duration_seconds,
        ),
        subsets=source_config.subsets,
        private_threadpool_size=source_config.private_threadpool_size,
    )
    artifact = write_rlds_normalization_artifact(
        source,
        args.output,
        max_samples=args.max_samples,
    )
    print(
        json.dumps(
            {
                "type": "normalization_complete",
                "source_format": artifact["source_format"],
                "output": str(args.output.resolve()),
                "artifact_hash": artifact["artifact_hash"],
            },
            sort_keys=True,
        ),
        flush=True,
    )
    return artifact


if __name__ == "__main__":
    main(parse_args())
