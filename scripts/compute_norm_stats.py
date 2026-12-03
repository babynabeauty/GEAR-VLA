#!/usr/bin/env python3
"""Compute normalization statistics through online RLDS conversion."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import json
from pathlib import Path
import sys

import yaml

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = REPOSITORY_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from gear_vla.datasets.rlds import RldsDataSource, RldsSourceConfig
from gear_vla.datasets.rlds_normalization import (
    write_rlds_normalization_artifact,
)
from gear_vla.shared.paths import resolve_path
from gear_vla.shared.recipes import recipe_root, resolve_recipe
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
    asset_id: str | None = None


def _recipe_defaults(name: str | Path) -> dict[str, object]:
    from gear_vla.training.config import parse_data_source_and_robot

    path = resolve_recipe(name, groups=("stage1", "stage2"))
    root = recipe_root(path)
    recipe = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(recipe, Mapping) or not isinstance(recipe.get("data"), Mapping):
        raise ValueError(f"{path} must contain a training data section.")
    data = recipe["data"]
    source, robot = parse_data_source_and_robot(data, root=root)
    output = data["norm_stats"]
    subsets = data.get("norm_stats_subsets")
    if subsets is not None and (
        not isinstance(subsets, list) or not all(isinstance(name, str) and name.strip() for name in subsets)
    ):
        raise ValueError("data.norm_stats_subsets must be a list of suite names.")
    return {
        "source_root": source.path,
        "asset_id": data.get("asset_id"),
        "output": (
            resolve_path(output, root=root, allow_legacy=False) if isinstance(output, str) else None
        ),
        "adapter": source.adapter,
        "adapter_module": list(source.adapter_modules),
        "source_action_frequency_hz": float(source.action_frequency_hz),
        "target_action_frequency_hz": float(robot.model_action_frequency_hz),
        "action_duration_seconds": float(robot.effective_action_duration_seconds),
        "subsets": source.subsets if subsets is None else subsets,
        "private_threadpool_size": source.private_threadpool_size,
    }


def parse_args(argv: Sequence[str] | None = None) -> Args:
    recipe_parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    recipe_parser.add_argument("--config", help="Training preset name or data YAML.")
    selected, _ = recipe_parser.parse_known_args(argv)
    parser = argparse.ArgumentParser(
        parents=[recipe_parser],
        description="Compute canonical normalization directly from RLDS.",
        usage=(
            "%(prog)s --config PRESET_OR_YAML [--output FILE] [--max-samples N]\n"
            "       %(prog)s --source-root DIR --adapter NAME --source-action-frequency-hz HZ "
            "--output FILE [options]"
        ),
    )
    defaults = {}
    if selected.config is not None:
        try:
            defaults = _recipe_defaults(selected.config)
        except (KeyError, OSError, TypeError, ValueError, yaml.YAMLError) as error:
            parser.error(str(error))
    else:
        parser.add_argument("--source-root", type=Path, required=True)
        parser.add_argument("--adapter", required=True)
        parser.add_argument("--asset-id", help="Dataset identifier used in the normalization artifact.")
        parser.add_argument("--adapter-module", action="append", default=[])
        parser.add_argument("--source-action-frequency-hz", type=float, required=True)
        parser.add_argument("--target-action-frequency-hz", type=float, default=30.0)
        parser.add_argument("--action-duration-seconds", type=float, default=1.0)
        parser.add_argument("--subsets", nargs="*", default=())
        parser.add_argument("--private-threadpool-size", type=int, default=2)
    recipe_output = defaults.pop("output", None)
    parser.add_argument("--output", type=Path, required=recipe_output is None)
    parser.add_argument("--max-samples", type=int, help="Compute partial statistics at an explicit --output.")
    parser.set_defaults(**defaults)
    values = parser.parse_args(argv)
    if values.max_samples is not None and values.output is None:
        parser.error("Use --output for partial statistics so the recipe keeps its full-data artifact.")
    return Args(
        source_root=values.source_root,
        output=values.output or recipe_output,
        adapter=values.adapter,
        adapter_modules=tuple(values.adapter_module),
        source_action_frequency_hz=values.source_action_frequency_hz,
        target_action_frequency_hz=values.target_action_frequency_hz,
        action_duration_seconds=values.action_duration_seconds,
        subsets=tuple(values.subsets),
        private_threadpool_size=values.private_threadpool_size,
        max_samples=values.max_samples,
        asset_id=values.asset_id,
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
        asset_id=args.asset_id,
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
