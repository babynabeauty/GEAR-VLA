#!/usr/bin/env python3
"""Summarize LIBERO rollout counts and the equally weighted mean across suites."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
from typing import Any


SUITE_TASK_COUNTS = {
    "libero_spatial": 10,
    "libero_object": 10,
    "libero_goal": 10,
    "libero_10": 10,
    "libero_90": 90,
}
SUITE_REFERENCE_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}
REFERENCE_CONTROL_FREQUENCY_HZ = 20


def public_run_path(path: Path) -> str:
    value = str(path)
    if PureWindowsPath(value).is_absolute() or PurePosixPath(value).is_absolute():
        return PureWindowsPath(value).name or "."
    return value


def public_server_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Keep public policy names and a portable locator, including for old servers."""
    result = dict(metadata)
    if result.get("policy") == "iflybot_libero_eef_v1":
        result["policy"] = "gear_vla_libero"
    elif result.get("policy") == "iflybot_vlm":
        result["policy"] = "gear_vla_vlm"
    if result.get("checkpoint_format") == "iflybot-vla-target-v3":
        result["checkpoint_format"] = "gear-vla-policy-v3"
    location = result.get("checkpoint_path")
    if isinstance(location, str) and location:
        name = PureWindowsPath(location).name
        if name != location and not result.get("checkpoint_sha256"):
            # Old step-only records cannot establish that two locations contain the same bytes.
            result["legacy_checkpoint_location_sha256"] = hashlib.sha256(location.encode()).hexdigest()
        result["checkpoint_path"] = name
    return result


def _expected_steps(suite: str, control_frequency_hz: int) -> int:
    return round(
        SUITE_REFERENCE_STEPS[suite]
        * control_frequency_hz
        / REFERENCE_CONTROL_FREQUENCY_HZ
    )


def _validate_task_summary(
    path: Path, suite: str, payload: dict[str, Any]
) -> tuple[int, dict[str, Any]]:
    config = payload.get("config")
    if not isinstance(config, dict):
        raise ValueError(f"{path} has no evaluator config.")
    if config.get("suite") != suite:
        raise ValueError(f"{path} belongs to {config.get('suite')!r}, not {suite!r}.")
    task_id = config.get("task_id")
    if not isinstance(task_id, int) or not 0 <= task_id < SUITE_TASK_COUNTS[suite]:
        raise ValueError(f"{path} has an invalid task_id.")
    episodes = payload.get("episodes")
    successes = payload.get("successes")
    trials = config.get("trials_per_task")
    max_steps = config.get("max_steps")
    if not isinstance(episodes, int) or not isinstance(successes, int):
        raise ValueError(f"{path} has invalid episode counts.")
    if not isinstance(trials, int) or episodes != trials or trials <= 0:
        raise ValueError(f"{path} is incomplete: episodes do not match trials.")
    if not isinstance(max_steps, int):
        raise ValueError(f"{path} has no max_steps.")
    control_frequency_hz = config.get("control_frequency_hz")
    if not isinstance(control_frequency_hz, int) or control_frequency_hz <= 0:
        raise ValueError(f"{path} has no valid control frequency.")
    if max_steps < _expected_steps(suite, control_frequency_hz):
        raise ValueError(
            f"{path} is a short rollout ({max_steps} steps); "
            f"{suite} requires {_expected_steps(suite, control_frequency_hz)}."
        )
    if not 0 <= successes <= episodes:
        raise ValueError(f"{path} has invalid success counts.")
    metadata = payload.get("server_metadata")
    if not isinstance(metadata, dict):
        raise ValueError(f"{path} has no server metadata.")
    return task_id, payload


def _read_task_summary(path: Path, suite: str) -> tuple[int, dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object.")
    return _validate_task_summary(path, suite, payload)


def _read_suite_summary(path: Path, suite: str) -> list[tuple[int, dict[str, Any]]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"{path} must contain a JSON object.")
    config = payload.get("config")
    per_task = payload.get("per_task")
    if not isinstance(config, dict) or config.get("suite") != suite:
        raise ValueError(f"{path} has no matching suite evaluator config.")
    if config.get("task_id") is not None or not isinstance(per_task, dict):
        raise ValueError(f"{path} is not a complete suite summary.")
    expected_ids = {str(task_id) for task_id in range(SUITE_TASK_COUNTS[suite])}
    if set(per_task) != expected_ids:
        raise ValueError(f"{path} is missing one or more {suite} tasks.")
    task_episodes = 0
    task_successes = 0
    for task_id in range(SUITE_TASK_COUNTS[suite]):
        task_stats = per_task[str(task_id)]
        if not isinstance(task_stats, dict):
            raise ValueError(f"{path} has invalid task {task_id} statistics.")
        task_episode_count = task_stats.get("episodes")
        task_success_count = task_stats.get("successes")
        if not isinstance(task_episode_count, int) or not isinstance(
            task_success_count, int
        ):
            raise ValueError(f"{path} has invalid task {task_id} counts.")
        task_episodes += task_episode_count
        task_successes += task_success_count
    episodes = payload.get("episodes")
    successes = payload.get("successes")
    if episodes != task_episodes or successes != task_successes:
        raise ValueError(f"{path} has inconsistent suite totals.")
    normalized: list[tuple[int, dict[str, Any]]] = []
    for task_id in range(SUITE_TASK_COUNTS[suite]):
        task_config = {**config, "task_id": task_id}
        task_payload = {
            "config": task_config,
            "episodes": per_task[str(task_id)]["episodes"],
            "successes": per_task[str(task_id)]["successes"],
            "server_metadata": payload.get("server_metadata"),
            "simulator_metadata": payload.get("simulator_metadata"),
            "evaluation": payload.get("evaluation"),
        }
        normalized.append(_validate_task_summary(path, suite, task_payload))
    return normalized


def summarize(
    run_root: Path, execute_steps: int, *, require_libero_90: bool = False
) -> dict[str, Any]:
    suites: dict[str, dict[str, Any]] = {}
    reference_metadata: dict[str, Any] | None = None
    reference_identity: dict[str, Any] | None = None
    reference_eval: dict[str, Any] | None = None
    reference_simulator: dict[str, Any] | None = None
    simulator_seen = False
    execute_steps_recorded: bool | None = None
    simulator_metadata_recorded: bool | None = None
    checkpoint_identity_recorded: bool | None = None

    for suite, expected_tasks in SUITE_TASK_COUNTS.items():
        suite_root = run_root / suite
        if suite == "libero_90" and not require_libero_90 and not suite_root.exists():
            continue
        task_summaries = sorted(suite_root.glob("task-*/summary.json"))
        suite_summary = suite_root / "summary.json"
        if task_summaries and suite_summary.exists():
            raise ValueError(f"{suite_root} contains both task and suite summaries.")
        if task_summaries:
            if len(task_summaries) != expected_tasks:
                raise ValueError(
                    f"{suite} has {len(task_summaries)} task summaries; "
                    f"expected {expected_tasks}."
                )
            normalized_summaries = [
                (path, _read_task_summary(path, suite)) for path in task_summaries
            ]
        elif suite_summary.exists():
            normalized_summaries = [
                (suite_summary, item)
                for item in _read_suite_summary(suite_summary, suite)
            ]
        else:
            raise ValueError(f"{suite_root} has no evaluation summary.")
        tasks: dict[int, dict[str, Any]] = {}
        for path, summary in normalized_summaries:
            if isinstance(summary, tuple):
                task_id, payload = summary
            else:
                raise TypeError(f"Invalid normalized summary from {path}.")
            if task_id in tasks:
                raise ValueError(f"Duplicate {suite} task {task_id}.")
            tasks[task_id] = payload
            metadata = public_server_metadata(payload["server_metadata"])
            for key in ("norm_artifact_hash", "denoise_steps"):
                if metadata.get(key) in (None, ""):
                    raise ValueError(f"{path} is missing server metadata {key!r}.")
            digest = metadata.get("checkpoint_sha256")
            has_checkpoint_identity = digest not in (None, "")
            if has_checkpoint_identity:
                if not isinstance(digest, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", digest, re.I):
                    raise ValueError(f"{path} has an invalid checkpoint SHA-256 identity.")
                metadata["checkpoint_sha256"] = digest.lower()
            elif metadata.get("checkpoint_step") in (None, ""):
                raise ValueError(f"{path} is missing a checkpoint step or SHA-256 identity.")
            identity = metadata.copy()
            if has_checkpoint_identity:
                # Both the filename and a legacy step inferred from it can change on relocation.
                identity.pop("checkpoint_path", None)
                identity.pop("checkpoint_step", None)
            if checkpoint_identity_recorded is None:
                checkpoint_identity_recorded = has_checkpoint_identity
            elif has_checkpoint_identity != checkpoint_identity_recorded:
                raise ValueError(
                    f"{path} mixes recorded and legacy checkpoint metadata."
                )
            evaluation = payload["config"]
            if reference_metadata is None:
                reference_metadata = metadata
                reference_identity = identity
                reference_eval = {
                    key: evaluation[key]
                    for key in (
                        "trials_per_task",
                        "seed",
                        "control_frequency_hz",
                        "resolution",
                    )
                }
            elif identity != reference_identity:
                raise ValueError(f"{path} does not use the same policy metadata.")
            elif any(evaluation[key] != reference_eval[key] for key in reference_eval):
                raise ValueError(f"{path} does not use the same evaluation settings.")
            execution = payload.get("evaluation")
            recorded_execute_steps = (
                execution.get("execute_steps_per_chunk")
                if isinstance(execution, dict)
                else None
            )
            has_recorded_execute_steps = recorded_execute_steps is not None
            if execute_steps_recorded is None:
                execute_steps_recorded = has_recorded_execute_steps
            elif has_recorded_execute_steps != execute_steps_recorded:
                raise ValueError(f"{path} mixes recorded and legacy execution metadata.")
            if recorded_execute_steps is not None:
                if recorded_execute_steps != execute_steps:
                    raise ValueError(f"{path} has a different execute step count.")
            simulator = payload.get("simulator_metadata")
            if simulator is not None and not isinstance(simulator, dict):
                raise ValueError(f"{path} has invalid simulator metadata.")
            if isinstance(simulator, dict):
                simulator = simulator.copy()
                source_path = simulator.pop("libero_source_path", None)
                if source_path is not None and not isinstance(source_path, str):
                    raise ValueError(f"{path} has an invalid simulator source path.")
                if source_path and not simulator.get("libero_source_fingerprint"):
                    simulator["legacy_source_location_sha256"] = hashlib.sha256(
                        source_path.encode()
                    ).hexdigest()
            if not simulator_seen:
                reference_simulator = simulator
                simulator_seen = True
            elif simulator != reference_simulator:
                raise ValueError(f"{path} does not use the same simulator metadata.")
            has_simulator_metadata = simulator is not None
            if simulator_metadata_recorded is None:
                simulator_metadata_recorded = has_simulator_metadata
            elif has_simulator_metadata != simulator_metadata_recorded:
                raise ValueError(f"{path} mixes recorded and legacy simulator metadata.")

        successes = sum(int(tasks[task_id]["successes"]) for task_id in sorted(tasks))
        episodes = sum(int(tasks[task_id]["episodes"]) for task_id in sorted(tasks))
        suites[suite] = {
            "tasks": expected_tasks,
            "episodes": episodes,
            "successes": successes,
            "success_rate": successes / episodes,
        }

    total_successes = sum(item["successes"] for item in suites.values())
    total_episodes = sum(item["episodes"] for item in suites.values())
    return {
        "status": "complete",
        "suites": suites,
        "total": {
            "suite_count": len(suites),
            "episodes": total_episodes,
            "successes": total_successes,
            "success_rate": total_successes / total_episodes,
            "unweighted_suite_average": sum(
                item["success_rate"] for item in suites.values()
            )
            / len(suites),
        },
        "evaluation": {
            **(reference_eval or {}),
            "execute_steps": execute_steps,
            "execute_steps_recorded": bool(execute_steps_recorded),
            "simulator_metadata_recorded": bool(simulator_metadata_recorded),
            "checkpoint_identity_recorded": bool(checkpoint_identity_recorded),
        },
        "server_metadata": reference_metadata or {},
        "simulator_metadata": reference_simulator,
        "run_root": public_run_path(run_root),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True)
    parser.add_argument("--execute-steps", type=int, default=15)
    parser.add_argument(
        "--require-libero-90",
        action="store_true",
        help="Require results for all five suites. By default LIBERO-90 is included when present.",
    )
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.execute_steps <= 0:
        parser.error("--execute-steps must be positive")
    try:
        result = summarize(
            args.run_root.expanduser(),
            args.execute_steps,
            require_libero_90=args.require_libero_90,
        )
    except (OSError, TypeError, ValueError, json.JSONDecodeError) as error:
        parser.error(str(error))
    rendered = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output is None:
        print(rendered, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(rendered, encoding="utf-8")
        print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
