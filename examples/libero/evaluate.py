from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
from datetime import datetime
import importlib
from importlib import metadata as importlib_metadata
import json
import logging
import os
from pathlib import Path
import re
from typing import Any

import imageio.v2 as imageio
import numpy as np
from tqdm import tqdm

from gear_vla_client import ActionChunkBroker, WebSocketClient
from gear_vla_client.runtime import Runtime, StepCompleted

if __package__:
    from .runtime_environment import LiberoEnvironmentAdapter
    from .summarize_results import public_run_path, public_server_metadata
else:
    from runtime_environment import LiberoEnvironmentAdapter
    from summarize_results import public_run_path, public_server_metadata


LOGGER = logging.getLogger("gear_vla.libero")
SUITE_MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_90": 400,
    "libero_10": 520,
}
SUITE_TASK_COUNTS = {
    "libero_spatial": 10,
    "libero_object": 10,
    "libero_goal": 10,
    "libero_90": 90,
    "libero_10": 10,
}
REFERENCE_CONTROL_FREQUENCY_HZ = 20
MODEL_CONTROL_FREQUENCY_HZ = 30
CHUNK_EXECUTE_STEPS = 15


@dataclass(frozen=True)
class EvalConfig:
    suite: str
    trials_per_task: int
    task_id: int | None
    host: str
    port: int
    seed: int
    wait_steps: int
    max_steps: int
    resolution: int
    render_gpu_device_id: int
    control_frequency_hz: int
    output_dir: Path
    save_video: bool


class _FrameObserver:
    def __init__(self) -> None:
        self.frames: list[np.ndarray] = []

    def on_event(self, event: object) -> None:
        if not isinstance(event, StepCompleted):
            return
        frame = event.state.info.get("frame")
        if frame is not None:
            self.frames.append(np.ascontiguousarray(frame))


def suite_max_steps(suite: str, control_frequency_hz: int) -> int:
    if suite not in SUITE_MAX_STEPS:
        raise ValueError(f"Unknown LIBERO suite: {suite!r}.")
    if control_frequency_hz <= 0:
        raise ValueError("control_frequency_hz must be positive.")
    return round(
        SUITE_MAX_STEPS[suite]
        * control_frequency_hz
        / REFERENCE_CONTROL_FREQUENCY_HZ
    )


def _create_environment(task: Any, config: EvalConfig) -> Any:
    from libero.libero import get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    bddl_path = Path(get_libero_path("bddl_files")) / task.problem_folder / task.bddl_file
    environment = OffScreenRenderEnv(
        bddl_file_name=str(bddl_path),
        camera_heights=config.resolution,
        camera_widths=config.resolution,
        render_gpu_device_id=config.render_gpu_device_id,
        control_freq=config.control_frequency_hz,
    )
    environment.seed(config.seed)
    return environment


def _run_episode(
    *,
    environment: Any,
    client: WebSocketClient,
    instruction: str,
    initial_state: np.ndarray,
    config: EvalConfig,
) -> tuple[bool, int, list[np.ndarray], dict[str, float | int]]:
    broker = ActionChunkBroker(client, execute_steps=CHUNK_EXECUTE_STEPS)
    frame_observer = _FrameObserver()
    runtime = Runtime(
        environment=LiberoEnvironmentAdapter(
            environment,
            instruction=instruction,
            initial_state=initial_state,
            wait_steps=config.wait_steps,
        ),
        agent=broker,
        observers=[frame_observer],
        max_episode_steps=config.max_steps,
    )
    result = runtime.run_episode()
    return (
        bool(result.success),
        result.steps,
        frame_observer.frames,
        {
            "inference_seconds": broker.inference_seconds,
            "inference_count": broker.inference_count,
            "execute_steps_per_chunk": CHUNK_EXECUTE_STEPS,
        },
    )


def evaluate(config: EvalConfig) -> dict[str, Any]:
    np.random.seed(config.seed)
    config.output_dir.mkdir(parents=True, exist_ok=True)
    episodes_path = config.output_dir / "episodes.jsonl"
    summary_path = config.output_dir / "summary.json"
    if episodes_path.exists() or summary_path.exists():
        raise FileExistsError(f"Evaluation results already exist in {config.output_dir}. Choose a new --output-dir.")
    from libero.libero import benchmark
    suite = benchmark.get_benchmark_dict()[config.suite]()
    task_ids = [config.task_id] if config.task_id is not None else list(range(suite.n_tasks))
    client = WebSocketClient(
        host=config.host,
        port=config.port,
        connect_timeout_s=30.0,
        expected_metadata={
            "request_format": "libero_eef_site_rmat6d_v1",
            "state_reference": "osc_grip_site",
            "active_arm": "left",
            "state_valid_mask": [True, False],
            "action_reference": "absolute_target_pose",
            "action_dim": 20,
            "action_horizon": 30,
            "control_frequency_hz": config.control_frequency_hz,
            "image_size": 448,
        },
    )
    episodes: list[dict[str, Any]] = []
    try:
        with episodes_path.open("x", encoding="utf-8", buffering=1) as stream:
            for task_id in tqdm(task_ids, desc=config.suite):
                task = suite.get_task(task_id)
                instruction = str(task.language)
                initial_states = suite.get_task_init_states(task_id)
                if config.trials_per_task > len(initial_states):
                    raise ValueError(
                        f"Task {task_id} provides {len(initial_states)} initial states, "
                        f"fewer than trials_per_task={config.trials_per_task}."
                    )
                environment = _create_environment(task, config)
                try:
                    for episode_index in range(config.trials_per_task):
                        success, steps, frames, timing = _run_episode(
                            environment=environment,
                            client=client,
                            instruction=instruction,
                            initial_state=initial_states[episode_index],
                            config=config,
                        )
                        record = {
                            "suite": config.suite,
                            "task_id": task_id,
                            "instruction": instruction,
                            "episode": episode_index,
                            "success": bool(success),
                            "steps": steps,
                            "control_frequency_hz": config.control_frequency_hz,
                            **timing,
                        }
                        episodes.append(record)
                        stream.write(json.dumps(record, ensure_ascii=True) + "\n")
                        stream.flush()
                        if config.save_video and frames:
                            suffix = "success" if success else "failure"
                            filename = (
                                f"task-{task_id:02d}_episode-{episode_index:02d}_"
                                f"{_slug(instruction)}_{suffix}.mp4"
                            )
                            imageio.mimwrite(
                                config.output_dir / filename,
                                frames,
                                fps=MODEL_CONTROL_FREQUENCY_HZ,
                            )
                        successes = sum(item["success"] for item in episodes)
                        LOGGER.info(
                            "task=%d episode=%d success=%s total=%d/%d (%.1f%%)",
                            task_id,
                            episode_index,
                            success,
                            successes,
                            len(episodes),
                            100.0 * successes / len(episodes),
                        )
                finally:
                    environment.close()
    finally:
        client.close()

    per_task = {}
    for task_id in task_ids:
        task_episodes = [item for item in episodes if item["task_id"] == task_id]
        per_task[str(task_id)] = {
            "episodes": len(task_episodes),
            "successes": sum(item["success"] for item in task_episodes),
            "success_rate": float(np.mean([item["success"] for item in task_episodes])),
        }
    successes = sum(item["success"] for item in episodes)
    summary = {
        "config": {**asdict(config), "output_dir": public_run_path(config.output_dir)},
        "episodes": len(episodes),
        "server_metadata": public_server_metadata(dict(client.server_metadata)),
        "simulator_metadata": _simulator_metadata(),
        "evaluation": {"execute_steps_per_chunk": CHUNK_EXECUTE_STEPS},
        "successes": successes,
        "success_rate": successes / len(episodes) if episodes else 0.0,
        "per_task": per_task,
    }
    summary_path.write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return summary


def _slug(value: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", value.lower()).strip("-")[:64]


def _simulator_metadata() -> dict[str, str | None]:
    metadata: dict[str, str | None] = {
        "mujoco_gl": os.environ.get("MUJOCO_GL"),
        "libero_source_fingerprint": None,
    }
    for module_name in ("libero", "mujoco", "robosuite", "bddl", "gym", "torch"):
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            metadata[f"{module_name}_version"] = None
        else:
            version = getattr(module, "__version__", None)
            if version is None:
                try:
                    version = importlib_metadata.version(module_name)
                except importlib_metadata.PackageNotFoundError:
                    version = "unknown"
            metadata[f"{module_name}_version"] = (
                str(version) if version is not None else "unknown"
            )
    source_record = Path(os.environ.get("LIBERO_CONFIG_PATH", "")) / "source.yaml"
    if source_record.is_file():
        for line in source_record.read_text(encoding="utf-8").splitlines():
            key, separator, value = line.partition(": ")
            if separator and key == "fingerprint":
                metadata["libero_source_fingerprint"] = value.strip()
    return metadata


def parse_args(argv: list[str] | None = None) -> EvalConfig:
    parser = argparse.ArgumentParser(description="Evaluate a GEAR-VLA server on LIBERO.")
    parser.add_argument("--suite", choices=tuple(SUITE_MAX_STEPS), required=True)
    parser.add_argument("--trials-per-task", type=int, default=1)
    parser.add_argument("--task-id", type=int)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=7000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--wait-steps", type=int, default=10)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--resolution", type=int, default=256)
    parser.add_argument("--render-gpu-device-id", type=int, default=-1)
    parser.add_argument(
        "--control-frequency-hz",
        type=int,
        default=MODEL_CONTROL_FREQUENCY_HZ,
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--no-video", action="store_true")
    args = parser.parse_args(argv)
    if (
        args.trials_per_task <= 0
        or args.wait_steps < 0
        or args.resolution <= 0
        or args.control_frequency_hz <= 0
    ):
        parser.error(
            "trials-per-task, resolution, and control-frequency-hz must be "
            "positive; wait-steps cannot be negative"
        )
    if (
        args.task_id is not None
        and not 0 <= args.task_id < SUITE_TASK_COUNTS[args.suite]
    ):
        parser.error(
            f"task-id must be in [0, {SUITE_TASK_COUNTS[args.suite] - 1}]"
        )
    max_steps = args.max_steps or suite_max_steps(
        args.suite,
        args.control_frequency_hz,
    )
    if max_steps <= 0:
        parser.error("max-steps must be positive")
    output_dir = args.output_dir or Path("runs/libero") / args.suite / datetime.now().strftime(
        "%Y%m%d-%H%M%S-%f"
    )
    return EvalConfig(
        suite=args.suite,
        trials_per_task=args.trials_per_task,
        task_id=args.task_id,
        host=args.host,
        port=args.port,
        seed=args.seed,
        wait_steps=args.wait_steps,
        max_steps=max_steps,
        resolution=args.resolution,
        render_gpu_device_id=args.render_gpu_device_id,
        control_frequency_hz=args.control_frequency_hz,
        output_dir=output_dir,
        save_video=not args.no_video,
    )


def main() -> None:
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
    summary = evaluate(parse_args())
    LOGGER.info(
        "LIBERO complete: %d/%d successes (%.1f%%)",
        summary["successes"],
        summary["episodes"],
        100.0 * summary["success_rate"],
    )


if __name__ == "__main__":
    main()
