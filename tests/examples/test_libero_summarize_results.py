from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


MODULE_PATH = (
    Path(__file__).resolve().parents[2] / "examples/libero/summarize_results.py"
)
MODULE_SPEC = importlib.util.spec_from_file_location(
    "gear_vla_libero_summarize_results", MODULE_PATH
)
assert MODULE_SPEC is not None and MODULE_SPEC.loader is not None
summarize_results = importlib.util.module_from_spec(MODULE_SPEC)
MODULE_SPEC.loader.exec_module(summarize_results)


SUCCESSFUL_TASKS = {
    "libero_spatial": 10,
    "libero_object": 8,
    "libero_goal": 9,
    "libero_10": 8,
}


def _server_metadata() -> dict[str, object]:
    return {
        "checkpoint_path": "checkpoints/step-061439.pt",
        "checkpoint_sha256": "sha256:" + "a" * 64,
        "checkpoint_format": "iflybot-vla-target-v3",
        "checkpoint_step": 61439,
        "norm_artifact_hash": "sha256:test-norm",
        "denoise_steps": 10,
        "policy": "iflybot_libero_eef_v1",
    }


def _simulator_metadata() -> dict[str, str]:
    return {
        "libero_source_fingerprint": "test-libero",
        "mujoco_version": "3.2.3",
        "robosuite_version": "1.4.0",
        "mujoco_gl": "osmesa",
    }


def _config(suite: str, task_id: int | None) -> dict[str, object]:
    return {
        "suite": suite,
        "task_id": task_id,
        "trials_per_task": 1,
        "seed": 7,
        "max_steps": summarize_results._expected_steps(suite, 30),
        "control_frequency_hz": 30,
        "resolution": 256,
    }


def _task_payload(suite: str, task_id: int, successes: int) -> dict[str, object]:
    return {
        "config": _config(suite, task_id),
        "episodes": 1,
        "successes": int(task_id < successes),
        "server_metadata": _server_metadata(),
        "simulator_metadata": _simulator_metadata(),
        "evaluation": {"execute_steps_per_chunk": 15},
    }


def _write_run(
    root: Path, *, suite_summaries: bool, successes_by_suite: dict[str, int] | None = None
) -> None:
    if successes_by_suite is None:
        successes_by_suite = SUCCESSFUL_TASKS
    for suite, successes in successes_by_suite.items():
        task_count = summarize_results.SUITE_TASK_COUNTS[suite]
        suite_root = root / suite
        suite_root.mkdir(parents=True)
        if suite_summaries:
            per_task = {
                str(task_id): {
                    "episodes": 1,
                    "successes": int(task_id < successes),
                    "success_rate": float(task_id < successes),
                }
                for task_id in range(task_count)
            }
            payload = {
                "config": _config(suite, None),
                "episodes": task_count,
                "successes": successes,
                "per_task": per_task,
                "server_metadata": _server_metadata(),
                "simulator_metadata": _simulator_metadata(),
                "evaluation": {"execute_steps_per_chunk": 15},
            }
            (suite_root / "summary.json").write_text(
                json.dumps(payload), encoding="utf-8"
            )
        else:
            for task_id in range(task_count):
                task_root = suite_root / f"task-{task_id:02d}"
                task_root.mkdir()
                (task_root / "summary.json").write_text(
                    json.dumps(_task_payload(suite, task_id, successes)), encoding="utf-8"
                )


@pytest.mark.parametrize("suite_summaries", [False, True])
def test_summarize_complete_four_suite_run(
    tmp_path: Path, suite_summaries: bool
) -> None:
    _write_run(tmp_path, suite_summaries=suite_summaries)

    result = summarize_results.summarize(tmp_path, execute_steps=15)

    assert result["total"]["successes"] == 35
    assert result["total"]["suite_count"] == 4
    assert result["total"]["episodes"] == 40
    assert result["evaluation"]["execute_steps_recorded"] is True
    assert result["evaluation"]["simulator_metadata_recorded"] is True
    assert result["evaluation"]["checkpoint_identity_recorded"] is True


@pytest.mark.parametrize("suite_summaries", [False, True])
def test_five_suites_report_pooled_and_equal_suite_rates(
    tmp_path: Path, suite_summaries: bool
) -> None:
    successes = {
        "libero_spatial": 10,
        "libero_object": 10,
        "libero_goal": 10,
        "libero_10": 8,
        "libero_90": 83,
    }
    _write_run(tmp_path, suite_summaries=suite_summaries, successes_by_suite=successes)
    result = summarize_results.summarize(tmp_path, 15)
    assert result == summarize_results.summarize(tmp_path, 15, require_libero_90=True)
    assert result["suites"]["libero_90"]["tasks"] == 90
    assert result["suites"]["libero_90"]["success_rate"] == pytest.approx(83 / 90)
    assert result["total"]["suite_count"] == 5
    assert result["total"]["episodes"] == 130
    assert result["total"]["successes"] == 121
    assert result["total"]["success_rate"] == pytest.approx(121 / 130)
    assert result["total"]["unweighted_suite_average"] == pytest.approx(
        (1 + 1 + 1 + 8 / 10 + 83 / 90) / 5
    )


def test_missing_or_partial_libero_90_cannot_complete_a_five_suite_run(tmp_path: Path) -> None:
    _write_run(tmp_path, suite_summaries=True)
    with pytest.raises(ValueError, match="libero_90.*no evaluation summary"):
        summarize_results.summarize(tmp_path, 15, require_libero_90=True)
    _write_run(tmp_path, suite_summaries=True, successes_by_suite={"libero_90": 90})
    path = tmp_path / "libero_90/summary.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    del payload["per_task"]["89"]
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="missing one or more libero_90 tasks"):
        summarize_results.summarize(tmp_path, 15)


def test_summarize_rejects_short_rollout(tmp_path: Path) -> None:
    _write_run(tmp_path, suite_summaries=False)
    summary_path = tmp_path / "libero_spatial/task-00/summary.json"
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    payload["config"]["max_steps"] = 2
    summary_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="short rollout"):
        summarize_results.summarize(tmp_path, execute_steps=15)


@pytest.mark.parametrize("digest", ["sha256:" + "a" * 64, "", "invalid"])
def test_release_file_without_a_step_requires_a_content_hash(tmp_path: Path, digest: str) -> None:
    _write_run(tmp_path, suite_summaries=True)
    for path in tmp_path.glob("*/summary.json"):
        payload = json.loads(path.read_text(encoding="utf-8"))
        payload["server_metadata"].update(
            checkpoint_step=None, checkpoint_path="model.pt", checkpoint_sha256=digest
        )
        path.write_text(json.dumps(payload), encoding="utf-8")
    if digest.startswith("sha256:"):
        assert summarize_results.summarize(tmp_path, 15)["total"]["successes"] == 35
    else:
        with pytest.raises(ValueError, match="SHA-256 identity"):
            summarize_results.summarize(tmp_path, 15)


def test_summarize_rejects_missing_task(tmp_path: Path) -> None:
    _write_run(tmp_path, suite_summaries=True)
    summary_path = tmp_path / "libero_goal/summary.json"
    payload = json.loads(summary_path.read_text(encoding="utf-8"))
    del payload["per_task"]["9"]
    summary_path.write_text(json.dumps(payload), encoding="utf-8")

    with pytest.raises(ValueError, match="missing one or more"):
        summarize_results.summarize(tmp_path, execute_steps=15)


def test_five_suites_accept_relocated_identical_weights_and_simulator(tmp_path: Path) -> None:
    successes = {**SUCCESSFUL_TASKS, "libero_90": 83}
    _write_run(tmp_path, suite_summaries=True, successes_by_suite=successes)
    for path in tmp_path.glob("*/summary.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        if path.parent.name == "libero_spatial":
            record["server_metadata"]["checkpoint_path"] = r"D:\research\weights\step-061439.pt"
            record["simulator_metadata"]["libero_source_path"] = r"D:\research\LIBERO"
        else:
            record["server_metadata"].update(
                checkpoint_path="/mnt/new/weights/model.pt", checkpoint_step=None,
                policy="gear_vla_libero", checkpoint_format="gear-vla-policy-v3",
            )
        path.write_text(json.dumps(record), encoding="utf-8")
    result = summarize_results.summarize(tmp_path, 15, require_libero_90=True)
    assert result["total"]["successes"] == sum(successes.values())
    assert result["server_metadata"]["checkpoint_path"] == "step-061439.pt"
    assert result["server_metadata"]["policy"] == "gear_vla_libero"
    assert result["server_metadata"]["checkpoint_sha256"] == "sha256:" + "a" * 64
    assert "libero_source_path" not in result["simulator_metadata"]
    assert result["run_root"] == tmp_path.name


@pytest.mark.parametrize(("field", "value"), [
    ("checkpoint_sha256", "sha256:" + "b" * 64),
    ("norm_artifact_hash", "different-statistics"),
    ("denoise_steps", 3),
])
def test_summarize_rejects_changed_policy_or_inference_settings(tmp_path: Path, field, value) -> None:
    _write_run(tmp_path, suite_summaries=True)
    path = tmp_path / "libero_10/summary.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["server_metadata"][field] = value
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="same policy metadata"):
        summarize_results.summarize(tmp_path, 15)


def test_step_only_records_retain_their_original_location_check(tmp_path: Path) -> None:
    _write_run(tmp_path, suite_summaries=True)
    for path in tmp_path.glob("*/summary.json"):
        record = json.loads(path.read_text(encoding="utf-8"))
        del record["server_metadata"]["checkpoint_sha256"]
        path.write_text(json.dumps(record), encoding="utf-8")
    result = summarize_results.summarize(tmp_path, 15)
    assert result["evaluation"]["checkpoint_identity_recorded"] is False
    assert result["server_metadata"]["checkpoint_path"] == "step-061439.pt"
    path = tmp_path / "libero_10/summary.json"
    record = json.loads(path.read_text(encoding="utf-8"))
    record["server_metadata"]["checkpoint_path"] = "/other/checkpoints/step-061439.pt"
    path.write_text(json.dumps(record), encoding="utf-8")
    with pytest.raises(ValueError, match="same policy metadata"):
        summarize_results.summarize(tmp_path, 15)
