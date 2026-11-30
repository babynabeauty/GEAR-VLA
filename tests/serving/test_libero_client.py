from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
from gear_vla_client import libero as libero_client

from examples.libero.evaluate import (
    EvalConfig,
    _run_episode,
    _simulator_metadata,
    parse_args,
    suite_max_steps,
)


def _observation() -> dict[str, np.ndarray]:
    image = np.arange(256 * 256 * 3, dtype=np.uint8).reshape(256, 256, 3)
    return {
        "agentview_image": image,
        "robot0_eye_in_hand_image": np.ascontiguousarray(image + 17),
        "robot0_eef_pos": np.zeros(3, dtype=np.float32),
        "robot0_eef_quat": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
        "robot0_gripper_qpos": np.array([-0.04, 0.04], dtype=np.float32),
    }


def test_libero_observation_matches_site_state_and_training_images(monkeypatch: pytest.MonkeyPatch) -> None:
    observation = _observation()
    resized_inputs: dict[str, np.ndarray] = {}

    def resize(image: np.ndarray, *, name: str) -> np.ndarray:
        resized_inputs[name] = image
        return np.zeros((448, 448, 3), dtype=np.uint8)

    monkeypatch.setattr(libero_client, "_resize_like_training", resize)
    rotation = np.array(
        [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
        dtype=np.float64,
    )

    request = libero_client.build_libero_observation(
        observation,
        instruction="Pick",
        controller_site_position=np.array([1.0, 2.0, 3.0]),
        controller_site_rotation=rotation,
    )

    np.testing.assert_array_equal(
        resized_inputs["agentview_image"],
        observation["agentview_image"][::-1, ::-1, ::-1],
    )
    np.testing.assert_array_equal(
        resized_inputs["robot0_eye_in_hand_image"],
        observation["robot0_eye_in_hand_image"][..., ::-1],
    )
    np.testing.assert_allclose(request["state"], [1.0, 2.0, 3.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 1.0])
    np.testing.assert_array_equal(request["state_valid_mask"], [True, False])
    assert request["request_format"] == "libero_eef_site_rmat6d_v1"
    assert request["state_reference"] == "osc_grip_site"
    assert request["active_arm"] == "left"
    assert request["prompt"] == "pick"
    assert request["images"]["cam_head"].flags.c_contiguous
    assert request["images"]["cam_left"].flags.c_contiguous


def test_libero_observation_requires_training_resize_dependencies(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "tensorflow", None)

    with pytest.raises(RuntimeError, match="requires TensorFlow"):
        libero_client._resize_like_training(np.zeros((256, 256, 3), dtype=np.uint8), name="image")


def test_libero_step_budget_preserves_duration_at_model_control_rate() -> None:
    assert suite_max_steps("libero_spatial", 30) == 330
    assert suite_max_steps("libero_90", 30) == 600
    assert suite_max_steps("libero_10", 20) == 520
    assert suite_max_steps("libero_10", 30) == 780


def test_libero_spatial_defaults_match_reference_baseline() -> None:
    config = parse_args(["--suite", "libero_spatial"])

    assert config.trials_per_task == 1
    assert config.seed == 7
    assert config.wait_steps == 10
    assert config.control_frequency_hz == 30
    assert config.max_steps == 330
    assert config.resolution == 256


def test_evaluator_reads_only_the_fingerprint_from_legacy_source_records(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("LIBERO_CONFIG_PATH", str(tmp_path))
    (tmp_path / "source.yaml").write_text(
        "source_path: /home/research/private/LIBERO\nfingerprint: abc123\n", encoding="utf-8",
    )
    metadata = _simulator_metadata()
    assert metadata["libero_source_fingerprint"] == "abc123"
    assert "libero_source_path" not in metadata


class _Controller:
    def __init__(self) -> None:
        self.ee_pos = np.array([1.0, 2.0, 3.0], dtype=np.float32)
        self.ee_ori_mat = np.array(
            [[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]],
            dtype=np.float32,
        )
        self.use_delta = True
        self.force_updated = False

    def update(self, *, force: bool = False) -> None:
        self.force_updated = force


class _Environment:
    def __init__(self) -> None:
        self.controller = _Controller()
        self.env = type(
            "EnvironmentState",
            (),
            {"robots": [type("Robot", (), {"controller": self.controller})()]},
        )()
        self.actions: list[np.ndarray] = []

    def reset(self) -> None:
        return None

    def set_init_state(self, initial_state: np.ndarray) -> dict[str, np.ndarray]:
        del initial_state
        return _observation()

    def step(
        self,
        action: np.ndarray,
    ) -> tuple[dict[str, np.ndarray], float, bool, dict]:
        self.actions.append(action)
        return _observation(), 0.0, True, {}


class _Client:
    def __init__(self) -> None:
        self.request: dict | None = None

    def reset(self) -> None:
        return None

    def infer(self, request: dict) -> dict:
        self.request = request
        return {
            "actions": np.tile(
                np.array([[1.0, 2.0, 3.0, 0.0, 0.0, 0.0, -1.0]]),
                (30, 1),
            ),
            "action_reference": "absolute_target_pose",
        }


def test_libero_episode_anchors_request_to_controller_site_and_executes_fifteen_step_chunks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        libero_client,
        "_resize_like_training",
        lambda image, *, name: np.zeros((448, 448, 3), dtype=np.uint8),
    )
    environment = _Environment()
    client = _Client()
    config = EvalConfig(
        suite="libero_spatial",
        trials_per_task=1,
        task_id=0,
        host="127.0.0.1",
        port=7000,
        seed=7,
        wait_steps=0,
        max_steps=1,
        resolution=256,
        render_gpu_device_id=-1,
        control_frequency_hz=30,
        output_dir=tmp_path,
        save_video=False,
    )

    success, steps, frames, timing = _run_episode(
        environment=environment,
        client=client,
        instruction="pick",
        initial_state=np.zeros(1),
        config=config,
    )

    assert client.request is not None
    expected = np.array(
        [1.0, 2.0, 3.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 1.0],
        dtype=np.float32,
    )
    np.testing.assert_allclose(client.request["state"], expected, atol=1e-6)
    assert success
    assert steps == 1
    assert len(environment.actions) == 1
    assert timing["execute_steps_per_chunk"] == 15
    assert timing["inference_count"] == 1
    np.testing.assert_array_equal(
        frames[0],
        _observation()["agentview_image"][::-1, ::-1],
    )
    assert environment.controller.force_updated
    assert not environment.controller.use_delta
