import os
import shutil
import subprocess
from pathlib import Path

import pytest

from examples.libero.evaluate import evaluate, parse_args
from gear_vla.policies.policy_config import get_policy_config, parse_robot_config
from gear_vla.shared.recipes import read_recipe

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("filename", ["episodes.jsonl", "summary.json"])
def test_evaluation_rejects_a_used_directory_before_connecting(tmp_path, filename):
    saved = tmp_path / filename
    saved.write_text("previous run")
    config = parse_args(["--suite", "libero_spatial", "--output-dir", str(tmp_path)])
    with pytest.raises(FileExistsError, match="new --output-dir"):
        evaluate(config)
    assert saved.read_text() == "previous run"


@pytest.fixture(scope="module")
def launch(tmp_path_factory):
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("The LIBERO launchers require Bash.")
    root = tmp_path_factory.mktemp("libero") / "checkout with spaces"
    examples = root / "examples/libero"
    shutil.copytree(ROOT / "examples/libero", examples, ignore=shutil.ignore_patterns("__pycache__"))
    # Capture the real launchers' arguments at the training, serving and simulator entry points.
    python = root / ".venv/libero-runtime/bin/python"
    python.parent.mkdir(parents=True)
    python.write_text(
        '#!/usr/bin/env bash\nset -eu\ntest -f examples/libero/run_evaluation.sh\n'
        'if [[ $1 != - ]]; then printf "%s\\n" "$@"; fi\n',
        encoding="utf-8",
        newline="\n",
    )
    python.chmod(0o755)

    def run(script, *args):
        target = examples / script
        assert os.access(target, os.X_OK)
        result = subprocess.run(
            [bash, target.as_posix(), *args], cwd=root.parent,
            env={**os.environ, "GEAR_VLA_PYTHON": python.as_posix()},
            capture_output=True, text=True, check=True,
        )
        return result.stdout.splitlines()

    return run


@pytest.mark.parametrize("name", ["spatial", "object", "goal", "long", "90"])
def test_suite_launches_its_training_checkpoint_and_benchmark(launch, name):
    preset = f"gear_vla_libero_{name}"
    recipe = read_recipe(ROOT / "configs/stage2" / f"{preset}.yaml")
    training = launch(f"{name}/finetune.sh", "--resume-step", "5000")
    assert training[training.index("scripts/train.py"):] == [
        "scripts/train.py", "--config", preset, "--resume-step", "5000",
    ]

    script = f"{name}/evaluate.sh"
    serving = launch(script, "--serve", "--step", "5000")
    assert serving[0] == "scripts/serve_policy.py"
    policy_preset = serving[serving.index("--config") + 1]
    assert policy_preset == preset
    assert get_policy_config(policy_preset).robot == parse_robot_config(recipe["data"]["robot"])
    assert serving[serving.index("--run-dir") + 1] == recipe["checkpoint_dir"] == f"runs/{preset}"
    assert serving[serving.index("--step") + 1] == "5000"
    copied = launch(script, "--serve", "--checkpoint", "checkpoints/copied run/5000")
    assert "--run-dir" not in copied
    assert copied[copied.index("--checkpoint") + 1] == "checkpoints/copied run/5000"

    command, *options = launch(script, "--host", "model-host", "--port", "7010")
    assert command.endswith("/examples/libero/evaluate.py")
    evaluation = parse_args(options)
    assert recipe["data"]["source"]["subsets"] == [evaluation.suite]
    assert evaluation.suite == ("libero_10" if name == "long" else f"libero_{name}")
    assert (evaluation.host, evaluation.port) == ("model-host", 7010)
    assert evaluation.task_id is None and evaluation.trials_per_task == 1 and evaluation.seed == 7
    assert evaluation.output_dir.parent == Path("runs/libero") / evaluation.suite
