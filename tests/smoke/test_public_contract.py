from __future__ import annotations

import ast
import importlib
import json
from pathlib import Path

from gear_vla.models.gear_vla_config import GearVLAConfig
from gear_vla.models.model import create_model
from gear_vla.shared.assets import content_hash, load_norm_stats
from gear_vla.training.checkpoints import save_model_checkpoint
from gear_vla.training.config import get_config

REPOSITORY_ROOT = Path(__file__).resolve().parents[2]


def test_public_packages_import_and_debug_config_uses_rlds() -> None:
    assert importlib.import_module("gear_vla").__version__
    assert importlib.import_module("gear_vla_client").WebSocketClient
    config = get_config(REPOSITORY_ROOT / "configs/stage1/debug_stage1.yaml")

    assert config.data.source.adapter == "my_robot"
    assert config.data.dataset_name == "my_robot_rlds"
    assert config.data.source.action_frequency_hz == 2.0


def test_checkpoint_keeps_normalization_statistics_separate(tmp_path: Path) -> None:
    model_config = GearVLAConfig(architecture="debug", action_horizon=2)
    stats = {
        "proprio": {"q01": [-1.0] * 20, "q99": [1.0] * 20},
        "action": {
            "q01": [[-1.0] * 20 for _ in range(2)],
            "q99": [[1.0] * 20 for _ in range(2)],
        },
    }
    checkpoint = save_model_checkpoint(
        checkpoint_dir=tmp_path,
        step=2,
        model=create_model(model_config),
        model_config=model_config,
        norm_stats=stats,
    )

    assert checkpoint.is_file()
    assert json.loads((checkpoint.parent / "assets/default/norm_stats.json").read_text()) == stats


def test_pretraining_v2_normalization_statistics_are_reused(tmp_path: Path) -> None:
    statistics = {"proprio": {}, "action": {}}
    artifact = {
        "format": "gear-vla-canonical-norm-v2",
        "statistics": statistics,
    }
    artifact["artifact_hash"] = content_hash(artifact)
    path = tmp_path / "norm.json"
    path.write_text(json.dumps(artifact), encoding="utf-8")

    assert load_norm_stats(path) == statistics


def test_public_source_has_no_dependency_on_private_repository() -> None:
    forbidden_roots = {"iFlyBot" + "VLA"}
    forbidden_modules = {"gear_vla.data"}
    forbidden_paths = ("/workspace" + "/mnt/", "vlm-vla-" + "pretrain-clean2")
    source_roots = (REPOSITORY_ROOT / "src", REPOSITORY_ROOT / "scripts")
    for root in source_roots:
        for path in root.rglob("*.py"):
            source = path.read_text(encoding="utf-8")
            assert not any(value in source for value in forbidden_paths)
            tree = ast.parse(source, filename=str(path))
            imports = {
                node.module
                for node in ast.walk(tree)
                if isinstance(node, ast.ImportFrom) and node.module
            }
            imports.update(
                alias.name
                for node in ast.walk(tree)
                if isinstance(node, ast.Import)
                for alias in node.names
            )
            assert imports.isdisjoint(forbidden_roots)
            assert not any(
                imported == forbidden or imported.startswith(forbidden + ".")
                for imported in imports
                for forbidden in forbidden_modules
            )


def test_public_recipes_have_no_machine_specific_paths() -> None:
    forbidden_fragments = ("/workspace/", "/home/", "borrowed_core_code")
    for root in (REPOSITORY_ROOT / "configs", REPOSITORY_ROOT / "examples"):
        for path in root.rglob("*"):
            if path.suffix not in {".yaml", ".yml", ".sh", ".py"}:
                continue
            source = path.read_text(encoding="utf-8")
            assert not any(fragment in source for fragment in forbidden_fragments), path


def test_lightweight_client_has_no_model_runtime_imports() -> None:
    client_root = REPOSITORY_ROOT / "packages/gear-vla-client"
    forbidden = {"torch", "transformers", "gear_vla.models", "gear_vla.training"}
    for path in client_root.rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        imported = {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        }
        imported.update(
            node.module
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module
        )
        assert not any(
            name == blocked or name.startswith(blocked + ".")
            for name in imported
            for blocked in forbidden
        )
