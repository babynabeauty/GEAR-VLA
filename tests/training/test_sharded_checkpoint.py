from __future__ import annotations

import json
import random
import shutil
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from gear_vla.models.checkpoint import VlaCheckpoint
from gear_vla.models.gear_vla_config import (
    GEAR_VLA_STATE_PROJECTOR_NAMES,
    GearVLAConfig,
)
from gear_vla.models.model import create_model
from gear_vla.policies.sppro_policy import SPPROPolicyConfig
from gear_vla.training.checkpoints import (
    ACCELERATOR_STATE_DIR,
    TRAINER_STATE_NAME,
    CheckpointManager,
    TrackerCheckpointState,
    capture_rng_state,
    checkpoint_state_dir,
    restore_rng_state,
)
from gear_vla.training.config import (
    DataConfig,
    OptimizerConfig,
    ParallelismConfig,
    RldsSourceConfig,
    TrainableModulesConfig,
    TrainConfig,
    WeightLoaderConfig,
)
from gear_vla.training.parallel import (
    DeepSpeedParallelRuntime,
    DistributedContext,
    build_deepspeed_config,
    precision_dtype,
)


class _FakeShardedRuntime:
    uses_sharded_optimizer = True
    distributed = DistributedContext(rank=0, world_size=1, local_rank=0)

    def __init__(
        self,
        model: nn.Module,
        *,
        zero_stage: int = 2,
        world_size: int = 1,
    ) -> None:
        self.model = model
        self.loaded_path: str | None = None
        self.zero_stage = zero_stage
        self.distributed = DistributedContext(
            rank=0,
            world_size=world_size,
            local_rank=0,
        )

    @property
    def resume_contract(self) -> dict[str, int | str]:
        return {
            "strategy": "deepspeed",
            "zero_stage": self.zero_stage,
            "world_size": self.distributed.world_size,
        }

    @staticmethod
    def wait_for_everyone() -> None:
        return None

    def save_sharded_state(self, path: str) -> None:
        state_dir = Path(path)
        state_dir.mkdir()
        (state_dir / "optimizer-rank0.pt").write_bytes(b"shard")

    def get_model_state_dict(self, model: nn.Module) -> dict[str, torch.Tensor]:
        return model.state_dict()

    def load_sharded_state(self, path: str) -> None:
        self.loaded_path = path

    @staticmethod
    def unwrap_model(model: nn.Module) -> nn.Module:
        return model


def test_precision_dtype_rejects_unknown_name() -> None:
    with pytest.raises(ValueError, match="Unsupported precision"):
        precision_dtype("float8")


def _train_config(tmp_path: Path) -> TrainConfig:
    return TrainConfig(
        name="zero2-test",
        stage="full_policy_finetuning",
        model=GearVLAConfig(architecture="debug"),
        data=DataConfig(
            source=RldsSourceConfig(
                path=tmp_path,
                adapter="my_robot",
                adapter_modules=("gear_vla.examples.minimal_rlds_adapter",),
                action_frequency_hz=30.0,
            ),
            robot=SPPROPolicyConfig(),
            norm_stats={},
        ),
        weight_loader=WeightLoaderConfig(kind="vla_checkpoint", path=tmp_path / "model.pt"),
        trainable_modules=TrainableModulesConfig(names=("action_scale",)),
        optimizer=OptimizerConfig(learning_rate=1e-4, max_grad_norm=0.5),
        checkpoint_dir=tmp_path / "checkpoints",
        batch_size=2,
        num_train_steps=10,
        gradient_accumulation_steps=4,
        precision="bfloat16",
        seed=0,
        parallelism=ParallelismConfig(strategy="deepspeed"),
    )


def test_zero2_config_matches_pretraining_runtime(tmp_path: Path) -> None:
    config = _train_config(tmp_path)

    assert build_deepspeed_config(config) == {
        "train_micro_batch_size_per_gpu": 2,
        "gradient_accumulation_steps": 4,
        "gradient_clipping": 0.5,
        "zero_optimization": {
            "stage": 2,
            "contiguous_gradients": True,
            "reduce_scatter": True,
            "reduce_bucket_size": 50_000_000,
            "allgather_partitions": True,
            "allgather_bucket_size": 50_000_000,
            "overlap_comm": True,
        },
    }


def test_zero1_config_matches_reference_pretraining_runtime(tmp_path: Path) -> None:
    config = _train_config(tmp_path)
    config = replace(
        config,
        parallelism=ParallelismConfig(
            strategy="deepspeed",
            zero_stage=1,
        ),
    )

    assert build_deepspeed_config(config) == {
        "train_micro_batch_size_per_gpu": 2,
        "gradient_accumulation_steps": 4,
        "gradient_clipping": 0.5,
        "zero_optimization": {
            "stage": 1,
            "contiguous_gradients": True,
            "reduce_bucket_size": 50_000_000,
            "overlap_comm": True,
            "allgather_partitions": True,
            "allgather_bucket_size": 50_000_000,
            "reduce_scatter": False,
        },
    }


def test_zero3_config_shards_parameters_and_gathers_portable_weights(
    tmp_path: Path,
) -> None:
    config = _train_config(tmp_path)
    config = replace(
        config,
        parallelism=ParallelismConfig(
            strategy="deepspeed",
            zero_stage=3,
        ),
    )

    assert build_deepspeed_config(config) == {
        "train_micro_batch_size_per_gpu": 2,
        "gradient_accumulation_steps": 4,
        "gradient_clipping": 0.5,
        "zero_optimization": {
            "stage": 3,
            "contiguous_gradients": True,
            "reduce_scatter": True,
            "reduce_bucket_size": 50_000_000,
            "overlap_comm": True,
            "stage3_prefetch_bucket_size": 50_000_000,
            "stage3_param_persistence_threshold": 100_000,
            "stage3_max_live_parameters": 1_000_000_000,
            "stage3_max_reuse_distance": 1_000_000_000,
            "stage3_gather_16bit_weights_on_model_save": True,
        },
    }


def test_sharded_optimizer_checkpoint_keeps_portable_model(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = create_model(GearVLAConfig(architecture="debug"))
    runtime = _FakeShardedRuntime(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)

    checkpoints = CheckpointManager(
        output_dir=tmp_path / "output",
        stage="full_policy_finetuning",
        model=model,
        model_config=model.config,
        norm_stats={},
        optimizer=optimizer,
        scheduler=scheduler,
        parallel_runtime=runtime,
    )
    checkpoint = checkpoints.save(
        global_step=3,
        optimizer_step=3,
        trainer_state={"data_epoch": 1, "world_size": 1},
        rng_states=[capture_rng_state()],
        tracker_state=TrackerCheckpointState(
            backend="wandb",
            run_id="run-123",
            project="gear-vla",
            entity=None,
        ),
    )

    state_dir = checkpoint_state_dir(checkpoint)
    assert (state_dir / ACCELERATOR_STATE_DIR / "optimizer-rank0.pt").is_file()
    payload = VlaCheckpoint.open(checkpoint)
    assert set(payload.model_state) == {"vlm", "action_head", "state_projector"}
    tracker_state = json.loads((state_dir / "tracker_state.json").read_text())
    assert tracker_state["run_id"] == "run-123"
    trainer_state = torch.load(
        state_dir / TRAINER_STATE_NAME,
        map_location="cpu",
        weights_only=False,
    )
    assert "optimizer" not in trainer_state
    assert "scheduler" not in trainer_state
    assert trainer_state["checkpoint_id"] == payload.contract["checkpoint_id"]
    assert trainer_state["parallelism"] == {
        "strategy": "deepspeed",
        "zero_stage": 2,
        "world_size": 1,
    }

    def reject_portable_model_load(*_args, **_kwargs):
        raise AssertionError("Sharded resume must restore model parameters from accelerator-state.")

    monkeypatch.setattr(VlaCheckpoint, "load_into", reject_portable_model_load)
    restored = checkpoints.restore(checkpoint, rank=0)
    assert restored.global_step == 3
    assert runtime.loaded_path == str(state_dir / ACCELERATOR_STATE_DIR)

    portable = tmp_path / "portable" / "model.safetensors"
    portable.parent.mkdir()
    shutil.copyfile(checkpoint, portable)
    with pytest.raises(FileNotFoundError, match="Exact resume sidecar"):
        checkpoints.restore(portable, rank=0)

    tampered_state = {**trainer_state, "checkpoint_id": "different-checkpoint"}
    torch.save(tampered_state, state_dir / TRAINER_STATE_NAME)
    with pytest.raises(ValueError, match="resume sidecar do not match"):
        checkpoints.restore(checkpoint, rank=0)

    torch.save(trainer_state, state_dir / TRAINER_STATE_NAME)
    (state_dir / "tracker_state.json").write_text("[]\n", encoding="utf-8")
    with pytest.raises(TypeError, match="must contain an object"):
        checkpoints.restore(checkpoint, rank=0)


def test_exact_resume_rejects_a_different_zero_stage(tmp_path: Path) -> None:
    model = create_model(GearVLAConfig(architecture="debug"))
    zero2_runtime = _FakeShardedRuntime(model, zero_stage=2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    checkpoints = CheckpointManager(
        output_dir=tmp_path / "output",
        stage="full_policy_finetuning",
        model=model,
        model_config=model.config,
        norm_stats={},
        optimizer=optimizer,
        scheduler=scheduler,
        parallel_runtime=zero2_runtime,
    )
    checkpoint = checkpoints.save(
        global_step=3,
        optimizer_step=3,
        trainer_state={"world_size": 1},
        rng_states=[capture_rng_state()],
        tracker_state=TrackerCheckpointState(
            backend="none",
            run_id=None,
            project=None,
            entity=None,
        ),
    )

    checkpoints.parallel_runtime = _FakeShardedRuntime(model, zero_stage=3)
    with pytest.raises(ValueError, match="same parallel runtime"):
        checkpoints.restore(checkpoint, rank=0)


def test_exact_resume_checks_world_size_before_loading_shards(tmp_path: Path) -> None:
    model = create_model(GearVLAConfig(architecture="debug"))
    runtime = _FakeShardedRuntime(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    checkpoints = CheckpointManager(
        output_dir=tmp_path / "output",
        stage="full_policy_finetuning",
        model=model,
        model_config=model.config,
        norm_stats={},
        optimizer=optimizer,
        scheduler=scheduler,
        parallel_runtime=runtime,
    )
    checkpoint = checkpoints.save(
        global_step=3,
        optimizer_step=3,
        trainer_state={"world_size": 1},
        rng_states=[capture_rng_state()],
        tracker_state=TrackerCheckpointState(
            backend="none",
            run_id=None,
            project=None,
            entity=None,
        ),
    )

    incompatible_runtime = _FakeShardedRuntime(model, world_size=2)
    checkpoints.parallel_runtime = incompatible_runtime
    with pytest.raises(ValueError, match="same parallel runtime"):
        checkpoints.restore(checkpoint, rank=0)
    assert incompatible_runtime.loaded_path is None


def test_exact_resume_requires_the_same_model_config(tmp_path: Path) -> None:
    model = create_model(GearVLAConfig(architecture="debug"))
    runtime = _FakeShardedRuntime(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0)
    checkpoints = CheckpointManager(
        output_dir=tmp_path / "output",
        stage="full_policy_finetuning",
        model=model,
        model_config=model.config,
        norm_stats={},
        optimizer=optimizer,
        scheduler=scheduler,
        parallel_runtime=runtime,
    )
    checkpoint = checkpoints.save(
        global_step=3,
        optimizer_step=3,
        trainer_state={"world_size": 1},
        rng_states=[capture_rng_state()],
        tracker_state=TrackerCheckpointState(
            backend="none",
            run_id=None,
            project=None,
            entity=None,
        ),
    )

    changed_config = replace(model.config, action_horizon=31)
    model.config = changed_config
    checkpoints.model_config = changed_config
    with pytest.raises(ValueError, match="same model configuration"):
        checkpoints.restore(checkpoint, rank=0)


def test_exact_resume_follows_backbone_contents_across_directories(tmp_path: Path, caplog) -> None:
    original = tmp_path / "first" / "backbone"
    original.mkdir(parents=True)
    (original / "config.json").write_text("{}", encoding="utf-8")
    (original / "tokenizer.json").write_text('{"version": 1}', encoding="utf-8")
    (original / "model.safetensors").write_bytes(b"model weights")
    relocated = tmp_path / "second" / "renamed-backbone"
    shutil.copytree(original, relocated)

    def manager(directory: Path) -> CheckpointManager:
        model = create_model(GearVLAConfig(architecture="debug"))
        # Exercise the real backbone identity contract with a small CPU model.
        model.config = GearVLAConfig(
            architecture="gear_vla_vlm", base_model_path=str(directory),
            state_projector_names=GEAR_VLA_STATE_PROJECTOR_NAMES,
        )
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
        return CheckpointManager(
            output_dir=tmp_path / "run", stage="full_policy_finetuning", model=model,
            model_config=model.config, norm_stats={}, optimizer=optimizer,
            scheduler=torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.0),
            parallel_runtime=_FakeShardedRuntime(model),
        )

    initial = manager(original)
    checkpoint = initial.save(
        global_step=3, optimizer_step=3, trainer_state={"world_size": 1},
        rng_states=[capture_rng_state()],
        tracker_state=TrackerCheckpointState(backend="none", run_id=None, project=None, entity=None),
    )
    state_path = checkpoint_state_dir(checkpoint) / TRAINER_STATE_NAME
    state = torch.load(state_path, map_location="cpu", weights_only=False)
    assert state["format"] == "gear-vla-training-state-v3"
    assert "base_model_path" not in state["model_config"]
    assert state["backbone_sha256"].startswith("sha256:")
    (relocated / "README.md").write_text("Local installation notes", encoding="utf-8")
    assert manager(relocated).restore(checkpoint, rank=0).global_step == 3
    for filename in ("model.safetensors", "tokenizer.json"):
        (relocated / filename).write_bytes(b"changed")
        with pytest.raises(ValueError, match="same backbone contents"):
            manager(relocated).restore(checkpoint, rank=0)
        shutil.copyfile(original / filename, relocated / filename)

    # A v2 state identifies the backbone by its original location.
    state["format"] = "gear-vla-training-state-v2"
    del state["backbone_sha256"]
    state["model_config"] = {
        **initial.model_config.to_dict(), "architecture": "iflybot_vlm",
        "state_projector_names": ("sppro_fold_v7", *GEAR_VLA_STATE_PROJECTOR_NAMES[1:]),
    }
    torch.save(state, state_path)
    assert manager(relocated).restore(checkpoint, rank=0).global_step == 3
    (original / "model.safetensors").write_bytes(b"different available source")
    with pytest.raises(ValueError, match="same backbone contents"):
        manager(relocated).restore(checkpoint, rank=0)
    original.rename(original.with_name("moved-away"))
    assert manager(relocated).restore(checkpoint, rank=0).global_step == 3
    assert "no backbone digest" in caplog.text


def test_deepspeed_backward_performs_engine_step() -> None:
    calls: list[str] = []

    class Engine:
        def backward(self, loss: torch.Tensor) -> None:
            assert loss.item() == 2.0
            calls.append("backward")

        def step(self) -> None:
            calls.append("step")

    runtime = DeepSpeedParallelRuntime.__new__(DeepSpeedParallelRuntime)
    runtime.config = SimpleNamespace(precision="float32")
    runtime._prepared_model = Engine()

    timings = runtime.backward(torch.tensor(2.0), collect_timings=False)

    assert timings is None
    assert calls == ["backward", "step"]


def test_checkpoint_rng_state_round_trips_all_training_generators() -> None:
    random.seed(7)
    np.random.seed(7)
    torch.manual_seed(7)
    state = capture_rng_state()
    expected = (random.random(), float(np.random.random()), torch.rand(()))

    random.random()
    np.random.random()
    torch.rand(())
    restore_rng_state(state, rank=0)

    assert random.random() == expected[0]
    assert float(np.random.random()) == expected[1]
    torch.testing.assert_close(torch.rand(()), expected[2])
