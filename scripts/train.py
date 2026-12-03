from __future__ import annotations

import argparse
from collections.abc import Sequence
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path

from filelock import FileLock, Timeout

from gear_vla.models.model import create_model
from gear_vla.shared.paths import checkpoint_file, experiment_directory, run_checkpoint
from gear_vla.training.checkpoints import checkpoint_state_dir
from gear_vla.training.config import TrainConfig, get_config
from gear_vla.training.data_loader import create_data_loader
from gear_vla.training.parallel import (
    all_gather_object,
    initialize_distributed,
    precision_dtype,
    set_random_seed,
)
from gear_vla.training.tracking import tracking_run_directory
from gear_vla.training.trainer import create_trainer


def load_train_config(argv: Sequence[str] | None = None) -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train a GEAR-VLA model.")
    parser.add_argument(
        "--config", required=True, help="Training preset name or YAML file."
    )
    parser.add_argument(
        "--exp-name",
        help="Store an independent experiment under the preset's run directory.",
    )
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument(
        "--resume-from", type=Path, help="Checkpoint with its trainer state."
    )
    resume.add_argument(
        "--resume-step", type=int, help="Saved step in the recipe's run directory."
    )
    args = parser.parse_args(argv)
    if args.resume_step is not None and args.resume_step < 0:
        parser.error("--resume-step must be nonnegative.")

    config = get_config(args.config)
    if args.exp_name is not None:
        name = args.exp_name
        try:
            run = experiment_directory(config.checkpoint_dir, name)
        except ValueError as exc:
            parser.error(str(exc))
        config = replace(
            config,
            checkpoint_dir=run,
            tracking=replace(config.tracking, log_dir=str(run / "logs"), run_name=name),
        )
    path = config.resume_from_checkpoint
    if args.resume_step is not None:
        path = run_checkpoint(config.checkpoint_dir, args.resume_step)
    elif args.resume_from is not None:
        path = args.resume_from.expanduser().resolve()
    if path is None:
        return config
    path = checkpoint_file(path)
    if not path.is_file():
        parser.error(f"Missing training checkpoint: {path}")
    if not any(
        (checkpoint_state_dir(path) / name).is_file()
        for name in ("metadata.pt", "trainer_state.pt")
    ):
        parser.error(f"Missing trainer state: {checkpoint_state_dir(path)}")
    return replace(config, resume_from_checkpoint=path)


@contextmanager
def training_run(config: TrainConfig):
    """Reserve the checkpoint and log destinations once for the whole torchrun job."""
    context = initialize_distributed()
    with ExitStack() as locks:
        error = None
        if context.is_primary:
            run = config.checkpoint_dir
            logs = tracking_run_directory(config.tracking)
            try:
                for directory in {run.resolve(), logs.resolve()}:
                    directory.mkdir(parents=True, exist_ok=True)
                    locks.enter_context(
                        FileLock(directory / ".training.lock", timeout=0)
                    )
                try:
                    latest = run_checkpoint(run)
                except FileNotFoundError:
                    latest = None
                if config.resume_from_checkpoint is None:
                    if (
                        latest is not None
                        or (logs / "metrics.jsonl").exists()
                        or (logs / "run_config.json").exists()
                    ):
                        raise FileExistsError(
                            f"Training output already exists for {run}. Choose --exp-name or resume with --resume-step."
                        )
                elif (
                    latest is not None
                    and latest.parent.name.isdigit()
                    and not latest.samefile(config.resume_from_checkpoint)
                ):
                    raise FileExistsError(
                        f"{run} already contains step {latest.parent.name}. Resume that step or choose a new --exp-name."
                    )
            except (OSError, Timeout) as exc:
                error = f"Cannot start training in {run}: {exc}"
        for message in all_gather_object(error):
            if message:
                raise RuntimeError(message)
        yield


def main() -> None:
    config = load_train_config()
    with training_run(config):
        set_random_seed(config.seed)
        data_loader = create_data_loader(config)
        model = create_model(
            config.model, torch_dtype=precision_dtype(config.precision)
        )
        trainer = create_trainer(config=config, model=model, data_loader=data_loader)
        trainer.train()


if __name__ == "__main__":
    main()
