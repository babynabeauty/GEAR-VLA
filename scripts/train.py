from __future__ import annotations

import argparse
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path

from gear_vla.models.model import create_model
from gear_vla.shared.paths import checkpoint_file, run_checkpoint
from gear_vla.training.checkpoints import checkpoint_state_dir
from gear_vla.training.config import TrainConfig, get_config
from gear_vla.training.data_loader import create_data_loader
from gear_vla.training.parallel import precision_dtype, set_random_seed
from gear_vla.training.trainer import create_trainer


def load_train_config(argv: Sequence[str] | None = None) -> TrainConfig:
    parser = argparse.ArgumentParser(description="Train a GEAR-VLA model.")
    parser.add_argument("--config", required=True, help="Training preset name or YAML file.")
    resume = parser.add_mutually_exclusive_group()
    resume.add_argument("--resume-from", type=Path, help="Checkpoint with its trainer state.")
    resume.add_argument("--resume-step", type=int, help="Saved step in the recipe's run directory.")
    args = parser.parse_args(argv)
    if args.resume_step is not None and args.resume_step < 0:
        parser.error("--resume-step must be nonnegative.")

    config = get_config(args.config)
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
    if not any((checkpoint_state_dir(path) / name).is_file() for name in ("metadata.pt", "trainer_state.pt")):
        parser.error(f"Missing trainer state: {checkpoint_state_dir(path)}")
    return replace(config, resume_from_checkpoint=path)


def main() -> None:
    config = load_train_config()
    set_random_seed(config.seed)
    data_loader = create_data_loader(config)
    model = create_model(config.model, torch_dtype=precision_dtype(config.precision))
    trainer = create_trainer(
        config=config,
        model=model,
        data_loader=data_loader,
    )
    trainer.train()


if __name__ == "__main__":
    main()
