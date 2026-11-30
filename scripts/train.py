from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path

from gear_vla.models.model import create_model
from gear_vla.training.config import get_config
from gear_vla.training.data_loader import create_data_loader
from gear_vla.training.parallel import precision_dtype, set_random_seed
from gear_vla.training.trainer import create_trainer


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a GEAR-VLA model.")
    parser.add_argument("--config", required=True, help="Training preset name or YAML file.")
    parser.add_argument("--resume-from", type=Path)
    args = parser.parse_args()

    config = get_config(args.config)
    if args.resume_from is not None:
        config = replace(
            config,
            resume_from_checkpoint=args.resume_from.expanduser().resolve(),
        )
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
