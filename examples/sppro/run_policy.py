from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from gear_vla.policies.policy_config import (
    get_policy_config,
    resolve_policy_checkpoint_path,
)
from gear_vla.policies.policy_factory import create_trained_policy


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one offline SPPRO inference.")
    parser.add_argument("--config", default="gear_vla_sppro", help="Policy preset name or YAML file.")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--observation", type=Path, required=True)
    args = parser.parse_args()

    config = get_policy_config(args.config)
    try:
        checkpoint_path = resolve_policy_checkpoint_path(config, args.checkpoint)
    except ValueError as error:
        parser.error(str(error))
    payload = np.load(args.observation, allow_pickle=False)
    images = {
        name: payload[name]
        for name in ("cam_head", "cam_left", "cam_right")
        if name in payload.files
    }
    policy = create_trained_policy(
        config=config,
        checkpoint_path=checkpoint_path,
    )
    observation = {
        "state": payload["state"],
        "images": images,
        "prompt": str(payload["prompt"]) if "prompt" in payload.files else "",
    }
    if "joint_positions" in payload.files:
        observation["joint_positions"] = payload["joint_positions"]
    for name in (
        "state_projector_inputs",
        "state_valid_mask",
        "state_projector_valid_mask",
        "state_representation",
        "active_arm",
    ):
        if name not in payload.files:
            continue
        value = payload[name]
        if value.ndim == 0:
            value = value.item()
        observation[name] = value
    result = policy.infer(observation)
    np.set_printoptions(precision=5, suppress=True)
    print(result["actions"])


if __name__ == "__main__":
    main()
