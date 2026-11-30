from __future__ import annotations

import argparse
import json
import logging
from collections.abc import Mapping
from pathlib import Path

from gear_vla.models.checkpoint import VLA_CHECKPOINT_FORMAT, validate_checkpoint_header
from gear_vla.policies.policy import GearVLAPolicy
from gear_vla.policies.policy_config import (
    PolicyConfig,
    get_policy_config,
    resolve_policy_checkpoint_path,
)
from gear_vla.policies.policy_factory import create_trained_policy
from gear_vla.serving.websocket_policy_server import WebSocketPolicyServer
from gear_vla.shared.assets import content_hash, file_sha256


def _normalization_artifact_hash(path: str | Path) -> str:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(payload, Mapping):
        raise TypeError("Normalization JSON must contain an object.")
    if payload.get("format") in {
        "gear-vla-canonical-norm-v1",
        "gear-vla-canonical-norm-v2",
    }:
        artifact_hash = payload.get("artifact_hash")
        if not isinstance(artifact_hash, str) or not artifact_hash:
            raise ValueError(
                "Canonical normalization JSON requires a non-empty artifact_hash."
            )
        return artifact_hash
    return content_hash(payload)


def _server_metadata(
    config: PolicyConfig,
    policy: GearVLAPolicy,
) -> dict[str, object]:
    contract = getattr(policy.model, "checkpoint_contract", None)
    if not isinstance(contract, Mapping):
        raise TypeError("Loaded policy model is missing its checkpoint contract.")
    missing_contract_fields = {
        "format",
        "version",
        "checkpoint_semantics",
    }.difference(contract)
    if missing_contract_fields:
        raise RuntimeError(
            "Loaded policy checkpoint contract is missing metadata fields: "
            f"{sorted(missing_contract_fields)}."
        )
    if not config.normalization_path:
        raise ValueError("Policy serving requires normalization_path.")
    validate_checkpoint_header(contract)
    metadata: dict[str, object] = {
        "policy": config.model.architecture,
        "action_dim": config.model.action_dim,
        "action_horizon": config.model.action_horizon,
        "checkpoint_step": getattr(policy.model, "checkpoint_step", None),
        "checkpoint_format": VLA_CHECKPOINT_FORMAT,
        "checkpoint_version": contract["version"],
        "checkpoint_semantics": contract["checkpoint_semantics"],
        "norm_artifact_hash": _normalization_artifact_hash(
            config.normalization_path
        ),
    }
    checkpoint_path = getattr(policy.model, "checkpoint_path", None)
    if checkpoint_path is not None:
        checkpoint_path = Path(checkpoint_path).expanduser().resolve()
        metadata.update(
            {
                "checkpoint_path": checkpoint_path.name,
                "checkpoint_sha256": file_sha256(checkpoint_path),
            }
        )
    if getattr(config.robot, "kind", None) != "libero":
        return metadata
    frequency = float(config.robot.model_action_frequency_hz)
    metadata.update(
        {
            "policy": "gear_vla_libero",
            "request_format": "libero_eef_site_rmat6d_v1",
            "state_reference": "osc_grip_site",
            "dataset_name": config.robot.state_projector_name,
            "active_arm": "left",
            "state_valid_mask": [True, False],
            "action_reference": "absolute_target_pose",
            "action_dim": config.model.action_dim,
            "action_horizon": config.model.action_horizon,
            "control_frequency_hz": (
                int(frequency) if frequency.is_integer() else frequency
            ),
            "image_size": config.robot.image_size,
            "denoise_steps": config.num_steps,
        }
    )
    return metadata


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Serve a trained GEAR-VLA policy.")
    parser.add_argument("--config", required=True, help="Policy preset name or YAML file.")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=7000)
    args = parser.parse_args()

    config = get_policy_config(args.config)
    try:
        checkpoint_path = resolve_policy_checkpoint_path(config, args.checkpoint)
    except ValueError as error:
        parser.error(str(error))
    policy = create_trained_policy(
        config=config,
        checkpoint_path=checkpoint_path,
    )
    server = WebSocketPolicyServer(
        policy=policy,
        host=args.host,
        port=args.port,
        metadata=_server_metadata(config, policy),
    )
    server.serve_forever()


if __name__ == "__main__":
    main()
