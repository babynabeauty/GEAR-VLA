"""GearVLA import path for the separately installed VGGT backend."""

VGGT_SOURCE_REVISION = "a288dd0f14786c93483e45524328726ab7b1b4ce"

try:
    from vggt.models.vggt import VGGT
except ModuleNotFoundError as exc:
    if exc.name != "vggt":
        raise
    raise ModuleNotFoundError(
        "The full GearVLA model requires the upstream VGGT backend. From the source "
        "checkout run 'python -m pip install -r requirements/vggt.txt'. "
        f"Required revision: {VGGT_SOURCE_REVISION}.",
        name="vggt",
    ) from exc

__all__ = ["VGGT", "VGGT_SOURCE_REVISION"]
