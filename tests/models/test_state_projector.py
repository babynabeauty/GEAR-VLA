from __future__ import annotations

import torch

from gear_vla.models.state_projector import GearStateProjector


def test_reset_parameters_changes_only_selected_projector() -> None:
    torch.manual_seed(7)
    projector = GearStateProjector(
        input_dim=4,
        hidden_dim=8,
        projector_names=("alpha", "beta", "gamma"),
        latent_hidden_dim=6,
    )
    before = {
        name: value.detach().clone()
        for name, value in projector.state_dict().items()
    }

    torch.manual_seed(11)
    projector.reset_parameters("beta")

    for name, value in projector.state_dict().items():
        if name.startswith("projectors.1.input_fc"):
            assert not torch.equal(value, before[name])
        elif name.startswith("projectors.1"):
            torch.testing.assert_close(value, torch.zeros_like(value))
        else:
            torch.testing.assert_close(value, before[name])


def test_reset_parameters_rejects_unknown_projector() -> None:
    projector = GearStateProjector(
        input_dim=4,
        hidden_dim=8,
        projector_names=("alpha", "beta", "gamma"),
    )

    try:
        projector.reset_parameters("missing")
    except ValueError as error:
        assert "Unknown state projector" in str(error)
    else:
        raise AssertionError("Expected an unknown projector name to fail.")


def test_reset_projector_can_keep_fp32_optimizer_parameters() -> None:
    projector = GearStateProjector(
        input_dim=4,
        hidden_dim=8,
        projector_names=("alpha", "beta"),
    ).to(dtype=torch.bfloat16)

    projector.reset_parameters("alpha", parameter_dtype=torch.float32)

    assert all(
        parameter.dtype == torch.float32
        for parameter in projector.projectors[0].parameters()
    )
    assert all(
        parameter.dtype == torch.bfloat16
        for parameter in projector.projectors[1].parameters()
    )


def test_projector_has_no_residual_output_parameters() -> None:
    projector = GearStateProjector(
        input_dim=4,
        hidden_dim=8,
        projector_names=("alpha",),
        latent_hidden_dim=6,
    )

    assert not any("output_fc" in name for name in projector.state_dict())
