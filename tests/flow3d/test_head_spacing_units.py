import pytest

from flow3d.contracts import PhysicsContractError, resolve_grid_spacings

torch = pytest.importorskip("torch")
from flow3d.models.heads import DirectFieldHead3D, Flow3DStage1Autoencoder, VectorPotentialCurlHead3D


@torch.no_grad()
def test_direct_heads_differentiate_in_cylinder_diameters_by_default():
    # C04 has h=0.01875 m and D=0.3 m. Thus x/D increases by 1/16 per cell.
    x_star = (torch.arange(7, dtype=torch.float64) / 16).reshape(1, 1, 1, 1, 7).expand(1, 1, 7, 7, 7)
    curl = VectorPotentialCurlHead3D(1, separate_mean_potential=False).double()
    curl.a_proj.weight.zero_()
    curl.a_proj.bias.zero_()
    curl.a_proj.weight[2, 0, 1, 1, 1] = 1  # A_z = x/D
    assert curl(x_star)["norm_fields"][0, 1, 3, 3, 3].item() == pytest.approx(-1.)

    direct = DirectFieldHead3D(1).double()
    direct.proj.weight.zero_()
    direct.proj.bias.zero_()
    direct.proj.weight[0, 0, 1, 1, 1] = 1  # u = x/D
    assert direct(x_star)["div_residual"][0, 3, 3, 3].item() == pytest.approx(1.)


@pytest.mark.parametrize("grid", [
    {"spacing_zyx_m": [.02, .03, .05], "cylinder_diameter_m": .5},
    {"spacing_zyx": [.04, .06, .1], "cylinder_diameter_m": .5},
    {"spacing_zyx": [.04, .06, .1], "spacing_zyx_m": [.02, .03, .05], "cylinder_diameter_m": .5},
])
@torch.no_grad()
def test_model_decode_uses_configured_h_over_d_and_allows_an_explicit_override(grid):
    cfg = {
        "grid": grid, "head": {"type": "head_b", "separate_mean_potential": False},
        "encoder": {"base_channels": 4, "latent_channels": 8},
        "spatial_transformer": {"num_heads": 2, "mlp_dim": 16},
    }
    model = Flow3DStage1Autoencoder.from_config(cfg).eval()
    assert model.default_diameter_m == .5
    spacing = (.04, .06, .1)
    assert model.default_spacing_zyx == pytest.approx(spacing)
    latent = torch.randn(1, 8, 2, 2, 2)
    geometry = torch.ones(1, 2, 16, 16, 16)
    fields = model.decode(latent, geometry)["norm_fields"]
    explicit = model.decode(latent, geometry, spacing_zyx=spacing)["norm_fields"]
    torch.testing.assert_close(fields, explicit)
    assert fields[:, :3].abs().max() > 0
    doubled = model.decode(latent, geometry, spacing_zyx=tuple(2*h for h in spacing))["norm_fields"]
    torch.testing.assert_close(doubled[:, :3], fields[:, :3] * .5)
    torch.testing.assert_close(doubled[:, 3], fields[:, 3])


def test_missing_grid_uses_reference_diameter_and_spacing():
    assert resolve_grid_spacings({}) == ((.0625,) * 3, (.01875,) * 3)
    assert resolve_grid_spacings({"cylinder_diameter_m": .6})[0] == pytest.approx((.03125,) * 3)
    assert resolve_grid_spacings({"spacing_zyx_m": [.03, .06, .09]})[0] == pytest.approx((.1, .2, .3))


@pytest.mark.parametrize("grid", [
    {"spacing_zyx": [.0625] * 3, "spacing_zyx_m": [.0625] * 3, "cylinder_diameter_m": .3},
    {"spacing_zyx_m": [.01875] * 3, "cylinder_diameter_m": 0.},
    {"spacing_zyx": [.0625, float("nan"), .0625]},
    {"spacing_zyx_m": [.01875, .01875]},
])
def test_invalid_or_conflicting_spacing_rejected_before_model_construction(grid):
    with pytest.raises(PhysicsContractError, match="diameter|spacing"):
        Flow3DStage1Autoencoder.from_config({"grid": grid})
