"""Head-B sidewall term closure, signed interactions and frozen-weight omissions."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from flow3d.contracts import PhysicsContractError
from flow3d.data.fixtures import make_cylinder_geometry_3d
from flow3d.models.heads import PhysicalReadout3D, VectorPotentialCurlHead3D
from flow3d.physics.cylinder_wall import prepare_cylinder_wall
from flow3d.physics.wall_attribution import attribute_head_b_wall, summarize_wall_attributions


@pytest.fixture
def grid():
    shape = (5, 36, 45)
    spacing, diameter = (.035, .020, .016), .20
    geometry, _ = make_cylinder_geometry_3d(shape, spacing, diameter, (.36, .39))
    return (geometry[0], tuple(s / diameter for s in spacing),
            prepare_cylinder_wall(*geometry, spacing, diameter))


def affine_frame(grid, observed_speed, *, observed_cross_speed=0.):
    mask, star, wall = grid
    nz, ny, nx = wall.shape
    x_star = torch.arange(nx, dtype=torch.float64) * star[2]
    y_star = torch.arange(ny, dtype=torch.float64) * star[1]
    potential = torch.zeros((1, 3, nz, ny, nx), dtype=torch.float64)
    potential[:, 2] = -.25 * y_star[:, None]
    phi = (-.5 * x_star).expand(1, nz, ny, nx)
    b = torch.tensor([1., 0., 0., .7, 2., 1.], dtype=torch.float64)
    mean = b.new_tensor([[.5, 0., 0.]])
    full = np.zeros((4, *wall.shape))
    full[0], full[3] = .5 * mask, .7 * mask
    aux = {"vector_potential": potential, "potential_phi": phi, "mean_flow": mean}
    truth = full.copy()
    truth[0] = observed_speed * mask
    truth[1] = observed_cross_speed * mask
    decoded = {"phys_fields": torch.from_numpy(full[None]), "head_aux": aux}
    return attribute_head_b_wall(decoded, b, mask, star, wall, truth, edge_order1=True)


def test_affine_wall_interactions_and_conditional_omissions(grid):
    row = affine_frame(grid, -.5)
    terms = row["components"]
    assert set(terms) == {"b_mean", "curl", "grad_phi", "learned_mean"}
    assert terms["b_mean"]["normal_velocity_rms_m_s"] == pytest.approx(2**-.5)
    assert terms["curl"]["normal_velocity_rms_m_s"] == pytest.approx(.5 * 2**-.5)
    assert terms["grad_phi"]["absolute_flux_m3_s"] == pytest.approx(terms["learned_mean"]["absolute_flux_m3_s"])
    assert row["full"]["absolute_flux_m3_s"] < sum(t["absolute_flux_m3_s"] for t in terms.values()) / 5
    assert row["full"]["normal_velocity_rmse_m_s"] ** 2 == pytest.approx(.5)
    assert row["curl_with_b_mean"]["normal_velocity_rmse_m_s"] ** 2 == pytest.approx(.5)
    assert row["leave_one_out"]["b_mean"]["normal_velocity_rmse_m_s"] == pytest.approx(0., abs=1e-12)
    assert row["leave_one_out"]["b_mean"]["mse_without_minus_full_m2_s2"] == pytest.approx(-.5)
    assert row["leave_one_out"]["grad_phi"]["mse_without_minus_full_m2_s2"] == pytest.approx(1.5)
    decomposition = row["mse_decomposition"]
    assert decomposition["squared_terms_m2_s2"]["b_mean_minus_cfd"] == pytest.approx(1.5**2 / 2)
    assert decomposition["cross_terms_m2_s2"]["grad_phi * learned_mean"] == pytest.approx(-1.)
    assert max(row["closure"].values()) < 1e-12


@pytest.mark.parametrize(("mean", "grad", "edges"), [(False, False, False), (True, True, True)])
def test_production_head_and_readout_replay_on_fluid_cells(grid, mean, grad, edges):
    mask, star, wall = grid
    feat = torch.randn((1, 2, *wall.shape), generator=torch.Generator().manual_seed(290))
    head = VectorPotentialCurlHead3D(2, separate_mean_potential=mean, use_potential_branch=grad, edge_order1=edges)
    mask_batch = torch.from_numpy(mask[None])
    b = torch.tensor([[.3, -.1, .05, 6.2, .37, 7.5]])
    with torch.inference_mode():
        head_aux = head(feat, mask_batch, star)
        field = PhysicalReadout3D()(head_aux["norm_fields"], b, mask_batch)
    decoded = {"head_aux": head_aux, "phys_fields": field}
    truth = field[0].numpy().copy()
    truth[:, mask == 0] = np.nan
    row = attribute_head_b_wall(decoded, b, mask, star, wall, truth, edge_order1=head.edge_order1)
    assert row["full"] == wall.measure(field[0].numpy(), truth)
    assert row["full"]["normal_velocity_rmse_m_s"] == 0
    with torch.inference_mode():
        pure = VectorPotentialCurlHead3D(2, separate_mean_potential=False, use_potential_branch=False, edge_order1=edges)
        pure.a_proj.load_state_dict(head.a_proj.state_dict())
        pure.p_proj.load_state_dict(head.p_proj.state_dict())
        direct = PhysicalReadout3D()(pure(feat, mask_batch, star)["norm_fields"], b, mask_batch)[0].numpy()
    fluid = mask.astype(bool)
    delta = direct[:3, fluid].astype(np.float64) - truth[:3, fluid]
    volume_rmse = np.sqrt(np.mean(np.sum(delta**2, axis=0)))
    assert row["fluid_volume_velocity"]["curl_with_b_mean_rmse_m_s"] == pytest.approx(volume_rmse, abs=1e-7)
    assert row["curl_with_b_mean"]["normal_velocity_rmse_m_s"] == pytest.approx(
        wall.measure(direct, truth)["normal_velocity_rmse_m_s"], abs=1e-7)
    assert ("grad_phi" in row["components"], "learned_mean" in row["components"]) == (grad, mean)
    assert row["closure"]["max_fluid_velocity_difference_m_s"] < 1e-5
    # An axial error far from the wall does not affect the wall trace, but violates full-field closure.
    decoded["phys_fields"] = field.clone()
    decoded["phys_fields"][0, 2, 2, 2, 2] += .2
    with pytest.raises(PhysicsContractError, match="reconstruct"):
        attribute_head_b_wall(decoded, b, mask, star, wall, truth, edge_order1=edges)


def test_within_trajectory_summary_pools_squared_normal_errors(grid):
    rows = [affine_frame(grid, speed) for speed in (.5, -.5)]
    summary = summarize_wall_attributions(rows)
    assert summary["frame_count"] == 2
    assert summary["full"]["normal_velocity_rmse_m_s"] == pytest.approx(.5)
    assert summary["leave_one_out"]["b_mean"]["normal_velocity_rmse_m_s"] == pytest.approx(.5)
    assert summary["full"]["reference_absolute_flux_m3_s"] == pytest.approx(rows[0]["full"]["absolute_flux_m3_s"])
    assert sum(sum(group.values()) for group in summary["mse_decomposition"].values()) == pytest.approx(.25)
    rows[-1]["full"]["surface_area_m2"] *= 2
    with pytest.raises(PhysicsContractError, match="same sidewall"):
        summarize_wall_attributions(rows)


def test_first_mode_separates_spanwise_variation_and_pools_frame_energies(grid):
    # Normal error in frame one is (1+z)*cos(theta) + 2*sin(theta),
    # where z has zero spanwise mean and variance 2. Frame two reverses the coherent mode.
    z = np.arange(-2, 3)[:, None, None]
    positive = affine_frame(grid, -.5 - z, observed_cross_speed=-2.)
    negative = affine_frame(grid, 1.5, observed_cross_speed=2.)
    key = "coherent_first_azimuthal_mode"
    assert positive[key] == pytest.approx({
        "cos_coefficient_m_s": 1., "sin_coefficient_m_s": 2.,
        "mode_mse_m2_s2": 2.5, "remaining_mse_m2_s2": 1., "total_mse_m2_s2": 3.5,
        "fraction_of_total_mse": 2.5 / 3.5,
    })
    combined = summarize_wall_attributions([positive, negative])[key]
    assert combined == pytest.approx({
        "mean_cos_coefficient_m_s": 0., "mean_sin_coefficient_m_s": 0.,
        "mode_mse_m2_s2": 2.5, "remaining_mse_m2_s2": .5, "total_mse_m2_s2": 3.,
        "fraction_of_total_mse": 2.5 / 3.,
    })
    perfect = affine_frame(grid, .5)
    assert perfect[key]["total_mse_m2_s2"] == 0
    assert perfect[key]["fraction_of_total_mse"] is None
    assert summarize_wall_attributions([perfect])[key]["fraction_of_total_mse"] is None
