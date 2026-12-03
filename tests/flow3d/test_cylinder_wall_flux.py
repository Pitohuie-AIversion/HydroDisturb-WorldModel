"""Analytic checks of the fluid-side velocity estimate on the cylinder's lateral wall."""

import numpy as np
import pytest

from flow3d.data.fixtures import make_cylinder_geometry_3d
from flow3d.physics.boundary import evaluate_cylinder_boundary_conditions


SHAPE = (5, 52, 68)
SPACING = (.021, .012, .009)
DIAMETER = .24
CENTER_YX = (.2761, .3173)
AREA = np.pi * DIAMETER * SHAPE[0] * SPACING[0]


@pytest.fixture
def cylinder():
    geometry, (_, y, x) = make_cylinder_geometry_3d(SHAPE, SPACING, DIAMETER, CENTER_YX)
    # The cylinder is off-centre and the transverse cell widths differ.
    x = x.astype(np.float64)[None, :] - CENTER_YX[1]
    y = y.astype(np.float64)[:, None] - CENTER_YX[0]
    return geometry, x, y


def wall(field, geometry, reference=None):
    return evaluate_cylinder_boundary_conditions(
        field, *geometry, SPACING, cylinder_diameter_m=DIAMETER, reference_4ch=reference,
    ).to_dict()["cylinder_wall_flux"]


def test_signed_flux_and_local_error_for_radial_affine_velocity(cylinder):
    geometry, x, y = cylinder
    reference = np.zeros((4, *SHAPE))
    reference[0], reference[1] = 1.7 * x, 1.7 * y
    predicted = reference.copy()
    # At each spanwise location the exact outward normal velocity on r=R equals rate*R.
    rates = np.array([-3., -2., .5, 1., 2.])[:, None, None]
    predicted[0], predicted[1] = rates * x, rates * y
    predicted[2] = 50.  # Axial transport does not cross the lateral surface.
    result = wall(predicted, geometry, reference)
    assert result["status"] == "estimated"
    assert result["method"] and result["normal_orientation"]
    assert result["surface_area_m2"] == pytest.approx(AREA, rel=1e-6)
    normal = rates.ravel() * DIAMETER / 2
    reference_normal = 1.7 * DIAMETER / 2
    assert result["signed_flux_m3_s"] == pytest.approx(AREA * normal.mean(), abs=1e-6)
    assert result["absolute_flux_m3_s"] == pytest.approx(AREA * abs(normal).mean(), abs=1e-6)
    assert result["reference_signed_flux_m3_s"] == pytest.approx(AREA * reference_normal, abs=1e-6)
    assert result["reference_absolute_flux_m3_s"] == pytest.approx(AREA * reference_normal, abs=1e-6)
    expected_rmse = np.sqrt(np.mean((normal - reference_normal) ** 2))
    assert result["normal_velocity_rmse_m_s"] == pytest.approx(expected_rmse, abs=1e-5)


def test_uniform_crossflow_exposes_cancellation_in_signed_integral(cylinder):
    geometry, _, _ = cylinder
    predicted = np.zeros((4, *SHAPE))
    predicted[0] = 1.
    result = wall(predicted, geometry, -predicted)
    # u_n = cos(theta). Opposite fields have matching signed AND absolute integrals.
    assert result["signed_flux_m3_s"] == pytest.approx(0., abs=1e-7)
    assert result["reference_signed_flux_m3_s"] == pytest.approx(0., abs=1e-7)
    assert result["absolute_flux_m3_s"] == pytest.approx(2 * AREA / np.pi, rel=.01)
    assert result["reference_absolute_flux_m3_s"] == pytest.approx(result["absolute_flux_m3_s"])
    assert result["normal_velocity_rmse_m_s"] == pytest.approx(np.sqrt(2.), rel=.005)


def test_tangential_flow_has_zero_penetration_and_ignores_solid_values(cylinder):
    geometry, x, y = cylinder
    predicted = np.zeros((4, *SHAPE))
    predicted[0], predicted[1], predicted[2] = -4 * y, 4 * x, 3.
    clean = wall(predicted, geometry)
    assert clean["signed_flux_m3_s"] == pytest.approx(0., abs=1e-6)
    assert clean["absolute_flux_m3_s"] == pytest.approx(0., abs=1e-6)
    solid = geometry[0] == 0
    predicted[0, solid] = 1e5
    predicted[1, solid] = np.nan
    perturbed = wall(predicted, geometry)
    assert perturbed["signed_flux_m3_s"] == clean["signed_flux_m3_s"]
    assert perturbed["absolute_flux_m3_s"] == clean["absolute_flux_m3_s"]


def test_radial_flow_vanishing_at_the_wall_converges_under_grid_refinement():
    # u_r = (r - R) / second has positive first-fluid-cell values and an exact zero wall trace.
    errors = []
    for refinement in (1, 2):
        shape = (SHAPE[0], SHAPE[1] * refinement, SHAPE[2] * refinement)
        spacing = (SPACING[0], SPACING[1] / refinement, SPACING[2] / refinement)
        geometry, (_, y, x) = make_cylinder_geometry_3d(shape, spacing, DIAMETER, CENTER_YX)
        x = x.astype(np.float64)[None, :] - CENTER_YX[1]
        y = y.astype(np.float64)[:, None] - CENTER_YX[0]
        r = np.hypot(x, y)
        field = np.zeros((4, *shape))
        field[0], field[1] = (r - DIAMETER / 2) * x / r, (r - DIAMETER / 2) * y / r
        diagnostics = evaluate_cylinder_boundary_conditions(field, *geometry, spacing, cylinder_diameter_m=DIAMETER)
        estimate = diagnostics.cylinder_wall_flux
        speed_error = estimate["absolute_flux_m3_s"] / estimate["surface_area_m2"]
        assert speed_error < .3 * diagnostics.first_shell_normal_speed_rms
        errors.append(speed_error)
    assert errors[1] < .4 * errors[0]


@pytest.mark.parametrize("geometry_type", [
    "no_obstacle", "cut_by_roi", "varying_cross_section", "wrong_diameter", "unknown_diameter", "subgrid",
])
def test_unresolved_lateral_surface_reports_unavailable(cylinder, geometry_type):
    geometry, _, _ = cylinder
    diameter = DIAMETER
    if geometry_type == "no_obstacle":
        geometry.fill(1.)
    elif geometry_type == "cut_by_roi":
        geometry, _ = make_cylinder_geometry_3d(SHAPE, SPACING, DIAMETER, (CENTER_YX[0], 0.))
    elif geometry_type == "varying_cross_section":
        geometry[:, -1] = np.roll(geometry[:, -1], 1, axis=-1)
    elif geometry_type == "wrong_diameter":
        diameter *= 1.5
    elif geometry_type == "unknown_diameter":
        diameter = None
    elif geometry_type == "subgrid":
        diameter = 2 * max(SPACING[1:])
        geometry, _ = make_cylinder_geometry_3d(SHAPE, SPACING, diameter, CENTER_YX)
    field = np.zeros((4, *SHAPE))
    diagnostics = evaluate_cylinder_boundary_conditions(field, *geometry, SPACING, cylinder_diameter_m=diameter)
    result = diagnostics.cylinder_wall_flux
    assert result["status"] == "unavailable"
    assert result["reason"]
    assert result.get("signed_flux_m3_s") is None
    assert result.get("absolute_flux_m3_s") is None
