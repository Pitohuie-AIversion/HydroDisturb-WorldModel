"""Cylinder sidewall estimates at the G1 and frozen-candidate scoring entry points."""
import importlib
from pathlib import Path

import numpy as np
import pytest

from flow3d.data.fixtures import make_cylinder_geometry_3d
from flow3d.metrics.reconstruction import evaluate_stage1_frame_si
from flow3d.physics.boundary import first_fluid_shell_mask


SHAPE = (6, 30, 36)
SPACING = (.025, .020, .018)
DIAMETER = .2
AREA = np.pi * DIAMETER * SHAPE[0] * SPACING[0]


@pytest.fixture
def radial_field():
    cy, cx = .29, .31
    geometry, (_, y, x) = make_cylinder_geometry_3d(SHAPE, SPACING, DIAMETER, (cy, cx))
    basis = np.zeros((4, *SHAPE), dtype=np.float32)
    basis[0] = x[None, :] - cx
    basis[1] = y[:, None] - cy
    fluid = geometry[0].astype(bool)
    basis[:, ~fluid] = 0

    def field(rate, pressure):
        result = basis * rate
        result[3, fluid] = pressure
        return result

    return geometry, field


def assert_wall_pair(wall, predicted_rate, target_rate):
    assert wall["status"] == "estimated"
    radius = DIAMETER / 2
    assert wall["surface_area_m2"] == pytest.approx(AREA)
    assert wall["signed_flux_m3_s"] == pytest.approx(AREA * predicted_rate * radius, rel=3e-6)
    assert wall["reference_signed_flux_m3_s"] == pytest.approx(AREA * target_rate * radius, rel=3e-6)
    assert wall["normal_velocity_rmse_m_s"] == pytest.approx(abs(predicted_rate - target_rate) * radius, rel=3e-6)


def test_g1_reconstruction_scores_paired_wall_flux_with_trajectory_diameter(radial_field):
    geometry, field = radial_field
    pred, truth = field(-2., 11.), field(1., 7.)
    scores = evaluate_stage1_frame_si(pred, truth, geometry, SPACING, cylinder_diameter_m=DIAMETER)
    assert_wall_pair(scores["cylinder_wall_flux"], -2., 1.)
    fluid = geometry[0].astype(bool)
    shell = first_fluid_shell_mask(fluid)
    delta_sq = np.square(pred[:3].astype(np.float64) - truth[:3]).sum(axis=0)
    assert scores["rmse_vel_ms"] == pytest.approx(np.sqrt(delta_sq[fluid].mean()))
    assert scores["near_wall_vel_rmse_ms"] == pytest.approx(np.sqrt(delta_sq[shell].mean()))
    assert scores["rmse_p_pa"] == pytest.approx(4.)


def test_candidate_rollout_wall_flux_uses_each_forecast_origin_and_target(radial_field, monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("h5py")
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    scoring = importlib.import_module("check_candidate_development")
    monkeypatch.setattr(scoring, "DEVICE", torch.device("cpu"))
    geometry, field = radial_field
    rates = torch.arange(1, 51, dtype=torch.float32)[:, None]
    background = torch.ones(50, 6)
    background[:, 3] = 2 * rates[:, 0]
    steps = [1200 + 3 * i for i in range(50)]
    case = {
        "ancestor": "analytic-cylinder", "source_sha256": "fixture", "steps": steps,
        "geometry": torch.from_numpy(geometry[None]), "spacing_m": SPACING,
        "spacing": tuple(h / DIAMETER for h in SPACING), "conditions": {"diameter_m": DIAMETER},
        "z": rates, "b": background, "labels": {"rate": rates},
        "truth": [field(i, 2 * i) for i in range(1, 51)],
        "times": [i / 4 for i in range(50)], "ctu": [i / 8 for i in range(50)],
    }

    class AnalyticCodec:
        def decode(self, z, geometry, *, b, spacing_zyx):
            assert spacing_zyx == case["spacing"]
            return {"phys_fields": torch.from_numpy(field(z.item(), b[0, 3].item()))[None]}

    class LinearRollout:
        def rollout_member(self, z, b, conditions, origin, horizon, *, seed):
            assert len(z) == len(b) == 4
            leads = torch.arange(1, horizon + 1, dtype=z.dtype)[:, None]
            future_b = b[-1].repeat(horizon, 1)
            future_b[:, 3] += 2.5 * leads[:, 0]
            return z[-1] + 1.25 * leads, future_b

    scores = scoring.assess(case, AnalyticCodec(), LinearRollout(), lambda z: {"rate": z},
                            {"rate": rates.mean(0).numpy()}, seed=9100)
    assert scores["same_frame_reconstruction"] == {name: 0. for name in scoring.SI_METRICS}
    unit_radial_speed = np.linalg.norm(field(1., 0.)[:2], axis=0)
    fluid = geometry[0].astype(bool)
    shell = first_fluid_shell_mask(fluid)
    full_rms = np.sqrt(np.square(unit_radial_speed[fluid]).mean())
    shell_rms = np.sqrt(np.square(unit_radial_speed[shell]).mean())

    def check_lead(row, issue):
        lead = row["lead"]
        target = issue + lead
        assert (row["target_step"], row["target_s"], row["target_ctu"]) == (steps[target], target / 4, target / 8)
        error = .25 * lead
        assert row["forecast"] == pytest.approx({
            "velocity_vector_rmse_m_s": error * full_rms,
            "pressure_rmse_pa": .5 * lead,
            "first_shell_velocity_vector_rmse_m_s": error * shell_rms,
        }, rel=1e-5)
        assert row["persistence"]["pressure_rmse_pa"] == pytest.approx(2 * lead)
        if lead in (10, 20, 45):
            true_rate = target + 1
            assert_wall_pair(row["cylinder_wall_flux"], true_rate + error, true_rate)
        else:
            assert "cylinder_wall_flux" not in row

    for origin, issue in zip(scores["origins"], (3, 17, 31), strict=True):
        assert origin["issue_step"] == steps[issue]
        assert [row["lead"] for row in origin["leads"]] == list(range(1, 11))
        for row in origin["leads"]:
            check_lead(row, issue)
    long_run = scores["long_rollout"]
    assert long_run["issue_step"] == steps[3]
    assert set(long_run["lead_scores"]) == {"10", "20", "45"}
    for row in long_run["lead_scores"].values():
        check_lead(row, 3)
