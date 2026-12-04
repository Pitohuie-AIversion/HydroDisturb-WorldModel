"""Orthogonal empirical challenger regression probes for discovered edge-case bugs."""

from __future__ import annotations

import numpy as np
import pytest

from flow3d.contracts import (
    Flow3DConditions,
    PhysicsContractError,
    action_times_tolerance,
    condition_cadence,
)
from flow3d.metrics.rollout import aggregate_cross_re_rollout, score_rollout_frame_si
from flow3d.models.conditions import _action


def _accumulated_f32(t0: float, dt: float, count: int) -> np.ndarray:
    t = np.float32(t0)
    dt32 = np.float32(dt)
    out = np.empty(count, dtype=np.float32)
    for idx in range(count):
        out[idx] = t
        t = np.float32(t + dt32)
    return out


def test_action_times_lookup_float32_drift_n5000_dt0001_and_offgrid_rejection():
    """Bug 1: action_times_tolerance (0.1 * dt_grid) drops on-grid targets at N=5000, dt=0.001."""
    dt = 0.001
    count = 5000
    times = _accumulated_f32(0.0, dt, count)
    row = {
        "dt_phys_s": dt,
        "known_mask": {"action_schedule": True, "dt_phys_s": True},
        "valid_mask": {"action_schedule": True, "dt_phys_s": True},
        "action_schedule": [float(i + 1) for i in range(count)],
        "extra_metadata": {
            "exogenous": True,
            "action_channel": "inlet",
            "action_unit": "m/s",
            "action_known_at_time_s": 0.0,
            "action_times_s": times.tolist(),
        },
    }

    drops_nom = []
    for idx in range(count):
        target = idx * dt
        feat = _action(row, 0.0, target, structured_actions=False)
        if feat[0] != 1.0 or feat[1] != float(idx + 1):
            drops_nom.append((idx, target, float(times[idx]), abs(float(times[idx]) - target)))
    assert not drops_nom, f"Dropped {len(drops_nom)}/{count} nominal targets (first: {drops_nom[0]})"

    dt_mean = float(times[-1] - times[0]) / (count - 1)
    drops_mean = []
    for idx in range(count):
        target = idx * dt_mean
        feat = _action(row, 0.0, target, structured_actions=False)
        if feat[0] != 1.0 or feat[1] != float(idx + 1):
            drops_mean.append((idx, target, float(times[idx]), abs(float(times[idx]) - target)))
    assert not drops_mean, f"Dropped {len(drops_mean)}/{count} mean-dt targets (first: {drops_mean[0]})"

    # Off-grid targets at 0.3 * dt_grid and 0.5 * dt_grid must remain strictly rejected.
    row_grid = {
        "known_mask": {"action_schedule": True},
        "valid_mask": {"action_schedule": True},
        "action_schedule": [10.0, 20.0, 30.0],
        "extra_metadata": {
            "exogenous": True,
            "action_channel": "inlet",
            "action_unit": "m/s",
            "action_known_at_time_s": 2.0,
            "action_times_s": [2.0, 3.0, 4.0],
        },
    }
    assert _action(row_grid, 2.0, 2.3, structured_actions=False) == [0.0] * 18
    assert _action(row_grid, 2.0, 2.5, structured_actions=False) == [0.0] * 18
    tol_edge = action_times_tolerance([2.0, 3.0, 4.0], 2.0)
    assert _action(row_grid, 2.0, 2.0 - 1.01 * tol_edge, structured_actions=False) == [0.0] * 18
    assert _action(row_grid, 2.0, 4.0 + 1.01 * tol_edge, structured_actions=False) == [0.0] * 18


def test_action_times_tolerance_nonuniform_local_spacing():
    """Bug 1b: min(diff(times)) pins tolerance on coarse regions of non-uniform schedules."""
    non_uniform = np.array([0.0, 0.001, 1.002, 2.002, 3.002, 4.002, 5.002], dtype=np.float32)
    row = {
        "dt_phys_s": 1.0,
        "known_mask": {"action_schedule": True, "dt_phys_s": True},
        "valid_mask": {"action_schedule": True, "dt_phys_s": True},
        "action_schedule": [float(i + 1) for i in range(len(non_uniform))],
        "extra_metadata": {
            "exogenous": True,
            "action_channel": "inlet",
            "action_unit": "m/s",
            "action_known_at_time_s": 0.0,
            "action_times_s": non_uniform.tolist(),
        },
    }
    # At t=5.0 (local spacing = 1.0), 0.002 drift is 0.2% of local dt and must match,
    # while 5.3 (30% of local dt) must remain rejected.
    feat_hit = _action(row, 0.0, 5.0, structured_actions=False)
    assert feat_hit[0] == 1.0 and feat_hit[1] == 7.0
    assert _action(row, 0.0, 5.3, structured_actions=False) == [0.0] * 18


@pytest.mark.parametrize(
    "kwargs",
    [
        {"u0_m_s": None, "reynolds_number": 0.0},
        {"u0_m_s": None, "reynolds_number": -100.0},
        {"u0_m_s": None, "reynolds_number": float("nan")},
        {"u0_m_s": 1.0, "viscosity_m2_s": None, "reynolds_number": -5.0},
        {"u0_m_s": 1.0, "viscosity_m2_s": -1e-6, "reynolds_number": None},
    ],
)
def test_flow3d_conditions_rejects_invalid_re_or_viscosity_when_other_fields_none(kwargs):
    """Bug 2a: Flow3DConditions skips Re/viscosity positivity checks when u0 or viscosity is None."""
    with pytest.raises(PhysicsContractError):
        Flow3DConditions(**kwargs)


def test_condition_cadence_respects_masked_reference_velocity_in_extra_metadata():
    """Bug 2b: condition_cadence ignores known_mask/valid_mask=False via extra_metadata fallback."""
    row_masked_known = {
        "u0_m_s": 0.0,
        "dt_phys_s": 0.1,
        "diameter_m": 0.3,
        "reference_velocity_m_s": 0.5,
        "known_mask": {"reference_velocity_m_s": False},
        "valid_mask": {"reference_velocity_m_s": True},
        "extra_metadata": {"reference_velocity_m_s": 0.5},
    }
    assert condition_cadence(row_masked_known, "dt_ctu", required=False) is None

    row_masked_valid = {
        **row_masked_known,
        "known_mask": {"reference_velocity_m_s": True},
        "valid_mask": {"reference_velocity_m_s": False},
    }
    assert condition_cadence(row_masked_valid, "dt_ctu", required=False) is None


def test_action_times_tolerance_does_not_exceed_half_dt_on_small_dt_or_shifted_origin():
    """Bug 3a: 16 * eps32 * scale floor in action_times_tolerance exceeds dt_local, accepting midpoints."""
    row_small = {
        "dt_phys_s": 1e-6,
        "known_mask": {"action_schedule": True, "dt_phys_s": True},
        "valid_mask": {"action_schedule": True, "dt_phys_s": True},
        "action_schedule": [10.0, 20.0, 30.0],
        "extra_metadata": {
            "exogenous": True,
            "action_channel": "inlet",
            "action_unit": "m/s",
            "action_known_at_time_s": 0.0,
            "action_times_s": [0.0, 1e-6, 2e-6],
        },
    }
    assert action_times_tolerance([0.0, 1e-6, 2e-6], 0.5e-6, dt_phys_s=1e-6) < 0.5e-6
    assert _action(row_small, 0.0, 0.5e-6, structured_actions=False) == [0.0] * 18
    assert _action(row_small, 0.0, 2.5e-6, structured_actions=False) == [0.0] * 18

    shifted = [1000.0 + i * 0.001 for i in range(100)]
    row_shifted = {
        "dt_phys_s": 0.001,
        "known_mask": {"action_schedule": True, "dt_phys_s": True},
        "valid_mask": {"action_schedule": True, "dt_phys_s": True},
        "action_schedule": [float(i + 1) for i in range(100)],
        "extra_metadata": {
            "exogenous": True,
            "action_channel": "inlet",
            "action_unit": "m/s",
            "action_known_at_time_s": 1000.0,
            "action_times_s": shifted,
        },
    }
    assert _action(row_shifted, 1000.0, 1000.0005, structured_actions=False) == [0.0] * 18

    row_single = {
        "dt_phys_s": 0.001,
        "known_mask": {"action_schedule": True, "dt_phys_s": True},
        "valid_mask": {"action_schedule": True, "dt_phys_s": True},
        "action_schedule": [5.0],
        "extra_metadata": {
            "exogenous": True,
            "action_channel": "inlet",
            "action_unit": "m/s",
            "action_known_at_time_s": 0.0,
            "action_times_s": [1e6],
        },
    }
    assert _action(row_single, 0.0, 1e6 + 0.5, structured_actions=False) == [0.0] * 18


@pytest.mark.parametrize(
    "kwargs",
    [
        {"diameter_m": True},
        {"dt_phys_s": True},
        {"dt_ctu": True},
    ],
)
def test_flow3d_conditions_rejects_bool_cadence_and_diameter(kwargs):
    """Bug 3b: Flow3DConditions accepts bool for diameter_m, dt_phys_s, and dt_ctu."""
    with pytest.raises(PhysicsContractError):
        Flow3DConditions(**kwargs)


@pytest.mark.parametrize(
    ("row", "key"),
    [
        ({"dt_phys_s": True}, "dt_phys_s"),
        ({"dt_ctu": True}, "dt_ctu"),
        ({"dt_phys_s": 0.1, "u0_m_s": True, "diameter_m": 0.3}, "dt_ctu"),
        ({"dt_phys_s": 0.1, "u0_m_s": 1.0, "diameter_m": True}, "dt_ctu"),
    ],
)
def test_condition_cadence_rejects_bool_inputs(row, key):
    """Bug 3c: condition_cadence converts True to 1.0 instead of rejecting bool inputs."""
    with pytest.raises(PhysicsContractError):
        condition_cadence(row, key)


def test_flow3d_conditions_extra_metadata_reference_velocity_survives_to_dict_roundtrip():
    """Bug 3d: to_dict() drops extra_metadata['reference_velocity_m_s'], breaking **to_dict() roundtrip."""
    cond = Flow3DConditions(
        u0_m_s=0.0,
        reynolds_number=100.0,
        viscosity_m2_s=1.5e-3,
        diameter_m=0.3,
        dt_phys_s=0.1,
        extra_metadata={"reference_velocity_m_s": 0.5},
    )
    assert cond.resolved_dt_ctu == pytest.approx(0.1 * 0.5 / 0.3)
    serialized = cond.to_dict()
    restored = Flow3DConditions(**serialized)
    assert restored.resolved_dt_ctu == pytest.approx(cond.resolved_dt_ctu)


def test_score_rollout_frame_si_constant_large_offset_returns_none_not_cancellation_noise():
    """Bug 4a: single-pass E[X^2]-E[X]^2 suffers catastrophic cancellation on constant non-zero fields."""
    mask = np.zeros((10, 10, 11), dtype=bool)
    mask.ravel()[:999] = True
    obs = np.zeros((4, 10, 10, 11), dtype=np.float32)
    obs[0] = np.float32(1000.123)
    obs[3] = np.float32(101325.375)
    pred = obs.copy()
    pred[0] += 0.1
    pred[3] += 1.0
    res = score_rollout_frame_si(pred, obs, mask, u0_m_s=1.0)
    assert res["velocity_fluct_vrmse"] is None
    assert res["pressure_nrmse"] is None


def test_aggregate_cross_re_rollout_does_not_substitute_other_method_when_requested_method_missing():
    """Bug 4b: aggregate_cross_re_rollout falls back to another method's score when explicit method is missing."""
    records = {
        "re40k": [
            {
                "lead_steps": 10,
                "scores": {
                    "hold": {"velocity_vrmse": 0.99, "first_shell_velocity_vrmse": 0.88},
                },
            }
        ]
    }
    agg = aggregate_cross_re_rollout(records, selection_horizon=10, method="mode_fm")
    assert agg["per_case"]["re40k"]["velocity_vrmse"] is None
    assert agg["selection_score"] is None
