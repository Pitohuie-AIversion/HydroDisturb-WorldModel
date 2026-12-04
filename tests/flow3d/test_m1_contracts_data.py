"""Targeted unit and regression tests for Milestone M1 (contracts, data, normalization)."""

from __future__ import annotations

import json
import math
import shutil

import numpy as np
import pytest

from flow3d.cli.predict_from_history import _conditions
from flow3d.contracts import (
    Flow3DConditions,
    PhysicsContractError,
    action_times_tolerance,
    condition_cadence,
)
from flow3d.data.adapters import (
    inspect_world_model_dataset_manifest,
    load_world_model_h5_trajectory,
)
from flow3d.data.interventions import paired_branch_report, validated_intervention
from flow3d.data.latent_cache import extract_sequence_anchors
from flow3d.data.normalization import (
    Flow3DNormStats,
    Flow3DNormalizer,
    compute_anchor_drift,
    reanchor_normalized_field,
)


def _float32_accumulated(dt: float, count: int) -> np.ndarray:
    t = np.float32(0.0)
    dt32 = np.float32(dt)
    vals = np.empty(count, dtype=np.float32)
    for idx in range(count):
        vals[idx] = t
        t = np.float32(t + dt32)
    return vals


@pytest.mark.parametrize(("dt", "count"), [(0.001, 5000), (0.005, 2001), (0.06, 1001)])
def test_action_times_tolerance_handles_float32_drift_and_rejects_off_grid(dt: float, count: int):
    times = _float32_accumulated(dt, count)
    for idx in range(count):
        target = idx * dt
        tol = action_times_tolerance(times, target, dt_phys_s=dt)
        assert abs(float(times[idx]) - target) <= tol

    # Non-uniform schedule: local grid step governs tolerance around target=5.0, not global min(diff).
    non_uniform = np.array([0.0, 0.001, 1.002, 2.002, 3.002, 4.002, 5.002], dtype=np.float32)
    tol_nu = action_times_tolerance(non_uniform, 5.0, dt_phys_s=1.0)
    assert abs(float(non_uniform[-1]) - 5.0) <= tol_nu
    assert abs(float(non_uniform[-1]) - 5.3) > action_times_tolerance(non_uniform, 5.3, dt_phys_s=1.0)
    assert abs(float(non_uniform[1]) - 0.2) > action_times_tolerance(non_uniform, 0.2, dt_phys_s=1.0)

    # Off-grid and out-of-range targets remain strictly rejected.
    for off_target in (2.3, 2.5, 2.7):
        tol_off = action_times_tolerance([2.0, 3.0], off_target)
        assert abs(2.0 - off_target) > tol_off and abs(3.0 - off_target) > tol_off
    tol_out = action_times_tolerance([2.0, 3.0, 4.0], 5.0)
    assert abs(4.0 - 5.0) > tol_out

    # Single-timestamp fallback uses dt_phys_s when available.
    assert action_times_tolerance([1.0], 1.0, dt_phys_s=0.5) == pytest.approx(0.05)


def test_zero_u0_and_reference_velocity_contracts():
    quiescent = Flow3DConditions(u0_m_s=0.0, dt_phys_s=0.05)
    assert quiescent.resolved_dt_ctu is None
    as_dict = quiescent.to_dict()
    assert as_dict["u0_m_s"] == 0.0
    assert as_dict["dt_ctu"] is None
    assert "reference_velocity_m_s" not in as_dict
    assert condition_cadence(as_dict, "dt_ctu", required=False) is None
    with pytest.raises(PhysicsContractError, match="dt_ctu"):
        condition_cadence(as_dict, "dt_ctu", required=True)

    # Exogenous reference velocity resolves dt_ctu and Re consistency.
    ref = Flow3DConditions(
        u0_m_s=0.0,
        reference_velocity_m_s=0.5,
        diameter_m=0.3,
        viscosity_m2_s=1.1889e-6,
        reynolds_number=126167.05,
        dt_phys_s=0.06,
    )
    assert ref.resolved_dt_ctu == pytest.approx(0.1)
    ref_dict = ref.to_dict()
    assert ref_dict["dt_ctu"] == pytest.approx(0.1)
    assert ref_dict["reference_velocity_m_s"] == 0.5
    assert Flow3DConditions(**ref_dict).resolved_dt_ctu == pytest.approx(0.1)

    # Validation failures: invalid reference_velocity_m_s, mismatched Re, or Re without ref.
    for bad_ref in (0.0, -0.5, float("nan"), float("inf"), True):
        with pytest.raises(PhysicsContractError, match="reference_velocity_m_s"):
            Flow3DConditions(u0_m_s=0.0, reference_velocity_m_s=bad_ref, dt_phys_s=0.05)  # type: ignore[arg-type]

    with pytest.raises(PhysicsContractError, match="Re consistency violation"):
        Flow3DConditions(
            u0_m_s=0.0,
            reference_velocity_m_s=0.5,
            diameter_m=0.3,
            viscosity_m2_s=1.1889e-6,
            reynolds_number=180000.0,
            dt_phys_s=0.06,
        )

    with pytest.raises(PhysicsContractError, match="reference_velocity_m_s"):
        Flow3DConditions(u0_m_s=0.0, reynolds_number=100.0, dt_phys_s=0.05)
    with pytest.raises(PhysicsContractError, match="reynolds_number"):
        Flow3DConditions(u0_m_s=0.0, reynolds_number=0.0, dt_phys_s=0.05)

    # Independent validation when other physics fields are None.
    for bad_kwargs in (
        {"u0_m_s": None, "reynolds_number": 0.0},
        {"u0_m_s": None, "reynolds_number": -100.0},
        {"u0_m_s": None, "reynolds_number": float("nan")},
        {"u0_m_s": 1.0, "viscosity_m2_s": None, "reynolds_number": -5.0},
        {"u0_m_s": 1.0, "viscosity_m2_s": -1e-6, "reynolds_number": None},
        {"u0_m_s": float("nan")},
    ):
        with pytest.raises(PhysicsContractError):
            Flow3DConditions(**bad_kwargs)

    # condition_cadence respects known_mask/valid_mask=False even when extra_metadata carries reference_velocity_m_s.
    masked_row = {
        "u0_m_s": 0.0,
        "dt_phys_s": 0.1,
        "diameter_m": 0.3,
        "reference_velocity_m_s": 0.5,
        "known_mask": {"reference_velocity_m_s": False},
        "valid_mask": {"reference_velocity_m_s": True},
        "extra_metadata": {"reference_velocity_m_s": 0.5},
    }
    assert condition_cadence(masked_row, "dt_ctu", required=False) is None
    assert condition_cadence(
        {**masked_row, "known_mask": {"reference_velocity_m_s": True}, "valid_mask": {"reference_velocity_m_s": False}},
        "dt_ctu",
        required=False,
    ) is None


def test_predict_from_history_conditions_accepts_reference_velocity_without_breaking_legacy():
    base = {
        "diameter_m": 0.3,
        "dt_phys_s": 0.06,
        "u0_m_s": 0.5,
        "dt_ctu": None,
        "reynolds_number": None,
        "viscosity_m2_s": None,
        "known_mask": {
            "diameter_m": True,
            "dt_phys_s": True,
            "u0_m_s": True,
            "dt_ctu": True,
            "reynolds_number": False,
            "viscosity_m2_s": False,
            "text_prompt": False,
            "action_schedule": False,
        },
    }
    base["valid_mask"] = dict(base["known_mask"])

    # Legacy archives without reference_velocity_m_s behave identically.
    legacy = _conditions(base, 0.2)
    assert "reference_velocity_m_s" not in legacy
    assert legacy["dt_ctu"] == pytest.approx(0.1)

    # Zero u0_m_s with valid reference_velocity_m_s resolves dt_ctu cleanly.
    with_ref = {
        **base,
        "u0_m_s": 0.0,
        "reference_velocity_m_s": 0.5,
        "known_mask": {**base["known_mask"], "reference_velocity_m_s": True},
        "valid_mask": {**base["valid_mask"], "reference_velocity_m_s": True},
    }
    resolved = _conditions(with_ref, 0.2)
    assert resolved["u0_m_s"] == 0.0
    assert resolved["reference_velocity_m_s"] == 0.5
    assert resolved["dt_ctu"] == pytest.approx(0.1)

    # Invalid reference_velocity_m_s fails closed.
    for bad in (-1.0, 0.0, True, float("nan")):
        with pytest.raises(ValueError, match="reference_velocity_m_s"):
            _conditions({**with_ref, "reference_velocity_m_s": bad}, 0.2)


@pytest.mark.parametrize("history_frames", [2, 6])
def test_interventions_and_adapters_accept_parameterized_history_frames(tmp_path, history_frames: int):
    h5py = pytest.importorskip("h5py")

    channels = ["u_star", "v_cross_star", "w_span_star", "p_star", "sdf_star", "solid_mask"]
    n_steps = 10
    rng = np.random.default_rng(123)
    fields = rng.normal(size=(n_steps, 6, 4, 4, 4)).astype("f")
    fields[:, 4] = 1.0
    fields[:, 5] = 0.0
    fields[:, 5, 0, 0, 0] = 1.0
    fields[:, 4, 0, 0, 0] = -1.0
    fields[:, :4, 0, 0, 0] = np.nan

    ts = (1.0 + np.arange(n_steps) * 0.05).astype(np.float32)

    def write_h5(path, modify_future: bool):
        data = fields.copy()
        if modify_future:
            data[history_frames:, 0, 1, 1, 1] += 0.5
        with h5py.File(path, "w") as f:
            f.attrs["u0_m_s"] = 2.0
            f.attrs["reynolds_number"] = 100.0
            f.attrs["cylinder_diameter_m"] = 0.3
            f.attrs["kinematic_viscosity_m2_s"] = 0.006
            f.attrs["density_kg_m3"] = 10.0
            f.attrs["source_model"] = "E:/solver/run/a.mph"
            f.attrs["tensor_channels"] = channels
            f.attrs["p_inf_pa"] = 0.0
            f["flow_fields"] = data
            f["time_physical_s"] = ts
            f["time_nondim_ctu"] = ts * 2.0 / 0.3
            f["step_indices"] = np.arange(n_steps)
            for i, key in enumerate(("z_span_m", "y_cross_m", "x_stream_m")):
                f[f"coordinates/{key}"] = np.arange(4) * 0.01 * (i + 1)

    p_ctrl = tmp_path / "control.h5"
    p_pulse = tmp_path / "pulse.h5"
    write_h5(p_ctrl, False)
    write_h5(p_pulse, True)

    base_row = {
        "source_model": "E:/solver/run/a.mph",
        "reynolds_number": 100.0,
        "u0_m_s": 2.0,
        "cylinder_diameter_m": 0.3,
        "density_kg_m3": 10.0,
        "kinematic_viscosity_m2_s": 0.006,
        "ground_truth_verified": True,
        "channels": channels,
        "tensor_shape": [n_steps, 6, 4, 4, 4],
        "num_steps": n_steps,
        "dt_phys_mean_s": 0.05,
        "dt_ctu_mean": 0.05 * 2.0 / 0.3,
        "ancestor_id": "anc_param",
        "boundary_condition_id": "fixed_inlet",
        "pressure_gauge": "outlet_zero",
    }
    rows = []
    for branch_id, fname, val in (("control", "control.h5", 0.0), ("pulse", "pulse.h5", 0.3)):
        rows.append({
            **base_row,
            "case_id": branch_id,
            "file_name": fname,
            "intervention": {
                "pair_id": "pair_param",
                "branch_id": branch_id,
                "channel": "inlet_jet",
                "unit": "m/s",
                "times_s": ts.tolist(),
                "values": [0.0] * history_frames + [val] * (n_steps - history_frames),
                "known_at_time_s": float(ts[history_frames - 1]),
                "exogenous": True,
            },
        })

    (tmp_path / "manifest.json").write_text(json.dumps({"trajectories": rows}), encoding="utf-8")
    (tmp_path / "multi_re_tier1_certification_summary.json").write_text(
        json.dumps({"cases": [{"case_dir": "e:/solver/run", "target_Re": 100.0, "status": "PASS"}]}),
        encoding="utf-8",
    )
    (tmp_path / "extraction_and_rampool_assessment.json").write_text(
        json.dumps({"ram_pool_audit": {"integrity_checks": {}}}),
        encoding="utf-8",
    )

    report = inspect_world_model_dataset_manifest(tmp_path, history_frames=history_frames)
    pairs = report["intervention_pairs"]
    assert pairs["history_frames"] == history_frames
    assert pairs["available_pair_count"] == 1
    assert pairs["available_pairs"][0]["horizon"] == n_steps - history_frames

    batch, details = load_world_model_h5_trajectory(p_pulse, history_frames=history_frames)
    assert details["intervention"]["history_and_grid_sha256"]
    cond = batch.conditions[0]
    assert cond.extra_metadata["action_times_s"] == [p.time_phys_s for p in batch.provenance]

    # Mutating frame (history_frames - 1) breaks prefix digest match in paired_branch_report.
    p_bad = tmp_path / "pulse_bad.h5"
    shutil.copyfile(p_pulse, p_bad)
    with h5py.File(p_bad, "r+") as f:
        f["flow_fields"][history_frames - 1, 0, 1, 1, 1] += 1.0
    rows[1]["file_name"] = "pulse_bad.h5"
    (tmp_path / "manifest.json").write_text(json.dumps({"trajectories": rows}), encoding="utf-8")
    report_bad = inspect_world_model_dataset_manifest(tmp_path, history_frames=history_frames)
    assert report_bad["intervention_pairs"]["available_pair_count"] == 0


def test_interventions_and_adapters_reject_invalid_history_frames(tmp_path):
    times_s = np.arange(6, dtype=np.float32) * 0.05
    row = {
        "file_name": "a.h5",
        "ancestor_id": "anc",
        "intervention": {
            "exogenous": True,
            "pair_id": "p",
            "branch_id": "b",
            "channel": "inlet",
            "unit": "m/s",
            "known_at_time_s": 0.0,
            "times_s": times_s.tolist(),
            "values": [0.0] * 6,
        },
    }
    for bad in (0, -2, True, 2.5):
        with pytest.raises(PhysicsContractError, match="history_frames"):
            validated_intervention(row, times_s, history_frames=bad)  # type: ignore[arg-type]
        with pytest.raises(PhysicsContractError, match="history_frames"):
            paired_branch_report([row], [], history_frames=bad)  # type: ignore[arg-type]
        with pytest.raises(PhysicsContractError, match="history_frames"):
            inspect_world_model_dataset_manifest(tmp_path, history_frames=bad)  # type: ignore[arg-type]
        with pytest.raises(PhysicsContractError, match="history_frames"):
            load_world_model_h5_trajectory(tmp_path / "missing.h5", history_frames=bad)  # type: ignore[arg-type]


def test_normalization_anchor_drift_reanchor_and_latent_cache_helper():
    rng = np.random.default_rng(99)
    mask = np.ones((3, 4, 5), dtype=np.float32)
    mask[0, 1:3, 2] = 0.0

    # Build a 4-frame sequence with drifting means and scales.
    seq_si = np.zeros((4, 4, 3, 4, 5), dtype=np.float32)
    for t in range(4):
        frame = rng.normal(loc=0.5 * t, scale=1.0 + 0.5 * t, size=(4, 3, 4, 5)).astype(np.float32)
        frame[3] = frame[3] * (20.0 + 10.0 * t) + 100.0 * t
        frame[:, mask < 0.5] = 0.0
        seq_si[t] = frame

    normalizer = Flow3DNormalizer()
    norm_seq, b_seq = normalizer.normalize(seq_si, mask)

    drift = compute_anchor_drift(b_seq)
    np.testing.assert_allclose(drift["origin_b"], b_seq[0])
    assert drift["rel_mean_shift"].shape == (4, 4)
    assert drift["log_scale_ratio"].shape == (4, 2)
    np.testing.assert_allclose(drift["rel_mean_shift"][0], 0.0, atol=1e-7)
    np.testing.assert_allclose(drift["log_scale_ratio"][0], 0.0, atol=1e-7)
    assert math.isclose(
        float(drift["log_scale_ratio"][2, 0]),
        math.log(float(b_seq[2, 4]) / float(b_seq[0, 4])),
        rel_tol=1e-6,
    )

    # Single-frame reanchor matches exact SI values under target frame anchor.
    reanchored_single = reanchor_normalized_field(norm_seq[2], b_seq[2], b_seq[0], fluid_mask=mask)
    assert reanchored_single.dtype == np.float32
    assert np.all(reanchored_single[:, mask < 0.5] == 0.0)
    si_restored = normalizer.denormalize_frame(reanchored_single, b_seq[0], fluid_mask=mask)
    np.testing.assert_allclose(si_restored, seq_si[2], rtol=1e-5, atol=1e-4)

    # Sequence reanchor onto common origin anchor b_seq[0] (both ndarray and Flow3DNormStats).
    reanchored_seq = reanchor_normalized_field(norm_seq, b_seq, b_seq[0], fluid_mask=mask)
    si_seq_restored = normalizer.denormalize(
        reanchored_seq, np.broadcast_to(b_seq[0], (4, 6)), fluid_mask=mask
    )
    np.testing.assert_allclose(si_seq_restored, seq_si, rtol=1e-5, atol=1e-4)

    stats_list = [Flow3DNormStats.from_array(row) for row in b_seq]
    reanchored_stats = reanchor_normalized_field(norm_seq, stats_list, stats_list[0], fluid_mask=mask)
    np.testing.assert_allclose(reanchored_stats, reanchored_seq, rtol=1e-6, atol=1e-6)
    reanchored_same = reanchor_normalized_field(norm_seq, stats_list[0], stats_list[0], fluid_mask=mask)
    np.testing.assert_allclose(reanchored_same, norm_seq, rtol=1e-6, atol=1e-6)

    # extract_sequence_anchors returns origin_b, drift summaries, and geometry.
    geom = np.stack([mask, np.ones_like(mask)], axis=0)
    anchors = extract_sequence_anchors({"b": b_seq, "geometry": geom})
    np.testing.assert_allclose(anchors["origin_b"], b_seq[0])
    np.testing.assert_allclose(anchors["rel_mean_shift"], drift["rel_mean_shift"])
    np.testing.assert_allclose(anchors["log_scale_ratio"], drift["log_scale_ratio"])
    np.testing.assert_array_equal(anchors["geometry"], geom)

    with pytest.raises(PhysicsContractError):
        extract_sequence_anchors({})
    with pytest.raises(PhysicsContractError):
        compute_anchor_drift(np.array([[0.0, 0.0, 0.0, 0.0, 0.0, 1.0]], dtype=np.float32))
    with pytest.raises(PhysicsContractError):
        reanchor_normalized_field(norm_seq[0], b_seq[0], np.array([0, 0, 0, 0, -1, 1], dtype=np.float32))
