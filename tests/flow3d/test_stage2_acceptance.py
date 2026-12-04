"""Black-box Stage 2 acceptance and regression tests for locked SPEC.md contracts."""

from __future__ import annotations

import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from flow3d.contracts import Flow3DConditions, PhysicsContractError
from flow3d.data.interventions import paired_branch_report, validated_intervention
from flow3d.data.normalization import Flow3DNormalizer
from flow3d.metrics.rollout import score_forecast_frame_si
from flow3d.models.conditions import ConditionEncoder, _action
from flow3d.models.dynamics import CleanQueryModeRes
from flow3d.models.flow_matching import FlowMatchingForecaster
from flow3d.training.flow_matching import load_flow_matching, save_flow_matching, train_flow_matching
from flow3d.training.forecast import (
    ModeResForecaster,
    load_forecaster,
    rollout_latents,
    save_forecaster,
    train_forecaster,
)
from flow3d.training.rollout_objective import rollout_objective


def _float32_accumulated_times(dt: float, count: int) -> list[float]:
    t = np.float32(0.0)
    dt32 = np.float32(dt)
    out = []
    for _ in range(count):
        out.append(float(t))
        t = np.float32(t + dt32)
    return out


def _collect_finite_numbers(obj) -> list[float]:
    if obj is None:
        return []
    if isinstance(obj, bool):
        return []
    if isinstance(obj, (int, float)):
        return [float(obj)]
    if isinstance(obj, dict):
        vals = []
        for v in obj.values():
            vals.extend(_collect_finite_numbers(v))
        return vals
    if isinstance(obj, (list, tuple)):
        vals = []
        for v in obj:
            vals.extend(_collect_finite_numbers(v))
        return vals
    return []


# ---------------------------------------------------------------------------
# Issue 1: Float32 action_times_s timestamp lookup drops
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(("dt", "count"), [(0.005, 2001), (0.06, 1001)])
def test_issue1_float32_action_times_lookup_matches_all_on_grid_targets(dt: float, count: int):
    times = _float32_accumulated_times(dt, count)
    row = {
        "dt_phys_s": dt,
        "known_mask": {"action_schedule": True},
        "valid_mask": {"action_schedule": True},
        "action_schedule": [float(i + 1) for i in range(count)],
        "extra_metadata": {
            "exogenous": True,
            "action_channel": "inlet",
            "action_unit": "m/s",
            "action_known_at_time_s": 0.0,
            "action_times_s": times,
        },
    }
    drops = []
    for idx in range(count):
        target = idx * dt
        features = _action(row, 0.0, target, False)
        if features[0] != 1.0 or not math.isclose(features[1], float(idx + 1), rel_tol=0.0, abs_tol=1e-9):
            drops.append((idx, target, features[:2]))
    assert not drops, f"Unexpected action lookup drops on dt={dt}, N={count}: {drops[:5]}"

    encoder = ConditionEncoder(dim=8).eval()
    z = torch.zeros(1, 2, 4, 1, 1, 1)
    b = torch.ones(1, 2, 6)
    late_target = (count - 1) * dt
    tokens = encoder([row], z, b, origin_times_s=[0.0], target_times_s=[late_target])
    missing = encoder([{}], z, b, origin_times_s=[0.0], target_times_s=[late_target])
    assert not torch.equal(tokens[0, 3], missing[0, 3])


def test_issue1_action_times_lookup_still_rejects_off_grid_and_out_of_range_targets():
    base_meta = {
        "exogenous": True,
        "action_channel": "inlet",
        "action_unit": "m/s",
        "action_known_at_time_s": 2.0,
    }
    row_two = {
        "known_mask": {"action_schedule": True},
        "valid_mask": {"action_schedule": True},
        "action_schedule": [1.0, 2.0],
        "extra_metadata": {**base_meta, "action_times_s": [2.0, 3.0]},
    }
    row_three = {
        "known_mask": {"action_schedule": True},
        "valid_mask": {"action_schedule": True},
        "action_schedule": [1.0, 2.0, 3.0],
        "extra_metadata": {**base_meta, "action_times_s": [2.0, 3.0, 4.0]},
    }
    assert _action(row_two, 2.0, 2.7, False) == [0.0] * 18
    assert _action(row_three, 2.0, 5.0, False) == [0.0] * 18

    encoder = ConditionEncoder(dim=8).eval()
    z = torch.zeros(1, 2, 4, 1, 1, 1)
    b = torch.ones(1, 2, 6)
    torch.testing.assert_close(
        encoder([row_two], z, b, origin_times_s=[2.0], target_times_s=[2.7])[0, 3],
        encoder([{}], z, b, origin_times_s=[2.0], target_times_s=[2.7])[0, 3],
    )
    torch.testing.assert_close(
        encoder([row_three], z, b, origin_times_s=[2.0], target_times_s=[5.0])[0, 3],
        encoder([{}], z, b, origin_times_s=[2.0], target_times_s=[5.0])[0, 3],
    )


# ---------------------------------------------------------------------------
# Issue 2: Frame-wise anchor drift & ModeResForecaster background prediction
# ---------------------------------------------------------------------------


def test_issue2_reanchor_normalized_field_preserves_exact_si_across_frame_anchors():
    from flow3d.data.normalization import reanchor_normalized_field

    rng = np.random.default_rng(7)
    fluid_mask = np.ones((3, 4, 5), dtype=np.float32)
    fluid_mask[1, 1:3, 2] = 0.0
    field_si = rng.normal(loc=2.0, scale=3.0, size=(4, 3, 4, 5)).astype(np.float32)
    field_si[3] = field_si[3] * 50.0 + 120.0
    field_si[:, fluid_mask < 0.5] = 0.0

    normalizer = Flow3DNormalizer()
    stats_from = normalizer.fit_frame(field_si, fluid_mask)
    stats_to = normalizer.fit_frame((field_si * 2.5 + 4.0).astype(np.float32), fluid_mask)
    norm_from, _ = normalizer.normalize_frame(field_si, fluid_mask, stats=stats_from)

    reanchored = reanchor_normalized_field(
        norm_from, stats_from.as_array(), stats_to.as_array(), fluid_mask=fluid_mask
    )
    assert reanchored.dtype == np.float32
    assert np.all(reanchored[:, fluid_mask < 0.5] == 0.0)

    si_from = normalizer.denormalize_frame(norm_from, stats_from, fluid_mask=fluid_mask)
    si_reanchored = normalizer.denormalize_frame(reanchored, stats_to, fluid_mask=fluid_mask)
    np.testing.assert_allclose(si_reanchored, si_from, rtol=1e-5, atol=1e-5)


def test_issue2_moderes_forecaster_dt_normalized_lags_and_positive_background(tmp_path):
    torch.manual_seed(11)
    model = ModeResForecaster(4, history_length=3, dt_normalized_lags=True, predict_background=True)
    history = torch.randn(2, 3, 4, 2, 2, 2)
    dt_small = torch.tensor([0.1, 0.1])
    dt_large = torch.tensor([0.3, 0.3])

    # Preserve exact forward(history, dt_ctu) signature and single-Tensor return.
    out = model(history, dt_small)
    assert isinstance(out, torch.Tensor)
    assert out.shape == (2, 4, 2, 2, 2)

    with torch.no_grad():
        model.bias.zero_()
        model.level_weight.zero_()
        model.lag_weights.fill_(0.4)
    inc_small = model(history, dt_small) - history[:, -1]
    inc_large = model(history, dt_large) - history[:, -1]
    torch.testing.assert_close(inc_large, 3.0 * inc_small, rtol=1e-5, atol=1e-6)

    with torch.no_grad():
        model.bg_net[-1].bias.copy_(torch.tensor([0.5, -0.2, 0.1, 0.3, -2.0, 1.5]))
    b_hist = torch.rand(3, 6) + 0.5
    pred_z, pred_b = rollout_latents(model, history[0], b_hist, 5, dt_ctu=0.2)
    assert pred_z.shape == (5, 4, 2, 2, 2)
    assert pred_b.shape == (5, 6)
    assert torch.isfinite(pred_b).all()
    assert torch.all(pred_b[:, 4:] > 0)
    assert not torch.allclose(pred_b, b_hist[-1].expand(5, -1))

    z_seq = torch.randn(10, 4, 2, 2, 2)
    b_seq = torch.rand(10, 6) + 0.5
    trained, info = train_forecaster(
        [{"z_clean": z_seq, "b": b_seq, "dt_ctu": 0.2}],
        history_length=3,
        rollout_steps=3,
        epochs=2,
        batch_size=2,
        dt_normalized_lags=True,
        predict_background=True,
    )
    assert math.isfinite(info["epoch_latent_mse"][-1])
    ckpt = tmp_path / "moderes_bg.pt"
    save_forecaster(trained, ckpt)
    restored, _ = load_forecaster(ckpt)
    _, restored_b = rollout_latents(restored, z_seq[:3], b_seq[:3], 4, dt_ctu=0.2)
    assert torch.all(restored_b[:, 4:] > 0)


# ---------------------------------------------------------------------------
# Issue 3: dt_ctu-normalized damped CleanQueryModeRes & streamwise mixing
# ---------------------------------------------------------------------------


def test_issue3_clean_query_dt_normalized_damped_momentum_and_streamwise_conv():
    with pytest.raises(ValueError):
        CleanQueryModeRes(
            channels=4,
            history_length=4,
            width=16,
            num_heads=2,
            condition_dim=16,
            dt_normalized_momentum=True,
            damping_alpha=1.0,
        )

    torch.manual_seed(19)
    model = CleanQueryModeRes(
        channels=4,
        history_length=4,
        width=16,
        num_heads=2,
        condition_dim=16,
        dt_normalized_momentum=True,
        damping_alpha=0.5,
        streamwise_conv=True,
        b_conditioned_delta=True,
    ).eval()

    # Under zero latent rate, momentum decays geometrically with ratio alpha=0.5.
    base = torch.tensor([0.0, 1.0, 2.0, 4.0]).view(1, 4, 1, 1, 1, 1).expand(1, 4, 4, 2, 2, 4).clone()
    b = torch.ones(1, 4, 6)
    cond = torch.zeros(1, 5, 16)
    dt = torch.tensor([0.5])

    cur_z, cur_b = base.clone(), b.clone()
    step_increments = []
    for _ in range(4):
        next_z, next_b = model(cur_z, cur_b, cond, dt, dt_prev_ctu=dt)
        step_increments.append((next_z - cur_z[:, -1]).mean().item())
        cur_z = torch.cat((cur_z[:, 1:], next_z[:, None]), dim=1)
        cur_b = torch.cat((cur_b[:, 1:], next_b[:, None]), dim=1)

    for actual, expected in zip(step_increments, [1.0, 0.5, 0.25, 0.125], strict=True):
        assert actual == pytest.approx(expected, rel=1e-5, abs=1e-5)

    # Increment scales proportionally with dt_ctu / dt_prev_ctu.
    dt_prev = torch.tensor([0.2])
    pred_same, _ = model(base, b, cond, torch.tensor([0.2]), dt_prev_ctu=dt_prev)
    pred_triple, _ = model(base, b, cond, torch.tensor([0.6]), dt_prev_ctu=dt_prev)
    torch.testing.assert_close(pred_triple - base[:, -1], 3.0 * (pred_same - base[:, -1]), rtol=1e-5, atol=1e-5)

    # Streamwise conv couples X-axis neighbors inside clean_tokens and carries gradient.
    with torch.no_grad():
        model.stream_pw.weight.normal_(std=0.2)
    z_var = torch.randn(1, 4, 4, 2, 2, 4, requires_grad=True)
    tokens = model.clean_tokens(z_var)
    # Reshape back to check gradient on X=1 token wrt X=2 input neighbor.
    grad_z = torch.autograd.grad(tokens[:, -1, 1].sum(), z_var)[0]
    assert grad_z[:, -1, :, 0, 0, 2].abs().sum() > 0
    assert hasattr(model, "compute_delta_b_norm") and hasattr(model, "compute_rate")

    # FlowMatchingForecaster integration with all M2 flags enabled.
    fm = FlowMatchingForecaster(
        4,
        history_length=4,
        width=16,
        num_heads=2,
        dt_normalized_momentum=True,
        damping_alpha=0.5,
        streamwise_conv=True,
        b_conditioned_delta=True,
        anti_shortcut=True,
        history_regime_dropout=0.25,
    )
    out_z, out_b = fm.rollout_member(
        torch.randn(4, 4, 2, 2, 4),
        torch.ones(4, 6),
        {"dt_phys_s": 0.05, "dt_ctu": 0.1, "reynolds_number": 40000.0},
        0.0,
        3,
        seed=9100,
    )
    assert out_z.shape == (3, 4, 2, 2, 4) and torch.isfinite(out_z).all()
    assert out_b.shape == (3, 6) and torch.all(out_b[:, 4:] > 0)


# ---------------------------------------------------------------------------
# Issue 4: Multi-step rollout_objective & train_flow_matching curriculum
# ---------------------------------------------------------------------------


def test_issue4_rollout_objective_supports_horizon_6_and_flow_matching_curriculum(tmp_path):
    torch.manual_seed(23)
    model = FlowMatchingForecaster(8, width=12, num_heads=2, candidate_conditions=True)
    horizon = 6
    z = torch.randn(1, 4 + horizon, 8, 1, 2, 2)
    b = torch.rand(1, 4 + horizon, 6) + 1.0
    target = torch.randn(1, 4, 1, 2, 2)
    conditions = [{"dt_phys_s": 0.05, "dt_ctu": 0.125}]

    for arm in ("A", "B", "C"):
        result = rollout_objective(
            model,
            z,
            b,
            conditions,
            [0.0],
            horizon,
            torch.Generator().manual_seed(3),
            torch.Generator().manual_seed(4),
            arm=arm,
            target_si=target if arm != "A" else None,
            fluid_mask=torch.ones_like(target[:, 0]) if arm != "A" else None,
            decode_si=(lambda zp, bp: zp[:, :4] + bp[:, :4, None, None, None]) if arm != "A" else None,
            trace=True,
        )
        assert len(result.states) == horizon
        assert torch.isfinite(result.total)
        if arm == "C":
            grads = torch.autograd.grad(result.total, [p for p in model.parameters() if p.requires_grad], allow_unused=True)
            assert any(g is not None and g.abs().sum() > 0 for g in grads)

    segment = {
        "split": "train",
        "frames": [{"split": "train"}] * 12,
        "z_clean": torch.randn(12, 8, 1, 2, 2),
        "b": torch.rand(12, 6) + 0.5,
        "conditions": {"dt_phys_s": 0.05, "dt_ctu": 0.1},
        "time_physical_s": [i * 0.05 for i in range(12)],
    }
    trained, trace = train_flow_matching(
        [segment],
        device="cpu",
        epochs=3,
        batch_size=2,
        width=12,
        num_heads=2,
        rollout_steps=6,
        rollout_curriculum=(2, 4, 6),
        detach_feedback=True,
    )
    assert len(trace["history"]) == 3
    for row in trace["history"]:
        assert math.isfinite(row["cfm_mse"]) and math.isfinite(row["scaled_background_mse"])

    ckpt = tmp_path / "fm_curriculum.pt"
    metadata = {
        "ode_steps": 4,
        "source_sigma": 0.05,
        "member_seeds": [9100, 9101],
    }
    save_flow_matching(trained, ckpt, metadata)
    restored, _ = load_flow_matching(ckpt)
    pred_z, pred_b = restored.rollout_member(
        segment["z_clean"][:4], segment["b"][:4], segment["conditions"], 0.15, 4, seed=9100
    )
    assert pred_z.shape == (4, 8, 1, 2, 2) and torch.all(pred_b[:, 4:] > 0)


# ---------------------------------------------------------------------------
# Issue 5: Anti-shortcut ConditionEncoder & rollout VRMSE / shell metrics
# ---------------------------------------------------------------------------


def test_issue5_anti_shortcut_condition_encoder_and_deterministic_regime_dropout():
    torch.manual_seed(31)
    enc = ConditionEncoder(dim=16, anti_shortcut=True).eval()
    enc_cand = ConditionEncoder(dim=16, candidate_conditions=True, anti_shortcut=True).eval()
    assert enc.projections[1].in_features == 6
    assert enc_cand.projections[1].in_features == 26

    z = torch.randn(2, 4, 4, 1, 2, 2)
    b = torch.rand(2, 4, 6) + 0.5
    cond_a = {
        "reynolds_number": 40_000.0,
        "u0_m_s": 0.2,
        "diameter_m": 0.3,
        "viscosity_m2_s": 1.5e-6,
        "dt_phys_s": 0.05,
        "dt_ctu": 0.1,
    }
    # Same Re and dt_ctu, different collinear raw U0 / D / nu.
    cond_b = {
        "reynolds_number": 40_000.0,
        "u0_m_s": 0.4,
        "diameter_m": 0.6,
        "viscosity_m2_s": 6.0e-6,
        "dt_phys_s": 0.05,
        "dt_ctu": 0.1,
    }
    tok_a = enc([cond_a, {}], z, b, origin_times_s=[0.0, 0.0], target_times_s=[0.1, 0.1])
    tok_b = enc([cond_b, {}], z, b, origin_times_s=[0.0, 0.0], target_times_s=[0.1, 0.1])
    assert torch.isfinite(tok_a).all()
    torch.testing.assert_close(tok_a[0, 1], tok_b[0, 1])

    # Deterministic regime_drop_mask zeroes slot 4 dependency on history for masked rows only.
    mask = torch.tensor([1, 0])
    z_perturbed = z.clone()
    z_perturbed[0] += 5.0
    z_perturbed[1] += 5.0
    t_orig = enc([cond_a, cond_a], z, b, origin_times_s=[0.0, 0.0], target_times_s=[0.1, 0.1], regime_drop_mask=mask)
    t_pert = enc(
        [cond_a, cond_a], z_perturbed, b, origin_times_s=[0.0, 0.0], target_times_s=[0.1, 0.1], regime_drop_mask=mask
    )
    t_repeat = enc([cond_a, cond_a], z, b, origin_times_s=[0.0, 0.0], target_times_s=[0.1, 0.1], regime_drop_mask=mask)
    torch.testing.assert_close(t_orig, t_repeat)
    torch.testing.assert_close(t_orig[0, 4], t_pert[0, 4])
    assert not torch.allclose(t_orig[1, 4], t_pert[1, 4])


def test_issue5_rollout_vrmse_near_wall_scoring_and_cross_re_aggregation():
    from flow3d.metrics.rollout import aggregate_cross_re_rollout, score_rollout_frame_si

    # 1. Valid geometry with solid block -> finite VRMSE, NRMSE, and shell metrics.
    mask = np.ones((3, 4, 4), dtype=np.float32)
    mask[1, 1:3, 1:3] = 0.0
    sdf = np.full((3, 4, 4), 0.5, dtype=np.float32)
    sdf[1, 0, :] = 0.15
    sdf[1, 3, :] = 0.15
    sdf[1, 1:3, 1:3] = -0.1
    geometry = np.stack([mask, sdf], axis=0)

    rng = np.random.default_rng(42)
    observed = rng.normal(loc=1.0, scale=0.5, size=(4, 3, 4, 4)).astype(np.float32)
    prediction = observed + 0.25 * rng.normal(size=observed.shape).astype(np.float32)

    baseline_score = score_forecast_frame_si(prediction, observed, mask)
    assert set(baseline_score.keys()) == {
        "ensemble_size",
        "fluid_cell_count",
        "velocity_vector_rmse_m_s",
        "pressure_rmse_pa",
        "velocity_energy_score_m_s",
        "pressure_crps_pa",
    }

    full = score_rollout_frame_si(prediction, observed, mask, geometry=geometry, u0_m_s=0.5)
    for key in (
        "velocity_vrmse",
        "velocity_fluct_vrmse",
        "pressure_nrmse",
        "velocity_rmse_over_u0",
        "first_shell_velocity_vector_rmse_m_s",
        "first_shell_velocity_vrmse",
        "near_wall_velocity_vector_rmse_m_s",
        "near_wall_velocity_vrmse",
    ):
        assert isinstance(full[key], float) and math.isfinite(full[key]) and full[key] > 0.0

    # 2. Zero denominator -> None (never NaN/Inf).
    zero_obs = np.zeros_like(observed)
    zero_denom = score_rollout_frame_si(prediction, zero_obs, mask, geometry=geometry, u0_m_s=0.0)
    assert zero_denom["velocity_vrmse"] is None
    assert zero_denom["velocity_fluct_vrmse"] is None
    assert zero_denom["pressure_nrmse"] is None
    assert zero_denom["velocity_rmse_over_u0"] is None
    assert zero_denom["first_shell_velocity_vrmse"] is None
    assert all(math.isfinite(v) for v in _collect_finite_numbers(zero_denom))

    # 3. Empty first shell (all fluid, no solid cells) & geometry=None -> None (never NaN/Inf).
    all_fluid = np.ones((3, 4, 4), dtype=np.float32)
    no_shell = score_rollout_frame_si(prediction, observed, all_fluid, geometry=None, u0_m_s=0.5)
    assert no_shell["first_shell_velocity_vector_rmse_m_s"] is None
    assert no_shell["first_shell_velocity_vrmse"] is None
    assert no_shell["near_wall_velocity_vector_rmse_m_s"] is None
    assert no_shell["near_wall_velocity_vrmse"] is None
    assert all(math.isfinite(v) for v in _collect_finite_numbers(no_shell))

    # 4. Cross-Re H10 geometric-mean aggregation, skipping None safely.
    records_by_case = {
        "re40k": [
            {
                "lead_steps": 10,
                "velocity_vrmse": 0.25,
                "first_shell_velocity_vrmse": 0.36,
                "first_shell_velocity_vector_rmse_m_s": 0.04,
                "pressure_nrmse": 0.5,
            }
        ],
        "re500k": [
            {
                "lead_steps": 10,
                "velocity_vrmse": 1.0,
                "first_shell_velocity_vrmse": None,
                "first_shell_velocity_vector_rmse_m_s": None,
                "pressure_nrmse": 2.0,
            }
        ],
    }
    agg = aggregate_cross_re_rollout(records_by_case, selection_horizon=10)
    assert isinstance(agg, dict)
    nums = _collect_finite_numbers(agg)
    assert nums and all(math.isfinite(v) for v in nums)
    assert any(math.isclose(v, 0.5, rel_tol=1e-6) for v in nums)

    all_none = aggregate_cross_re_rollout(
        {
            "re40k": [{"lead_steps": 10, "velocity_vrmse": None, "first_shell_velocity_vrmse": None}],
            "re500k": [{"lead_steps": 10, "velocity_vrmse": None, "first_shell_velocity_vrmse": None}],
        },
        selection_horizon=10,
    )
    assert _collect_finite_numbers(all_none) == []


# ---------------------------------------------------------------------------
# Issue 6: Parameterized history_frames & u0_m_s=0 / reference_velocity_m_s
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("history_frames", [2, 6])
def test_issue6_interventions_accept_parameterized_history_frames(history_frames: int):
    times_s = np.arange(8, dtype=np.float32) * 0.05
    known_at = float(times_s[history_frames - 1])
    prefix = [0.1] * history_frames
    suffix_a = [0.2] * (8 - history_frames)
    suffix_b = [0.5] * (8 - history_frames)

    def make_row(file_name: str, branch_id: str, values: list[float]) -> dict:
        return {
            "file_name": file_name,
            "ancestor_id": "anc_0",
            "num_steps": 8,
            "intervention": {
                "exogenous": True,
                "pair_id": "pair_0",
                "branch_id": branch_id,
                "channel": "inlet_jet",
                "unit": "m/s",
                "known_at_time_s": known_at,
                "times_s": times_s.tolist(),
                "values": values,
            },
        }

    row_a = make_row("a.h5", "branch_a", prefix + suffix_a)
    row_b = make_row("b.h5", "branch_b", prefix + suffix_b)

    eligible = []
    for row in (row_a, row_b):
        plan = validated_intervention(row, times_s, history_frames=history_frames)
        assert plan is not None
        eligible.append({**row, "intervention": {**plan, "history_and_grid_sha256": "digest_0"}})

    report = paired_branch_report([row_a, row_b], eligible, history_frames=history_frames)
    assert report["history_frames"] == history_frames
    assert report["available_pair_count"] == 1
    assert report["available_pairs"][0]["horizon"] == 8 - history_frames


def test_issue6_interventions_reject_invalid_history_frames():
    times_s = np.arange(8, dtype=np.float32) * 0.05
    row = {
        "file_name": "a.h5",
        "ancestor_id": "anc_0",
        "num_steps": 8,
        "intervention": {
            "exogenous": True,
            "pair_id": "pair_0",
            "branch_id": "branch_a",
            "channel": "inlet_jet",
            "unit": "m/s",
            "known_at_time_s": 0.0,
            "times_s": times_s.tolist(),
            "values": [0.0] * 8,
        },
    }
    with pytest.raises(PhysicsContractError):
        validated_intervention(row, times_s, history_frames=0)
    with pytest.raises(PhysicsContractError):
        paired_branch_report([row], [], history_frames=0)


def test_issue6_zero_velocity_and_reference_velocity_contracts():
    quiescent = Flow3DConditions(u0_m_s=0.0, dt_phys_s=0.05)
    assert quiescent.resolved_dt_ctu is None
    serialized = quiescent.to_dict()
    assert serialized["u0_m_s"] == 0.0
    assert serialized["dt_ctu"] is None

    ref_cond = Flow3DConditions(
        u0_m_s=0.0,
        reference_velocity_m_s=0.5,
        diameter_m=0.3,
        viscosity_m2_s=1.1889e-6,
        reynolds_number=126167.05,
        dt_phys_s=0.06,
    )
    assert ref_cond.resolved_dt_ctu == pytest.approx(0.1)
    ref_dict = ref_cond.to_dict()
    assert ref_dict["dt_ctu"] == pytest.approx(0.1)
    assert ref_dict["reference_velocity_m_s"] == 0.5

    with pytest.raises(PhysicsContractError):
        Flow3DConditions(
            u0_m_s=0.0,
            reference_velocity_m_s=0.5,
            diameter_m=0.3,
            viscosity_m2_s=1.1889e-6,
            reynolds_number=180000.0,
            dt_phys_s=0.06,
        )

    with pytest.raises(PhysicsContractError):
        Flow3DConditions(u0_m_s=0.0, reynolds_number=100.0, dt_phys_s=0.05)
