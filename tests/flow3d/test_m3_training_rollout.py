"""Targeted unit and regression tests for Milestone M3 training, rollout objectives, metrics, and CLI."""
from __future__ import annotations

import inspect
import json
import math
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from flow3d.cli.forecast import evaluate, main as forecast_main, summarize
from flow3d.metrics.rollout import (
    aggregate_cross_re_rollout,
    score_forecast_frame_si,
    score_rollout_frame_si,
)
from flow3d.models.flow_matching import FlowMatchingForecaster
from flow3d.training import flow_matching as fm_train_mod
from flow3d.training.dynamics import ConditionedForecaster, train_conditioned
from flow3d.training.flow_matching import (
    MEMBER_SEEDS,
    _multi_step_loss,
    _two_step_loss,
    load_flow_matching,
    save_flow_matching,
    train_flow_matching,
)
from flow3d.training.forecast import (
    ModeResForecaster,
    load_forecaster,
    rollout_latents,
    save_forecaster,
    train_forecaster,
)
from flow3d.training.rollout_objective import rollout_objective


def _synthetic_geometry(shape_zyx=(2, 4, 4)):
    z, y, x = shape_zyx
    mask = np.ones((z, y, x), dtype=np.float32)
    mask[:, y // 2 : y // 2 + 1, x // 2 : x // 2 + 1] = 0.0
    sdf = np.full((z, y, x), 0.6, dtype=np.float32)
    sdf[:, max(0, y // 2 - 1), :] = 0.15
    sdf[:, y // 2 : y // 2 + 1, x // 2 : x // 2 + 1] = -0.1
    return np.stack([mask, sdf], axis=0)


def _synthetic_segment(num_steps=16, channels=8, latent_zyx=(1, 2, 2), geom_zyx=(2, 4, 4), seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(num_steps, dtype=np.float32)
    z_clean = (
        0.1 * t[:, None, None, None, None]
        + 0.05 * rng.normal(size=(num_steps, channels, *latent_zyx)).astype(np.float32)
    )
    b = np.column_stack([
        0.5 + 0.02 * t,
        0.01 * t,
        -0.01 * t,
        1.0 + 0.05 * t,
        np.full(num_steps, 0.4, dtype=np.float32),
        np.full(num_steps, 0.8, dtype=np.float32),
    ]).astype(np.float32)
    return {
        "split": "train",
        "frames": [{"split": "train"} for _ in range(num_steps)],
        "z_clean": z_clean,
        "b": b,
        "geometry": _synthetic_geometry(geom_zyx),
        "conditions": {
            "dt_phys_s": 0.05,
            "dt_ctu": 0.1,
            "reynolds_number": 40_000.0,
            "u0_m_s": 0.2,
            "diameter_m": 0.3,
            "viscosity_m2_s": 1.5e-6,
        },
        "time_physical_s": (t * 0.05).tolist(),
    }


def _collect_numbers(obj) -> list[float]:
    if obj is None or isinstance(obj, bool):
        return []
    if isinstance(obj, (int, float)):
        return [float(obj)]
    if isinstance(obj, dict):
        out = []
        for v in obj.values():
            out.extend(_collect_numbers(v))
        return out
    if isinstance(obj, (list, tuple)):
        out = []
        for v in obj:
            out.extend(_collect_numbers(v))
        return out
    return []


def test_train_conditioned_curriculum_near_wall_m2_flags_and_roundtrip(tmp_path):
    seg = _synthetic_segment(num_steps=18, channels=8, latent_zyx=(1, 2, 2), seed=10)
    model, info = train_conditioned(
        [seg],
        history_length=4,
        rollout_steps=6,
        rollout_curriculum=(2, 4, 6),
        epochs=6,
        learning_rate=2e-3,
        batch_size=4,
        seed=7,
        device="cpu",
        width=16,
        context_noise_std=0.001,
        rollout_noise_std=0.0,
        near_wall_weight=2.0,
        wall_sdf_tau=0.5,
        detach_feedback=True,
        dt_normalized_momentum=True,
        damping_alpha=0.5,
        streamwise_conv=True,
        b_conditioned_delta=True,
        anti_shortcut=True,
        history_regime_dropout=0.25,
    )
    assert [row["rollout_steps"] for row in info["history"]] == [2, 4, 6, 6, 6, 6]
    # Strictly verify convergence within the H=6 curriculum stage (epoch 2 -> epoch 5).
    assert info["history"][-1]["latent_mse"] < info["history"][2]["latent_mse"]
    assert info["history"][-1]["scaled_b_mse"] < info["history"][2]["scaled_b_mse"]
    assert model.dt_normalized_momentum is True
    assert model.streamwise_conv is True
    assert model.b_conditioned_delta is True
    assert model.anti_shortcut is True
    assert model.history_regime_dropout == pytest.approx(0.25)

    # Verify regime_drop_mask is forwarded identically across all rollout leads.
    seen_masks = []
    orig_cond = model.conditions.forward

    def spy_cond(*args, **kwargs):
        seen_masks.append(kwargs.get("regime_drop_mask"))
        return orig_cond(*args, **kwargs)

    model.conditions.forward = spy_cond
    drop = torch.tensor([True])
    z_in = torch.as_tensor(seg["z_clean"][:4])[None]
    b_in = torch.as_tensor(seg["b"][:4])[None]
    out_z, out_b = model(z_in, b_in, [seg["conditions"]], [0.15], 3, regime_drop_mask=drop)
    assert len(seen_masks) == 3 and all(m is drop for m in seen_masks)
    model.conditions.forward = orig_cond

    ckpt = tmp_path / "conditioned_m3.pt"
    save_forecaster(model, ckpt, metadata={"history_length": 4})
    restored, meta = load_forecaster(ckpt)
    assert meta["history_length"] == 4
    r_z, r_b = restored(z_in, b_in, [seg["conditions"]], [0.15], 3, regime_drop_mask=drop)
    torch.testing.assert_close(r_z, out_z)
    torch.testing.assert_close(r_b, out_b)


def test_train_flow_matching_curriculum_near_wall_m2_and_two_step_routing(monkeypatch, tmp_path):
    seg = _synthetic_segment(num_steps=14, channels=8, latent_zyx=(1, 2, 2), seed=21)

    # 1. Default rollout_steps=2, rollout_curriculum=None, near_wall_weight=0.0 routes via _two_step_loss.
    routed_calls = []

    def spy_two_step(model, z, b, conditions, origins, active, rng, **kwargs):
        routed_calls.append(active)
        return _two_step_loss(model, z, b, conditions, origins, active, rng, **kwargs)

    monkeypatch.setattr(fm_train_mod, "_two_step_loss", spy_two_step)
    train_flow_matching([seg], device="cpu", epochs=1, batch_size=2, width=12, num_heads=2)
    assert len(routed_calls) > 0

    # 2. Multi-step curriculum + near-wall + M2 flags decrease loss and roundtrip cleanly.
    smooth_seg = _synthetic_segment(num_steps=16, channels=8, latent_zyx=(1, 2, 2), seed=21)
    t = np.arange(16, dtype=np.float32)
    smooth_seg["z_clean"] = (0.15 * t[:, None, None, None, None]) * np.ones((1, 8, 1, 2, 2), dtype=np.float32)
    trained, trace = train_flow_matching(
        [smooth_seg],
        device="cpu",
        epochs=6,
        batch_size=4,
        learning_rate=5e-4,
        width=16,
        num_heads=2,
        source_sigma=0.02,
        context_noise=0.001,
        candidate_conditions=True,
        structured_actions=True,
        fixed_history=True,
        rollout_steps=6,
        rollout_curriculum=(2, 4, 6),
        near_wall_weight=2.0,
        wall_sdf_tau=0.5,
        detach_feedback=True,
        dt_normalized_momentum=True,
        damping_alpha=0.5,
        streamwise_conv=True,
        b_conditioned_delta=True,
        anti_shortcut=True,
        history_regime_dropout=0.25,
    )
    assert [row["rollout_steps"] for row in trace["history"]] == [2, 4, 6, 6, 6, 6]
    # Strictly verify loss reduction within the H=6 curriculum stage (epoch 2 -> epoch 5).
    assert trace["history"][-1]["cfm_mse"] < trace["history"][2]["cfm_mse"]
    assert trace["history"][-1]["scaled_background_mse"] < trace["history"][2]["scaled_background_mse"]

    ckpt = tmp_path / "fm_m3.pt"
    meta = {"ode_steps": 4, "source_sigma": 0.02, "member_seeds": list(MEMBER_SEEDS[:2])}
    save_flow_matching(trained, ckpt, meta)
    restored, loaded_meta = load_flow_matching(ckpt)
    assert loaded_meta == meta
    z_hist = torch.as_tensor(seg["z_clean"][:4])
    b_hist = torch.as_tensor(seg["b"][:4])
    z1, b1 = trained.rollout_member(z_hist, b_hist, seg["conditions"], 0.15, 4, seed=MEMBER_SEEDS[0])
    z2, b2 = restored.rollout_member(z_hist, b_hist, seg["conditions"], 0.15, 4, seed=MEMBER_SEEDS[0])
    torch.testing.assert_close(z1, z2)
    torch.testing.assert_close(b1, b2)
    assert torch.all(b2[:, 4:] > 0)


def test_rollout_objective_multi_horizon_near_wall_and_zero_weight_parity():
    torch.manual_seed(5)
    model = FlowMatchingForecaster(8, width=12, num_heads=2, candidate_conditions=True)
    z = torch.randn(2, 10, 8, 1, 2, 2)
    b = torch.rand(2, 10, 6) + 1.0
    target = torch.randn(2, 4, 2, 4, 4)
    fluid = torch.ones((2, 2, 4, 4), dtype=torch.bool)
    fluid[:, 0, 1:3, 1:3] = False
    sdf = torch.full((2, 2, 4, 4), 0.6)
    sdf[:, 0, 0, :] = 0.1
    cond = [{"dt_phys_s": 0.05, "dt_ctu": 0.125}] * 2

    def decode(zp, bp):
        return (
            torch.nn.functional.interpolate(zp[:, :4], size=(2, 4, 4), mode="trilinear", align_corners=False)
            + bp[:, :4, None, None, None]
        )

    # Exact parity at near_wall_weight=0.0 whether sdf_over_d is passed or omitted.
    base = rollout_objective(
        model, z, b, cond, [0.0, 0.0], 2,
        torch.Generator().manual_seed(11), torch.Generator().manual_seed(12),
        arm="B", target_si=target, fluid_mask=fluid, decode_si=decode, near_wall_weight=0.0,
    )
    with_sdf_zero = rollout_objective(
        model, z, b, cond, [0.0, 0.0], 2,
        torch.Generator().manual_seed(11), torch.Generator().manual_seed(12),
        arm="B", target_si=target, fluid_mask=fluid, decode_si=decode, near_wall_weight=0.0, sdf_over_d=sdf,
    )
    torch.testing.assert_close(base.total, with_sdf_zero.total, rtol=0, atol=0)
    torch.testing.assert_close(base.physical, with_sdf_zero.physical, rtol=0, atol=0)

    # Horizon=6 + custom supervised_leads + near_wall_weight > 0 produce finite loss and gradients.
    weighted = rollout_objective(
        model, z, b, cond, [0.0, 0.0], 6,
        torch.Generator().manual_seed(13), torch.Generator().manual_seed(14),
        arm="C", target_si=target, fluid_mask=fluid, decode_si=decode,
        supervised_leads=(1, 3, 6), near_wall_weight=2.0, wall_sdf_tau=0.5, sdf_over_d=sdf, trace=True,
    )
    assert len(weighted.cfm) == 3 and len(weighted.states) == 6
    assert torch.isfinite(weighted.total)
    weighted.total.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in model.parameters())

    with pytest.raises(ValueError, match="sdf_over_d"):
        rollout_objective(
            model, z, b, cond, [0.0, 0.0], 2,
            torch.Generator().manual_seed(1), torch.Generator().manual_seed(2),
            arm="A", near_wall_weight=1.0,
        )


def test_moderes_forecaster_dt_normalized_background_and_serialization(tmp_path):
    sig = inspect.signature(ModeResForecaster.forward)
    assert list(sig.parameters) == ["self", "history", "dt_ctu"]

    torch.manual_seed(12)
    model = ModeResForecaster(4, history_length=3, dt_normalized_lags=True, damping_alpha=0.5, predict_background=True)
    hist = torch.randn(2, 3, 4, 2, 2, 2)
    with torch.no_grad():
        model.bias.zero_()
        model.level_weight.zero_()
        model.lag_weights.fill_(0.5)
    inc1 = model(hist, torch.tensor([0.1, 0.1])) - hist[:, -1]
    inc2 = model(hist, torch.tensor([0.4, 0.4])) - hist[:, -1]
    torch.testing.assert_close(inc2, 4.0 * inc1, rtol=1e-5, atol=1e-6)

    seg = _synthetic_segment(num_steps=14, channels=4, latent_zyx=(2, 2, 2), seed=33)
    trained, info = train_forecaster(
        [seg],
        history_length=3,
        rollout_steps=4,
        rollout_curriculum=(2, 4),
        epochs=6,
        learning_rate=1e-2,
        batch_size=2,
        seed=5,
        context_noise_std=0.002,
        near_wall_weight=1.5,
        dt_normalized_lags=True,
        damping_alpha=0.5,
        predict_background=True,
    )
    assert info["b_rule"] == "learned_history_only"
    # Epoch 1 is the first H=4 stage; later H=4 epochs should reduce the H=4 loss.
    assert info["epoch_latent_mse"][-1] < info["epoch_latent_mse"][1]

    ckpt = tmp_path / "moderes_m3.pt"
    save_forecaster(trained, ckpt, metadata={"tag": "m3"})
    restored, meta = load_forecaster(ckpt)
    assert meta == {"tag": "m3"}
    z_out, b_out = rollout_latents(restored, seg["z_clean"][:3], seg["b"][:3], 5, dt_ctu=0.1)
    assert z_out.shape == (5, 4, 2, 2, 2)
    assert b_out.shape == (5, 6) and torch.all(b_out[:, 4:] > 0)

    # Legacy checkpoint roundtrip remains intact.
    legacy = ModeResForecaster(4, history_length=3)
    legacy_ckpt = tmp_path / "legacy.pt"
    save_forecaster(legacy, legacy_ckpt)
    raw = torch.load(legacy_ckpt, weights_only=True)
    assert "dt_normalized_lags" not in raw and "predict_background" not in raw
    assert "scale_floor_uvw" not in raw and "scale_floor_p" not in raw
    restored_legacy, _ = load_forecaster(legacy_ckpt)
    assert restored_legacy.dt_normalized_lags is False and restored_legacy.predict_background is False

    # Non-default scale_floor_uvw / scale_floor_p scalar attributes survive roundtrip.
    custom = ModeResForecaster(
        4, history_length=3, predict_background=True, scale_floor_uvw=1e-4, scale_floor_p=5e-3
    )
    custom_ckpt = tmp_path / "custom_floors.pt"
    save_forecaster(custom, custom_ckpt)
    restored_custom, _ = load_forecaster(custom_ckpt)
    assert restored_custom.scale_floor_uvw == pytest.approx(1e-4)
    assert restored_custom.scale_floor_p == pytest.approx(5e-3)


def test_rollout_metrics_zero_denom_empty_shell_and_cross_re_aggregation():
    mask = np.ones((3, 4, 4), dtype=np.float32)
    mask[1, 1:3, 1:3] = 0.0
    geom = _synthetic_geometry((3, 4, 4))
    rng = np.random.default_rng(7)
    obs = rng.normal(loc=1.5, scale=0.4, size=(4, 3, 4, 4)).astype(np.float32)
    pred = obs + 0.2 * rng.normal(size=obs.shape).astype(np.float32)

    base = score_forecast_frame_si(pred, obs, mask)
    assert set(base) == {
        "ensemble_size",
        "fluid_cell_count",
        "velocity_vector_rmse_m_s",
        "pressure_rmse_pa",
        "velocity_energy_score_m_s",
        "pressure_crps_pa",
    }

    full = score_rollout_frame_si(pred, obs, mask, geometry=geom, u0_m_s=0.5)
    assert set(full) >= set(base) | {
        "velocity_vrmse",
        "velocity_fluct_vrmse",
        "pressure_nrmse",
        "velocity_rmse_over_u0",
        "first_shell_velocity_vector_rmse_m_s",
        "first_shell_velocity_vrmse",
        "near_wall_velocity_vector_rmse_m_s",
        "near_wall_velocity_vrmse",
    }
    assert all(math.isfinite(v) for v in _collect_numbers(full))

    # Zero denominators & empty shell/geometry -> None, never NaN/Inf.
    zero_obs = np.zeros_like(obs)
    zero_res = score_rollout_frame_si(pred, zero_obs, mask, geometry=geom, u0_m_s=0.0)
    assert zero_res["velocity_vrmse"] is None
    assert zero_res["velocity_fluct_vrmse"] is None
    assert zero_res["pressure_nrmse"] is None
    assert zero_res["velocity_rmse_over_u0"] is None
    assert zero_res["first_shell_velocity_vrmse"] is None
    assert all(math.isfinite(v) for v in _collect_numbers(zero_res))

    all_fluid = np.ones((3, 4, 4), dtype=np.float32)
    no_geom = score_rollout_frame_si(pred, obs, all_fluid, geometry=None, u0_m_s=None)
    assert no_geom["first_shell_velocity_vector_rmse_m_s"] is None
    assert no_geom["near_wall_velocity_vector_rmse_m_s"] is None
    assert no_geom["velocity_rmse_over_u0"] is None
    assert all(math.isfinite(v) for v in _collect_numbers(no_geom))

    agg = aggregate_cross_re_rollout(
        {
            "re40k": [{"lead_steps": 10, "scores": {"mode_fm": {"velocity_vrmse": 0.16, "first_shell_velocity_vrmse": 0.25}}}],
            "re500k": [{"lead_steps": 10, "scores": {"mode_fm": {"velocity_vrmse": 0.25, "first_shell_velocity_vrmse": None}}}],
        },
        selection_horizon=10,
    )
    assert agg["h10_vrmse_geom_mean"] == pytest.approx(0.2)
    assert agg["h10_near_wall_geom_mean"] == pytest.approx(0.25)
    assert agg["selection_score"] == pytest.approx(0.45)

    all_none = aggregate_cross_re_rollout(
        {"re40k": [{"lead_steps": 10, "velocity_vrmse": None}], "re500k": [{"lead_steps": 10, "velocity_vrmse": None}]},
        selection_horizon=10,
    )
    assert all_none["selection_score"] is None
    assert _collect_numbers(all_none) == []


def test_cli_forecast_exposes_m3_flags_and_reports_normalized_summary(tmp_path):
    # Invalid CLI arguments rejected cleanly.
    with pytest.raises(SystemExit) as exc:
        forecast_main([
            "run", "--cache-manifest", "c.json", "--dataset-dir", "d", "--out-dir", "o",
            "--model", "channelwise", "--anti-shortcut",
        ])
    assert exc.value.code == 2

    # End-to-end evaluation and summary include VRMSE + near-wall fields alongside baseline keys.
    n = 10
    geom = _synthetic_geometry((2, 4, 4))
    z = torch.randn(n, 4, 1, 2, 2)
    b = torch.rand(n, 6) + 0.5
    segment = {
        "trajectory_id": "run_re40k",
        "ancestor_id": "anc",
        "step_indices": list(range(n)),
        "z_clean": z.numpy(),
        "b": b.numpy(),
        "geometry": geom,
        "spacing_star": (1.0, 1.0, 1.0),
        "conditions": {"dt_ctu": 0.1, "dt_phys_s": 0.05, "u0_m_s": 0.2},
        "time_nondim_ctu": [0.1 * i for i in range(n)],
        "time_physical_s": [0.05 * i for i in range(n)],
    }

    class Cache:
        def sequences(self, split):
            yield segment

        def targets_si(self, seg, directory, indices):
            return np.ones((len(indices), 4, 2, 4, 4), dtype=np.float32) * 0.5

    class Decoder:
        def decode(self, frame, geometry, **kwargs):
            return {"phys_fields": torch.ones((len(frame), 4, 2, 4, 4), dtype=torch.float32)}

    model = ConditionedForecaster(4, history_length=4, width=16, num_heads=2, anti_shortcut=True)
    rows = evaluate(Cache(), None, model, Decoder(), 4, 2, "cpu", None, split="val", origin_stride=4)
    summary = summarize(rows)
    assert summary[0]["lead_steps"] == 1
    method_summary = summary[0]["methods"]["mode_res"]
    assert "velocity_vector_rmse_m_s" in method_summary
    assert "pressure_rmse_pa" in method_summary
    assert "velocity_vrmse" in method_summary
    assert "first_shell_velocity_vrmse" in method_summary
    # Valid JSON without NaN/Inf.
    encoded = json.dumps(summary, allow_nan=False)
    assert Path(tmp_path).exists() and encoded


def test_multi_step_loss_caps_history_clock_at_lead_ge_3():
    torch.manual_seed(19)
    model = FlowMatchingForecaster(8, width=12, num_heads=2, candidate_conditions=True)
    dt_ctu = 0.125
    z = torch.randn(1, 8, 8, 1, 2, 2)
    b = torch.rand(1, 8, 6) + 0.5
    cond = [{"dt_phys_s": 0.05, "dt_ctu": dt_ctu}]

    clock_inputs = []

    def record_clock(_module, args, _output):
        clock_inputs.append(args[0].detach().clone())

    with model.history_clock.register_forward_hook(record_clock):
        _multi_step_loss(
            model,
            z,
            b,
            cond,
            [0.0],
            4,
            torch.Generator().manual_seed(7),
            rollout_steps=4,
            context_noise=0.0,
            clock_cap=True,
        )

    assert len(clock_inputs) == 4
    expected_leads = [
        torch.arange(-3, 1, dtype=torch.float32) * dt_ctu,   # lead 1: [-3, -2, -1, 0] * dt
        torch.arange(-2, 2, dtype=torch.float32) * dt_ctu,   # lead 2: [-2, -1, 0, 1] * dt
        torch.arange(-2, 2, dtype=torch.float32) * dt_ctu,   # lead 3 (capped): [-2, -1, 0, 1] * dt
        torch.arange(-2, 2, dtype=torch.float32) * dt_ctu,   # lead 4 (capped): [-2, -1, 0, 1] * dt
    ]
    for actual, expected in zip(clock_inputs, expected_leads, strict=True):
        torch.testing.assert_close(actual.flatten(), expected)

    # Also verify active_history=1 with rollout_steps=4 works without shape mismatch.
    clock_inputs.clear()
    with model.history_clock.register_forward_hook(record_clock):
        cfm, bg = _multi_step_loss(
            model,
            z,
            b,
            cond,
            [0.0],
            1,
            torch.Generator().manual_seed(8),
            rollout_steps=4,
            context_noise=0.0,
            clock_cap=True,
        )
    assert torch.isfinite(cfm) and torch.isfinite(bg)
    assert [t.shape[1] for t in clock_inputs] == [1, 2, 3, 4]
    torch.testing.assert_close(clock_inputs[2].flatten(), torch.arange(-1, 2, dtype=torch.float32) * dt_ctu)
    torch.testing.assert_close(clock_inputs[3].flatten(), torch.arange(-2, 2, dtype=torch.float32) * dt_ctu)
