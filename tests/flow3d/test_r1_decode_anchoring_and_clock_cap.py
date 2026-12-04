"""Unit and regression tests for Milestone M1: R1 decode anchoring, history_clock_cap, and physical_weight."""
from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from flow3d.models.flow_matching import FlowMatchingForecaster
from flow3d.physics.readout import (
    apply_decode_residual_anchoring,
    compute_decode_residual,
)
from flow3d.training import flow_matching as fm_train_mod
from flow3d.training.flow_matching import (
    MEMBER_SEEDS,
    _multi_step_loss,
    _two_step_loss,
    load_flow_matching,
    save_flow_matching,
    train_flow_matching,
)
from flow3d.training.rollout_objective import rollout_objective


def _as_backend(arr: np.ndarray, backend: str):
    if backend == "numpy":
        return arr.copy()
    if backend == "torch":
        return torch.from_numpy(arr.copy())
    raise AssertionError(backend)


def _to_numpy(val) -> np.ndarray:
    if isinstance(val, np.ndarray):
        return val
    return val.detach().cpu().numpy()


@pytest.mark.parametrize("backend", ["numpy", "torch"])
@pytest.mark.parametrize(
    ("dec_dtype", "obs_dtype", "field_dtype"),
    [
        (np.float32, np.float32, np.float32),
        (np.float64, np.float32, np.float64),
        (np.float32, np.float64, np.float32),
        (np.float64, np.float64, np.float64),
    ],
)
def test_decode_residual_anchoring_mixed_dtypes_solid_nans_and_signed_zero(
    backend: str,
    dec_dtype,
    obs_dtype,
    field_dtype,
):
    rng = np.random.default_rng(123)
    shape = (4, 2, 3, 4)
    fluid_mask_np = np.ones((2, 3, 4), dtype=bool)
    fluid_mask_np[0, 0, 0] = False
    fluid_mask_np[1, 2, 3] = False

    observed_np = rng.normal(loc=1.5, scale=0.4, size=shape).astype(obs_dtype)
    decoded_np = observed_np.astype(dec_dtype) + rng.normal(loc=0.0, scale=0.1, size=shape).astype(dec_dtype)
    # Inject NaNs inside solid cells of raw observation & decoded solid anomalies.
    observed_np[:, ~fluid_mask_np] = np.nan
    decoded_np[:, ~fluid_mask_np] = 123.0

    decoded = _as_backend(decoded_np, backend)
    observed = _as_backend(observed_np, backend)
    fluid_mask = _as_backend(fluid_mask_np, backend)

    residual = compute_decode_residual(decoded, observed, fluid_mask=fluid_mask)
    res_np = _to_numpy(residual)
    assert res_np.dtype == np.float32
    assert np.isfinite(res_np).all()
    # Solid cells in residual must be exact +0.0.
    assert np.all(res_np[:, ~fluid_mask_np].view(np.uint32) == np.uint32(0))

    expected_res = (
        decoded_np.astype(np.float64) - observed_np.astype(np.float64)
    )[:, fluid_mask_np].astype(np.float32)
    np.testing.assert_allclose(res_np[:, fluid_mask_np], expected_res, rtol=1e-6, atol=1e-6)

    # Field with signed -0.0 and arbitrary finite/NaN values on solid cells.
    field_np = rng.normal(loc=-0.5, scale=0.8, size=shape).astype(field_dtype)
    field_np[:, 0, 0, 0] = np.copysign(field_dtype(0.0), field_dtype(-1.0))
    field_np[:, 1, 2, 3] = field_dtype(42.5)
    field = _as_backend(field_np, backend)

    bit_dtype = np.uint32 if field_dtype == np.float32 else np.uint64
    orig_bits = field_np.view(bit_dtype)

    # gamma=0.0 returns a copy/clone with bit-exact preservation everywhere.
    zero_out = apply_decode_residual_anchoring(field, residual, lead=3, gamma=0.0, fluid_mask=fluid_mask)
    assert zero_out is not field
    zero_np = _to_numpy(zero_out)
    assert zero_np.dtype == field_dtype
    np.testing.assert_array_equal(zero_np.view(bit_dtype), orig_bits)
    # Mutating output does not alias input.
    if backend == "numpy":
        zero_out[0, 0, 1, 1] += 10.0
        assert field[0, 0, 1, 1] == field_np[0, 0, 1, 1]
    else:
        zero_out[0, 0, 1, 1] += 10.0
        assert float(field[0, 0, 1, 1]) == pytest.approx(float(field_np[0, 0, 1, 1]))

    # gamma=0.95 and gamma=1.0 apply (gamma ** lead) on fluid cells and preserve exact solid bits.
    for gamma, lead in ((0.95, 1), (0.95, 10), (1.0, 4)):
        anchored = apply_decode_residual_anchoring(field, residual, lead=lead, gamma=gamma, fluid_mask=fluid_mask)
        anc_np = _to_numpy(anchored)
        assert anc_np.dtype == field_dtype
        np.testing.assert_array_equal(
            anc_np[:, ~fluid_mask_np].view(bit_dtype),
            orig_bits[:, ~fluid_mask_np],
        )
        weight = float(gamma) ** lead
        expected_fluid = (
            field_np[:, fluid_mask_np].astype(np.float64) - weight * res_np[:, fluid_mask_np].astype(np.float64)
        ).astype(field_dtype)
        np.testing.assert_allclose(anc_np[:, fluid_mask_np], expected_fluid, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_decode_residual_accepts_numeric_binary_mask_and_none_mask(backend: str):
    shape = (4, 1, 2, 2)
    dec_np = np.full(shape, 2.5, dtype=np.float32)
    obs_np = np.full(shape, 1.0, dtype=np.float32)
    dec = _as_backend(dec_np, backend)
    obs = _as_backend(obs_np, backend)

    # fluid_mask=None updates entire field.
    res_all = compute_decode_residual(dec, obs)
    np.testing.assert_allclose(_to_numpy(res_all), np.full(shape, 1.5, dtype=np.float32))
    out_all = apply_decode_residual_anchoring(dec, res_all, lead=2, gamma=0.5)
    np.testing.assert_allclose(_to_numpy(out_all), np.full(shape, 2.5 - 0.25 * 1.5, dtype=np.float32))

    # Binary float 0.0 / 1.0 mask works identically to boolean mask.
    mask_f = _as_backend(np.array([[[1.0, 0.0], [1.0, 1.0]]], dtype=np.float32), backend)
    res_masked = compute_decode_residual(dec, obs, fluid_mask=mask_f)
    assert _to_numpy(res_masked)[0, 0, 0, 1] == 0.0
    assert _to_numpy(res_masked)[0, 0, 0, 0] == 1.5


@pytest.mark.parametrize("backend", ["numpy", "torch"])
def test_decode_residual_and_anchoring_reject_invalid_inputs(backend: str):
    shape = (4, 1, 2, 2)
    good_a = _as_backend(np.ones(shape, dtype=np.float32), backend)
    good_b = _as_backend(np.zeros(shape, dtype=np.float32), backend)
    good_mask = _as_backend(np.ones((1, 2, 2), dtype=bool), backend)

    # Invalid lead / gamma (including bool rejection).
    for bad_lead in (0, -1, True, False, 1.5):
        with pytest.raises(ValueError):
            apply_decode_residual_anchoring(good_a, good_b, lead=bad_lead, gamma=0.95)
    for bad_gamma in (-0.1, 1.01, float("nan"), float("inf"), float("-inf"), True, False, "0.95"):
        with pytest.raises(ValueError):
            apply_decode_residual_anchoring(good_a, good_b, lead=1, gamma=bad_gamma)

    # Bool or integer data fields rejected.
    bool_field = _as_backend(np.ones(shape, dtype=bool), backend)
    int_field = _as_backend(np.ones(shape, dtype=np.int32), backend)
    for bad_field in (bool_field, int_field):
        with pytest.raises(ValueError):
            compute_decode_residual(bad_field, good_b)
        with pytest.raises(ValueError):
            apply_decode_residual_anchoring(bad_field, good_b, lead=1, gamma=0.5)

    # Shape mismatches.
    with pytest.raises(ValueError):
        compute_decode_residual(good_a, _as_backend(np.zeros((4, 1, 2, 3), dtype=np.float32), backend))
    with pytest.raises(ValueError):
        compute_decode_residual(
            _as_backend(np.ones((3, 1, 2, 2), dtype=np.float32), backend),
            _as_backend(np.ones((3, 1, 2, 2), dtype=np.float32), backend),
        )

    # Invalid fluid_mask: wrong shape, non-binary, NaN, all-False.
    with pytest.raises(ValueError):
        compute_decode_residual(good_a, good_b, fluid_mask=_as_backend(np.ones((1, 2, 3), dtype=bool), backend))
    with pytest.raises(ValueError):
        compute_decode_residual(good_a, good_b, fluid_mask=_as_backend(np.full((1, 2, 2), 0.5, dtype=np.float32), backend))
    with pytest.raises(ValueError):
        compute_decode_residual(
            good_a, good_b, fluid_mask=_as_backend(np.array([[[1.0, np.nan], [1.0, 1.0]]], dtype=np.float32), backend)
        )
    with pytest.raises(ValueError):
        compute_decode_residual(good_a, good_b, fluid_mask=_as_backend(np.zeros((1, 2, 2), dtype=bool), backend))

    # Non-finite fluid cell in decoded/observed/field/residual rejected (even at gamma=0.0).
    nan_fluid = _as_backend(np.array([[[[np.nan, 0.0], [0.0, 0.0]]] * 4], dtype=np.float32).reshape(shape), backend)
    with pytest.raises(ValueError):
        compute_decode_residual(good_a, nan_fluid, fluid_mask=good_mask)
    with pytest.raises(ValueError):
        apply_decode_residual_anchoring(nan_fluid, good_b, lead=1, gamma=0.0, fluid_mask=good_mask)
    with pytest.raises(ValueError):
        apply_decode_residual_anchoring(good_a, nan_fluid, lead=1, gamma=0.0, fluid_mask=good_mask)

    # Mixed NumPy / Torch rejected.
    with pytest.raises(ValueError):
        compute_decode_residual(np.ones(shape, dtype=np.float32), torch.ones(shape, dtype=torch.float32))


def test_history_clock_cap_validation_context_targets_and_rollout_invariance():
    for bad_cap in (0, -2, True, False, 2.0):
        with pytest.raises(ValueError, match="history_clock_cap"):
            FlowMatchingForecaster(8, width=12, num_heads=2, candidate_conditions=True, history_clock_cap=bad_cap)

    torch.manual_seed(31)
    dt_ctu = 0.125
    dt_phys_s = 0.05
    z = torch.randn(1, 4, 8, 1, 2, 2)
    b = torch.rand(1, 4, 6) + 0.5
    # Action schedule at t=0.20 (lead=4 from origin t=0.0) verifies true lead is still used for targets.
    cond = {
        "dt_phys_s": dt_phys_s,
        "dt_ctu": dt_ctu,
        "known_mask": {"action_schedule": True, "dt_phys_s": True},
        "valid_mask": {"action_schedule": True, "dt_phys_s": True},
        "action_schedule": [10.0, 20.0, 30.0, 40.0, 50.0],
        "extra_metadata": {
            "exogenous": True,
            "action_channel": "inlet",
            "action_unit": "m/s",
            "action_known_at_time_s": 0.0,
            "action_times_s": [0.0, 0.05, 0.10, 0.15, 0.20],
        },
    }
    cond_no_action = {"dt_phys_s": dt_phys_s, "dt_ctu": dt_ctu}

    model_cap2 = FlowMatchingForecaster(
        8, width=12, num_heads=2, candidate_conditions=True, structured_actions=True, history_clock_cap=2
    ).eval()
    model_cap3 = FlowMatchingForecaster(
        8, width=12, num_heads=2, candidate_conditions=True, structured_actions=True, history_clock_cap=3
    ).eval()
    model_cap3.load_state_dict(model_cap2.state_dict())
    model_none = FlowMatchingForecaster(
        8, width=12, num_heads=2, candidate_conditions=True, structured_actions=True, history_clock_cap=None
    ).eval()
    model_none.load_state_dict(model_cap2.state_dict())
    with torch.no_grad():
        model_cap2.history_clock.weight.normal_(std=0.25)
        model_cap3.history_clock.weight.copy_(model_cap2.history_clock.weight)
        model_none.history_clock.weight.copy_(model_cap2.history_clock.weight)

    def capture_clock_inputs(m, z_in, b_in, leads):
        seen = []
        with m.history_clock.register_forward_hook(lambda _mod, args, _out: seen.append(args[0].detach().clone())):
            for ld in leads:
                m.context(z_in, b_in, [cond_no_action], [0.0], ld)
        return seen

    seen_cap2 = capture_clock_inputs(model_cap2, z, b, [1, 2, 3, 4, 5])
    seen_cap3 = capture_clock_inputs(model_cap3, z, b, [1, 2, 3, 4, 5])
    seen_none = capture_clock_inputs(model_none, z, b, [1, 2, 3, 4, 5])

    for ld, c2, c3, cn in zip([1, 2, 3, 4, 5], seen_cap2, seen_cap3, seen_none, strict=True):
        torch.testing.assert_close(c2.flatten(), torch.arange(min(ld, 2) - 4, min(ld, 2)) * dt_ctu)
        torch.testing.assert_close(c3.flatten(), torch.arange(min(ld, 3) - 4, min(ld, 3)) * dt_ctu)
        torch.testing.assert_close(cn.flatten(), torch.arange(ld - 4, ld) * dt_ctu)

    # Also verify truncated history (length=2) works cleanly with cap=2.
    seen_short = capture_clock_inputs(model_cap2, z[:, -2:], b[:, -2:], [1, 2, 3])
    torch.testing.assert_close(seen_short[2].flatten(), torch.arange(0, 2) * dt_ctu)

    # Target times still use true lead even when history_clock_cap caps frame_offsets.
    ctx_a = model_cap2.context(z, b, [cond], [0.0], 4)
    cond_changed_t4 = {**cond, "action_schedule": [10.0, 20.0, 30.0, 40.0, 999.0]}
    ctx_b = model_cap2.context(z, b, [cond_changed_t4], [0.0], 4)
    assert not torch.equal(ctx_a.keys, ctx_b.keys)

    # With static conditions, lead >= cap produces invariant context & sample_step outputs.
    ctx_l3 = model_cap2.context(z, b, [cond_no_action], [0.0], 3)
    ctx_l4 = model_cap2.context(z, b, [cond_no_action], [0.0], 4)
    torch.testing.assert_close(ctx_l3.keys, ctx_l4.keys, rtol=0, atol=0)
    torch.testing.assert_close(ctx_l3.values, ctx_l4.values, rtol=0, atol=0)
    torch.testing.assert_close(ctx_l3.next_b, ctx_l4.next_b, rtol=0, atol=0)
    s3, sb3 = model_cap2.sample_step(z, b, [cond_no_action], [0.0], 3, [torch.Generator().manual_seed(77)])
    s4, sb4 = model_cap2.sample_step(z, b, [cond_no_action], [0.0], 4, [torch.Generator().manual_seed(77)])
    torch.testing.assert_close(s3, s4, rtol=0, atol=0)
    torch.testing.assert_close(sb3, sb4, rtol=0, atol=0)

    # rollout_member matches model_none for leads 1..2 and diverges for leads >= 3.
    rz_cap, rb_cap = model_cap2.rollout_member(z[0], b[0], cond_no_action, 0.0, 5, seed=9100)
    rz_none, rb_none = model_none.rollout_member(z[0], b[0], cond_no_action, 0.0, 5, seed=9100)
    torch.testing.assert_close(rz_cap[:2], rz_none[:2], rtol=0, atol=0)
    torch.testing.assert_close(rb_cap[:2], rb_none[:2], rtol=0, atol=0)
    assert not torch.equal(rz_cap[2:], rz_none[2:])


def test_history_clock_cap_save_load_roundtrip_and_train_routing(tmp_path, monkeypatch):
    torch.manual_seed(42)
    z = torch.randn(4, 8, 1, 2, 2)
    b = torch.rand(4, 6) + 0.5
    cond = {"dt_phys_s": 0.05, "dt_ctu": 0.1}

    # 1. Roundtrip with history_clock_cap=None omits config key.
    model_none = FlowMatchingForecaster(8, width=12, num_heads=2, candidate_conditions=True, history_clock_cap=None)
    p_none = tmp_path / "cap_none.pt"
    meta = {"ode_steps": 4, "source_sigma": 0.05, "member_seeds": [9100]}
    save_flow_matching(model_none, p_none, meta)
    raw_none = torch.load(p_none, map_location="cpu", weights_only=True)
    assert "history_clock_cap" not in raw_none["config"]
    restored_none, _ = load_flow_matching(p_none)
    assert restored_none.history_clock_cap is None

    # 2. Roundtrip with history_clock_cap=2 persists and replays identically.
    model_cap2 = FlowMatchingForecaster(8, width=12, num_heads=2, candidate_conditions=True, history_clock_cap=2)
    p_cap2 = tmp_path / "cap_2.pt"
    save_flow_matching(model_cap2, p_cap2, meta)
    raw_cap2 = torch.load(p_cap2, map_location="cpu", weights_only=True)
    assert raw_cap2["config"]["history_clock_cap"] == 2
    restored_cap2, _ = load_flow_matching(p_cap2)
    assert restored_cap2.history_clock_cap == 2
    rz1, rb1 = model_cap2.rollout_member(z, b, cond, 0.0, 5, seed=MEMBER_SEEDS[0])
    rz2, rb2 = restored_cap2.rollout_member(z, b, cond, 0.0, 5, seed=MEMBER_SEEDS[0])
    torch.testing.assert_close(rz1, rz2, rtol=0, atol=0)
    torch.testing.assert_close(rb1, rb2, rtol=0, atol=0)

    # 3. train_flow_matching forwards history_clock_cap and preserves _two_step_loss routing.
    row = {
        "split": "train",
        "frames": [{"split": "train"}] * 9,
        "z_clean": torch.randn(9, 8, 1, 2, 2),
        "b": torch.rand(9, 6) + 0.3,
        "conditions": cond,
        "time_physical_s": [i * 0.05 for i in range(9)],
    }
    two_step_calls = []
    orig_two_step = _two_step_loss

    def spy_two_step(*args, **kwargs):
        two_step_calls.append(True)
        return orig_two_step(*args, **kwargs)

    monkeypatch.setattr(fm_train_mod, "_two_step_loss", spy_two_step)
    trained, _ = train_flow_matching(
        [row],
        device="cpu",
        epochs=1,
        width=12,
        num_heads=2,
        candidate_conditions=True,
        history_clock_cap=3,
    )
    assert len(two_step_calls) > 0
    assert trained.history_clock_cap == 3

    with pytest.raises(ValueError, match="history_clock_cap"):
        train_flow_matching([row], device="cpu", epochs=1, width=12, num_heads=2, history_clock_cap=0)


def test_clock_hook_does_not_override_explicit_history_clock_cap():
    torch.manual_seed(55)
    dt_ctu = 0.125
    z = torch.randn(1, 8, 8, 1, 2, 2)
    b = torch.rand(1, 8, 6) + 0.5
    cond = [{"dt_phys_s": 0.05, "dt_ctu": dt_ctu}]
    target = torch.randn(1, 4, 1, 2, 2)
    fluid = torch.ones((1, 1, 2, 2), dtype=torch.bool)

    model_cap3 = FlowMatchingForecaster(8, width=12, num_heads=2, candidate_conditions=True, history_clock_cap=3)
    seen_ms = []
    with model_cap3.history_clock.register_forward_hook(lambda _m, args, _o: seen_ms.append(args[0].detach().clone())):
        _multi_step_loss(
            model_cap3, z, b, cond, [0.0], 4, torch.Generator().manual_seed(5),
            rollout_steps=4, context_noise=0.0, clock_cap=True,
        )
    assert len(seen_ms) == 4
    torch.testing.assert_close(seen_ms[2].flatten(), torch.arange(-1, 3, dtype=torch.float32) * dt_ctu)
    torch.testing.assert_close(seen_ms[3].flatten(), torch.arange(-1, 3, dtype=torch.float32) * dt_ctu)

    seen_ro = []
    with model_cap3.history_clock.register_forward_hook(lambda _m, args, _o: seen_ro.append(args[0].detach().clone())):
        rollout_objective(
            model_cap3, z, b, cond, [0.0], 4,
            torch.Generator().manual_seed(5), torch.Generator().manual_seed(6),
            arm="B", target_si=target, fluid_mask=fluid,
            decode_si=lambda zp, bp: zp[:, :4] + bp[:, :4, None, None, None],
        )
    assert len(seen_ro) == 4
    torch.testing.assert_close(seen_ro[2].flatten(), torch.arange(-1, 3, dtype=torch.float32) * dt_ctu)
    torch.testing.assert_close(seen_ro[3].flatten(), torch.arange(-1, 3, dtype=torch.float32) * dt_ctu)


def test_rollout_objective_physical_weight_scaling_and_validation():
    torch.manual_seed(91)
    model = FlowMatchingForecaster(8, width=12, num_heads=2, candidate_conditions=True, history_clock_cap=2)
    z = torch.randn(1, 8, 8, 1, 2, 2)
    b = torch.rand(1, 8, 6) + 0.5
    cond = [{"dt_phys_s": 0.05, "dt_ctu": 0.125}]
    target = torch.randn(1, 4, 1, 2, 2)
    fluid = torch.ones((1, 1, 2, 2), dtype=torch.bool)
    decode = lambda zp, bp: zp[:, :4] + bp[:, :4, None, None, None]

    def run(pw):
        return rollout_objective(
            model, z, b, cond, [0.0], 4,
            torch.Generator().manual_seed(11), torch.Generator().manual_seed(12),
            arm="B", target_si=target, fluid_mask=fluid, decode_si=decode,
            supervised_leads=(1, 2, 3, 4), physical_weight=pw,
        )

    out_1 = run(1.0)
    out_005 = run(0.05)
    out_0 = run(0.0)

    for obj in (out_005, out_0):
        torch.testing.assert_close(obj.physical, out_1.physical, rtol=0, atol=0)
        torch.testing.assert_close(obj.velocity_mse, out_1.velocity_mse, rtol=0, atol=0)
        torch.testing.assert_close(obj.pressure_mse, out_1.pressure_mse, rtol=0, atol=0)
        torch.testing.assert_close(obj.cfm, out_1.cfm, rtol=0, atol=0)
        torch.testing.assert_close(obj.background, out_1.background, rtol=0, atol=0)

    base = out_1.cfm.mean() + out_1.background.mean()
    torch.testing.assert_close(out_1.total, base + out_1.physical)
    torch.testing.assert_close(out_005.total, base + 0.05 * out_005.physical)
    torch.testing.assert_close(out_0.total, base)

    for bad_pw in (-0.1, float("nan"), float("inf"), float("-inf"), True, False):
        with pytest.raises(ValueError, match="physical_weight"):
            rollout_objective(
                model, z, b, cond, [0.0], 2,
                torch.Generator().manual_seed(1), torch.Generator().manual_seed(2),
                arm="A", physical_weight=bad_pw,
            )
