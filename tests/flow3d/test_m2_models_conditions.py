import math

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from flow3d.models.conditions import ConditionEncoder, _action, _anti_shortcut_physics, _numeric
from flow3d.models.dynamics import CleanQueryModeRes
from flow3d.models.flow_matching import FlowMatchingForecaster


def _accumulated_f32_times(t0: float, dt: float, count: int) -> list[float]:
    times = []
    cur = np.float32(t0)
    step = np.float32(dt)
    for _ in range(count):
        times.append(float(cur))
        cur = np.float32(cur + step)
    return times


@pytest.mark.parametrize(("dt", "count"), [(0.005, 2001), (0.06, 1001)])
def test_action_lookup_handles_float32_accumulated_time_axes_without_drops(dt, count):
    times = _accumulated_f32_times(0.0, dt, count)
    schedule = [float(i + 1) for i in range(count)]
    row = {
        "dt_phys_s": dt,
        "known_mask": {"action_schedule": True, "dt_phys_s": True},
        "valid_mask": {"action_schedule": True, "dt_phys_s": True},
        "action_schedule": schedule,
        "extra_metadata": {
            "exogenous": True,
            "action_channel": "inlet",
            "action_unit": "m/s",
            "action_known_at_time_s": 0.0,
            "action_times_s": times,
        },
    }
    for idx in range(count):
        target = idx * dt
        feat = _action(row, 0.0, target, structured_actions=False)
        assert feat[0] == 1.0, f"dropped on-grid timestamp at idx={idx}, target={target}"
        assert feat[1] == float(schedule[idx])

    off_grid_row = {
        "known_mask": {"action_schedule": True},
        "valid_mask": {"action_schedule": True},
        "action_schedule": [10.0, 20.0, 30.0],
        "extra_metadata": {
            "exogenous": True,
            "action_channel": "inlet",
            "action_unit": "m/s",
            "action_known_at_time_s": 1.0,
            "action_times_s": [2.0, 3.0, 4.0],
        },
    }
    assert _action(off_grid_row, 1.0, 2.7, structured_actions=False) == [0.0] * 18
    assert _action(off_grid_row, 1.0, 5.0, structured_actions=False) == [0.0] * 18


def test_condition_encoder_anti_shortcut_widths_safe_zero_and_regime_dropout():
    enc_default = ConditionEncoder(dim=12)
    assert [layer.in_features for layer in enc_default.projections] == [3, 8, 4, 18, 16]

    enc_anti = ConditionEncoder(dim=12, anti_shortcut=True, history_regime_dropout=0.25)
    assert [layer.in_features for layer in enc_anti.projections] == [3, 6, 4, 18, 16]

    enc_anti_cand = ConditionEncoder(dim=12, candidate_conditions=True, structured_actions=True, anti_shortcut=True)
    assert [layer.in_features for layer in enc_anti_cand.projections] == [513, 26, 4, 25, 16]

    with pytest.raises(ValueError, match="history_regime_dropout"):
        ConditionEncoder(dim=12, history_regime_dropout=-0.1)
    with pytest.raises(ValueError, match="history_regime_dropout"):
        ConditionEncoder(dim=12, history_regime_dropout=1.0)

    assert _anti_shortcut_physics({}) == [0.0] * 6
    quiescent = {"u0_m_s": 0.0, "reynolds_number": 0.0}
    assert _numeric(quiescent, "reynolds_number", math.log10) == [0.0, 0.0]
    assert _anti_shortcut_physics(quiescent) == [1.0, 0.0, 0.0, 0.0, 0.0, 1.0]
    masked_u0_zero_re = {"u0_m_s": 0.0, "reynolds_number": 0.0, "known_mask": {"u0_m_s": False}}
    with pytest.raises(ValueError, match="reynolds_number"):
        _numeric(masked_u0_zero_re, "reynolds_number", math.log10)
    with pytest.raises(ValueError, match="reynolds_number"):
        _anti_shortcut_physics(masked_u0_zero_re)

    flow = {"reynolds_number": 100_000.0, "u0_m_s": 0.5, "dt_phys_s": 0.06, "diameter_m": 0.3}
    assert _anti_shortcut_physics(flow) == pytest.approx([1.0, 0.0, 1.0, 0.1, -1.0, 0.0])

    z = torch.randn(2, 4, 4, 1, 2, 2)
    b = torch.rand(2, 4, 6) + 0.5
    tokens_empty = enc_anti([{}, quiescent], z, b, origin_times_s=[0.0, 0.0], target_times_s=[0.1, 0.1])
    assert torch.isfinite(tokens_empty).all()

    mask = torch.tensor([True, False])
    base = enc_anti.eval()([flow, flow], z, b, origin_times_s=[0.0, 0.0], target_times_s=[0.1, 0.1])
    dropped = enc_anti.eval()(
        [flow, flow], z, b, origin_times_s=[0.0, 0.0], target_times_s=[0.1, 0.1], regime_drop_mask=mask
    )
    torch.testing.assert_close(dropped[:, :4], base[:, :4])
    torch.testing.assert_close(dropped[1, 4], base[1, 4])
    zero_regime = enc_anti.projections[4](torch.zeros(16))
    torch.testing.assert_close(dropped[0, 4], zero_regime)

    with pytest.raises(ValueError, match="regime_drop_mask"):
        enc_anti([flow, flow], z, b, origin_times_s=[0.0, 0.0], target_times_s=[0.1, 0.1],
                 regime_drop_mask=torch.tensor([True]))

    # In train mode with history_regime_dropout > 0, regime slot drops stochastically; in eval mode, never drops.
    torch.manual_seed(0)
    enc_drop = ConditionEncoder(dim=12, anti_shortcut=True, history_regime_dropout=0.5)
    enc_drop.eval()
    eval_tok = enc_drop([flow] * 8, z[:1].expand(8, -1, -1, -1, -1, -1), b[:1].expand(8, -1, -1),
                        origin_times_s=[0.0] * 8, target_times_s=[0.1] * 8)
    assert torch.allclose(eval_tok[:, 4], eval_tok[:1, 4].expand(8, -1))
    enc_drop.train()
    train_tok = enc_drop([flow] * 8, z[:1].expand(8, -1, -1, -1, -1, -1), b[:1].expand(8, -1, -1),
                         origin_times_s=[0.0] * 8, target_times_s=[0.1] * 8)
    zero_reg = enc_drop.projections[4](torch.zeros(16))
    is_dropped = torch.isclose(train_tok[:, 4], zero_reg[None, :], atol=1e-6).all(dim=-1)
    assert is_dropped.any() and (~is_dropped).any()


def test_clean_query_dt_normalized_momentum_streamwise_conv_and_b_delta():
    torch.manual_seed(7)
    legacy = CleanQueryModeRes(channels=6, history_length=4, width=12, num_heads=3)
    assert not hasattr(legacy, "stream_conv")
    assert not hasattr(legacy, "momentum_logit")
    assert not hasattr(legacy, "delta_b_proj")

    with pytest.raises(ValueError, match="damping_alpha"):
        CleanQueryModeRes(channels=6, history_length=4, width=12, num_heads=3,
                          dt_normalized_momentum=True, damping_alpha=1.0)

    model = CleanQueryModeRes(
        channels=6,
        history_length=4,
        width=12,
        num_heads=3,
        dt_normalized_momentum=True,
        damping_alpha=0.5,
        streamwise_conv=True,
        b_conditioned_delta=True,
    )
    z = torch.zeros(1, 4, 6, 1, 2, 4)
    z[:, 2] = 1.0
    z[:, 3] = 3.0
    b = torch.ones(1, 4, 6)
    cond = torch.zeros(1, 5, 256)
    dt = torch.tensor([0.2])

    # Under zero latent rate, increment is damped by sigmoid(momentum_logit)=0.5 and scales with dt/dt_prev.
    pred_same_dt, next_b = model(z, b, cond, dt)
    torch.testing.assert_close(pred_same_dt, torch.full_like(pred_same_dt, 3.0 + 0.5 * 2.0))
    torch.testing.assert_close(next_b, b[:, -1])

    pred_double_dt, _ = model(z, b, cond, dt * 2.0, dt_prev_ctu=dt)
    torch.testing.assert_close(pred_double_dt, torch.full_like(pred_double_dt, 3.0 + 0.5 * 2.0 * 2.0))

    # Multi-step zero-rate rollout decays geometrically instead of exploding linearly.
    cur_z, cur_b = z.clone(), b.clone()
    deltas = []
    for _ in range(3):
        nz, nb = model(cur_z, cur_b, cond, dt)
        deltas.append(float((nz - cur_z[:, -1]).detach().mean()))
        cur_z = torch.cat((cur_z[:, 1:], nz[:, None]), dim=1)
        cur_b = torch.cat((cur_b[:, 1:], nb[:, None]), dim=1)
    assert deltas == pytest.approx([1.0, 0.5, 0.25])

    # Streamwise conv mixes X-axis neighbors before frame_slots concatenation, even with spatial/temporal attn disabled.
    with torch.no_grad():
        model.stream_pw.weight.normal_(std=0.2)
        model.stream_pw.bias.zero_()
        model.spatial.proj.weight.zero_()
        model.spatial.proj.bias.zero_()
        model.spatial.mlp[-2].weight.zero_()
        model.spatial.mlp[-2].bias.zero_()
        model.temporal_out.weight.zero_()
        model.temporal_out.bias.zero_()
    x_perturbed = torch.zeros(1, 2, 6, 1, 2, 4, requires_grad=True)
    # Perturb neighbor x=2 and observe clean_tokens at x=1 via stream_conv before attention/frame_slots.
    tokens = model.clean_tokens(x_perturbed, frame_slots=torch.zeros(1, 2, 5, 12))
    assert tokens.shape == (1, 2, 1 * 2 * 4 + 5, 12)
    # Gradient from spatial token x=1 (index 1 in Z*Y*X) to input x=2 (index 2) is nonzero, while x=3 (distance 2) is 0.
    grad_x = torch.autograd.grad(tokens[0, 1, 1].sum(), x_perturbed)[0]
    assert grad_x[0, 1, :, 0, 0, 2].abs().sum() > 0
    assert grad_x[0, 1, :, 0, 0, 3].abs().sum() == 0

    # b_conditioned_delta shares compute_delta_b_norm & compute_rate.
    with torch.no_grad():
        model.delta_b_proj.weight.normal_(std=0.5)
        model.latent_rate[-1].weight.normal_(std=0.2)
    b_shifted = b[:, -1].clone()
    b_shifted[:, 0] += 1.5
    b_shifted[:, 4] *= 2.0
    delta_b = model.compute_delta_b_norm(b, b_shifted)
    assert delta_b.shape == (1, 6)
    torch.testing.assert_close(delta_b[:, 0], torch.tensor([1.5]))
    torch.testing.assert_close(delta_b[:, 4], torch.tensor([math.log(2.0)]))
    query = torch.randn(1, 8, 12)
    r0 = model.compute_rate(query, (1, 2, 4), delta_b_norm=torch.zeros(1, 6))
    r1 = model.compute_rate(query, (1, 2, 4), delta_b_norm=delta_b)
    assert not torch.allclose(r0, r1)


def test_flow_matching_m2_flags_prefix_consistent_dropout_and_shared_rate():
    with pytest.raises(ValueError, match="history_secant"):
        FlowMatchingForecaster(8, width=12, num_heads=2, dt_normalized_momentum=True, history_secant=False)

    torch.manual_seed(11)
    model = FlowMatchingForecaster(
        8,
        history_length=4,
        width=12,
        num_heads=2,
        candidate_conditions=True,
        structured_actions=True,
        history_secant=True,
        dt_normalized_momentum=True,
        damping_alpha=0.5,
        streamwise_conv=True,
        b_conditioned_delta=True,
        anti_shortcut=True,
        history_regime_dropout=0.5,
    )
    with torch.no_grad():
        model.dynamics.stream_pw.weight.fill_(0.05)
        model.dynamics.delta_b_proj.weight.fill_(0.1)
        model.dynamics.background_rate[-1].weight.fill_(0.05)
        model.dynamics.latent_rate[-1].weight.fill_(0.05)

    z = torch.randn(2, 4, 8, 1, 2, 3)
    b = torch.rand(2, 4, 6) + 0.5
    conds = [
        {"reynolds_number": 40_000.0, "u0_m_s": 0.2, "dt_phys_s": 0.15, "dt_ctu": 0.1},
        {"reynolds_number": 500_000.0, "u0_m_s": 2.0, "dt_phys_s": 0.015, "dt_ctu": 0.1},
    ]
    ctx = model.context(
        z, b, conds, [1.0, 2.0], 2,
        regime_drop_mask=torch.tensor([True, False]),
        dt_prev_ctu=torch.tensor([0.05, 0.1]),
    )
    assert ctx.delta_b_norm is not None and ctx.delta_b_norm.shape == (2, 6)
    expected_inc_0 = 0.5 * (0.1 / 0.05) * (z[0, -1] - z[0, -2])
    expected_inc_1 = 0.5 * (0.1 / 0.1) * (z[1, -1] - z[1, -2])
    torch.testing.assert_close(ctx.last_increment[0], expected_inc_0)
    torch.testing.assert_close(ctx.last_increment[1], expected_inc_1)

    state = (ctx.last + 0.02 * torch.randn_like(ctx.last)).requires_grad_(True)
    tau = torch.tensor([0.25, 0.75], requires_grad=True)
    vel = model.velocity(ctx, state, tau)
    assert vel.shape == ctx.last.shape and torch.isfinite(vel).all()
    vel.square().sum().backward()
    assert model.dynamics.stream_conv.weight.grad.abs().sum() > 0
    assert model.dynamics.delta_b_proj.weight.grad.abs().sum() > 0
