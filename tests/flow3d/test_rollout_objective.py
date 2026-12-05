"""Regression checks for the frozen-codec rollout design on small CPU tensors."""
import pytest

torch = pytest.importorskip("torch")

from flow3d.models.flow_matching import FlowMatchingForecaster
from flow3d.training.rollout_objective import rollout_objective


@pytest.mark.parametrize("horizon", [2, 4])
def test_only_cross_step_credit_differs_between_physical_arms(horizon):
    torch.manual_seed(14)
    model = FlowMatchingForecaster(8, width=12, num_heads=2, candidate_conditions=True)
    z = torch.randn(1, 4 + horizon, 8, 1, 2, 2)
    b = torch.rand(1, 4 + horizon, 6) + 1
    target = torch.randn(1, 4, 1, 2, 2)
    conditions = [{"dt_phys_s": .05, "dt_ctu": .125}]
    results = {}
    for arm in ("B", "C"):
        result = rollout_objective(
            model, z, b, conditions, [0.], horizon,
            torch.Generator().manual_seed(3), torch.Generator().manual_seed(4),
            arm=arm, target_si=target, fluid_mask=torch.ones_like(target[:, 0]),
            decode_si=lambda zp, bp: zp[:, :4] + bp[:, :4, None, None, None], trace=True,
        )
        results[arm] = result
        history = [node for pair in result.states[:-1] for node in pair]
        gradients = torch.autograd.grad(result.physical, history, allow_unused=True)
        if arm == "B":
            assert all(g is None for g in gradients)
        else:
            assert all(g is not None and torch.isfinite(g).all() and g.norm() > 0 for g in gradients)
    for name in ("total", "cfm", "background", "physical"):
        torch.testing.assert_close(getattr(results["B"], name), getattr(results["C"], name), rtol=0, atol=0)


def test_live_encoder_history_receives_terminal_loss_and_targets_stay_frozen():
    torch.manual_seed(37)
    model = FlowMatchingForecaster(8, width=12, num_heads=2, candidate_conditions=True)
    z = torch.randn(1, 8, 8, 1, 2, 2, requires_grad=True)
    b = (torch.rand(1, 8, 6) + 1).requires_grad_()
    physical = torch.randn(1, 4, 1, 2, 2, requires_grad=True)
    observed = z[:, :4].detach().clone().requires_grad_()

    def run(history):
        return rollout_objective(
            model, z, b, [{"dt_phys_s": .05, "dt_ctu": .125}], [0.], 4,
            torch.Generator().manual_seed(9), torch.Generator().manual_seed(10),
            arm="C", decode_si=lambda zp, bp: zp[:, :4] + bp[:, :4, None, None, None],
            target_si=physical, fluid_mask=torch.ones_like(physical[:, 0]),
            observed_history_z=history,
        )

    frozen = run(None)
    live = run(observed)
    torch.testing.assert_close(live.total, frozen.total, atol=0, rtol=0)
    endpoint_grad, = torch.autograd.grad(live.physical, observed, retain_graph=True)
    assert torch.isfinite(endpoint_grad).all() and endpoint_grad.norm() > 0
    assert torch.autograd.grad(live.total, (z, b, physical), allow_unused=True) == (None, None, None)
    with pytest.raises(ValueError, match="history"):
        run(observed[:, :3])


def test_future_labels_do_not_enter_free_rollout_or_advance_capped_history_clock(monkeypatch):
    torch.manual_seed(23)
    model = FlowMatchingForecaster(8, width=12, num_heads=2, candidate_conditions=True)
    z = torch.randn(1, 8, 8, 1, 2, 2)
    b = torch.rand(1, 8, 6) + 1
    target = torch.randn(1, 4, 1, 2, 2)
    conditions = [{"dt_phys_s": .05, "dt_ctu": .125}]
    external_leads, internal_clock = [], []
    original_context = model.context

    def context(hz, hb, known, times, lead, **kwargs):
        external_leads.append(lead)
        return original_context(hz, hb, known, times, lead, **kwargs)

    monkeypatch.setattr(model, "context", context)

    def record_clock(module, args, result):
        internal_clock.append(args[0].clone())

    def run(latents, background, si):
        return rollout_objective(
            model, latents, background, conditions, [1.], 4,
            torch.Generator().manual_seed(992), torch.Generator().manual_seed(993),
            arm="C", target_si=si, fluid_mask=torch.ones_like(si[:, 0], dtype=torch.bool),
            decode_si=lambda zp, bp: zp[:, :4] + bp[:, :4, None, None, None], trace=True,
        )

    with model.history_clock.register_forward_hook(record_clock):
        original = run(z, b, target)
        z2, b2 = z.clone(), b.clone()
        z2[:, 4:] += 20
        b2[:, 4:] += 5
        perturbed = run(z2, b2, target + 50)

    assert external_leads == [1, 2, 3, 4] * 2
    for lead, clock in zip(external_leads, internal_clock, strict=True):
        end = min(lead, 2)
        torch.testing.assert_close(clock.flatten(), torch.arange(end - 4, end) * .125)
    assert len(original.states) == len(perturbed.states) == 4
    for pair, other in zip(original.states, perturbed.states, strict=True):
        for state, changed in zip(pair, other, strict=True):
            torch.testing.assert_close(state, changed, rtol=0, atol=0)
    assert not torch.equal(original.cfm, perturbed.cfm)
    assert not torch.equal(original.background, perturbed.background)
    assert not torch.equal(original.physical, perturbed.physical)


def test_physical_endpoint_uses_origin_scales_and_weights_windows_equally():
    torch.manual_seed(27)
    model = FlowMatchingForecaster(8, width=12, num_heads=2, candidate_conditions=True)
    z = torch.randn(2, 6, 8, 1, 2, 2)
    b = torch.rand(2, 6, 6) + 1
    b[:, 3, 4:] = torch.tensor([[2., 4.], [4., 2.]])
    fluid = torch.tensor([[[[True, False], [False, False]]], [[[True, True], [True, False]]]])
    target = torch.zeros(2, 4, 1, 2, 2)
    target[:, :3] = 4
    target[:, 3] = 8
    target.masked_fill_(~fluid[:, None], 10000.)
    cond = [{"dt_phys_s": .05, "dt_ctu": .1}] * 2
    out = rollout_objective(
        model, z, b, cond, [0., 0.], 2, torch.Generator().manual_seed(11),
        torch.Generator().manual_seed(12), arm="B", target_si=target, fluid_mask=fluid,
        decode_si=lambda zp, bp: zp[:, :4] * 0,
    )
    # Equal weight for the two windows even though one contains three times as many fluid cells.
    torch.testing.assert_close(out.velocity_mse, torch.tensor((4. + 1.) / 2))
    torch.testing.assert_close(out.pressure_mse, torch.tensor((4. + 16.) / 2))
    torch.testing.assert_close(out.physical, (out.velocity_mse + out.pressure_mse) / 2)
    torch.testing.assert_close(out.total, out.cfm.mean() + out.background.mean() + out.physical)


def test_history_secant_switch_applies_to_bridge_and_euler_and_survives_reload(monkeypatch, tmp_path):
    from flow3d.training.flow_matching import load_flow_matching, save_flow_matching

    torch.manual_seed(71)
    model = FlowMatchingForecaster(8, width=12, num_heads=2, candidate_conditions=True)
    z = torch.randn(1, 6, 8, 1, 2, 2)
    b = torch.rand(1, 6, 6) + 1
    cond = [{"dt_phys_s": .05, "dt_ctu": .125}]
    target = torch.randn(1, 4, 1, 2, 2)
    calls = []
    velocity = model.velocity

    def record(ctx, state, tau):
        calls.append(ctx.last_increment.detach().clone())
        return velocity(ctx, state, tau)

    monkeypatch.setattr(model, "velocity", record)
    def loss():
        return rollout_objective(
            model, z, b, cond, [0.], 2, torch.Generator().manual_seed(3), torch.Generator().manual_seed(4),
            arm="B", target_si=target, fluid_mask=torch.ones_like(target[:, 0]),
            decode_si=lambda zp, bp: zp[:, :4] + bp[:, :4, None, None, None], trace=True,
        )
    on = loss()
    assert len(calls) == 10 and all(torch.count_nonzero(x) for x in calls)
    for x in calls[:5]:
        torch.testing.assert_close(x, z[:, 3] - z[:, 2])
    for x in calls[5:]:
        torch.testing.assert_close(x, on.states[0][0] - z[:, 3])
    calls.clear()
    model.history_secant = False
    off = loss()
    assert len(calls) == 10 and all(torch.count_nonzero(x) == 0 for x in calls)
    assert not torch.equal(on.states[0][0], off.states[0][0])
    torch.testing.assert_close(on.states[0][1], off.states[0][1], rtol=0, atol=0)
    path = tmp_path / "secant_off.pt"
    save_flow_matching(model, path, {"ode_steps": 4, "source_sigma": .05, "member_seeds": [3]})
    restored, _ = load_flow_matching(path)
    assert restored.history_secant is False
    ctx = restored.context(z[:, :4], b[:, :4], cond, [0.], 1)
    assert torch.count_nonzero(ctx.last_increment) == 0


def test_paired_eight_step_rollout_changes_only_the_history_after_step_four(monkeypatch):
    torch.manual_seed(51)
    model = FlowMatchingForecaster(8, width=12, num_heads=2, candidate_conditions=True)
    z = torch.randn(1, 12, 8, 1, 2, 2)
    b = torch.rand(1, 12, 6) + 1
    fields = [torch.randn(1, 4, 1, 2, 2) for _ in range(2)]
    captured = []
    context = model.context

    def capture(hz, hb, conditions, times, lead, **kwargs):
        captured.append((hz.detach().clone(), hb.detach().clone()))
        return context(hz, hb, conditions, times, lead, **kwargs)

    monkeypatch.setattr(model, "context", capture)

    def run(resets):
        captured.clear()
        decoded = []

        def decode(zp, bp):
            decoded.append(zp)
            return zp[:, :4] + bp[:, :4, None, None, None]

        loss = rollout_objective(
            model, z, b, [{"dt_phys_s": .05, "dt_ctu": .1}], [1.], 8,
            torch.Generator().manual_seed(6), torch.Generator().manual_seed(7),
            arm="B", supervised_leads=range(1, 9), target_si=fields[1],
            intermediate_si_targets={4: fields[0]}, refresh_after=resets,
            decode_si=decode, fluid_mask=torch.ones_like(fields[0][:, 0]), trace=True,
        )
        assert len(decoded) == 2
        grads = torch.autograd.grad(loss.physical, decoded)
        assert all(torch.isfinite(g).all() and g.norm() > 0 for g in grads)
        return list(captured), loss.states

    free, states = run(())
    reset, _ = run((4,))
    for before, other in zip(free[:4], reset[:4], strict=True):
        for lhs, rhs in zip(before, other, strict=True):
            torch.testing.assert_close(lhs, rhs, rtol=0, atol=0)
    for i, truth in enumerate((z, b)):
        torch.testing.assert_close(reset[4][i], truth[:, 4:8], rtol=0, atol=0)
        torch.testing.assert_close(free[4][i], torch.stack([pair[i] for pair in states[:4]], dim=1))
        assert not torch.equal(reset[4][i], free[4][i])
