"""Long-history condition, target indexing and recursive forecast checks for Stage 2."""

import pytest

torch = pytest.importorskip("torch")

from flow3d.models.flow_matching import FlowMatchingForecaster
from flow3d.training.flow_matching import load_flow_matching, save_flow_matching
import flow3d.training.rollout_objective as rollout


def test_long_history_conditions_match_each_causal_prefix():
    torch.manual_seed(37)
    model = FlowMatchingForecaster(4, history_length=32, width=8, num_heads=2, candidate_conditions=True)
    z = torch.randn(2, 32, 4, 1, 2, 1, requires_grad=True)
    b = torch.randn(2, 32, 6, requires_grad=True)
    conditions = [{"dt_phys_s": 0.05, "dt_ctu": 0.125}, {"dt_phys_s": 0.2, "dt_ctu": 0.5}]
    kw = dict(origin_times_s=[2.0, 3.0], target_times_s=[2.05, 3.2],
              regime_drop_mask=torch.tensor([False, True]))
    together = model.conditions(conditions, z, b, **kw, all_prefixes=True)
    reference = torch.stack([model.conditions(conditions, z[:, :n], b[:, :n], **kw)
                             for n in range(1, 33)], dim=1)
    torch.testing.assert_close(together, reference)
    # A mid-history frame's tokens cannot depend on observations made after that frame.
    z_grad, b_grad = torch.autograd.grad(together[:, 15].sum(), (z, b))
    assert z_grad[:, :16].count_nonzero() and b_grad[:, :16].count_nonzero()
    assert not z_grad[:, 16:].count_nonzero() and not b_grad[:, 16:].count_nonzero()


def test_long_history_native_clock_labels_fifo_and_reload(monkeypatch, tmp_path):
    torch.manual_seed(41)
    model = FlowMatchingForecaster(4, history_length=32, width=8, num_heads=2, candidate_conditions=True)
    z = torch.randn(1, 35, 4, 1, 1, 1)
    b = torch.rand(1, 35, 6) + 1
    condition = {"dt_phys_s": 0.05, "dt_ctu": 0.125}
    captured, clocks, targets = [], [], []
    context, bridge = model.context, rollout.straight_bridge

    def record_context(hz, hb, conditions, times, lead, **kwargs):
        captured.append((hz.detach().clone(), hb.detach().clone()))
        return context(hz, hb, conditions, times, lead, **kwargs)

    def record_bridge(source, target, tau):
        targets.append(target)
        return bridge(source, target, tau)

    monkeypatch.setattr(model, "context", record_context)
    monkeypatch.setattr(rollout, "straight_bridge", record_bridge)
    with model.history_clock.register_forward_pre_hook(lambda _, args: clocks.append(args[0].detach().clone())):
        out = rollout.rollout_objective(
            model, z, b, [condition], [2.0], 3, torch.Generator().manual_seed(3),
            torch.Generator().manual_seed(4), arm="A", supervised_leads=[1, 2, 3],
            clock_cap=False, refresh_after=[2], trace=True,
        )
    for lead, (target, clock) in enumerate(zip(targets, clocks, strict=True), start=1):
        torch.testing.assert_close(clock.flatten(), torch.arange(lead - 32, lead) * 0.125)
        torch.testing.assert_close(target, z[:, 31 + lead])
    for i, truth in enumerate((z, b)):
        torch.testing.assert_close(captured[0][i], truth[:, :32])
        torch.testing.assert_close(captured[1][i][:, :-1], truth[:, 1:32])
        torch.testing.assert_close(captured[1][i][:, -1], out.states[0][i])
        torch.testing.assert_close(captured[2][i], truth[:, 2:34])
    su, sp = b[:, 31, 4:].unbind(-1)
    units = torch.stack((su, su, su, sp, su, sp), dim=-1)
    errors = [((bp - b[:, 32 + i]) / units).square().mean() for i, (_, bp) in enumerate(out.states)]
    torch.testing.assert_close(out.background, torch.stack(errors))
    assert torch.isfinite(out.total)
    out.total.backward()
    assert torch.isfinite(model.dynamics.time_pos.grad).all()

    path = tmp_path / "long.pt"
    save_flow_matching(model, path, {"ode_steps": 4, "source_sigma": 0.05, "member_seeds": [5]})
    restored, _ = load_flow_matching(path)
    assert restored.history_length == 32 and restored.history_clock_cap is None
    forecast = (z[0, :32], b[0, :32], condition, 2.0, 3)
    for before, after in zip(model.rollout_member(*forecast, seed=5),
                             restored.rollout_member(*forecast, seed=5), strict=True):
        torch.testing.assert_close(before, after, rtol=0, atol=0)
