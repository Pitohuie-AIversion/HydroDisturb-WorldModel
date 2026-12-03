"""Shared origins and causal, selectively detached supervision in the G22 Mode-Res pair."""
import importlib
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")


@pytest.fixture
def g22(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "scripts"))
    return importlib.import_module("train_g22_mode_res")


def test_exact_common_budget_and_native_issues(g22):
    segments = [{"split": "train", "frames": [{"split":"train", "time_idx": j+i} for i in range(50)]}
                for j in (1100, 1700)]
    plan = g22.common_schedule(segments)
    assert plan == g22.common_schedule(segments)
    for ep in plan["epochs"]:
        assert len(ep) == 45 and all(len(group) == 2 for group in ep)
        assert {tuple(r) for group in ep for r in group} == {
            (j, i, [1100,1700][j]+i+3) for j in (0,1) for i in range(45)}
    segments[0]["frames"][-1]["time_idx"] += 1
    with pytest.raises(ValueError, match="contiguous"):
        g22.common_schedule(segments)


def test_detached_terminal_gradient_and_future_cfd_is_not_model_input(g22):
    torch.manual_seed(8)
    model = g22.ConditionedForecaster(8, width=12, num_heads=2)
    z, b = torch.randn(1,6,8,1,2,2), torch.rand(1,6,6) + 1.
    conditions, times = [{"dt_ctu": .1, "dt_phys_s": .05}], [.2]
    noise = torch.zeros_like(z[:, :4])
    def run(lead, z, b):
        outputs, histories = [], []
        def save_output(module, args, out):
            outputs.append(out)
        def save_input(module, args):
            histories.append((args[0].detach().clone(), args[1].detach().clone()))
        h1 = model.dynamics.register_forward_hook(save_output)
        h2 = model.dynamics.register_forward_pre_hook(save_input)
        try:
            metrics = g22.endpoint_loss(model, z, b, conditions, times, lead, noise, mixed_precision=False)
        finally:
            h1.remove()
            h2.remove()
        return torch.stack(metrics), outputs, histories
    short, _, _ = run(1,z,b)
    terminal, feedback, histories = run(2,z,b)
    assert len(feedback) == 2
    for hist, pred in zip(histories[1], feedback[0], strict=True):
        torch.testing.assert_close(hist[:, -1], pred)
    grads = torch.autograd.grad(terminal.sum(), (*feedback[0], *feedback[1]), allow_unused=True, retain_graph=True)
    assert all(g is None or torch.count_nonzero(g) == 0 for g in grads[:2])
    assert all(torch.isfinite(g).all() and g.norm()>0 for g in grads[2:])
    terminal.sum().backward()
    assert model.dynamics.latent_rate[-1].weight.grad.norm() > 0
    assert model.dynamics.background_rate[-1].weight.grad.norm() > 0
    # Change only the first future target. It is supervised by the one-step arm,
    # and cannot enter the two-step arm's terminal target or its feedback history.
    altered_z, altered_b = z.clone(), b.clone()
    altered_z[:,4] += 4.
    altered_b[:,4] += 3.
    amended, _, amended_hist = run(2,altered_z,altered_b)
    torch.testing.assert_close(terminal, amended, atol=0, rtol=0)
    for old,new in zip(histories[1],amended_hist[1],strict=True):
        torch.testing.assert_close(old,new,atol=0,rtol=0)
    assert not torch.isclose(short,run(1,altered_z,altered_b)[0]).any()
    altered_z, altered_b = z.clone(), b.clone()
    altered_z[:,5] += 3.
    altered_b[:,5] += 2.
    assert not torch.isclose(terminal,run(2,altered_z,altered_b)[0]).any()
    torch.testing.assert_close(short,run(1,altered_z,altered_b)[0],atol=0,rtol=0)
