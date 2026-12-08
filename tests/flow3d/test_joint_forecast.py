import pytest

torch = pytest.importorskip("torch")
from torch import nn

from flow3d.models.flow_matching import FlowMatchingForecaster
from flow3d.models.heads import PhysicalReadout3D
from flow3d.training.dynamics import ConditionedForecaster
from flow3d.training.joint_forecast import JointForecast, step_batch
from flow3d.training.re350k_stage2_ddp import DeterministicJointForecast


class TinyCodec(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = nn.Conv3d(4, 8, 1)
        self.decoder = nn.Conv3d(8, 4, 1)
        self.readout = PhysicalReadout3D()

    def encode(self, frames, geometry):
        return self.encoder(frames.flatten(0, 1)).unflatten(0, frames.shape[:2])

    def decode(self, latent, geometry, b):
        fields = self.decoder(latent.flatten(0, 1)).unflatten(0, latent.shape[:2])
        return {"phys_fields": self.readout(fields, b, geometry[:, :1])}


def test_joint_flow_supervision_and_four_step_forecast_share_a_label_free_rollout(monkeypatch):
    torch.manual_seed(37)
    dynamics = FlowMatchingForecaster(8, width=12, num_heads=2, spatiotemporal_depth=6, ode_steps=4)
    model = JointForecast(TinyCodec(), dynamics)
    history = torch.randn(1, 4, 4, 1, 2, 2)
    observed_b = torch.ones(1, 4, 6)
    future_b = torch.tensor([[[1., 2., 3., 4., .5, 1.5], [4., 5., 6., 7., .8, 2.]]])
    geometry = torch.ones(1, 2, 1, 2, 2)
    conditions = [{"dt_phys_s": .02, "dt_ctu": .092}]
    times = []
    timelines = []
    velocity = dynamics.velocity
    context = dynamics.context

    def record_time(ctx, state, tau):
        times.append(float(tau[0]))
        return velocity(ctx, state, tau)

    def record_history(z, *args, **kwargs):
        timelines.append(z.detach().clone())
        result = context(z, *args, **kwargs)
        assert result.next_b is None
        return result

    monkeypatch.setattr(dynamics, "velocity", record_time)
    monkeypatch.setattr(dynamics, "context", record_history)

    def forward(b, targets=None):
        return model(history, observed_b, b, geometry, conditions, [0.06], amp=False,
                     generator=torch.Generator().manual_seed(11), matching_targets=targets)

    forecast, matching = forward(future_b)
    assert matching is None
    assert times == [0.0, .25, .5, .75] * 2
    first_history, second_history = timelines
    torch.testing.assert_close(second_history[:, :3], first_history[:, 1:])
    first_latent = second_history[:, -1:]
    torch.testing.assert_close(forecast[:, :1], model.ae.decode(first_latent, geometry, future_b[:, :1])["phys_fields"])

    shifted_b = future_b.clone()
    shifted_b[:, :, 0] += 3
    shifted_forecast, _ = forward(shifted_b)
    difference = torch.zeros_like(forecast)
    difference[:, :, 0] = 3
    torch.testing.assert_close(shifted_forecast - forecast, difference)

    times.clear()
    targets = torch.randn_like(forecast, requires_grad=True)
    training_forecast, matching = forward(future_b, targets)
    assert len(times) == 10
    assert times[1:5] == times[6:] == [0.0, .25, .5, .75]
    assert 0 <= times[0] < 1 and 0 <= times[5] < 1
    torch.testing.assert_close(training_forecast, forecast)
    matching_grad = torch.autograd.grad(matching, dynamics.flow_time[0].weight, retain_graph=True)[0]
    assert torch.isfinite(matching_grad).all() and matching_grad.norm() > 0
    (training_forecast.square().mean() + matching).backward()
    assert targets.grad is None
    for parameter in (model.ae.encoder.weight, model.ae.decoder.weight, dynamics.flow_time[0].weight):
        assert parameter.grad is not None
        assert torch.isfinite(parameter.grad).all() and parameter.grad.norm() > 0


def test_latent_rate_h8_updates_from_h1_and_backpropagates_through_oracle_b_rollout():
    torch.manual_seed(42)
    dynamics = ConditionedForecaster(8, width=16, spatiotemporal_depth=2, update_rule="latent_rate")
    model = DeterministicJointForecast(TinyCodec(), dynamics, oracle_b_feedback=True)
    with torch.no_grad():
        dynamics.dynamics.latent_rate[-1].bias.fill_(2.0)
    fields = torch.randn(1, 12, 4, 1, 2, 2)
    background = torch.arange(72, dtype=torch.float32).view(1, 12, 6) / 50 + 0.5
    geometry = torch.ones(2, 1, 2, 2)
    states, backgrounds = [], []

    def capture(_module, inputs, outputs):
        backgrounds.append(inputs[1])
        states.append(outputs[0])

    hook = dynamics.dynamics.register_forward_hook(capture)
    try:
        errors, _, prediction, _, _ = step_batch(
            model, {"norm": fields, "b": background, "origin_s": torch.tensor([0.06])},
            geometry, {"dt_phys_s": .02, "dt_ctu": .5}, 4, device="cpu", amp=False,
        )
    finally:
        hook.remove()

    assert errors.shape == (1, 8, 2)
    assert prediction.shape == (1, 8, 4, 1, 2, 2)
    assert len(states) == len(backgrounds) == 8
    last = model.ae.encode(fields[:, :4], geometry[None])[:, -1]
    for lead, (state, history_b) in enumerate(zip(states, backgrounds, strict=True), start=1):
        torch.testing.assert_close(state, last + lead)
        torch.testing.assert_close(history_b, background[:, lead - 1:lead + 3])
    expected = model.ae.decode(torch.stack(states, dim=1), geometry[None], b=background[:, 4:])
    torch.testing.assert_close(prediction, expected["phys_fields"])

    first_latent_grad, = torch.autograd.grad(errors[:, -1].sum(), states[0], retain_graph=True)
    assert first_latent_grad.isfinite().all() and first_latent_grad.count_nonzero() > 0
    errors.mean(dim=(0, 1)).sum().backward()
    for parameter in (model.ae.encoder.weight, model.ae.decoder.weight, dynamics.dynamics.latent_rate[-1].weight):
        assert parameter.grad is not None
        assert parameter.grad.isfinite().all() and parameter.grad.count_nonzero() > 0


def test_direct_leads_share_history_and_only_use_future_b_for_readout():
    torch.manual_seed(42)
    dynamics = ConditionedForecaster(8, width=16, update_rule="direct_lead")
    model = DeterministicJointForecast(TinyCodec(), dynamics)
    with torch.no_grad():
        dynamics.dynamics.latent_rate[-1].weight.normal_(std=.1)
    fields = torch.randn(2, 6, 4, 1, 2, 2)
    background = torch.rand(2, 6, 6) + .5
    leads = torch.tensor([[2, 71], [8, 100]])
    geometry = torch.ones(2, 1, 2, 2)
    condition = {"dt_phys_s": .02, "dt_ctu": .1}
    history_calls = []
    hook = dynamics.dynamics.spatiotemporal_blocks[0].register_forward_hook(
        lambda *_: history_calls.append(1),
    )

    def forecast(norm, b, lead_steps):
        return step_batch(
            model, {"norm": norm, "b": b, "lead_steps": lead_steps, "origin_s": torch.tensor([.06, .08])},
            geometry, condition, 4, device="cpu", amp=False,
        )

    try:
        errors, _, both, target, _ = forecast(fields, background, leads)
    finally:
        hook.remove()
    assert history_calls == [1]
    assert errors.shape == (2, 2, 2) and both.shape == (2, 2, 4, 1, 2, 2)
    for column in range(2):
        index = [0, 1, 2, 3, 4 + column]
        _, _, single, expected_target, _ = forecast(fields[:, index], background[:, index], leads[:, column:column + 1])
        torch.testing.assert_close(single[:, 0], both[:, column])
        torch.testing.assert_close(expected_target[:, 0], target[:, column])

    shared_b = background.clone()
    shared_b[:, 5] = shared_b[:, 4]
    _, _, same_readout, _, _ = forecast(fields, shared_b, leads)
    assert (same_readout[:, 0] - same_readout[:, 1]).abs().max() > 1e-5

    shifted = background.clone()
    shifted[:, 4:, 0] += 2
    _, _, changed, _, _ = forecast(fields, shifted, leads)
    expected_shift = torch.zeros_like(both)
    expected_shift[:, :, 0] = 2
    torch.testing.assert_close(changed - both, expected_shift)

    errors.mean(dim=(0, 1)).sum().backward()
    for parameter in (model.ae.encoder.weight, model.ae.decoder.weight, dynamics.lead_embedding[0].weight):
        assert parameter.grad is not None and parameter.grad.count_nonzero() > 0
