import math
from unittest.mock import patch

import pytest

torch = pytest.importorskip("torch")

from flow3d.models.dimensionless_predictor import (
    DimensionlessConditionedForecaster,
    DimensionlessPredictor,
    FourierDimensionlessTimeEmbedding,
    background_huber_loss,
    target_background_coordinates,
)


@pytest.fixture(scope="module", autouse=True)
def small_tensor_threads():
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(previous)


@pytest.fixture
def history():
    generator = torch.Generator().manual_seed(42)
    z = torch.randn(2, 4, 2, 1, 1, 2, generator=generator)
    b = torch.randn(2, 4, 6, generator=generator)
    b[..., 4:] = b[..., 4:].exp()
    return z, b, torch.tensor([0.28, 0.21]), torch.tensor([1.36, -2.0])


@pytest.mark.parametrize("length", [1, 2, 4])
def test_background_feature_shape_and_exact_initial_persistence(history, length):
    z, b, dt, u0 = history
    z, b = z[:, -length:], b[:, -length:]
    model = DimensionlessPredictor(channels=2, width=256)
    features = []
    hook = model.background_mlp[0].register_forward_pre_hook(lambda _, args: features.append(args[0]))
    try:
        next_z, next_b, coords = model(z, b, dt, u0)
    finally:
        hook.remove()
    assert features[0].shape == (2, 277)
    assert features[0].dtype == torch.float32
    assert next_z.dtype == next_b.dtype == coords.dtype == torch.float32
    assert torch.equal(next_z, z[:, -1])
    assert torch.equal(next_b, b[:, -1])
    assert torch.count_nonzero(coords) == 0
    if length == 1:
        assert torch.count_nonzero(features[0][:, 256:274]) == 0


def test_history_clock_uses_relative_dimensionless_times_without_discrete_positions(history):
    z, _, dt, _ = history
    model = DimensionlessPredictor(channels=2, width=8)
    assert isinstance(model.time_mlp, FourierDimensionlessTimeEmbedding)
    with patch.object(model.time_mlp, "forward", wraps=model.time_mlp.forward) as time_mlp:
        with patch.object(model.spatiotemporal_blocks[0], "forward", wraps=model.spatiotemporal_blocks[0].forward) as block:
            clean = model.encode_history(z, dt)
    assert clean.shape == (2, 4, 2, 8)
    times = time_mlp.call_args.args[0]
    torch.testing.assert_close(times, dt[:, None, None] * torch.tensor([-3, -2, -1, 0])[None, :, None])
    assert block.call_args.kwargs == {"time_positions": None}
    assert not torch.equal(model.encode_history(z, dt * 2), clean)


@pytest.mark.parametrize("times", [
    [10.0, 10.25, 10.5, 19.75, 20.0],
    [[-0.75, -0.5, -0.25, 0.0], [-0.6, -0.4, -0.2, 0.0]],
])
def test_fourier_time_features_use_linear_time_at_all_frequencies(times):
    embedding = FourierDimensionlessTimeEmbedding(width=8)
    t = torch.tensor(times, dtype=torch.float64)[..., None]
    with patch.object(embedding.proj, "forward", wraps=embedding.proj.forward) as project:
        result = embedding(t)

    features = project.call_args.args[0]
    assert features.shape == (*t.shape[:-1], 34)
    assert features.dtype == torch.float32
    assert result.shape == (*t.shape[:-1], 8)
    periods = 40.0 * (0.5 / 40.0) ** torch.linspace(0, 1, 16, dtype=torch.float64)
    angles = math.tau * t / periods
    torch.testing.assert_close(features[..., :1], t.float())
    torch.testing.assert_close(features[..., 1:2], (t.sign() * t.abs().log1p()).float())
    torch.testing.assert_close(features[..., 2:18], angles.sin().float(), atol=4e-5, rtol=1e-5)
    torch.testing.assert_close(features[..., 18:], angles.cos().float(), atol=4e-5, rtol=1e-5)
    if t.ndim == 2:
        torch.testing.assert_close(features[:, -1], torch.tensor([1.0, -1.0, 1.0, -1.0, 1.0]))


def test_condition_slots_and_background_history_use_the_requested_dimensionless_inputs(history):
    z, b, dt, u0 = history
    z, b = z[:, -2:], b[:, -2:]
    lead = dt * 3
    model = DimensionlessPredictor(channels=2, width=8, use_reynolds=True, use_actions=True, action_dim=3)
    inputs = []
    handles = [layer.register_forward_pre_hook(lambda _, args: inputs.append(args[0]))
               for layer in model.condition_projections]
    try:
        tokens, h_b, h_phys = model.encode_conditions(z, b, dt, lead, u0, reynolds_number=torch.tensor([1e5, 1e7]))
    finally:
        for hook in handles:
            hook.remove()
    relative = target_background_coordinates(b[:, -1], b[:, -2], model.scale_floors)
    log_tau = torch.log1p(lead)
    u_gap = torch.asinh((u0.abs() - b[:, -1, 0]) / u0.abs())
    turb_ratio = (b[:, -1, 4] / u0.abs()).log()
    last_z = z[:, -1].flatten(1)
    torch.testing.assert_close(h_b, relative.repeat(1, 3))
    torch.testing.assert_close(h_phys, torch.stack((log_tau, u_gap, turb_ratio), dim=-1))
    phase = (math.tau / 5.0) * lead
    expected_cadence = torch.stack((dt, log_tau, lead / dt, phase.sin(), phase.cos(),
                                    (2 * phase).sin(), (2 * phase).cos()), dim=-1)
    torch.testing.assert_close(inputs[0], expected_cadence)
    expected_regime = torch.cat((h_phys[:, 1:], -relative, last_z.mean(dim=-1, keepdim=True),
                                 last_z.square().mean(dim=-1, keepdim=True).sqrt()), dim=-1)
    torch.testing.assert_close(inputs[1], expected_regime)
    torch.testing.assert_close(inputs[2], torch.tensor([[0.0], [1.0]]))
    assert torch.equal(inputs[3], torch.zeros(2, 3))
    assert tokens.shape == (2, 4, 8)
    actions = torch.ones(2, 3)
    with_action, _, _ = model.encode_conditions(
        z, b, dt, lead, u0, reynolds_number=torch.tensor([1e5, 1e7]), action_features=actions,
    )
    assert torch.equal(tokens[:, :3], with_action[:, :3])
    assert not torch.equal(tokens[:, 3], with_action[:, 3])


BF16_DEVICES = ["cpu"]
if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
    BF16_DEVICES.append("cuda")


@pytest.mark.parametrize("device", BF16_DEVICES)
def test_bf16_autocast_preserves_tiny_fp32_background_updates(device):
    model = DimensionlessPredictor(channels=2, width=8).to(device)
    z = torch.zeros(1, 4, 2, 1, 1, 1, device=device)
    last_b = torch.tensor([[1.36, 0.0, 0.0, 1.0, 0.3, 130.0]], device=device)
    b = last_b[:, None].expand(-1, 4, -1)
    dt = torch.tensor([0.28], device=device)
    target_mu = torch.asinh(0.0002 / last_b[0, 4])
    target_sigma = torch.log1p(0.1 / last_b[0, 5])
    log_tau = dt.log1p()[0]
    with torch.no_grad():
        model.background_mlp[-1].bias[0] = model.c_mu * torch.atanh(target_mu / model.c_mu) / log_tau
        model.background_mlp[-1].bias[5] = model.c_sigma * torch.atanh(target_sigma / model.c_sigma) / log_tau

    head_dtypes = {}

    def capture_dtype(name):
        def record(_, args, output):
            head_dtypes[name] = (args[0].dtype, output.dtype)
        return record

    handles = [model.latent_rate[-1].register_forward_hook(capture_dtype("latent")),
               model.background_mlp.register_forward_hook(capture_dtype("background"))]
    try:
        with torch.autocast(device, dtype=torch.bfloat16):
            next_z, next_b, coords = model(z, b, dt, last_b[:, 0])
            targets = target_background_coordinates(last_b, next_b, model.scale_floors)
            loss = background_huber_loss(coords, targets)
    finally:
        for hook in handles:
            hook.remove()
    assert head_dtypes["latent"][1] == torch.bfloat16
    assert head_dtypes["background"] == (torch.float32, torch.float32)
    assert all(value.dtype == torch.float32 for value in (next_z, next_b, coords, targets, loss))
    delta = next_b - last_b
    assert delta[0, 0].item() == pytest.approx(0.0002, abs=1.2e-7)
    assert delta[0, 5].item() == pytest.approx(0.1, abs=2e-5)
    assert torch.equal(next_b.to(torch.bfloat16), last_b.to(torch.bfloat16))


def test_startup_jump_fits_coordinate_limits_and_has_huber_gradient():
    model = DimensionlessPredictor(channels=2, width=8)
    z = torch.zeros(1, 2, 2, 1, 1, 1)
    last = torch.tensor([[1.36, 0.0, 0.0, 20.0, 0.2, 130.0]])
    target = last.clone()
    target[:, 3] -= 30 * last[:, 5]
    target[:, 5] *= math.exp(2.7)
    dt = torch.tensor([0.28])
    b = last[:, None].expand(-1, 2, -1)
    wanted = target_background_coordinates(last, target, model.scale_floors)
    assert wanted[0, 3].item() == pytest.approx(math.asinh(-30))
    assert wanted[0, 5].item() == pytest.approx(2.7)
    _, _, coords = model(z, b, dt, last[:, 0])
    coords.retain_grad()
    loss = background_huber_loss(coords, wanted)
    loss.backward()
    for grad in (coords.grad, model.background_mlp[-1].bias.grad):
        assert torch.isfinite(grad).all()
        assert (grad.flatten()[[3, 5]] != 0).all()

    limits = torch.tensor([model.c_mu] * 4 + [model.c_sigma] * 2)
    with torch.no_grad():
        model.background_mlp[-1].bias.copy_((limits * torch.atanh(wanted / limits) / dt.log1p())[0])
        _, following, learned = model(z, b, dt, last[:, 0])
    torch.testing.assert_close(learned, wanted)
    torch.testing.assert_close(following, target)


def test_huber_checks_shapes_and_finiteness():
    pred = torch.zeros(2, 6)
    with pytest.raises(ValueError, match="shapes"):
        background_huber_loss(pred, torch.zeros(1, 6))
    for invalid in (torch.full_like(pred, float("nan")), torch.full_like(pred, float("inf"))):
        with pytest.raises(ValueError, match="finite"):
            background_huber_loss(pred, invalid)
        with pytest.raises(ValueError, match="finite"):
            background_huber_loss(invalid, pred)


@pytest.mark.parametrize("head", ["latent", "background"])
def test_lead_modulation_gains_gradients_after_the_first_head_update(history, head):
    z, b, dt, u0 = history
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(31)
        model = DimensionlessPredictor(channels=2, width=8)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
    lead = torch.tensor([10.25, 19.75])
    parameters = tuple(model.lead_modulation.parameters())
    assert all(torch.count_nonzero(parameter) == 0 for parameter in parameters)

    def backward():
        next_z, _, coords = model(z, b, dt, u0, lead_dt_ctu=lead)
        loss = (next_z - (z[:, -1] + 0.1)).square().mean() if head == "latent" else (coords - 0.1).square().mean()
        loss.backward()

    backward()
    assert all(torch.count_nonzero(parameter.grad) == 0 for parameter in parameters)
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    backward()

    for parameter in parameters:
        assert torch.isfinite(parameter.grad).all()
        assert all(torch.count_nonzero(chunk) > 0 for chunk in parameter.grad.chunk(6))
    for module in (model.cross_out, model.query, model.latent_in, model.query_mlp):
        for parameter in module.parameters():
            assert torch.isfinite(parameter.grad).all()
            assert torch.count_nonzero(parameter.grad) > 0


def _conditions(dt, u0):
    return [{"dt_ctu": step.item(), "u0_m_s": speed.item()} for step, speed in zip(dt, u0, strict=True)]


def test_single_re_predictions_ignore_reynolds_and_physical_seconds(history):
    z, b, dt, u0 = history
    model = DimensionlessConditionedForecaster(2, width=8, update_rule="direct_lead").eval()
    assert not hasattr(model.dynamics, "inertia_logit")
    with torch.no_grad():
        model.dynamics.latent_rate[-1].weight.fill_(0.1)
        model.dynamics.background_mlp[-1].weight.fill_(0.1)
        rows = _conditions(dt, u0)
        baseline = model(z, b, rows, [0.0, 0.0], 2, return_background_coords=True)
        altered = [{**row, "dt_phys_s": 1000.0, "reynolds_number": 350_000} for row in rows]
        other = model(z, b, altered, [2.0, 3.0], 2, return_background_coords=True)
        malformed = [{**row, "dt_phys_s": float("nan"), "reynolds_number": "ignored"} for row in rows]
        ignored = model(z, b, malformed, [0.0, 0.0], 2, return_background_coords=True)
    assert model.dynamics.slot_embedding.shape == (2, 8)
    for expected, actual, unused in zip(baseline, other, ignored, strict=True):
        assert torch.equal(expected, actual)
        assert torch.equal(expected, unused)


def test_direct_lead_reuses_history_encoding_and_kv_and_predicts_background(history):
    z, b, dt, u0 = history
    model = DimensionlessConditionedForecaster(2, width=8, update_rule="direct_lead").eval()
    dynamics = model.dynamics
    leads = torch.tensor([[1, 3, 5], [4, 1, 3]])
    rows = _conditions(dt, u0)
    with torch.no_grad():
        dynamics.latent_rate[-1].bias.fill_(0.5)
        dynamics.background_mlp[-1].weight.fill_(0.1)
        dynamics.background_mlp[-1].bias.fill_(0.125)
        with patch.object(dynamics, "encode_history", wraps=dynamics.encode_history) as encode:
            with patch.object(dynamics.memory_kv, "forward", wraps=dynamics.memory_kv.forward) as kv:
                forecast, stats, coords = model(z, b, rows, [0.0, 0.0], 3, lead_steps=leads,
                                               return_background_coords=True)
        encode.assert_called_once()
        assert [call.args[0].shape[1] for call in kv.call_args_list] == [8, 2, 2, 2]
        for column in range(leads.shape[1]):
            single = model(z, b, rows, [0.0, 0.0], 1, lead_steps=leads[:, column:column + 1],
                           return_background_coords=True)
            for actual, expected in zip((forecast, stats, coords), single, strict=True):
                torch.testing.assert_close(actual[:, column:column + 1], expected)
    assert forecast.shape == (2, 3, 2, 1, 1, 2)
    assert stats.shape == coords.shape == (2, 3, 6)
    expected_gate = (leads * dt[:, None]).tanh()[..., None, None, None, None]
    torch.testing.assert_close(forecast, z[:, -1:] + 0.5 * expected_gate)
    assert not torch.equal(stats, b[:, -1:].expand_as(stats))
    assert not torch.equal(stats[:, 0], stats[:, 1])
    torch.testing.assert_close(coords, target_background_coordinates(b[:, -1:], stats, dynamics.scale_floors))


@pytest.mark.parametrize("update_rule", ["damped_inertia", "mode_res", "latent_rate"])
def test_forecaster_rejects_rolling_update_rules_and_feedback_background(history, update_rule):
    z, b, dt, u0 = history
    with pytest.raises(ValueError, match="direct_lead"):
        DimensionlessConditionedForecaster(2, width=8, update_rule=update_rule)
    model = DimensionlessConditionedForecaster(2, width=8)
    with pytest.raises(ValueError, match="observed history"):
        model(z, b, _conditions(dt, u0), None, 2, predict_background=False, feedback_background=torch.ones(2, 2, 6))


def test_default_direct_leads_advance_from_observed_history_without_inertia_or_rollout(history):
    z, b, dt, u0 = history
    model = DimensionlessConditionedForecaster(2, width=8).eval()
    with torch.no_grad():
        model.dynamics.latent_rate[-1].bias.fill_(0.25)
        with patch.object(model.dynamics, "encode_history", wraps=model.dynamics.encode_history) as encode:
            forecast, stats, coords = model(
                z, b, _conditions(dt, u0), None, 3, predict_background=False, return_background_coords=True,
            )
    encode.assert_called_once()
    leads = torch.tensor([[1, 2, 3], [1, 2, 3]])
    expected = z[:, -1:] + 0.25 * (leads * dt[:, None]).tanh()[..., None, None, None, None]
    torch.testing.assert_close(forecast, expected)
    assert stats is coords is None


def test_latent_residual_is_linear_near_zero_and_saturates_at_long_leads(history):
    z, b, dt, u0 = history
    model = DimensionlessPredictor(channels=2, width=8)
    assert isinstance(model.lead_mlp, FourierDimensionlessTimeEmbedding)
    lead = torch.tensor([1e-4, 20.0])
    with torch.no_grad(), patch.object(model.lead_mlp, "forward", wraps=model.lead_mlp.forward) as embed_lead:
        model.latent_rate[-1].bias.fill_(0.5)
        next_z, _, _ = model(z, b, dt, u0, lead_dt_ctu=lead[:, None], predict_background=False)
    torch.testing.assert_close(embed_lead.call_args.args[0], lead[:, None])
    torch.testing.assert_close(next_z[0], z[0, -1] + 0.5 * lead[0])
    torch.testing.assert_close(next_z[1], z[1, -1] + 0.5, rtol=0, atol=0)


def test_patch_rate_reconstructs_channel_and_voxel_offsets():
    model = DimensionlessPredictor(channels=2, width=8, patch_size=2)
    z = torch.zeros(1, 1, 2, 2, 4, 6)
    dt = torch.tensor([0.25])
    assert model.encode_history(z, dt).shape == (1, 1, 6, 8)
    with torch.no_grad():
        model.latent_rate[-1].bias.copy_(torch.arange(16.0))
        result, _, _ = model(z, torch.ones(1, 1, 6), dt, torch.ones(1), predict_background=False)
    expected = torch.arange(16.0).reshape(1, 2, 2, 2, 2).repeat(1, 1, 1, 2, 3)
    torch.testing.assert_close(result, expected * dt.tanh())
    with pytest.raises(ValueError, match="divisible by patch size"):
        model.encode_history(z[..., :-1], dt)


def test_action_slot_only_reads_a_declared_schedule_known_at_the_issue_time(history):
    z, b, dt, u0 = history
    model = DimensionlessConditionedForecaster(2, width=8, update_rule="direct_lead", use_actions=True)
    rows = _conditions(dt, u0)
    scheduled = {"known_mask": {"action_schedule": True}, "valid_mask": {"action_schedule": True},
                 "action_schedule": [1.0, 2.0, 3.0],
                 "extra_metadata": {"exogenous": True, "action_known_at_time_s": 1.0,
                                    "action_times_s": [1.125, 1.25, 1.375],
                                    "action_channel": "inlet", "action_unit": "m/s"}}
    rows[0].update(scheduled, dt_phys_s=0.125)
    rows[1].update(scheduled)  # Schedule is issued after this row's origin, so seconds are unnecessary.
    with patch.object(model.dynamics, "encode_conditions", wraps=model.dynamics.encode_conditions) as conditions:
        model(z, b, rows, [1.0, 0.0], 2, lead_steps=torch.tensor([[3, 1], [1, 2]]))
    first, second = (call.kwargs["action_features"] for call in conditions.call_args_list)
    assert first.shape == second.shape == (2, 18)
    assert first[0, 1] == 3.0 and second[0, 1] == 1.0
    assert torch.count_nonzero(first[1]) == torch.count_nonzero(second[1]) == 0


@pytest.mark.parametrize(("changes", "match"), [
    ({"dt_ctu": 0.0}, "dt_ctu"), ({"dt_ctu": None}, "dt_ctu"),
    ({"u0_m_s": 0.0}, "u0_m_s"), ({"u0_m_s": float("nan")}, "u0_m_s"),
    ({"reynolds_number": -1.0}, "reynolds_number"), ({"reynolds_number": None}, "reynolds_number"),
])
def test_forecaster_checks_enabled_physical_conditions(history, changes, match):
    z, b, dt, u0 = history
    model = DimensionlessConditionedForecaster(2, width=8, use_reynolds=True)
    rows = [dict(row, reynolds_number=350_000) for row in _conditions(dt, u0)]
    rows[0].update(changes)
    with pytest.raises(ValueError, match=match):
        model(z, b, rows, None, 1)
