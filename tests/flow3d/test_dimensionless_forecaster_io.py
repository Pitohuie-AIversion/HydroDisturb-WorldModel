import pytest

torch = pytest.importorskip("torch")

from flow3d.cli.forecast import forecast_latents
from flow3d.data.cadence import build_strided_condition
from flow3d.models.dimensionless_predictor import DimensionlessConditionedForecaster, DimensionlessPredictor
from flow3d.training.forecast import load_forecaster, save_forecaster


@pytest.fixture(scope="module", autouse=True)
def single_torch_thread():
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield
    finally:
        torch.set_num_threads(threads)


def make_forecaster(update_rule, *, use_reynolds, use_actions=False, **predictor_options):
    architecture = dict(channels=2, history_length=3, width=8, num_heads=2, patch_size=2,
                        spatiotemporal_depth=1, ffn_dim=19, use_reynolds=use_reynolds, use_actions=use_actions)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(17)
        model = DimensionlessConditionedForecaster(**architecture, update_rule=update_rule)
        if predictor_options:
            model.dynamics = DimensionlessPredictor(**architecture, **predictor_options)
        with torch.no_grad():
            model.dynamics.lead_modulation[-1].weight.normal_(std=0.1)
            model.dynamics.lead_modulation[-1].bias.normal_(std=0.1)
            model.dynamics.latent_rate[-1].weight.normal_(std=0.1)
            model.dynamics.background_mlp[-1].weight.normal_(std=0.1)
    return model.eval(), {**architecture, "update_rule": update_rule, **predictor_options}


def observed_history(length):
    generator = torch.Generator().manual_seed(23)
    z = torch.randn(length, 2, 2, 2, 4, generator=generator)
    b = torch.rand(length, 6, generator=generator) + 0.1
    return z, b


@pytest.mark.parametrize("use_reynolds", [False, True])
def test_dimensionless_checkpoint_roundtrip_with_meta_loading_and_long_leads(tmp_path, use_reynolds):
    model, hyperparameters = make_forecaster(
        "direct_lead", use_reynolds=use_reynolds, use_actions=True, action_dim=7,
        scale_floor_uvw=0.25, scale_floor_p=0.125, c_mu=1.75, c_sigma=0.75,
    )
    z, b = observed_history(model.history_length)
    conditions = {"dt_ctu": 0.25, "u0_m_s": 1.4}
    if use_reynolds:
        conditions["reynolds_number"] = 350_000
    args = (z[None], b[None], [conditions], None, 3)
    forecast_options = {"lead_steps": torch.tensor([[1, 40, 80]]), "return_background_coords": True}
    metadata = {"cache_manifest_sha256": "fixture", "history_length": model.history_length}

    path = tmp_path / "dimensionless.pt"
    save_forecaster(model, path, metadata=metadata)
    payload = torch.load(path, weights_only=True)
    assert payload["format"] == "flow3d.dimensionless_predictor.v1"
    assert {name: payload[name] for name in hyperparameters} == hyperparameters
    restored, restored_metadata = load_forecaster(path, device="cpu")
    assert isinstance(restored, DimensionlessConditionedForecaster)
    assert all(not module.training for module in restored.modules())
    assert all(parameter.device.type == "cpu" for parameter in restored.parameters())
    assert all(buffer.device.type == "cpu" for buffer in restored.buffers())
    assert restored_metadata == metadata

    with torch.inference_mode():
        expected = model(*args, **forecast_options)
        actual = restored(*args, **forecast_options)
    for observed, wanted in zip(actual, expected, strict=True):
        assert torch.equal(observed, wanted)


@pytest.mark.parametrize(("reynolds", "stride", "speed"), [(350_000, 3, 1.4), (1_000_000, 2, 4.0)])
def test_forecast_latents_uses_observed_strided_history(tmp_path, reynolds, stride, speed):
    model, _ = make_forecaster("direct_lead", use_reynolds=True)
    conditions = build_strided_condition(
        {"reynolds_number": reynolds, "u0_m_s": speed, "diameter_m": 0.3, "dt_s": 0.02},
        stride, include_reynolds=True,
    )
    start, length, horizon = 1, model.history_length, 3
    z, b = (frames[::stride] for frames in observed_history(1 + stride * (start + length - 1)))
    segment = {"z_clean": z.numpy(), "b": b.numpy(), "conditions": conditions}
    dimensionless_conditions = {key: conditions[key] for key in ("dt_ctu", "u0_m_s", "reynolds_number")}
    dimensionless = {**segment, "conditions": dimensionless_conditions}

    pred_z, pred_b = forecast_latents(model, segment, start, length, horizon, "cpu")
    assert pred_z.shape == (horizon, *z.shape[1:])
    assert pred_b.shape == (horizon, 6)
    assert torch.isfinite(pred_z).all() and torch.isfinite(pred_b).all()
    assert (pred_b[:, 4:] > 0).all()

    with torch.inference_mode():
        expected_z, expected_b = model(z[None, start:], b[None, start:], [conditions], None, horizon)
    assert torch.equal(pred_z, expected_z[0])
    assert torch.equal(pred_b, expected_b[0])

    path = tmp_path / "dimensionless.pt"
    save_forecaster(model, path)
    restored, _ = load_forecaster(path)
    for forecaster, inputs in ((model, dimensionless), (restored, segment), (restored, dimensionless)):
        actual_z, actual_b = forecast_latents(forecaster, inputs, start, length, horizon, "cpu")
        assert torch.equal(actual_z, pred_z)
        assert torch.equal(actual_b, pred_b)


def test_forecast_latents_uses_last_observation_time_for_known_actions():
    model, _ = make_forecaster("direct_lead", use_reynolds=False, use_actions=True)
    z, b = observed_history(4)
    conditions = {
        "dt_ctu": 0.25, "u0_m_s": 1.0, "dt_phys_s": 0.125,
        "action_schedule": [2.0, 3.0],
        "known_mask": {"action_schedule": True},
        "valid_mask": {"action_schedule": True},
        "extra_metadata": {"exogenous": True, "action_known_at_time_s": 0.25,
                           "action_times_s": [0.375, 0.5], "action_channel": "inlet", "action_unit": "m/s"},
    }
    segment = {"z_clean": z, "b": b, "conditions": conditions, "time_physical_s": [0.0, 0.125, 0.25, 0.375]}

    pred_z, pred_b = forecast_latents(model, segment, 0, 3, 2, "cpu")
    with torch.inference_mode():
        expected_z, expected_b = model(z[None, :3], b[None, :3], [conditions], [0.25], 2)
        early_z, _ = model(z[None, :3], b[None, :3], [conditions], [0.125], 2)
    assert torch.equal(pred_z, expected_z[0])
    assert torch.equal(pred_b, expected_b[0])
    assert not torch.equal(pred_z, early_z[0])
