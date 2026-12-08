import numpy as np
import pytest

torch = pytest.importorskip("torch")

from flow3d.cli.forecast import forecast_latents, main as forecast_main
from flow3d.cli.predict_from_history import main as history_main
from flow3d.training.dynamics import ConditionedForecaster, train_conditioned
from flow3d.training.forecast import ModeResForecaster, load_forecaster, save_forecaster


def test_feedback_detach_preserves_forecast_and_blocks_second_lead_gradient_to_first_pair():
    model = ConditionedForecaster(8, width=16)
    z = torch.rand(1, 4, 8, 1, 1, 2)
    b = torch.rand(1, 4, 6) + .1
    history = (z, b, [{"dt_phys_s": .1, "dt_ctu": .3}], [.3], 2)
    forecasts = []
    for detach in (False, True):
        steps = []
        hook = model.dynamics.register_forward_hook(lambda module, args, outputs: steps.append(outputs))
        try:
            fields, stats = model(*history, detach_feedback=detach)
        finally:
            hook.remove()
        loss = fields[:, 1].sum() + stats[:, 1].sum()
        grads = torch.autograd.grad(loss, steps[0], allow_unused=True)
        if detach:
            assert all(g is None or g.count_nonzero() == 0 for g in grads)
        else:
            assert all(g is not None and g.count_nonzero() > 0 for g in grads)
        forecasts.append((fields.detach(), stats.detach()))
    assert all(torch.equal(a, b) for a, b in zip(*forecasts))


def test_latent_only_rollout_persists_observed_background_and_preserves_feedback_gradient(monkeypatch):
    model = ConditionedForecaster(8, width=16, patch_size=2)
    z = torch.rand(1, 4, 8, 2, 2, 2, requires_grad=True)
    b = torch.arange(24.).reshape(1, 4, 6) + 1

    def unexpected_background(*args):
        pytest.fail("latent-only rollout should skip the background prediction branch")

    monkeypatch.setattr(model.dynamics, "_next_background", unexpected_background)
    backgrounds, outputs = [], []
    b_hook = model.conditions.register_forward_pre_hook(lambda module, args: backgrounds.append(args[2]))
    z_hook = model.dynamics.register_forward_hook(lambda module, args, outputs_: outputs.append(outputs_[0]))
    try:
        fields, stats = model(z, b, [{"dt_phys_s": .1, "dt_ctu": .3}], [.3], 2, predict_background=False)
    finally:
        b_hook.remove()
        z_hook.remove()

    assert fields.shape == (1, 2, 8, 2, 2, 2)
    assert stats is None
    torch.testing.assert_close(backgrounds[0], b)
    torch.testing.assert_close(backgrounds[1], torch.cat((b[:, 1:], b[:, -1:]), dim=1))
    history_gradient, feedback_gradient = torch.autograd.grad(fields[:, 1].sum(), (z, outputs[0]))
    assert history_gradient.count_nonzero() > 0
    assert feedback_gradient.count_nonzero() > 0


@pytest.mark.parametrize(("conditions", "missing"), [
    ({"dt_phys_s": 0.1}, "dt_ctu"),
    ({"dt_phys_s": 0.1, "dt_ctu": 0.7, "known_mask": {"dt_ctu": False}}, "dt_ctu"),
    ({"dt_phys_s": 0.1, "dt_ctu": 0.7, "valid_mask": {"dt_phys_s": False}}, "dt_phys_s"),
])
def test_conditioned_rollout_requires_two_known_cadences(conditions, missing):
    model = ConditionedForecaster(8, width=16)
    with pytest.raises(ValueError, match=missing):
        model(torch.zeros(1, 4, 8, 1, 1, 1), torch.ones(1, 4, 6), [conditions], [2.], 1)


@pytest.mark.parametrize(("active_history", "factor", "undamped", "damped"), [
    (4, .75, [8., 12., 17.], [8., 11.25, 14.6875]),
    (1, .75, [6., 8., 11.], [6., 7.75, 10.0625]),
    (4, 0., [8., 12., 17.], [8., 9., 10.]),
])
def test_rollout_damps_only_past_increments_after_first_lead(active_history, factor, undamped, damped):
    model = ConditionedForecaster(8, width=16).eval()
    with torch.no_grad():
        model.dynamics.latent_rate[-1].bias.fill_(2.)  # dt_ctu * predicted rate = 1 per step
        model.dynamics.background_rate[-1].bias.fill_(.25)
    observations = torch.tensor([1., 2., 3., 5.]).view(4, 1, 1, 1, 1).expand(-1, 8, -1, -1, -1)
    row = {"z_clean": observations, "b": torch.ones(4, 6), "time_physical_s": [0., .1, .2, .3],
           "conditions": {"dt_ctu": .5, "dt_phys_s": .1}}
    args = (model, row, 4 - active_history, active_history, 3, "cpu")
    default_z, default_b = forecast_latents(*args)
    unit_z, unit_b = forecast_latents(*args, increment_factor=1.)
    damped_z, damped_b = forecast_latents(*args, increment_factor=factor)
    assert torch.equal(unit_z, default_z) and torch.equal(unit_b, default_b)
    for actual, expected in ((unit_z, undamped), (damped_z, damped)):
        per_lead = torch.tensor(expected).view(3, 1, 1, 1, 1)
        assert torch.equal(actual, per_lead.expand_as(actual))
    assert torch.equal(damped_b, unit_b)
    assert (damped_b[1:, 0] > damped_b[:-1, 0]).all()


def test_checkpoint_restores_increment_factor_and_accepts_legacy_weights(tmp_path):
    model = ConditionedForecaster(8, width=16, increment_factor=.75)
    path = tmp_path / "conditioned.pt"
    save_forecaster(model, path)
    restored, _ = load_forecaster(path)
    old = torch.load(path, weights_only=True)
    old.pop("increment_factor")
    torch.save(old, path)
    legacy, _ = load_forecaster(path)
    z = torch.arange(4.).view(4, 1, 1, 1, 1).expand(-1, 8, -1, -1, -1)
    row = {"z_clean": z, "b": torch.ones(4, 6), "time_physical_s": [0., 1., 2., 3.],
           "conditions": {"dt_ctu": 1., "dt_phys_s": 1.}}
    for checkpoint, expected in ((restored, 4.75), (legacy, 5.)):
        pred, _ = forecast_latents(checkpoint, row, 0, 4, 2, "cpu")
        assert torch.equal(pred[1], torch.full_like(pred[1], expected))


def test_checkpoint_keeps_full_latent_rate_update_at_the_first_lead(tmp_path):
    model = ConditionedForecaster(8, width=16, update_rule="latent_rate")
    path = tmp_path / "conditioned.pt"
    save_forecaster(model, path)
    restored, _ = load_forecaster(path)

    z = torch.arange(4.0).view(1, 4, 1, 1, 1, 1).expand(-1, -1, 8, -1, -1, -1)
    pred, _ = restored(z, torch.ones(1, 4, 6), [{"dt_ctu": .5, "dt_phys_s": .1}], [.3], 2)
    torch.testing.assert_close(pred, z[:, -1:].expand_as(pred))


@pytest.mark.parametrize(("main", "prefix"), [
    (forecast_main, ["predict"]),
    (history_main, ["--history", "observations.npz"]),
])
@pytest.mark.parametrize("extra", [
    ["--increment-factor", "nan"],
    ["--increment-factor", "-0.1"],
    ["--increment-factor", "1.1"],
    ["--flow-matching", "--increment-factor", ".75"],
])
def test_predict_clis_reject_invalid_damping_before_loading_files(main, prefix, extra, capsys):
    argv = [*prefix, "--cache-manifest", "cache.json", "--model", "model.pt", "--output", "out.npz"]
    with pytest.raises(SystemExit) as error:
        main([*argv, *extra])
    assert error.value.code == 2
    message = capsys.readouterr().err.rsplit("error:", 1)[-1]
    assert "increment" in message and "unrecognized" not in message


def test_history_cli_rejects_damping_for_channelwise_checkpoint(tmp_path):
    path = tmp_path / "channelwise.pt"
    save_forecaster(ModeResForecaster(8, history_length=4), path)
    with pytest.raises(ValueError, match="Clean/Query"):
        history_main(["--history", "obs.npz", "--model", str(path), "--cache-manifest", "cache.json",
                      "--output", "prediction.npz", "--increment-factor", ".75"])


def test_conditioned_pushforward_roundtrip_and_future_isolation(tmp_path):
    rng = np.random.default_rng(42)
    row = {
        "split": "train", "frames": [{"split": "train"}] * 8,
        "b": rng.random((8, 6), dtype=np.float32) + 0.25,
        "z_clean": rng.normal(size=(8, 8, 2, 2, 2)).astype(np.float32),
        "conditions": {"dt_ctu": 0.1, "dt_phys_s": 0.01},
        "time_physical_s": np.arange(8) * 0.01,
    }
    settings = dict(history_length=4, rollout_steps=2, epochs=1, seed=42, batch_size=2,
                    learning_rate=2e-4, device="cpu", width=16, increment_factor=.75)
    with pytest.raises(ValueError, match="train segments"):
        train_conditioned([dict(row, split="val")], **settings)
    model, info = train_conditioned([row], **settings)
    assert info["train_windows"] == 3 and info["increment_factor"] == model.increment_factor == .75
    before = forecast_latents(model, row, 0, 4, 5, "cpu")
    path = tmp_path/"forecaster.pt"
    save_forecaster(model, path, metadata={"cache_manifest_sha256": "fixture", "history_length": 4})
    loaded, metadata = load_forecaster(path)
    assert metadata["history_length"] == 4
    # The decoder must be able to advance beyond recorded data from the same four observations.
    truncated = {**row, "z_clean": row["z_clean"][:4], "b": row["b"][:4],
                 "time_physical_s": row["time_physical_s"][:4]}
    after = forecast_latents(loaded, truncated, 0, 4, 5, "cpu")
    for original, restored in zip(before, after, strict=True):
        torch.testing.assert_close(restored, original)
        assert torch.isfinite(restored).all()
    assert (after[1][:, 4:] > 0).all()
