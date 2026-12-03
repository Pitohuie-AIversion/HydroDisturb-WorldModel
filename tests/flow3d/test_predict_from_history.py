import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from flow3d.cli.predict_from_history import _conditions, encode_history, load_history
from flow3d.data.normalization import SI_NORMALIZER_VERSION


def conditions():
    physical = dict(diameter_m=1., dt_phys_s=.25, u0_m_s=1., dt_ctu=None,
                    reynolds_number=None, viscosity_m2_s=None)
    mask = dict(diameter_m=True, dt_phys_s=True, u0_m_s=True, dt_ctu=True, reynolds_number=False,
                viscosity_m2_s=False, text_prompt=False, action_schedule=False)
    return {**physical, "known_mask": mask, "valid_mask": mask.copy()}


def fixture():
    dims = (2, 3, 4)
    geom = np.ones((2, *dims), dtype=np.float32)
    geom[:, 0, 0, 0] = [0., -2.]
    obs = np.arange(4 * 4 * np.prod(dims), dtype=np.float32).reshape(4, 4, *dims)
    obs[:, :, 0, 0, 0] = np.nan
    return dict(fields=obs, geometry=geom, axis_order="T,C,Z,Y,X", channels=["u", "v", "w", "p"],
                units=["m/s", "m/s", "m/s", "Pa"], geometry_channels=["fluid_mask", "sdf_over_d"],
                conditions_json=json.dumps(conditions()), trajectory_id="observed",
                time_physical_s=np.arange(4)*.25, time_nondim_ctu=np.arange(4)*.25,
                step_indices=np.arange(0, 8, 2), spacing_zyx_m=np.array([.1, .2, .3]))


def test_prefix_only_encoding_has_one_statistic_per_observed_frame(tmp_path):
    data = fixture()
    path = tmp_path / "history.npz"
    np.savez(path, **data)
    history = load_history(path, 4, (2, 3, 4))

    class IdentityEncoder:
        def encode(self, z, geometry):
            assert z.isfinite().all() and z[:, :, 0, 0, 0].count_nonzero() == 0
            assert geometry.shape == (1, 2, 2, 3, 4)
            return z

    contract = dict(normalization={"scale_floor_uvw":1e-6, "scale_floor_p":1e-6},
                    normalizer_version=SI_NORMALIZER_VERSION, latent_shape=[4,2,3,4])
    encode_history(IdentityEncoder(), contract, history, torch.device("cpu"))
    assert history["z_clean"].shape == (4, 4, 2, 3, 4) and history["conditions"]["dt_ctu"] == .25
    np.testing.assert_allclose(history["b"][:, :4], np.nanmean(data["fields"], axis=(2, 3, 4)))


@pytest.mark.parametrize("change,message", [
    ({"axis_order": "T,C,X,Y,Z"}, "axis_order"),
    ({"units": ["m/s"]*4}, "units"),
    ({"future_field": np.zeros(1)}, "observation keys"),
    ({"time_nondim_ctu":np.array([0., .25, .5, 1.])}, "declared dt_ctu"),
    ({"step_indices":np.array([1,2,5,6])}, "solver steps"),
    ({"fields": np.zeros((5,4,2,3,4),np.float32)}, "frozen grid"),
    ({"geometry": np.full((2,2,3,4), -1., np.float32)}, "binary"),
])
def test_invalid_observation_archive_is_rejected(tmp_path, change, message):
    path = tmp_path / "history.npz"
    np.savez(path, **{**fixture(), **change})
    with pytest.raises(ValueError, match=message):
        load_history(path, 4, (2, 3, 4))


def test_action_is_exogenous_and_known_by_original_issue_time():
    row = conditions()
    row["action_schedule"] = [1., 2.]
    row["valid_mask"]["action_schedule"] = row["known_mask"]["action_schedule"] = True
    row["extra_metadata"] = dict(exogenous=True, action_times_s=[2., 3.], action_known_at_time_s=.75,
                                 action_channel="inlet_speed", action_unit="m/s",
                                 action_direction_xyz=[1., 0., 0.], action_frequency_hz=0.)
    assert _conditions(row, .75)["extra_metadata"] == row["extra_metadata"]
    for changes in ({"action_direction_xyz": [1., 1., 1.]}, {"action_direction_xyz": [1., 0.]},
                    {"action_frequency_hz": -1}, {"action_frequency_hz": True}):
        with pytest.raises(ValueError, match="action_(direction|frequency)"):
            _conditions({**row, "extra_metadata": {**row["extra_metadata"], **changes}}, .75)
    with pytest.raises(ValueError, match="known by"):
        _conditions(row, .5)
    row["extra_metadata"]["exogenous"] = False
    with pytest.raises(ValueError, match="exogenous"):
        _conditions(row, 2.)


def test_masks_are_boolean_and_unknown_cadence_is_rejected():
    row = conditions()
    row["known_mask"]["dt_phys_s"] = 1
    with pytest.raises(ValueError, match="booleans"):
        _conditions(row, 1.)
    row["known_mask"]["dt_phys_s"] = False
    with pytest.raises(ValueError, match="valid dt_phys_s"):
        _conditions(row, 1.)


@pytest.fixture
def readout_cli(tmp_path, monkeypatch):
    from flow3d.cli import predict_from_history as cli
    from flow3d.training.dynamics import ConditionedForecaster
    from flow3d.training.forecast import save_forecaster

    data = fixture()
    # Distinct physical and convective clocks; the readout half-life is in seconds.
    data["conditions_json"] = json.dumps({**conditions(), "u0_m_s": 2.})
    data["time_nondim_ctu"] *= 2
    data["fields"][-1, :, :, 1, :] *= -1  # Change both z and b on the last observed frame.
    history = tmp_path / "history.npz"
    np.savez(history, **data)
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    model_path = tmp_path / "forecaster.pt"
    model = ConditionedForecaster(4, width=8, num_heads=2, increment_factor=.75)
    with torch.no_grad():
        model.dynamics.latent_rate[-1].bias.fill_(.25)
        model.dynamics.background_rate[-1].bias.fill_(.125)
    save_forecaster(model, model_path, metadata={"history_length": 4, "cache_manifest_sha256": cli.sha256_file(manifest)})

    class HalfAmplitudeCodec:
        def encode(self, normalized, geometry):
            return normalized

        def decode(self, z, geometry, *, b, spacing_zyx):
            # The known SI reconstruction is half the same-frame observation.
            scales = b[:, [4, 4, 4, 5], None, None, None]
            restored = z * scales + b[:, :4, None, None, None]
            return {"phys_fields": .5 * restored * geometry[:, :1]}

    shape = data["fields"].shape[2:]
    contract = dict(normalization={"scale_floor_uvw": 1e-6, "scale_floor_p": 1e-6},
                    normalizer_version=SI_NORMALIZER_VERSION, latent_shape=[4, *shape], spatial_shape_zyx=shape)
    monkeypatch.setattr(cli, "load_encoder", lambda *args: (HalfAmplitudeCodec(), contract, "fixture", tmp_path / "codec.pt"))
    args = ["--history", str(history), "--model", str(model_path), "--cache-manifest", str(manifest), "--horizon", "3"]
    direct_path = tmp_path / "direct.npz"
    cli.main([*args, "--output", str(direct_path)])
    with np.load(direct_path) as direct:
        baseline = direct["fields"]
        times = direct["time_physical_s"]
        assert {"origin_residual", "residual_half_life_s", "residual_lead_weights", "si_model_weight"}.isdisjoint(direct.files)
    return data, args, baseline, times


def test_shell_residual_from_raw_history_only_changes_readout(tmp_path, readout_cli):
    from flow3d.cli import predict_from_history as cli

    # Exactly three face neighbours of the one solid corner voxel.
    data, args, baseline, times = readout_cli
    shape = data["fields"].shape[2:]
    shell = np.zeros(shape, dtype=bool)
    shell[1, 0, 0] = shell[0, 1, 0] = shell[0, 0, 1] = True
    origin = data["fields"][-1, :3]
    for half_life, weights in ((None, [1., 1., 1.]), (.25, [.5, .25, .125])):
        output = tmp_path / f"shell_{half_life}.npz"
        options = [] if half_life is None else ["--residual-half-life-s", str(half_life)]
        cli.main([*args, "--output", str(output), "--origin-residual", "shell-velocity", *options])
        with np.load(output) as corrected:
            fields = corrected["fields"]
            assert corrected["origin_residual"].item() == "shell-velocity"
            assert corrected["increment_factor"].item() == .75
            if half_life is None:
                assert "residual_half_life_s" not in corrected
            else:
                assert corrected["residual_half_life_s"].item() == half_life
            np.testing.assert_array_equal(corrected["time_physical_s"], times)
            np.testing.assert_array_equal(corrected["residual_lead_weights"], weights)
            np.testing.assert_array_equal(fields[:, 3].view(np.uint32), baseline[:, 3].view(np.uint32))
            np.testing.assert_array_equal(fields[:, :3, ~shell].view(np.uint32), baseline[:, :3, ~shell].view(np.uint32))
            for step, weight in enumerate(weights):
                expected = baseline[step, :3][:, shell] + .5 * weight * origin[:, shell]
                np.testing.assert_allclose(fields[step, :3][:, shell], expected, rtol=1e-6, atol=2e-5)


def test_si_blend_from_raw_history_with_solver_stride_two(tmp_path, readout_cli):
    from flow3d.cli import predict_from_history as cli

    data, args, baseline, times = readout_cli
    mask = data["geometry"][0].astype(bool)
    previous, latest = data["fields"][-2:].astype(np.float64)
    for weight in (0., 0.25, 1.):
        output = tmp_path / f"blend_{weight}.npz"
        cli.main([*args, "--output", str(output), "--si-model-weight", str(weight)])
        with np.load(output) as bundle:
            mixed = bundle["fields"]
            assert bundle["si_model_weight"].item() == weight
            assert mixed.dtype == np.float32
            np.testing.assert_array_equal(bundle["time_physical_s"], times)
            np.testing.assert_array_equal(bundle["target_step_indices"], [8, 10, 12])
            np.testing.assert_array_equal(mixed[:, :, ~mask].view(np.uint32), baseline[:, :, ~mask].view(np.uint32))
            for lead, field in enumerate(mixed, 1):
                linear = latest[:, mask] + lead * (latest[:, mask] - previous[:, mask])
                expected = (1. - weight) * linear + weight * baseline[lead - 1][:, mask].astype(np.float64)
                np.testing.assert_array_equal(field[:, mask], expected.astype(np.float32))
            if weight == 1.:
                np.testing.assert_array_equal(mixed.view(np.uint32), baseline.view(np.uint32))


def test_latent_only_never_decodes_forecasts_and_agrees_with_full_readout(tmp_path, readout_cli, monkeypatch):
    from flow3d.cli import predict_from_history as cli
    from flow3d.models.probe import LatentPhysicsProbe

    _, args, _, _ = readout_cli
    codec, *metadata = cli.load_encoder(None)
    codec.probe = LatentPhysicsProbe(4, hidden_dim=8, spectrum_bins=3)
    monkeypatch.setattr(cli, "load_encoder", lambda *unused: (codec, *metadata))
    full = tmp_path / "full_probe.npz"
    fast = tmp_path / "fast_probe.npz"
    cli.main([*args, "--latent-probe", "--output", str(full)])
    monkeypatch.setattr(codec, "decode", lambda *a, **kw: pytest.fail("latent-only invoked SI decoder"))
    cli.main([*args, "--latent-probe", "--latent-only", "--output", str(fast)])
    with np.load(full) as a, np.load(fast) as b:
        assert "decoded_b" in a and {"decoded_b", "fields"}.isdisjoint(b.files)
        assert a["predicted_b"].shape == (3, 6)
        for key in ("predicted_b", "probe_enstrophy_tilde", "probe_log_spectrum_tilde", "target_step_indices"):
            np.testing.assert_array_equal(a[key], b[key])


@pytest.mark.parametrize("extra", [
    ["--residual-half-life-s", "1"],
    ["--origin-residual", "shell-velocity", "--residual-half-life-s", "0"],
    ["--origin-residual", "shell-velocity", "--residual-half-life-s", "nan"],
    ["--origin-residual", "shell-velocity", "--flow-matching"],
    ["--si-model-weight", "nan"],
    ["--si-model-weight", "inf"],
    ["--si-model-weight", "1.1"],
    ["--si-model-weight", "-0.1"],
    ["--si-model-weight", "0.5", "--flow-matching"],
])
def test_readout_rejects_invalid_cli_configuration(extra):
    from flow3d.cli.predict_from_history import main

    args = ["--history", "history.npz", "--model", "model.pt", "--cache-manifest", "cache.json", "--output", "out.npz"]
    with pytest.raises(SystemExit) as exc:
        main([*args, *extra])
    assert exc.value.code == 2


def test_torch_shell_readout_preserves_signed_zero_outside_selected_velocities():
    from flow3d.physics.readout import apply_shell_velocity_residual, shell_velocity_residual

    shell = torch.tensor([[[False, True, False]]])
    reconstructed = torch.ones(4, 1, 1, 3)
    observed = reconstructed * 3
    observed[:, :, :, 0] = float("nan")  # Undefined raw SI values inside the solid.
    residual = shell_velocity_residual(observed, reconstructed, shell)
    torch.testing.assert_close(residual, torch.full((3, 1), 2.))
    field = torch.full_like(observed, -0.)
    original_bits = field.view(torch.int32).clone()
    apply_shell_velocity_residual(field, shell, residual, 0.)
    assert torch.equal(field.view(torch.int32), original_bits)
    apply_shell_velocity_residual(field, shell, residual, .25)
    torch.testing.assert_close(field[:3, shell], torch.full((3, 1), .5))
    assert torch.equal(field[3].view(torch.int32), original_bits[3])
    assert torch.equal(field[:3, ~shell].view(torch.int32), original_bits[:3, ~shell])
