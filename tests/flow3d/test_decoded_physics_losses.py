import h5py
import numpy as np
import pytest
import torch

from flow3d.models.heads import (
    DirectFieldHead3D,
    Flow3DStage1Autoencoder,
    PhysicalReadout3D,
    VectorPotentialCurlHead3D,
)
from flow3d.training.decoded_physics_losses import (
    AdaptiveDecodedPhysicsLoss,
    CALIBRATED_PHYSICS_WEIGHTS,
    DECODED_OBSERVABLE_TERMS,
    PHYSICS_TERMS,
    RECONSTRUCTION_TERMS,
    DecodedPhysicsLoss,
    normalize_physics_term,
    resolve_physics_weight,
)
from flow3d.metrics.reconstruction import radial_spectrum_bins
from flow3d.training.re350k_stage2_ddp import DeterministicJointForecast
from flow3d.training.probe import physics_probe_targets


@pytest.fixture
def adaptive_fields():
    shape = (6, 12, 16)
    z, y, x = torch.meshgrid(*(torch.arange(n) * .0625 for n in shape), indexing="ij")
    distance = torch.stack([((x - center).square() + (y - .3125).square()).sqrt() - .125
                            for center in (.3125, .5625)])
    geometry = torch.stack((distance > 0, distance), dim=1)
    module = AdaptiveDecodedPhysicsLoss.from_manifest(
        {"u0_m_s": -2.5, "spacing_over_d_zyx": (.0625,) * 3}, shape,
    )
    rng = torch.Generator().manual_seed(20)
    target = torch.randn(2, 4, 4, *shape, generator=rng)
    pred = target + .25 * torch.randn(target.shape, generator=rng)
    return module, geometry, pred, target


@pytest.mark.parametrize("term", ["a", "sdf_spectrum"])
def test_adaptive_losses_use_fp32_and_only_backpropagate_to_predictions(adaptive_fields, term):
    module, geometry, pred, target = adaptive_fields
    pred.requires_grad_()
    target.requires_grad_()
    pair = torch.tensor([[3, 0], [0, 1]])
    leads = torch.tensor([[60, 4, 5, 59], [10, 11, 20, 30]])
    field = "phys" if term == "a" else "norm"
    args = {"geometry": geometry, f"target_{field}": target, "lead_steps": leads,
            "lead_dt_ctu": leads * .25, "lead_pair_indices": pair}
    with torch.autocast("cpu", dtype=torch.bfloat16):
        perfect = module(term, **args, **{f"pred_{field}": target})
        result = module(term, **args, **{f"pred_{field}": pred})
    assert perfect["loss"].item() == perfect["raw_rmse"].item() == 0.0
    assert result["loss"].dtype == torch.float32 and result["loss"] > 0
    torch.testing.assert_close(result["raw_rmse"], result["loss"].detach().sqrt())
    result["loss"].backward()
    assert pred.grad.dtype == torch.float32 and pred.grad.isfinite().all() and pred.grad.count_nonzero()
    assert not pred.grad[:, :, 3].count_nonzero()
    assert target.grad is None and not list(module.parameters()) and not module.state_dict()


def test_wall_window_has_zero_value_and_slope_at_wall_and_adapts_to_shift(adaptive_fields):
    module, geometry, _, _ = adaptive_fields
    window = module.wall_window(geometry)
    assert torch.all(window[geometry[:, 1] <= 0] == 0)
    assert window[0, 2, 5, 5] == 0 < window[1, 2, 5, 5]
    assert window[1, 2, 5, 9] == 0 < window[0, 2, 5, 9]
    # At one grid cell above the wall, the Hann window is attenuated by the cosine ramp.
    assert window[0, 2, 5, 8].item() == pytest.approx(
        module._hann_window[2, 5, 8].item() * .5 * (1 - np.cos(np.pi / 4))
    )
    distance = torch.zeros(module.grid_shape, requires_grad=True)
    wall = module.wall_window(torch.stack((torch.ones_like(distance), distance)))
    assert not wall.count_nonzero()
    assert not torch.autograd.grad(wall.sum(), distance)[0].count_nonzero()
    torch.testing.assert_close(module.wall_window(geometry[1])[0], window[1])


def test_acceleration_ring_weights_and_pair_selection(adaptive_fields):
    module, geometry, pred, target = adaptive_fields
    distances = torch.tensor([-.1, 0., .05, .10, .20, 3.50, 3.51, 5.5, 30.])
    ring_geom = torch.ones_like(geometry[0])
    ring_geom[0, 0, 0, 0] = 0
    ring_geom[1, 0, 0, :len(distances)] = distances
    ring = module.ring_weights(ring_geom)[0, 0, 0, :len(distances)]
    torch.testing.assert_close(ring, torch.tensor([0., 0., .5 * (1 - np.cos(np.pi / 4)), .5, 1., 1.,
                                                  .15 + .85 * np.exp(-.5 * (.01 / 2) ** 2),
                                                  .15 + .85 * np.exp(-.5), .15], dtype=torch.float32))
    leads = torch.tensor([[1, 2, 3, 4], [1, 2, 3, 4]])
    times = torch.tensor([[.2, .5, 1., 1.3], [.3, .6, .8, 1.2]])
    opts = dict(geometry=geometry, pred_phys=pred, target_phys=target, lead_steps=leads, lead_dt_ctu=times)
    delta = (pred - target)[:, :, :3]
    weights = module.ring_weights(geometry)
    acc_error = delta.diff(dim=1) / (2.5 * times.diff(dim=1)[:, :, None, None, None, None])
    by_pair = (acc_error.square().sum(dim=2) * weights[:, None]).sum((-3, -2, -1)) / weights.sum((-3, -2, -1))[:, None]
    torch.testing.assert_close(module("a", **opts)["loss"], by_pair.mean())
    explicit = torch.tensor([[[0, 1], [2, 3]], [[1, 2], [2, 3]]])
    expected = by_pair[torch.arange(2)[:, None], explicit[..., 0]].mean()
    torch.testing.assert_close(module("a", **opts, lead_pair_indices=explicit)["loss"], expected)
    with pytest.raises(ValueError, match="adjacent"):
        module("a", **opts, lead_pair_indices=torch.tensor([[0, 2], [0, 1]]))
    with pytest.raises(ValueError, match="positive"):
        module("a", **{**opts, "lead_dt_ctu": -times})


def test_sdf_spectrum_matches_independent_weighted_fft(adaptive_fields):
    module, geometry, pred, target = adaptive_fields
    grid = module.grid_shape
    _, bins = radial_spectrum_bins(grid, module.spacing_over_d_zyx, 16)
    hann = np.hanning(grid[0])[:, None, None] * np.hanning(grid[1])[None, :, None] * np.hanning(grid[2])
    multiplicity = np.full(grid[-1] // 2 + 1, 2.)
    multiplicity[[0, -1]] = 1.

    def log_shells(velocity, window):
        mean = (velocity * window).sum(axis=(-3, -2, -1), keepdims=True) / window.sum()
        fft = np.fft.rfftn((velocity - mean) * window, axes=(-3, -2, -1), norm="forward")
        power = (np.abs(fft) ** 2).sum(axis=1) * .5 * multiplicity / (np.mean(window ** 2) + 1e-12)
        shells = np.stack([power[:, bins == s].sum(axis=-1) for s in range(16)], axis=-1)
        return np.log10(np.maximum(0.0, shells) + 3e-4)

    errors = []
    for geom, prediction, truth in zip(geometry.numpy(), pred.numpy(), target.numpy(), strict=True):
        window = hann * np.where(geom[0] > .5, .5 * (1 - np.cos(np.pi * np.clip(geom[1] / .25, 0, 1))), 0.)
        errors.append(np.mean((log_shells(prediction[:, :3], window) - log_shells(truth[:, :3], window)) ** 2, axis=-1))
    weights = torch.tensor([[1., 2., 3., 4.], [4., 3., 2., 1.]])
    reference = (np.stack(errors) * weights.numpy()).sum(axis=-1).mean() / 10
    result = module("sdf_spectrum", geometry=geometry, pred_norm=pred, target_norm=target, lead_weights=weights)
    assert result["loss"].item() == pytest.approx(reference, rel=2e-5)


@pytest.mark.parametrize("custom_floor", [None, 8e-4])
def test_spectral_floor_bounds_small_shell_gradients_and_preserves_resolved_sensitivity(custom_floor):
    grid, spacing = (1, 1, 16), (.0625,) * 3
    manifest = {"u0_m_s": 1.0, "spacing_over_d_zyx": spacing}
    kwargs = {} if custom_floor is None else {"spectral_floor": custom_floor}
    module = AdaptiveDecodedPhysicsLoss.from_manifest(manifest, grid, **kwargs)
    floor = 3e-4 if custom_floor is None else custom_floor
    assert module.spectral_floor == floor

    # This cosine has one nonzero rFFT mode with amplitude 1/2 before scaling.
    _, bins = radial_spectrum_bins(grid, spacing, 16)
    shell = bins[0, 0, 4]
    mode = torch.zeros(3, *grid)
    mode[0, 0, 0] = torch.tensor([1., 0., -1., 0.]).repeat(4)
    energy = torch.tensor([floor * 1e-5, floor * 1e3], requires_grad=True)
    velocity = (2.0 * energy.sqrt())[None, :, None, None, None, None] * mode
    log_spectrum = module._spectrum(velocity, torch.ones(1, *grid), module._half_multiplicity)
    actual = log_spectrum[0, :, shell]
    torch.testing.assert_close(actual, (energy + floor).log10())
    # A tiny shift in shell energy sees the same bound as the derivative at zero.
    gradient, = torch.autograd.grad(actual.sum(), energy)
    bound = 1.0 / (floor * np.log(10.0))
    assert gradient[0].item() == pytest.approx(bound, rel=2e-5)
    assert gradient[1].item() == pytest.approx(1.0 / (energy[1].item() * np.log(10.0)), rel=1e-3)


@pytest.mark.parametrize("spectral_floor", [0.0, -1e-4, float("inf"), float("nan")])
def test_spectral_floor_requires_positive_finite_value(spectral_floor):
    with pytest.raises(ValueError, match="spectral_floor must be positive and finite"):
        AdaptiveDecodedPhysicsLoss(u_inf=1., spacing_over_d_zyx=(.1,) * 3, grid_shape=(4, 4, 4),
                                   spectral_floor=spectral_floor)


@pytest.fixture
def fields():
    rng = torch.Generator().manual_seed(19)
    geometry = torch.ones(2, 8, 12, 24)
    geometry[0, :, :2, :3] = 0
    module = DecodedPhysicsLoss.from_synthetic_geometry(geometry, u_inf=-2.5, num_spectrum_shells=16)
    target = torch.randn(2, 4, 4, 8, 12, 24, generator=rng)
    pred = (target + 0.35 * torch.randn(target.shape, generator=rng)).bfloat16()
    return module, pred, target.bfloat16()


def lead_arguments():
    return {
        "lead_steps": torch.tensor([[1, 2, 3, 4], [2, 3, 8, 9]]),
        "lead_dt_ctu": torch.tensor([[.35, .61, .90, 1.21], [.66, .91, 2.43, 2.75]]),
    }


def reference_values(module, term, values, leads):
    values = values.float()
    if term in ("enstrophy", "spectrum"):
        norm = values.flatten(0, 1)
        truth = physics_probe_targets(
            norm, module.fluid_mask.expand(len(norm), -1, -1, -1),
            module.spacing_over_d_zyx, module.num_spectrum_shells,
        )
        if term == "enstrophy":
            return truth["enstrophy_tilde"].log1p()
        return truth["log_spectrum_tilde"]

    values = values / 2.5
    if term in ("du", "pod"):
        zs, ys, xs = [slice(a, b) for a, b in module.roi_spans_zyx]
        crop = values[:, :, :3, zs, ys, xs]
        if term == "du":
            return 1 - crop[:, :, 0].mean((-3, -2, -1))
        centered = crop - module.pod_mean_star
        return torch.stack([(centered * mode).sum((-4, -3, -2, -1)) for mode in module.pod_modes_star], -1)

    columns = []
    for (z0, z1), (y0, y1), (x0, x1) in module.station_spans_zyx:
        columns.append(values[:, :, 1, z0:z1, y0:y1, x0:x1].mean((-3, -2, -1)))
    station = torch.stack(columns, dim=-1)
    if term == "v":
        return station
    dt = leads["lead_dt_ctu"][:, 1::2] - leads["lead_dt_ctu"][:, ::2]
    return (station[:, 1::2] - station[:, ::2]) / dt[..., None]


@pytest.mark.parametrize("term", DECODED_OBSERVABLE_TERMS)
def test_loss_and_gradient_match_decoded_field_reference(fields, term):
    module, pred, target = fields
    pred_phys = pred.clone().requires_grad_()
    pred_norm = pred.clone().requires_grad_()
    target_norm = target.clone().requires_grad_()
    leads = lead_arguments()
    scale = module.term_scales.get(term, torch.ones(1))
    delta = reference_values(module, term, pred, leads) - reference_values(module, term, target, leads)
    with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
        result = module(term, pred_phys=pred_phys, target_phys=target, pred_norm=pred_norm,
                        target_norm=target_norm, **leads)
        perfect = module(term, pred_phys=target, target_phys=target, pred_norm=target,
                         target_norm=target, **leads)
    assert perfect["loss"].item() == perfect["raw_rmse"].item() == 0.0
    assert result["loss"].dtype == torch.float32
    torch.testing.assert_close(result["loss"], (delta / scale).square().mean(), rtol=2e-5, atol=2e-7)
    torch.testing.assert_close(result["raw_rmse"], delta.square().mean().sqrt(), rtol=2e-5, atol=2e-7)
    assert not result["raw_rmse"].requires_grad

    result["loss"].backward()
    uses_norm = term in ("enstrophy", "spectrum")
    grad = pred_norm.grad if uses_norm else pred_phys.grad
    assert grad is not None and grad.isfinite().all() and grad.abs().sum() > 0
    assert target_norm.grad is None
    assert list(module.parameters()) == []
    assert not module.state_dict()


def test_flat_frames_and_compute_all_terms(fields):
    module, pred, target = fields
    args = dict(pred_phys=pred, target_phys=target, pred_norm=pred, target_norm=target)
    result = module.compute_all_terms(**args, **lead_arguments())
    assert tuple(result) == DECODED_OBSERVABLE_TERMS
    assert tuple(module.compute_all_terms(**args, include_ay=False)) == tuple(
        term for term in DECODED_OBSERVABLE_TERMS if term != "ay"
    )
    for term in ("du", "pod", "v", "enstrophy", "spectrum"):
        flat = {k: v.flatten(0, 1) for k, v in args.items()}
        torch.testing.assert_close(module(term, **flat)["loss"], result[term]["loss"])


def test_acceleration_fallback_and_invalid_pairs(fields):
    module, pred, target = fields
    delta_v = reference_values(module, "v", pred, None) - reference_values(module, "v", target, None)
    arguments = dict(pred_phys=pred, target_phys=target)
    steps = torch.tensor([[2, 1, 3, 8], [4, 5, 6, 5]])
    times = steps * .25
    differences = torch.stack([
        delta_v[b, j] - delta_v[b, i]
        for b, row in enumerate(steps.tolist())
        for i in range(len(row)) for j in range(i + 1, len(row)) if row[j] - row[i] == 1
    ]) / .25
    actual = module("ay", **arguments, lead_steps=steps, lead_dt_ctu=times)
    torch.testing.assert_close(actual["loss"], differences.square().mean())
    with pytest.raises(ValueError, match="adjacent"):
        module("ay", **arguments, lead_steps=steps * 10, lead_dt_ctu=times)
    with pytest.raises(ValueError, match="positive"):
        module("ay", **arguments, lead_steps=steps, lead_dt_ctu=-times)
    with pytest.raises(ValueError, match="lead_steps"):
        module("ay", **arguments)


@pytest.mark.parametrize("temporal_80_20", [True, False])
def test_archive_fit_and_cache_exclude_held_out_frames(tmp_path, temporal_80_20):
    shape = (34, 57, 72)
    frames = 15
    source = tmp_path / "flow.h5"
    train_steps = list(range(1, 13)) if temporal_80_20 else [1, 2, 3, 4, 5, 9, 10, 11, 12]
    rng = np.random.default_rng(40)
    with h5py.File(source, "w") as h5:
        flow = h5.create_dataset("flow_fields", shape=(frames, 6, *shape), dtype="f4")
        flow[:, :3] = rng.standard_normal((frames, 3, *shape), dtype="f4")
        h5["step_indices"] = np.arange(1, frames + 1)
        h5["time_nondim_ctu"] = (np.arange(frames) / 5) ** 1.2
        for axis, limit, size, start in zip("zyx", (1., -1., 1.), shape, (25, 42, 54)):
            h5[f"coordinates/{axis}_star"] = limit + (np.arange(size) - start) * .2
    geom = np.ones((2, *shape), dtype=np.float32)
    (tmp_path / "data").mkdir()
    np.save(tmp_path / "data" / "geometry.npy", geom)
    manifest = dict(source=source.name, splits={"train": train_steps}, u0_m_s=2.,
                    spacing_over_d_zyx=[.2, .2, .2], source_step_count=frames)

    def fit():
        return DecodedPhysicsLoss.from_re350k_archive(
            tmp_path, manifest, cadence_stride=2, temporal_80_20=temporal_80_20,
            cache_dir=tmp_path / "cache",
        )

    before = fit()
    cached = fit()
    assert len(list((tmp_path / "cache").glob("*.npz"))) == 1
    assert torch.equal(before.pod_modes_star, cached.pod_modes_star)
    indices = np.array(train_steps) - 1
    with h5py.File(source, "r+") as h5:
        flow = h5["flow_fields"]
        roi = tuple(slice(a, b) for a, b in before.roi_spans_zyx)
        velocity = flow[(indices, slice(0, 3), *roi)]
        stations = np.stack([
            flow[(indices, 1, *(slice(a, b) for a, b in spans))].mean((1, 2, 3), dtype="f8")
            for spans in before.station_spans_zyx
        ], axis=1)
        ctu = h5["time_nondim_ctu"][indices]
        held_out = sorted(set(range(frames)) - set(indices))
        for index in held_out:
            flow[index, :3] = 1.e5

    after = fit()
    assert len(list((tmp_path / "cache").glob("*.npz"))) == 2
    assert torch.equal(before.pod_mean_star, after.pod_mean_star)
    assert torch.equal(before.pod_modes_star, after.pod_modes_star)
    torch.testing.assert_close(before.pod_mean_star, torch.from_numpy(velocity.mean(0, dtype="f8").astype("f4")))
    gram = torch.einsum("mczyx,nczyx->mn", before.pod_modes_star, before.pod_modes_star)
    torch.testing.assert_close(gram, torch.eye(2), atol=2.e-6, rtol=0)
    for term in ("du", "pod", "v", "ay"):
        assert torch.equal(before.term_scales[term], after.term_scales[term])
    pairs = [(i, j) for i, start in enumerate(train_steps) for j, end in enumerate(train_steps)
             if end == start + 2 and start + 1 in train_steps]
    left, right = np.array(pairs).T
    endpoints = np.unique(np.concatenate((left, right)))
    expected_ay = ((stations[right] - stations[left]) / (ctu[right] - ctu[left])[:, None]).std(axis=0)
    deficit = 1. - velocity[:, 0].mean(axis=(1, 2, 3), dtype="f8")
    coefs = np.einsum("nczyx,mczyx->nm", velocity - before.pod_mean_star.numpy(),
                      before.pod_modes_star.numpy(), dtype="f8")
    scales = {
        "du": [deficit[endpoints].std()], "pod": coefs[endpoints].std(0),
        "v": stations[endpoints].std(0), "ay": expected_ay,
    }
    for term, expected in scales.items():
        torch.testing.assert_close(before.term_scales[term], torch.tensor(expected, dtype=torch.float32))


def test_calibrated_weight_resolution():
    assert PHYSICS_TERMS == DECODED_OBSERVABLE_TERMS
    assert RECONSTRUCTION_TERMS == ("velocity", "pressure")
    assert tuple(CALIBRATED_PHYSICS_WEIGHTS) == DECODED_OBSERVABLE_TERMS
    for value in (None, "", " NONE "):
        assert normalize_physics_term(value) is None
        assert resolve_physics_weight(value, -2) == 0.0
    for term in PHYSICS_TERMS:
        assert normalize_physics_term(f" {term.upper()} ") == term
        assert resolve_physics_weight(term) == CALIBRATED_PHYSICS_WEIGHTS[term] > 0
        assert np.isfinite(resolve_physics_weight(term))
        assert resolve_physics_weight(term, 0.) == 0.
    with pytest.raises(ValueError):
        normalize_physics_term("pressure")
    for value in (-0.01, float("nan")):
        with pytest.raises(ValueError):
            resolve_physics_weight("du", value)


def test_zero_scalar_potential_preserves_curl_prediction_and_receives_velocity_gradient():
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        closed = VectorPotentialCurlHead3D(2, use_potential_branch=False)
        torch.manual_seed(42)
        active = VectorPotentialCurlHead3D(2, use_potential_branch=True)
    active.load_state_dict(closed.state_dict(), strict=False)
    torch.nn.init.zeros_(active.phi_proj.weight)
    torch.nn.init.zeros_(active.phi_proj.bias)
    feat = torch.randn(1, 2, 5, 6, 7, generator=torch.Generator().manual_seed(19))
    baseline = closed(feat)
    expanded = active(feat)
    for key in ("norm_fields", "coulomb_gauge_loss"):
        torch.testing.assert_close(expanded[key], baseline[key], rtol=0, atol=0)
    assert active.phi_proj.weight.count_nonzero() == active.phi_proj.bias.count_nonzero() == 0
    assert expanded["harmonic_laplacian_loss"].item() == 0.0

    target_velocity = torch.ones_like(expanded["norm_fields"][:, :3])
    velocity_loss = (expanded["norm_fields"][:, :3] - target_velocity).square().mean()
    gradient, = torch.autograd.grad(velocity_loss, active.phi_proj.weight)
    assert gradient.isfinite().all() and gradient.count_nonzero() > 0
    with torch.no_grad():
        active.phi_proj.weight.add_(gradient, alpha=-1e-4)
    harmonic_loss = active(feat)["harmonic_laplacian_loss"]
    harmonic_gradient, = torch.autograd.grad(harmonic_loss, active.phi_proj.weight)
    assert harmonic_loss.item() > 0 and harmonic_gradient.isfinite().all() and harmonic_gradient.count_nonzero() > 0


def test_head_potential_branch_is_optional():
    closed = VectorPotentialCurlHead3D(2)
    active = VectorPotentialCurlHead3D(2, use_potential_branch=True)
    assert not closed.use_potential_branch and closed.phi_proj is None
    assert active.use_potential_branch and active.phi_proj is not None
    assert set(active.state_dict()) - set(closed.state_dict()) == {"phi_proj.weight", "phi_proj.bias"}


@pytest.mark.parametrize(("aux_key", "projection"), [
    ("coulomb_gauge_loss", "a_proj"),
    ("harmonic_laplacian_loss", "phi_proj"),
])
def test_head_regularizer_keeps_gradients(aux_key, projection):
    head = VectorPotentialCurlHead3D(2, use_potential_branch=True)
    feat = torch.randn(1, 2, 5, 6, 7, generator=torch.Generator().manual_seed(19)).requires_grad_()
    loss = head(feat)[aux_key]
    assert loss.dtype == torch.float32 and loss.item() > 0
    for gradient in torch.autograd.grad(loss, (getattr(head, projection).weight, feat)):
        assert gradient.isfinite().all() and gradient.count_nonzero() > 0


def test_head_regularizer_availability():
    feat = torch.ones(1, 2, 5, 6, 7)
    direct_aux = DirectFieldHead3D(2)(feat)
    curl_aux = VectorPotentialCurlHead3D(2)(feat)
    assert "coulomb_gauge_loss" not in direct_aux
    assert "harmonic_laplacian_loss" not in direct_aux
    assert curl_aux["coulomb_gauge_loss"].requires_grad
    assert curl_aux["harmonic_laplacian_loss"].item() == 0


@pytest.mark.parametrize("head_type", ["head_a", "head_b"])
def test_joint_forecast_decodes_head_losses_at_dimensionless_spacing(head_type):
    class FlattenTime(torch.nn.Module):
        def forward(self, field, geometry):
            return field.flatten(0, 1)

    class LastLatent(torch.nn.Module):
        def forward(self, z, history_b, conditions, origin_s, steps, **kwargs):
            return z[:, -1:].expand(-1, steps, -1, -1, -1, -1), None

    if head_type == "head_b":
        head = VectorPotentialCurlHead3D(4, use_potential_branch=True)
        with torch.no_grad():
            head.phi_proj.weight[0, 0, 1, 1, 1] = 0.1
        expected_powers = {"coulomb_gauge_loss": 2, "harmonic_laplacian_loss": 4}
    else:
        head = DirectFieldHead3D(4)
        expected_powers = {"div_loss": 2}
    default_spacing = (0.11, 0.17, 0.23)
    ae = Flow3DStage1Autoencoder(
        FlattenTime(), torch.nn.Identity(), torch.nn.Identity(), FlattenTime(),
        head, PhysicalReadout3D(), default_spacing_zyx=default_spacing,
    )
    spacing = [2 * value for value in default_spacing]
    model = DeterministicJointForecast(ae, LastLatent())
    history = torch.randn(1, 2, 4, 5, 6, 7, generator=torch.Generator().manual_seed(19))
    geometry = torch.ones(1, 2, 5, 6, 7)
    history_b, future_b = torch.ones(1, 2, 6), torch.ones(1, 1, 6)

    default = ae.decode(history[:, -1:], geometry, b=future_b)
    prediction, _, norm = model(history, history_b, future_b, geometry, [{}], [0.0],
                                 amp=False, return_norm=True)
    torch.testing.assert_close(prediction, default["phys_fields"])
    torch.testing.assert_close(norm, default["norm_fields"])
    default_aux = default["head_aux"]
    output = ae.decode(history[:, -1:], geometry, spacing_zyx=spacing)
    for key, power in expected_powers.items():
        assert default_aux[key].item() > 0
        torch.testing.assert_close(output["head_aux"][key], default_aux[key] / 2 ** power)
