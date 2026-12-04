import numpy as np
import pytest
from copy import deepcopy

torch = pytest.importorskip("torch")

from flow3d.metrics.reconstruction import compute_3d_energy_spectrum
from flow3d.models import Flow3DStage1Autoencoder
from flow3d.models.heads import _trainer_shard_output
from flow3d.training.probe import physics_probe_targets
from flow3d.training.trainer import Flow3DStage1Trainer


@pytest.mark.parametrize("nx", [10, 11])
def test_cfd_probe_targets_match_analytic_shear_and_g1_fft(nx):
    shape = (7, 9, nx)
    spacing = (0.18, 0.13, 0.09)
    obs = np.zeros((2, 4, *shape), np.float32)
    mask = np.ones((2, *shape), bool)
    mask[:, 3, 3, 3] = False
    obs[0, 0] = 0.7 * np.arange(shape[1])[None, :, None] * spacing[1] + 2.
    obs[1, :3] = 1.
    obs[:, :, 3, 3, 3] = np.nan
    raw = torch.tensor(obs, requires_grad=True)
    target = physics_probe_targets(raw, torch.as_tensor(mask), spacing, 5)
    assert not any(value.requires_grad for value in target.values())
    np.testing.assert_allclose(target["enstrophy_tilde"].ravel(), [0.5 * 0.7 ** 2, 0], rtol=2e-6)
    for i in range(2):
        _, e = compute_3d_energy_spectrum(obs[i, :3], mask[i], spacing, num_bins=5)
        np.testing.assert_allclose(target["log_spectrum_tilde"][i], np.log10(e.clip(min=1e-16)), atol=1e-5)
    with pytest.raises(ValueError, match="no full fluid derivative stencil"):
        physics_probe_targets(raw, torch.zeros_like(torch.as_tensor(mask)), spacing, 5)


def test_official_trainer_supervises_encoder_and_both_heads_without_decoder_loss(tmp_path):
    torch.manual_seed(28)
    cfg = {"encoder": {"base_channels": 8, "latent_channels": 32},
           "spatial_transformer": {"num_heads": 4, "mlp_dim": 64}, "latent_norm": {"num_groups": 4},
           "head": {"type": "head_a"}, "probe": {"enabled": True, "hidden_dim": 16, "spectrum_bins": 4, "loss_weight": .02},
           "loss": {"reconstruction_weight": 0., "pressure_weight": 0., "divergence_weight": 0.},
           "runtime": {"cpu_threads": 2}}
    model = Flow3DStage1Autoencoder.from_config(cfg)
    t = Flow3DStage1Trainer(model, cfg, device="cpu", num_gpus=0, amp=False, save_dir=tmp_path)
    field = torch.randn(2, 4, 8, 16, 24)
    geo = torch.ones_like(field[:, :2])
    batch = {"norm_field": field, "geometry": geo, "spacing_star": (0.1, 0.2, 0.3)}
    step = t.train_step(batch)
    assert step.probe_enstrophy_loss > 0 and step.probe_log_spectrum_loss > 0
    assert step.total_loss == pytest.approx(.02 * (step.probe_enstrophy_loss + step.probe_log_spectrum_loss))
    for parameter in (model.encoder.stem_conv.weight, model.probe.enstrophy_head.weight, model.probe.spectrum_head.weight):
        assert torch.isfinite(parameter.grad).all() and parameter.grad.abs().max() > 0.
    with torch.no_grad():
        out = model(field, geo, spacing_zyx=batch["spacing_star"], run_probe=True)
        for phase in ("train", "validation"):
            assert _trainer_shard_output(out, phase)["probe"] is out["probe"]
    result = t.evaluate([batch])
    assert set(result.extra) == {"val_probe_enstrophy_loss", "val_probe_log_spectrum_loss"}
    assert result.val_loss == pytest.approx(.02 * sum(result.extra.values()))


@pytest.mark.parametrize(("skip_readout", "use_cache"), [(True, False), (False, True), (True, True)])
def test_training_fast_paths_preserve_curl_update_and_validation(tmp_path, monkeypatch, skip_readout, use_cache):
    from flow3d.training import probe

    torch.manual_seed(42)
    cfg = {"encoder": {"base_channels": 8, "latent_channels": 32},
           "spatial_transformer": {"num_heads": 4, "mlp_dim": 64},
           "latent_norm": {"type": "affine_free_rmsnorm"},
           "head": {"type": "head_b", "separate_mean_potential": False},
           "probe": {"enabled": True, "hidden_dim": 16, "spectrum_bins": 4},
           "loss": {"stat_consistency_weight": 0.1}, "runtime": {"cpu_threads": 2}}
    model = Flow3DStage1Autoencoder.from_config(cfg)
    reference = Flow3DStage1Trainer(model, cfg, device="cpu", num_gpus=0, amp=False, save_dir=tmp_path)
    fast_cfg = deepcopy(cfg)
    fast_cfg["runtime"].update(skip_train_phys_readout=skip_readout, use_cached_probe_targets=use_cache)
    faster = Flow3DStage1Trainer(deepcopy(model), fast_cfg, device="cpu", num_gpus=0, amp=False, save_dir=tmp_path)
    field = torch.randn(2, 4, 8, 16, 24)
    geometry = torch.ones_like(field[:, :2])
    geometry[:, 0, :, 4:7, 8:11] = 0.
    batch = {"norm_field": field, "phys_field": field, "geometry": geometry, "spacing_star": (.1, .2, .3),
             "b": torch.tensor([[0., 0., 0., 0., 1., 1.]]).repeat(2, 1)}
    target = physics_probe_targets(field, geometry[:, :1], batch["spacing_star"], 4)
    baseline = reference.train_step(batch)
    calls = []
    def targets(*args):
        calls.append("target")
        return physics_probe_targets(*args)
    monkeypatch.setattr(probe, "physics_probe_targets", targets)
    faster.model.readout.register_forward_hook(lambda *args: calls.append("readout"))
    result = faster.train_step(dict(batch, physics_probe_targets=target))
    assert calls.count("target") == (not use_cache) and calls.count("readout") == (not skip_readout)
    for key in ("total_loss", "probe_enstrophy_loss", "probe_log_spectrum_loss", "grad_norm"):
        assert getattr(result, key) == getattr(baseline, key)
    for online, control in zip(faster.model.parameters(), reference.model.parameters(), strict=True):
        torch.testing.assert_close(online, control, rtol=0, atol=0)
        torch.testing.assert_close(online.grad, control.grad, rtol=0, atol=0)
    calls.clear()
    assert faster.evaluate([batch]).rmse_p_pa > 0
    assert calls == ["readout", "target"]
    if use_cache:
        with pytest.raises(ValueError, match="requires physics_probe_targets"):
            faster.train_step(batch)
