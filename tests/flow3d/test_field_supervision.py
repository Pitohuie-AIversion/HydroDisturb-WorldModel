import numpy as np
import pytest

torch = pytest.importorskip("torch")

from flow3d.data.normalization import Flow3DNormalizer
from flow3d.training.field_losses import grid_harmonic_loss, stat_consistency_loss, vorticity_loss
from flow3d.training.trainer import Flow3DStage1Trainer


def test_masked_curl_loss_matches_uniform_shear_and_ignores_pressure():
    truth = torch.zeros(2, 4, 7, 8, 9)
    predicted = torch.zeros_like(truth)
    predicted[:, 0] = torch.arange(8)[None, :, None] * .25 * 1.4
    predicted[:, 3] = 12.
    mask = torch.ones((2, 1, 7, 8, 9), dtype=torch.bool)
    mask[:, :, 3, 4, 4] = False
    predicted[:, :, 3, 4, 4] = torch.nan
    predicted.requires_grad_()
    loss = vorticity_loss(predicted, truth, mask, (.2, .25, .3))
    assert loss.item() == pytest.approx(1.4 ** 2, rel=1e-6)
    loss.backward()
    assert predicted.grad.isfinite().all() and predicted.grad[:, :3].norm() > 0
    assert torch.count_nonzero(predicted.grad[:, 3]) == 0


def test_grid_harmonic_loss_matches_full_dft_and_masks_gradients():
    rng = np.random.default_rng(33)
    shape = (2, 4, 3, 24, 32)
    gt, pred = (rng.normal(size=shape).astype(np.float32) for _ in range(2))
    mask = rng.uniform(size=(2, 1, 3, 24, 32)) > .1
    mask[0, :, 1] = False
    ny, nx = shape[-2:]
    ky = np.fft.fftfreq(ny)[:, None]
    kx = np.fft.fftfreq(nx)[None, :]
    bins = ((np.hypot(ky, kx) >= .25)
            & (np.abs(ky - np.round(8 * ky) / 8) <= 1 / ny + 1e-12)
            & (np.abs(kx - np.round(8 * kx) / 8) <= 1 / nx + 1e-12))
    window = np.outer(np.hanning(ny), np.hanning(nx))
    expected = []
    for i in range(shape[0]):
        planes = []
        for z, fluid in enumerate(mask[i, 0]):
            if fluid.any():
                amplitudes = []
                for field in (gt, pred):
                    vel = field[i, :3, z]
                    centered = vel - vel[:, fluid].mean(1)[:, None, None]
                    amplitudes.append(abs(np.fft.fft2(centered * (window * fluid), norm="forward")[:, bins]))
                planes.append(np.sum((amplitudes[0] - amplitudes[1])**2) / np.mean((window * fluid)**2))
        expected.append(np.mean(planes))
    gt = torch.from_numpy(np.where(mask, gt, np.nan)).requires_grad_()
    pred = torch.from_numpy(np.where(mask, pred, np.nan)).requires_grad_()
    fluid = torch.from_numpy(mask)
    loss = grid_harmonic_loss(pred, gt, fluid)
    assert loss.item() == pytest.approx(np.mean(expected), rel=1e-5)
    loss.backward()
    assert gt.grad is None and pred.grad.isfinite().all()
    assert pred.grad[:, :3].abs().sum((0, 2, 3, 4)).min() > 0
    assert pred.grad[:, 3].count_nonzero() == 0
    assert pred.grad.masked_select(~fluid).count_nonzero() == 0


def test_grid_harmonic_loss_targets_excess_texture_and_preserves_true_harmonics():
    ky, kx = torch.meshgrid(torch.arange(64), torch.arange(64), indexing="ij")
    gt = torch.zeros(1, 4, 1, 64, 64)
    gt[:, 0] = torch.cos(2 * torch.pi * kx / 4)
    mask = torch.ones_like(gt[:, :1], dtype=torch.bool)
    assert grid_harmonic_loss(gt, gt, mask) == 0.
    suppressed = gt.clone()
    suppressed[:, 0] = 0.
    assert grid_harmonic_loss(suppressed, gt, mask) > .25
    texture = gt.clone()
    texture[:, 2] = torch.cos(torch.pi * ky)
    off_grid = gt.clone()
    off_grid[:, 2] = torch.cos(2 * torch.pi * 20 * (ky + kx) / 64)
    assert grid_harmonic_loss(off_grid, gt, mask) < .01 * grid_harmonic_loss(texture, gt, mask)


@pytest.mark.parametrize("constant", [False, True])
def test_stat_loss_matches_six_si_statistics_and_handles_constant_frames(constant):
    torch.manual_seed(13)
    shape = (3, 4, 5)
    norm = Flow3DNormalizer(scale_floor_uvw=.01, scale_floor_p=.02)
    b = torch.tensor([[1., -2., 5., 9., .01, .02] if constant else [1., -2., 5., 9., 2., .3]])
    pred = torch.ones((1, 4, *shape)) if constant else torch.randn(1, 4, *shape)
    pred[:, 3] += .75
    fluid = torch.ones((1, 1, *shape), dtype=torch.bool)
    fluid[:, :, 1, 2, 3] = False
    pred[:, :, 1, 2, 3] = torch.nan
    pred.requires_grad_()
    scales = b[0, [4, 4, 4, 5, 4, 5]].numpy()
    field = pred[0].detach().numpy() * scales[:4, None, None, None] + b[0, :4, None, None, None].numpy()
    expected = norm.fit_frame(field, fluid[0, 0].numpy()).as_array()
    ref_loss = np.square((expected - b[0].numpy()) / scales).mean()
    loss = stat_consistency_loss(pred, fluid, b, norm.scale_floor_uvw, norm.scale_floor_p)
    np.testing.assert_allclose(loss.item(), ref_loss, rtol=4e-5)
    loss.backward()
    assert pred.grad.isfinite().all() and pred.grad[:, 3].norm() > 0


@pytest.mark.parametrize("weight", [0., .1])
def test_trainer_switches_control_train_and_validation_objectives(tmp_path, weight):
    class Scale(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.tensor(.7))

        def forward(self, field, geometry, b, spacing_zyx):
            return {"norm_fields": field * self.scale, "phys_fields": None}

    cfg = {"runtime": {"num_gpus": 0, "cpu_threads": 2},
           "loss": {"vorticity_weight": weight, "stat_consistency_weight": weight, "grid_harmonic_weight": weight}}
    trainer = Flow3DStage1Trainer(Scale(), cfg, device="cpu", num_gpus=0, amp=False, save_dir=tmp_path)
    field = torch.randn(2, 4, 5, 8, 16)
    batch = {"norm_field": field, "geometry": torch.ones_like(field[:, :2]), "b": torch.ones(2, 6),
             "spacing_star": (.1, .2, .3)}
    before = trainer.evaluate([batch])
    step = trainer.train_step(batch)
    assert set(step.field_losses) == ({"vorticity", "stat_consistency", "grid_harmonic"} if weight else set())
    assert step.loss_aux == pytest.approx(weight * sum(step.field_losses.values()), rel=2e-6)
    assert before.val_loss == pytest.approx(step.total_loss, rel=2e-6)
    assert before.extra == pytest.approx({"val_" + k + "_loss": v for k, v in step.field_losses.items()})
