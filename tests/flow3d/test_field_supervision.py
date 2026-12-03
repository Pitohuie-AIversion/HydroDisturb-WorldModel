import numpy as np
import pytest

torch = pytest.importorskip("torch")

from flow3d.data.normalization import Flow3DNormalizer
from flow3d.training.field_losses import stat_consistency_loss, vorticity_loss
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
           "loss": {"vorticity_weight": weight, "stat_consistency_weight": weight}}
    trainer = Flow3DStage1Trainer(Scale(), cfg, device="cpu", num_gpus=0, amp=False, save_dir=tmp_path)
    field = torch.randn(2, 4, 5, 6, 7)
    batch = {"norm_field": field, "geometry": torch.ones_like(field[:, :2]), "b": torch.ones(2, 6),
             "spacing_star": (.1, .2, .3)}
    before = trainer.evaluate([batch])
    step = trainer.train_step(batch)
    assert set(step.field_losses) == ({"vorticity", "stat_consistency"} if weight else set())
    assert step.loss_aux == pytest.approx(weight * sum(step.field_losses.values()), rel=2e-6)
    assert before.val_loss == pytest.approx(step.total_loss, rel=2e-6)
    assert before.extra == pytest.approx({"val_" + k + "_loss": v for k, v in step.field_losses.items()})
