import torch

from scripts.train_g56_rollout_energy import energy_loss
from scripts.train_g56_rollout_energy import free_endpoints
from scripts.train_g56_rollout_energy import gradient_audit
from flow3d.models.flow_matching import FlowMatchingForecaster


def test_energy_loss_uses_only_masked_velocity_fluctuations():
    target = torch.randn(2, 4, 2, 3, 4, requires_grad=True)
    mask = torch.ones(2, 1, 2, 3, 4)
    mask[..., -1] = 0
    pred = (target.detach()*2 + .7).requires_grad_(True)
    loss, energy, truth = energy_loss(pred, target, mask)
    torch.testing.assert_close(energy, truth*4)
    torch.testing.assert_close(loss, torch.tensor(4.).log().square())
    loss.backward()
    assert pred.grad[:, :3].norm() > 0
    assert torch.count_nonzero(pred.grad[:, 3]) == torch.count_nonzero(pred.grad[..., -1]) == 0
    assert target.grad is None


def test_free_rollout_energy_only_reaches_current_latent_path():
    torch.manual_seed(125)
    model = FlowMatchingForecaster(8, 4, 12, 2, candidate_conditions=True, structured_actions=True,
                                   history_secant=False, history_clock_cap=2)
    z = torch.randn(1, 6, 8, 1, 2, 2, requires_grad=True)
    b = (torch.rand(1, 6, 6) + 1).requires_grad_()
    leads = []
    for h, zp, bp in free_endpoints(model, z, b, [{"dt_phys_s": .05, "dt_ctu": .1}], [0.],
                                     torch.Generator().manual_seed(88)):
        loss = energy_loss(zp[:, :4], torch.randn_like(zp[:, :4]), torch.ones_like(zp[:, :1]))[0]
        gradient_audit(loss, zp, bp, model)
        detached_inputs = [z, b, *(leads[-1][1:] if leads else ())]
        assert all(v is None for v in torch.autograd.grad(loss, detached_inputs, allow_unused=True))
        leads.append((h, zp, bp))
    assert [h for h, *_ in leads] == [2, 4]
