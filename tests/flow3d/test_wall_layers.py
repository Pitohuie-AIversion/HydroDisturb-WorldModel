import numpy as np
import pytest

from flow3d.physics.wall_layers import fluid_layer_faces, prepare_first_shell_velocity, velocity_jump


def test_oriented_faces_cover_layers_once_without_joining_opposite_domain_faces():
    fluid = np.ones((3, 6, 4), dtype=bool)
    fluid[:, 0, :] = False
    layers, faces = fluid_layer_faces(fluid, 3)
    ids = np.arange(fluid.size).reshape(fluid.shape)
    for index, layer in enumerate(layers, start=1):
        np.testing.assert_array_equal(layer, ids[:, index, :].ravel())
    for index, (inner, outer) in enumerate(faces):
        assert set(zip(inner, outer)) == set(zip(layers[index], layers[index + 1]))
        assert len(inner) == len(layers[index])


def test_velocity_jump_matches_nonzero_shear_and_penalizes_reversed_shear():
    torch = pytest.importorskip("torch")
    faces = (torch.tensor([0, 1]), torch.tensor([1, 2]))
    truth = torch.tensor([[0., 1., 2.], [4., 3., 2.], [2., 2., 2.]])
    np.testing.assert_array_equal(velocity_jump(truth, faces), [[1., 1.], [-1., -1.], [0., 0.]])
    prediction = (-truth).requires_grad_()
    error = velocity_jump(prediction, faces) - velocity_jump(truth, faces)
    loss = error.square().sum(dim=0).mean()
    assert loss.item() == 8.0
    loss.backward()
    assert prediction.grad is not None and prediction.grad.norm() > 0


def test_first_shell_pairs_sampled_velocity_components_on_anisotropic_grid():
    spacing = (.04, .03, .02)
    z, y, x = np.indices((5, 13, 16))
    sdf = (.6 * x * spacing[2] + .8 * y * spacing[1] - .23) / .3
    shell = prepare_first_shell_velocity(sdf >= 0, sdf, spacing)
    pred = np.full((4, *sdf.shape), np.nan)
    truth = np.full_like(pred, np.nan)
    # A time-varying axial component is tangential to this oblique wall.
    axial = (z.ravel()[shell.indices] % 2) * 3.
    pred.reshape(4, -1)[:3, shell.indices] = np.array([
        np.full_like(axial, 1.2 - .8), np.full_like(axial, 1.6 + .6), axial,
    ])
    truth.reshape(4, -1)[:3, shell.indices] = 0.
    scores = shell.measure(pred, truth)
    assert scores["normal_velocity_rmse_m_s"] == pytest.approx(2.)
    assert scores["tangential_velocity_rmse_m_s"] == pytest.approx(np.sqrt(1. + np.mean(axial**2)))
    assert scores["velocity_vector_rmse_m_s"] == pytest.approx(np.sqrt(5. + np.mean(axial**2)))
    with pytest.raises(ValueError, match="undefined SDF normal"):
        prepare_first_shell_velocity(sdf >= 0, np.zeros_like(sdf), spacing)
