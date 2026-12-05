from __future__ import annotations

import numpy as np
import pytest

torch = pytest.importorskip("torch")
import torch.nn as nn

from stage1.config import GridConfig, LossConfig, ModelConfig, Stage1Config
from stage1.losses.reconstruction import divergence_loss, masked_mse, total_loss, vorticity_loss
from stage1.models.dcae import Stage1DC_AE
from stage1.physics.operators import (
    build_full_3d_stencil_mask,
    centered_difference,
    divergence,
    masked_mean,
    vorticity_z,
)
from stage1.physics.torch_operators import (
    torch_build_full_3d_stencil_mask,
    torch_curl,
    torch_divergence,
)
from stage1.training import Stage1Trainer


def _make_obstacle_mask_np(shape: tuple[int, int, int] = (6, 7, 8)) -> np.ndarray:
    mask = np.ones(shape, dtype=np.float32)
    mask[2:4, 3:5, 3:5] = 0.0
    return mask


def test_numpy_operators_and_losses_ignore_solid_nans():
    shape = (6, 7, 8)
    spacing = (0.2, 0.25, 0.5)
    mask = _make_obstacle_mask_np(shape)
    z = np.arange(shape[0], dtype=np.float32)[:, None, None] * spacing[0]
    y = np.arange(shape[1], dtype=np.float32)[None, :, None] * spacing[1]
    x = np.arange(shape[2], dtype=np.float32)[None, None, :] * spacing[2]

    u_clean = 1.5 * x + 2.0 * y + 0.0 * z
    v_clean = -1.5 * y + 0.5 * x + 0.0 * z
    w_clean = 0.25 * z + 0.0 * y + 0.0 * x
    p_clean = x - y + z

    solid = mask < 0.5
    u_clean[solid] = 0.0
    v_clean[solid] = 0.0
    w_clean[solid] = 0.0
    p_clean[solid] = 0.0

    u_nan = u_clean.copy()
    v_nan = v_clean.copy()
    w_nan = w_clean.copy()
    p_nan = p_clean.copy()
    u_nan[solid] = np.nan
    v_nan[solid] = np.inf
    w_nan[solid] = -np.inf
    p_nan[solid] = np.nan

    valid_3d = build_full_3d_stencil_mask(mask)
    assert np.allclose(centered_difference(u_nan, spacing[2], -1, valid_3d), centered_difference(u_clean, spacing[2], -1, valid_3d))
    assert np.all(np.isfinite(centered_difference(u_nan, spacing[2], -1)))

    div_nan = divergence(u_nan, v_nan, w_nan, spacing, mask)
    div_clean = divergence(u_clean, v_clean, w_clean, spacing, mask)
    assert np.all(np.isfinite(div_nan))
    assert np.allclose(div_nan, div_clean)

    vort_nan = vorticity_z(u_nan, v_nan, spacing, mask)
    vort_clean = vorticity_z(u_clean, v_clean, spacing, mask)
    assert np.all(np.isfinite(vort_nan))
    assert np.allclose(vort_nan, vort_clean)

    assert np.isfinite(masked_mean(u_nan, mask))
    assert np.isclose(masked_mean(u_nan, mask), masked_mean(u_clean, mask))

    pred_nan = np.stack([u_nan, v_nan, w_nan, p_nan], axis=0)[None]
    pred_clean = np.stack([u_clean, v_clean, w_clean, p_clean], axis=0)[None]
    target_nan = np.zeros_like(pred_nan)
    target_nan[:, :, solid] = np.nan
    target_clean = np.zeros_like(pred_clean)
    mask_b = mask[None]

    assert np.isclose(masked_mse(pred_nan, target_nan, mask_b), masked_mse(pred_clean, target_clean, mask_b))
    assert np.isclose(divergence_loss(pred_nan[:, :3], spacing, mask_b), divergence_loss(pred_clean[:, :3], spacing, mask_b))
    assert np.isclose(
        vorticity_loss(pred_nan[:, :3], target_nan[:, :3], spacing, mask_b),
        vorticity_loss(pred_clean[:, :3], target_clean[:, :3], spacing, mask_b),
    )
    losses_nan = total_loss(
        pred_nan, target_nan, mask_b, spacing,
        weights={"reconstruction": 1.0, "divergence": 0.5, "vorticity": 0.25},
    )
    losses_clean = total_loss(
        pred_clean, target_clean, mask_b, spacing,
        weights={"reconstruction": 1.0, "divergence": 0.5, "vorticity": 0.25},
    )
    for key in ("total", "reconstruction", "divergence", "vorticity"):
        assert np.isfinite(losses_nan[key])
        assert np.isclose(losses_nan[key], losses_clean[key])


def test_numpy_and_torch_divergence_use_full_3d_joint_stencil_mask():
    shape = (6, 7, 8)
    spacing = (0.5, 0.25, 0.125)
    mask = _make_obstacle_mask_np(shape)

    z = np.arange(shape[0], dtype=np.float32)[:, None, None] * spacing[0]
    y = np.arange(shape[1], dtype=np.float32)[None, :, None] * spacing[1]
    x = np.arange(shape[2], dtype=np.float32)[None, None, :] * spacing[2]

    # Case 1: Incompressible 3D linear field (du/dx + dv/dy + dw/dz = 2 + 3 - 5 = 0).
    # Single-axis independent masks would give spurious non-zero divergence at z=0 and z-neighbors of obstacle.
    u = 2.0 * x + 0.0 * y + 0.0 * z
    v = 3.0 * y + 0.0 * x + 0.0 * z
    w = -5.0 * z + 0.0 * x + 0.0 * y

    div_np = divergence(u, v, w, spacing, mask)
    assert np.allclose(div_np, 0.0, atol=1e-6)

    vel_t = torch.from_numpy(np.stack([u, v, w], axis=0))[None]
    mask_t = torch.from_numpy(mask)[None, None]
    div_t = torch_divergence(vel_t, mask_t, spacing)
    assert torch.allclose(div_t, torch.zeros_like(div_t), atol=1e-6)

    # Case 2: Purely du/dx = 2.0 field; invalid Z or Y stencils (e.g. z=0 or obstacle Z-neighbors) must be zeroed.
    zeros = np.zeros_like(u)
    div_x_np = divergence(u, zeros, zeros, spacing, mask)
    valid_np = build_full_3d_stencil_mask(mask) > 0.5
    assert np.all(div_x_np[~valid_np] == 0.0)
    assert np.allclose(div_x_np[valid_np], 2.0, atol=1e-6)
    # Specifically verify an obstacle Z-neighbor where X-stencil is valid but Z-stencil is invalid:
    assert valid_np[1, 3, 3] == False  # noqa: E712
    assert div_x_np[1, 3, 3] == 0.0

    vel_x_t = torch.from_numpy(np.stack([u, zeros, zeros], axis=0))[None]
    div_x_t = torch_divergence(vel_x_t, mask_t, spacing)
    valid_t = torch_build_full_3d_stencil_mask(mask_t) > 0.5
    assert torch.all(div_x_t[~valid_t] == 0.0)
    assert torch.allclose(div_x_t[valid_t], torch.full_like(div_x_t[valid_t], 2.0), atol=1e-6)


def test_torch_divergence_and_curl_scrub_solid_nans_and_preserve_autograd():
    torch.manual_seed(7)
    shape = (6, 7, 8)
    spacing = (0.2, 0.25, 0.3)
    mask = torch.from_numpy(_make_obstacle_mask_np(shape))[None, None]
    solid = mask.expand(1, 3, *shape) < 0.5

    vel_clean = torch.randn(1, 3, *shape, dtype=torch.float32)
    vel_clean = torch.where(solid, torch.zeros_like(vel_clean), vel_clean).requires_grad_(True)

    vel_nan = torch.where(solid, torch.full_like(vel_clean.detach(), float("nan")), vel_clean.detach()).requires_grad_(True)

    div_clean = torch_divergence(vel_clean, mask, spacing)
    div_nan = torch_divergence(vel_nan, mask, spacing)
    assert torch.isfinite(div_nan).all()
    assert torch.allclose(div_nan, div_clean, atol=1e-6)

    curl_clean = torch_curl(vel_clean, mask, spacing)
    curl_nan = torch_curl(vel_nan, mask, spacing)
    assert torch.isfinite(curl_nan).all()
    assert torch.allclose(curl_nan, curl_clean, atol=1e-6)

    loss_nan = div_nan.square().sum() + curl_nan.square().sum()
    loss_nan.backward()
    assert vel_nan.grad is not None
    assert torch.isfinite(vel_nan.grad).all()
    assert torch.all(vel_nan.grad[solid] == 0.0)
    assert vel_nan.grad[~solid].norm() > 0.0


def test_stage1_trainer_vorticity_loss_and_solid_nan_sanitization():
    class ScaleFieldModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = nn.Parameter(torch.tensor(0.5, dtype=torch.float32))

        def forward(self, batch: torch.Tensor) -> dict[str, torch.Tensor]:
            # Deliberately retain solid-region values (and if unmasked, test loss sanitization too)
            scaled_fields = batch[:, :4] * self.scale
            recon = torch.cat((scaled_fields, batch[:, 4:6]), dim=1)
            return {"z_clean": scaled_fields, "reconstruction": recon}

    shape = (8, 8, 8)
    spacing = (0.2, 0.25, 0.3)
    mask_np = np.ones(shape, dtype=np.float32)
    mask_np[3:5, 3:5, 3:5] = 0.0
    y = torch.arange(shape[1], dtype=torch.float32)[None, :, None] * spacing[1]

    # u = 1.6 * y -> du/dy = 1.6 -> curl_z = -1.6; pred has scale=0.5 so curl_err_z = (0.5 - 1.0) * (-1.6) = 0.8
    # |curl_err|^2 = 0.8^2 = 0.64 on every valid 3D stencil cell.
    batch = torch.zeros(1, 6, *shape, dtype=torch.float32)
    batch[:, 0] = 1.6 * y
    batch[:, 4] = torch.from_numpy(mask_np)
    # Inject NaNs inside solid cells
    solid = batch[:, 4:5] < 0.5
    batch[:, :4] = torch.where(solid.expand(-1, 4, -1, -1, -1), torch.tensor(float("nan")), batch[:, :4])

    cfg_zero = Stage1Config(
        grid=GridConfig(spatial_size=shape, spacing=spacing),
        model=ModelConfig(latent_channels=8, base_channels=8, hard_mask_output=False),
        loss=LossConfig(reconstruction_weight=0.0, divergence_weight=0.0, vorticity_weight=0.0),
    )
    trainer_zero = Stage1Trainer(model=ScaleFieldModel(), config=cfg_zero)
    res_zero = trainer_zero.train_step(batch)
    assert res_zero.vorticity == 0.0
    assert res_zero.loss == 0.0

    cfg_vort = Stage1Config(
        grid=GridConfig(spatial_size=shape, spacing=spacing),
        model=ModelConfig(latent_channels=8, base_channels=8, hard_mask_output=False),
        loss=LossConfig(reconstruction_weight=0.0, divergence_weight=0.0, vorticity_weight=1.5),
    )
    model_vort = ScaleFieldModel()
    trainer_vort = Stage1Trainer(model=model_vort, config=cfg_vort)
    # Inspect gradient before step by running a forward/backward or checking parameter update
    initial_scale = float(model_vort.scale.detach())
    res_vort = trainer_vort.train_step(batch)
    assert np.isfinite(res_vort.loss)
    assert res_vort.vorticity == pytest.approx(0.64, rel=1e-5)
    assert res_vort.loss == pytest.approx(1.5 * 0.64, rel=1e-5)
    # Optimizer updated scale toward 1.0 because vorticity gradient wrt scale was non-zero and finite
    assert float(model_vort.scale.detach()) > initial_scale


def test_stage1_trainer_with_real_dcae_handles_solid_nans_and_vorticity_grads():
    torch.manual_seed(11)
    shape = (8, 8, 8)
    spacing = (0.05, 0.05, 0.05)
    cfg = Stage1Config(
        grid=GridConfig(spatial_size=shape, spacing=spacing),
        model=ModelConfig(latent_channels=8, base_channels=8, hard_mask_output=False),
        loss=LossConfig(reconstruction_weight=1.0, divergence_weight=0.1, vorticity_weight=0.2),
    )
    model = Stage1DC_AE(latent_channels=8, base_channels=8, hard_mask_output=False)
    trainer = Stage1Trainer(model=model, config=cfg)

    batch = torch.randn(1, 6, *shape, dtype=torch.float32)
    mask = torch.ones(1, 1, *shape, dtype=torch.float32)
    mask[:, :, 3:5, 3:5, 3:5] = 0.0
    batch[:, 4:5] = mask
    batch[:, 5:6] = 0.5
    # Poison solid cells with NaN and Inf
    solid = (mask < 0.5).expand(-1, 4, -1, -1, -1)
    batch[:, :4] = torch.where(solid, torch.tensor(float("nan")), batch[:, :4])

    res = trainer.train_step(batch)
    assert np.isfinite(res.loss)
    assert np.isfinite(res.reconstruction)
    assert np.isfinite(res.divergence)
    assert np.isfinite(res.vorticity) and res.vorticity > 0.0
    for name, param in model.named_parameters():
        assert torch.isfinite(param).all(), f"non-finite param after step: {name}"
        if param.grad is not None:
            assert torch.isfinite(param.grad).all(), f"non-finite grad on {name}"


def test_stage1_trainer_blocks_solid_nan_emitted_by_model_prediction():
    class SolidNaNModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.bias = nn.Parameter(torch.tensor(0.25, dtype=torch.float32))

        def forward(self, batch: torch.Tensor) -> dict[str, torch.Tensor]:
            # Add learnable bias in fluid cells, emit NaN in solid cells of prediction.
            solid = batch[:, 4:5] < 0.5
            fields = batch[:, :4] + self.bias
            fields = torch.where(solid.expand(-1, 4, -1, -1, -1), torch.tensor(float("nan")), fields)
            return {"z_clean": fields, "reconstruction": torch.cat((fields, batch[:, 4:6]), dim=1)}

    shape = (8, 8, 8)
    spacing = (0.2, 0.25, 0.3)
    cfg = Stage1Config(
        grid=GridConfig(spatial_size=shape, spacing=spacing),
        model=ModelConfig(latent_channels=8, base_channels=8, hard_mask_output=False),
        loss=LossConfig(reconstruction_weight=1.0, divergence_weight=0.5, vorticity_weight=0.5),
    )
    model = SolidNaNModel()
    trainer = Stage1Trainer(model=model, config=cfg)

    batch = torch.zeros(1, 6, *shape, dtype=torch.float32)
    batch[:, 4] = 1.0
    batch[:, 4, 3:5, 3:5, 3:5] = 0.0
    res = trainer.train_step(batch)
    assert np.isfinite(res.loss)
    assert res.reconstruction == pytest.approx(0.25 ** 2, rel=1e-5)
    assert res.divergence == pytest.approx(0.0, abs=1e-6)
    assert res.vorticity == pytest.approx(0.0, abs=1e-6)
    assert torch.isfinite(model.bias) and float(model.bias.detach()) < 0.25
