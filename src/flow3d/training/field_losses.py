"""Stage 1 physical losses on decoded normalized fields and their observed reference frame."""

from functools import lru_cache

from flow3d.physics.torch_operators import torch_build_full_3d_stencil_mask, torch_curl_h


@lru_cache(maxsize=8)
def _grid_harmonic_bins(ny, nx, device):
    import torch

    # Frequencies in cycles per grid cell. Keep the same +/-1 DFT-bin
    # neighborhoods around multiples of 1/8 that the wake-slice audit used.
    fy = torch.fft.fftfreq(ny, dtype=torch.float64, device=device)
    fx = torch.fft.rfftfreq(nx, dtype=torch.float64, device=device)
    near_y = (fy * ny - (fy * 8).round() * (ny / 8)).abs() <= 1 + 1e-9
    near_x = (fx * nx - (fx * 8).round() * (nx / 8)).abs() <= 1 + 1e-9
    short = fy[:, None].square() + fx.square() >= .25 ** 2
    iy, ix = torch.where(near_y[:, None] & near_x & short)
    hermitian = torch.where((ix == 0) | (ix * 2 == nx), 1., 2.)
    wy = torch.hann_window(ny, periodic=False, dtype=torch.float32, device=device)
    wx = torch.hann_window(nx, periodic=False, dtype=torch.float32, device=device)
    return wy[:, None] * wx, iy, ix, hermitian


def grid_harmonic_loss(predicted, observed, fluid_mask):
    """Match per-component short-wave spectral amplitudes in each y-x plane.

    Inputs are normalized [B,4,Z,Y,X] fields and a [B,1,Z,Y,X] fluid mask.
    Sum squared amplitude differences over the chosen frequencies and u,v,w,
    normalizing by valid taper power and averaging over supported planes and frames.
    This keeps the loss in the same squared normalized velocity units as spatial MSE.
    """
    import torch

    if predicted.ndim != 5 or predicted.shape[1] != 4 or observed.shape != predicted.shape:
        raise ValueError("grid harmonic loss expects matching [B,4,Z,Y,X] fields")
    if fluid_mask.shape != predicted[:, :1].shape:
        raise ValueError("grid harmonic loss expects a matching [B,1,Z,Y,X] fluid mask")
    ny, nx = predicted.shape[-2:]
    if min(ny, nx) < 8:
        raise ValueError("grid harmonic loss needs at least eight cells in y and x")
    window, iy, ix, weights = _grid_harmonic_bins(ny, nx, predicted.device)
    with torch.autocast(predicted.device.type, enabled=False):
        losses = []
        # Keep FFT workspaces to one frame; only selected complex bins need
        # to survive until backward. The three velocity channels remain separate.
        for pred, truth, fluid in zip(predicted, observed.detach(), fluid_mask, strict=True):
            fluid = fluid > .5
            counts = fluid.sum((-2, -1), keepdim=True).clamp_min(1)
            taper = fluid * window
            power = taper.square().mean((-2, -1)).squeeze(0)
            valid = power > 0
            if not valid.any():
                raise ValueError("grid harmonic loss needs a fluid cell inside the Hann window in every frame")

            def amplitudes(frame):
                clean = torch.where(fluid, frame[:3].float(), 0.)
                centered = clean - clean.sum((-2, -1), keepdim=True) / counts
                transform = torch.fft.rfft2(centered * taper, norm="forward")
                return transform[..., iy, ix].abs()

            residual = amplitudes(pred) - amplitudes(truth)
            energy = (residual.square() * weights).sum((0, 2))
            losses.append((energy[valid] / power[valid]).mean())
        return torch.stack(losses).mean()


def vorticity_loss(predicted, observed, fluid_mask, spacing_star):
    """Mean squared curl-vector error in (x/D, ũ), averaged within each frame then over frames."""
    import torch

    fluid = fluid_mask[:, 0]
    valid = torch_build_full_3d_stencil_mask(fluid).bool()
    counts = valid.sum((-3, -2, -1))
    if (counts == 0).any():
        raise ValueError("vorticity supervision requires an interior fluid stencil in every frame")
    error = torch.where(fluid_mask, predicted[:, :3].float() - observed[:, :3].float(), 0.)
    omega = torch_curl_h(error, spacing_star, mask=fluid)
    return ((omega.square().sum(1) * valid).sum((-3, -2, -1)) / counts).mean()


def stat_consistency_loss(predicted, fluid_mask, b, scale_floor_uvw, scale_floor_p):
    """MSE of the six reconstructed SI statistics relative to the frame's observed scales.

    For x̂=μ+σ·x̃, (mean(x̂)−μ)/σ is mean(x̃). Likewise a reconstructed scale
    divided by σ is max(std(x̃),floor/σ), with joint variance for u,v,w.
    Working in normalized coordinates avoids cancellation at large SI offsets.
    """
    import torch

    if b is None or b.shape != (len(predicted), 6) or not b.isfinite().all() or (b[:, 4:] <= 0).any():
        raise ValueError("stat_consistency_weight needs finite observed b and positive velocity/pressure scales")
    counts = fluid_mask.sum((-3, -2, -1))
    if (counts == 0).any():
        raise ValueError("statistics supervision requires fluid cells in every frame")
    clean = torch.where(fluid_mask, predicted.float(), 0.)
    means = clean.sum((-3, -2, -1)) / counts
    centered = torch.where(fluid_mask, clean - means[..., None, None, None], 0.)
    variances = centered.square().sum((-3, -2, -1)) / counts
    joint = torch.stack((variances[:, :3].sum(1), variances[:, 3]), dim=1)
    floors = b.new_tensor([scale_floor_uvw, scale_floor_p], dtype=torch.float64)
    # Clamp before sqrt so a spatially constant field also has finite derivatives.
    ratios = torch.maximum(joint.double(), (floors / b[:, 4:].double()).square()).sqrt()
    return torch.cat((means, ratios.float() - 1.), dim=1).square().mean()
