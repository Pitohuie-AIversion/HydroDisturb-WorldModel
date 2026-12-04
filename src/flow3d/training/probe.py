"""Reference labels for the two dimensionless Stage 1 latent probe outputs."""

from functools import lru_cache
import math

import numpy as np

from flow3d.metrics.reconstruction import radial_spectrum_bins
from flow3d.physics.torch_operators import torch_build_full_3d_stencil_mask, torch_curl_h


@lru_cache(maxsize=4)
def _spectrum_grid(shape, spacing, bins, device):
    import torch

    _, indices = radial_spectrum_bins(shape, spacing, bins)
    # Both excluded tails go into a final, discarded accumulator.
    indices = np.where((indices < 0) | (indices >= bins), bins, indices)
    index = torch.as_tensor(indices.ravel(), device=device)
    wz, wy, wx = (torch.hann_window(n, periodic=False, dtype=torch.float64, device=device) for n in shape)
    window = wz[:, None, None] * wy[None, :, None] * wx[None, None, :]
    nx = shape[-1]
    multiplicity = torch.full((nx // 2 + 1,), 2., dtype=window.dtype, device=device)
    multiplicity[0] = 1.
    if nx % 2 == 0:
        multiplicity[-1] = 1.
    prefactor = .5 * multiplicity / (window.square().mean() + 1e-12)
    return index, window, prefactor


def physics_probe_targets(norm_field, fluid_mask, spacing_star, spectrum_bins):
    """Compute same-frame targets from observed ũ=(u−μ)/σuvw and coordinates x/D.

    Enstrophy is half the mean squared curl on fluid cells with a full stencil.
    Spectral labels are log10 shell-integrated energies (floor 1e-16), with the
    same fluid demeaning, Hann window, Hermitian weights and shells as the G1 metric.
    """
    import torch

    if norm_field.ndim != 5 or norm_field.shape[1] != 4:
        raise ValueError("expected normalized CFD observations [B,4,Z,Y,X]")
    if fluid_mask.ndim == 5 and fluid_mask.shape[1] == 1:
        fluid_mask = fluid_mask[:, 0]
    if fluid_mask.shape != norm_field[:, 0].shape or fluid_mask.device != norm_field.device:
        raise ValueError("expected matching fluid masks [B,Z,Y,X] on the CFD device")
    shape = tuple(norm_field.shape[-3:])
    spacing = tuple(float(d) for d in spacing_star)
    if len(spacing) != 3 or any(not math.isfinite(d) or d <= 0 for d in spacing) or spectrum_bins < 1:
        raise ValueError("probe needs positive dimensionless spacings and spectrum_bins")
    with torch.no_grad(), torch.autocast(norm_field.device.type, enabled=False):
        mask = fluid_mask > 0.5
        valid = torch_build_full_3d_stencil_mask(mask)
        valid_counts = valid.sum(dim=(-3, -2, -1))
        if (valid_counts == 0).any():
            raise ValueError("latent enstrophy target has no full fluid derivative stencil")
        index, window, prefactor = _spectrum_grid(shape, spacing, spectrum_bins, norm_field.device)
        enstrophy, spectra = [], []
        # FFT and derivative temporaries are per frame, including for a full training batch.
        for observed, fluid, interior, count in zip(norm_field, mask, valid, valid_counts, strict=True):
            velocity = torch.where(fluid, observed[:3], 0.).double()
            omega = torch_curl_h(velocity, spacing, mask=fluid)
            enstrophy.append(.5 * (omega.square().sum(0) * interior).sum() / count)
            mean = velocity.sum(dim=(-3, -2, -1), keepdim=True) / fluid.sum()
            fluct = torch.where(fluid, velocity - mean, 0.)
            fft = torch.fft.rfftn(fluct * window, dim=(-3, -2, -1), norm="forward")
            energy = fft.abs().square().sum(0) * prefactor
            shell = energy.new_zeros(spectrum_bins + 1).scatter_add_(0, index, energy.ravel())
            spectra.append(shell[:spectrum_bins].clamp_min(1e-16).log10())
        targets = {"enstrophy_tilde": torch.stack(enstrophy).float()[:, None],
                   "log_spectrum_tilde": torch.stack(spectra).float()}
        if any(not t.isfinite().all() for t in targets.values()):
            raise ValueError("non-finite CFD latent probe target")
        return targets


def physics_probe_losses(prediction, norm_field, fluid_mask, spacing_star, *, cached_targets=None):
    """Compare both probe outputs to CFD; log1p compresses the dynamic range of enstrophy."""
    import torch
    from torch.nn import functional as F

    if cached_targets is None:
        target = physics_probe_targets(norm_field, fluid_mask, spacing_star, prediction["log_spectrum_tilde"].shape[-1])
    else:
        target = {}
        for name in ("enstrophy_tilde", "log_spectrum_tilde"):
            values = cached_targets[name]
            if not isinstance(values, torch.Tensor) or values.dtype != torch.float32 or values.shape != prediction[name].shape:
                raise ValueError(f"cached {name} must match the prediction shape and use the official FP32 label dtype")
            if not torch.isfinite(values).all() or (name == "enstrophy_tilde" and (values < 0).any()):
                raise ValueError(f"invalid cached CFD probe target: {name}")
            target[name] = values.detach().to(prediction[name].device, non_blocking=True)
    enstrophy = F.mse_loss(prediction["enstrophy_tilde"].float().log1p(), target["enstrophy_tilde"].log1p())
    spectrum = F.mse_loss(prediction["log_spectrum_tilde"].float(), target["log_spectrum_tilde"])
    return enstrophy, spectrum
