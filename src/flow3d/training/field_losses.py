"""Stage 1 physical losses on decoded normalized fields and their observed reference frame."""

from flow3d.physics.torch_operators import torch_build_full_3d_stencil_mask, torch_curl_h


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
