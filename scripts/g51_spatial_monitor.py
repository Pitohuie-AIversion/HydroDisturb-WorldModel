"""Same-frame SI reconstruction on the registered three-case G50 internal validation panel."""
import math
from pathlib import Path
import sys

import numpy as np
import torch

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from flow3d.physics.boundary import first_fluid_shell_mask
from flow3d.physics.cylinder_wall import prepare_cylinder_wall
from scripts.score_g49_spatial_energy import Spectrum


VAL_STEPS = {"re200k": range(661, 667), "re350k": range(1236, 1242), "re1m": range(1486, 1492)}
ENERGIES = ("kinetic", "spatial_fluctuation", "temporal_fluctuation", "short_wave")
DEFINITIONS = {
    "frames": "Six consecutive internal validation steps per case, same-frame native SI fields, true CFD b.",
    "precision": "One FP32 frame per encode/decode with autocast disabled. Physical reductions, "
                 "temporal variance and 3D energy spectra use FP64.",
    "relative_rmse": "Per-case RMS field error divided by the CFD spatial standard deviation pooled over "
                     "the six frames. Velocity variances sum over u,v,w. Wall uses the CFD velocity scale.",
    "wall": "One-sided affine fluid-side estimate of cylinder sidewall normal velocity. "
            "First-shell full velocity RMSE is recorded separately.",
    "energy": "Equal-case, equal-component mean absolute natural-log ratio to CFD for total, spatial "
              "fluctuation, temporal fluctuation and short-wave specific kinetic energy. Each term is "
              "computed from energies averaged over the six frames before taking its log.",
    "spatial_fluctuation": "Subtract the three instantaneous fluid-volume velocity means separately.",
    "temporal_fluctuation": "Subtract each fluid cell's own six-frame temporal mean, population divisor 6.",
    "spectrum": "Full 3D fluid-centered velocity times solid mask and nonperiodic Hann taper; "
                "48 radial physical wavenumber shell sums, DC and Nyquist included; short-wave "
                "is radial frequency >= 0.25 cycles/cell. All energies in m2/s2.",
}


def case_metrics(model, frames, device):
    first = frames[0]
    geom_cpu = first["geometry"]
    geom = geom_cpu.to(device, dtype=torch.float32)[None]
    mask = geom[0, 0] > 0.5
    spacing = np.asarray(first["spacing_m"], dtype=np.float64)
    diameter = spacing / np.asarray(first["spacing_star"])
    np.testing.assert_allclose(diameter, diameter[0])
    native_geometry = geom_cpu.numpy()
    wall = prepare_cylinder_wall(*native_geometry, spacing, diameter[0])
    if wall.reason:
        raise ValueError(f"unresolved cylinder on validation grid: {wall.reason}")
    shell = torch.as_tensor(first_fluid_shell_mask(native_geometry[0]), device=device)
    spectrum = Spectrum(mask, spacing)
    # Dimensionless errors are obtained by pooling numerators and denominators separately.
    error_sum = torch.zeros(6, dtype=torch.float64, device=device)
    energy_sums = torch.zeros((2, 3), dtype=torch.float64, device=device)
    shell_sums = torch.zeros((2, 48), dtype=torch.float64, device=device)
    running_mean = [torch.zeros((3, *mask.shape), device=device, dtype=torch.float64) for _ in range(2)]
    temporal_m2 = [torch.zeros_like(m) for m in running_mean]
    for n, item in enumerate(frames, 1):
        if item["geometry"] is not geom_cpu or tuple(item["spacing_m"]) != tuple(spacing):
            raise ValueError("expected one registered geometry and grid per validation case")
        x = item["norm_field"].to(device, dtype=torch.float32)[None]
        b = item["b"].to(device, dtype=torch.float32)[None]
        truth = item["phys_field"].to(device)
        latent = model.encode(x, geom)
        pred = model.decode(latent, geom, b=b, spacing_zyx=item["spacing_star"])["phys_fields"][0]
        err = pred.double() - truth.double()
        mse = err[:, mask].square().mean(1)
        var = truth[:, mask].double().var(1, correction=0)
        wall_rmse = wall.measure(pred.cpu().numpy(), item["phys_field"].numpy())["normal_velocity_rmse_m_s"]
        error_sum += torch.stack((mse[:3].sum(), mse[3], err.new_tensor(wall_rmse**2),
                                  err[:3, shell].square().sum(0).mean(), var[:3].sum(), var[3]))
        for arm, field in enumerate((truth, pred)):
            u = field[:3].double()
            delta = u - running_mean[arm]
            running_mean[arm] += delta / n
            temporal_m2[arm] += delta * (u - running_mean[arm])
            fluid = u[:, mask]
            centered = u - fluid.mean(1)[:, None, None, None]
            coeff, ref = spectrum.fft(centered)
            shells, bands = spectrum.scores(coeff, ref)
            shell_sums[arm] += shells
            energy_sums[arm] += torch.stack((0.5 * fluid.square().sum(0).mean(),
                                             0.5 * centered[:, mask].square().sum(0).mean(), bands[-1]))
    count = len(frames)
    e = (error_sum / count).tolist()
    squared_scales = [e[4], e[5], e[4], e[4]]
    mse_names = ("velocity", "pressure", "wall", "first_shell")
    quantities = {}
    for arm, name in enumerate(("truth", "prediction")):
        kinetic, spatial, short = (energy_sums[arm] / count).tolist()
        temporal = (0.5 * temporal_m2[arm][:, mask].sum(0).mean() / count).item()
        quantities[name] = dict(zip(ENERGIES, (kinetic, spatial, temporal, short), strict=True))
    ratios = {
        k: max(float(quantities["prediction"][k]), 1e-12) / max(float(quantities["truth"][k]), 1e-12)
        for k in ENERGIES
    }
    result = {
        k: math.sqrt(max(float(v), 0.0) / max(float(scale), 1e-12))
        for k, v, scale in zip(mse_names, e[:4], squared_scales, strict=True)
    }
    result.update(energy=sum(abs(math.log(max(r, 1e-12))) for r in ratios.values()) / len(ratios),
                  steps=[int(row["step_index"]) for row in frames], energy_ratios=ratios, energies=quantities,
                  rmse_si=dict(zip(mse_names, map(math.sqrt, e[:4]), strict=True)),
                  shell_energy_m2_s2=dict(zip(("truth", "prediction"), (shell_sums/count).tolist(), strict=True)),
                  k_edges_rad_m=spectrum.edges.cpu().tolist())
    return result


@torch.inference_mode()
def measure(model, val_samples, device):
    """Return case-balanced physics metrics for exactly the 18 native internal validation frames."""
    device = torch.device(device)
    samples = {(s["case_id"], s["step_index"]): s for s in val_samples}
    expected = {(case, step) for case, steps in VAL_STEPS.items() for step in steps}
    if len(val_samples) != len(expected) or set(samples) != expected:
        raise ValueError("unexpected G51 internal validation frame identities")
    training = model.training
    try:
        model.eval()
        with torch.autocast(device.type, enabled=False):
            cases = {case: case_metrics(model, [samples[case, i] for i in steps], device)
                     for case, steps in VAL_STEPS.items()}
    finally:
        model.train(training)
    result = {key: float(np.mean([row[key] for row in cases.values()]))
              for key in ("velocity", "pressure", "wall", "first_shell", "energy")}
    if not all(math.isfinite(v) and v >= 0 for v in result.values()):
        raise FloatingPointError("nonfinite internal physical metric")
    return dict(**result, per_case=cases, definitions=DEFINITIONS)
