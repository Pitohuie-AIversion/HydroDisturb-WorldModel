"""Paired SI sidewall diagnostics for a frozen Head-B reconstruction."""

from itertools import combinations
import math

import numpy as np
import torch

from flow3d.contracts import PhysicsContractError
from flow3d.physics.torch_operators import torch_curl_h, torch_grad_h


def _wall_scores(velocity, reference, area):
    return {
        "signed_flux_m3_s": float(area * velocity.mean()),
        "absolute_flux_m3_s": float(area * np.abs(velocity).mean()),
        "normal_velocity_rmse_m_s": float(np.sqrt(np.mean((velocity - reference) ** 2))),
    }


def _coherent_first_mode(residual, normals_xy):
    """Project predicted minus CFD normal speed onto one cos/sin pair shared by all Z slabs."""
    # Uniform azimuthal quadrature: cos and sin are orthogonal with mean square 1/2.
    cos, sin = normals_xy.T
    a = float(2 * np.mean(residual * cos))
    b = float(2 * np.mean(residual * sin))
    mode = a * cos + b * sin
    mode_mse = float(np.mean(mode**2))
    total = float(np.mean(residual**2))
    return {
        "cos_coefficient_m_s": a, "sin_coefficient_m_s": b,
        "mode_mse_m2_s2": mode_mse, "remaining_mse_m2_s2": float(np.mean((residual - mode)**2)),
        "total_mse_m2_s2": total, "fraction_of_total_mse": min(1., mode_mse / total) if total else None,
    }


@torch.inference_mode()
def attribute_head_b_wall(decoded, b, fluid_mask, spacing_star, wall, reference_4ch, *, edge_order1):
    """Resolve the production SI velocity into named terms on one frame's fluid grid and wall.

    Spatial derivatives use the original head stencils on the unmasked potentials.
    Each term is converted with the same frame's SI statistics before tracing.
    The fixed-weight omissions hold every remaining predicted term and b fixed.
    """
    if wall.reason is not None:
        raise PhysicsContractError(f"wall attribution requires a resolved sidewall: {wall.reason}")
    decoded_si = decoded["phys_fields"]
    head = decoded["head_aux"]
    if decoded_si is None or tuple(decoded_si.shape) != (1, 4, *wall.shape):
        raise PhysicsContractError("expected one SI reconstruction on the prepared wall grid")
    if decoded_si.dtype not in (torch.float32, torch.float64):
        raise PhysicsContractError("expected the FP32 or FP64 physical readout")
    b = torch.as_tensor(b, device=decoded_si.device, dtype=decoded_si.dtype)
    if b.shape not in ((1, 6), (6,)) or not torch.isfinite(b).all() or not (b.reshape(6)[4:] > 0).all():
        raise PhysicsContractError("expected one finite six-component b with positive velocity and pressure scales")
    b = b.reshape(6)
    mask = torch.as_tensor(fluid_mask, device=decoded_si.device)
    if tuple(mask.shape) != wall.shape or not torch.all((mask == 0) | (mask == 1)) or not mask.any():
        raise PhysicsContractError("expected a binary fluid mask on the prepared wall grid")
    mask = mask.bool()
    potential = head["vector_potential"]
    if tuple(potential.shape) != (1, 3, *wall.shape):
        raise PhysicsContractError("expected the vector potential from the same Head-B frame")
    terms = {
        "b_mean": b[:3, None, None, None],
        "curl": b[4] * torch_curl_h(potential[0], spacing_star, edge_order1=edge_order1),
    }
    if head["potential_phi"] is not None:
        terms["grad_phi"] = b[4] * torch_grad_h(head["potential_phi"][0], spacing_star, edge_order1=edge_order1)
    if head["mean_flow"] is not None:
        terms["learned_mean"] = b[4] * head["mean_flow"][0, :, None, None, None]

    # The production head and readout can round at different stages; sum SI terms in FP64.
    physical = decoded_si[0].detach().cpu().numpy()
    mask_cpu = mask.cpu().numpy()
    full = wall.measure(physical, reference_4ch)
    summed = np.zeros((3, *wall.shape), dtype=np.float64)
    component_field = np.zeros((4, *wall.shape), dtype=physical.dtype)
    traces = {}
    amplitude = 0.
    for name, term in terms.items():
        component_field[:3] = term.detach().cpu().numpy()
        component_field[:3, ~mask_cpu] = 0.
        summed += component_field[:3]
        amplitude += float(np.max(np.abs(component_field[:3])))
        traces[name] = wall._trace(component_field)
    field_difference = np.abs(summed - physical[:3])
    field_error = float(np.max(field_difference, where=mask_cpu[None], initial=0.))
    predicted = wall._trace(physical)
    reference = wall._trace(reference_4ch)
    trace_error = float(np.max(np.abs(sum(traces.values()) - predicted)))
    tolerance = 16 * np.finfo(physical.dtype).eps * amplitude
    trace_gain = np.sqrt(2.) * np.abs(wall.weights).sum(axis=1).max()
    if not (field_error <= tolerance and trace_error <= tolerance * trace_gain):
        raise PhysicsContractError("Head-B terms do not reconstruct the production fluid velocity and wall trace")

    area = full["surface_area_m2"]
    mse = full["normal_velocity_rmse_m_s"] ** 2
    components, leave_one_out = {}, {}
    for name, trace in traces.items():
        components[name] = {
            "signed_flux_m3_s": float(area * trace.mean()),
            "absolute_flux_m3_s": float(area * np.abs(trace).mean()),
            "normal_velocity_rms_m_s": float(np.sqrt(np.mean(trace**2))),
        }
        omitted = _wall_scores(predicted - trace, reference, area)
        omitted["mse_without_minus_full_m2_s2"] = omitted["normal_velocity_rmse_m_s"] ** 2 - mse
        leave_one_out[name] = omitted

    # Expand E[(mean-CFD + curl + grad + learned_mean)^2] on the same paired samples.
    errors = {"b_mean_minus_cfd": traces["b_mean"] - reference}
    errors.update((name, trace) for name, trace in traces.items() if name != "b_mean")
    diagonal = {name: float(np.mean(trace**2)) for name, trace in errors.items()}
    cross = {f"{a} * {b}": float(2 * np.mean(errors[a] * errors[b])) for a, b in combinations(errors, 2)}
    # Check the whole fluid volume as well as the sidewall when omitting the two extensions.
    curl_si = (terms["b_mean"] + terms["curl"]).cpu().numpy()
    target_velocity = reference_4ch[:3, mask_cpu].astype(np.float64)
    volume_scores = {}
    for name, velocity in (("full", physical[:3]), ("curl_with_b_mean", curl_si)):
        error = velocity[:, mask_cpu] - target_velocity
        volume_scores[f"{name}_rmse_m_s"] = float(np.sqrt(np.mean(np.sum(error**2, axis=0))))
    return {
        "full": full,
        "fluid_volume_velocity": volume_scores,
        "components": components,
        "leave_one_out": leave_one_out,
        "curl_with_b_mean": _wall_scores(traces["curl"] + traces["b_mean"], reference, area),
        "mse_decomposition": {"squared_terms_m2_s2": diagonal, "cross_terms_m2_s2": cross},
        "coherent_first_azimuthal_mode": _coherent_first_mode(predicted - reference, wall.normals_xy),
        "closure": {
            "max_fluid_velocity_difference_m_s": field_error,
            "max_normal_velocity_difference_m_s": trace_error,
            "abs_mse_difference_m2_s2": abs(math.fsum([*diagonal.values(), *cross.values()]) - mse),
        },
    }


def _pool_scores(rows):
    """Equal area per quadrature point and the same number of points in every frame."""
    result = {}
    for key in rows[0]:
        values = [row[key] for row in rows]
        if key.endswith(("_rms_m_s", "_rmse_m_s")):
            result[key] = float(np.sqrt(np.mean(np.square(values))))
        else:
            result[key] = float(np.mean(values))
    return result


def summarize_wall_attributions(frames):
    """Pool a single trajectory's traces over equally weighted frames on a fixed wall."""
    if not frames:
        raise PhysicsContractError("at least one attributed frame is required")
    first = frames[0]
    identity = ("status", "reason", "method", "normal_orientation", "azimuth_samples", "spanwise_slabs", "surface_area_m2")
    if any(row["components"].keys() != first["components"].keys() or
           any(row["full"][key] != first["full"][key] for key in identity) for row in frames):
        raise PhysicsContractError("pool frames with the same sidewall quadrature and Head-B branches")
    summary = {
        "frame_count": len(frames),
        "fluid_volume_velocity": _pool_scores([row["fluid_volume_velocity"] for row in frames]),
        "full": {key: first["full"][key] for key in identity},
        "curl_with_b_mean": _pool_scores([row["curl_with_b_mean"] for row in frames]),
        "closure": {key: max(row["closure"][key] for row in frames) for key in first["closure"]},
    }
    summary["full"].update(_pool_scores([{k: v for k, v in row["full"].items() if k not in identity} for row in frames]))
    for group in ("components", "leave_one_out", "mse_decomposition"):
        summary[group] = {name: _pool_scores([row[group][name] for row in frames]) for name in first[group]}
    modes = [row["coherent_first_azimuthal_mode"] for row in frames]
    energies = {key: float(np.mean([mode[key] for mode in modes]))
                for key in ("mode_mse_m2_s2", "remaining_mse_m2_s2", "total_mse_m2_s2")}
    total = energies["total_mse_m2_s2"]
    summary["coherent_first_azimuthal_mode"] = {
        "mean_cos_coefficient_m_s": float(np.mean([mode["cos_coefficient_m_s"] for mode in modes])),
        "mean_sin_coefficient_m_s": float(np.mean([mode["sin_coefficient_m_s"] for mode in modes])),
        **energies, "fraction_of_total_mse": min(1., energies["mode_mse_m2_s2"] / total) if total else None,
    }
    return summary
