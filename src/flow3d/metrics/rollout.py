"""G3 point and distribution scores for one decoded forecast time and one ancestor."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
import math
from typing import Any

import numpy as np

from flow3d.contracts import PhysicsContractError
from flow3d.physics.boundary import first_fluid_shell_mask

_NORMALIZED_METRIC_KEYS = (
    "velocity_vrmse",
    "velocity_fluct_vrmse",
    "pressure_nrmse",
    "velocity_rmse_over_u0",
    "first_shell_velocity_vector_rmse_m_s",
    "first_shell_velocity_vrmse",
    "near_wall_velocity_vector_rmse_m_s",
    "near_wall_velocity_vrmse",
)

_AGGREGATE_METRIC_KEYS = (
    "velocity_vrmse",
    "velocity_fluct_vrmse",
    "pressure_nrmse",
    "velocity_rmse_over_u0",
    "first_shell_velocity_vector_rmse_m_s",
    "first_shell_velocity_vrmse",
    "near_wall_velocity_vector_rmse_m_s",
    "near_wall_velocity_vrmse",
    "velocity_vector_rmse_m_s",
    "pressure_rmse_pa",
)


def _safe_ratio(numerator: float, denominator: float) -> float | None:
    if not (math.isfinite(numerator) and math.isfinite(denominator)) or denominator <= 0.0:
        return None
    ratio = float(numerator / denominator)
    return ratio if math.isfinite(ratio) else None


def _compute_rollout_metrics(
    prediction: np.ndarray,
    observed: np.ndarray,
    fluid_mask: np.ndarray,
    *,
    include_normalized: bool = False,
    geometry: np.ndarray | None = None,
    u0_m_s: float | None = None,
    wall_sdf_threshold: float = 0.25,
) -> dict[str, float | int | None]:
    obs = np.asarray(observed)
    mask = np.asarray(fluid_mask)
    members = np.asarray(prediction)
    if mask.ndim != 3 or obs.shape != (4, *mask.shape) or not np.isfinite(mask).all():
        raise PhysicsContractError(
            "expected a (4,Z,Y,X) observation and matching finite fluid mask"
        )
    if members.shape == obs.shape:
        members = members[None]
    elif members.ndim != 5 or members.shape[1:] != obs.shape or len(members) < 2:
        raise PhysicsContractError(
            "an ensemble requires at least two full (4,Z,Y,X) forecasts"
        )
    if include_normalized:
        wall_thr = float(wall_sdf_threshold)
        if not math.isfinite(wall_thr) or wall_thr <= 0.0:
            raise PhysicsContractError("wall_sdf_threshold must be finite and positive")
        sdf: np.ndarray | None = None
        if geometry is not None:
            geom = np.asarray(geometry, dtype=np.float64)
            if geom.shape == (2, *mask.shape):
                sdf = geom[1]
            elif geom.shape == mask.shape:
                sdf = geom
            else:
                raise PhysicsContractError(
                    "geometry must have shape (2,Z,Y,X) or (Z,Y,X) matching fluid_mask"
                )
            if not np.isfinite(sdf).all():
                raise PhysicsContractError("geometry contains non-finite values")
    else:
        wall_thr = 0.25
        sdf = None

    valid = mask > 0.5
    count = int(valid.sum())
    if count == 0:
        raise PhysicsContractError("no valid fluid cells for forecast scoring")
    k = len(members)
    velocity_squared = pressure_squared = 0.0
    velocity_energy = pressure_crps = 0.0
    if include_normalized:
        shell = first_fluid_shell_mask(valid)
        near_wall = (valid & (sdf > 0.0) & (sdf <= wall_thr)) if sdf is not None else None
        obs_vel_sq_sum = 0.0
        anchor_vel: np.ndarray | None = None
        anchor_p: float | None = None
        d_vel_sum = np.zeros(3, dtype=np.float64)
        d_vel_sq_sum = 0.0
        d_p_sum = 0.0
        d_p_sq_sum = 0.0
        shell_count = int(shell.sum())
        shell_err_sq_sum = 0.0
        shell_obs_sq_sum = 0.0
        nw_count = int(near_wall.sum()) if near_wall is not None else 0
        nw_err_sq_sum = 0.0
        nw_obs_sq_sum = 0.0

    # Accumulate in FP64 by depth slice. A full-volume K x K distance array is unnecessary.
    for z, plane in enumerate(valid):
        if not plane.any():
            continue
        if k == 1:
            # Deterministic methods dominate rollout evaluation. Their anomaly from
            # truth gives both point and distribution scores without member copies.
            error = np.subtract(members[0, :, z], obs[:, z], dtype=np.float64,
                                where=plane, out=np.zeros((4, *plane.shape), np.float64))
            if not np.isfinite(error).all():
                raise PhysicsContractError("non-finite forecast or observation in the fluid domain")
            speed_squared = np.einsum("cyx,cyx->yx", error[:3], error[:3])
            velocity_squared += speed_squared.sum()
            pressure_squared += np.square(error[3]).sum()
            velocity_energy += np.sqrt(speed_squared).sum()
            pressure_crps += np.abs(error[3]).sum()
            if include_normalized:
                obs_plane = obs[:, z][:, plane].astype(np.float64)
                if not np.isfinite(obs_plane).all():
                    raise PhysicsContractError("non-finite forecast or observation in the fluid domain")
                if anchor_vel is None:
                    anchor_vel = obs_plane[:3, 0].copy()
                    anchor_p = float(obs_plane[3, 0])
                assert anchor_p is not None
                d_vel = obs_plane[:3] - anchor_vel[:, None]
                d_vel_sum += d_vel.sum(axis=1)
                d_vel_sq_sum += float(np.square(d_vel).sum())
                d_p = obs_plane[3] - anchor_p
                d_p_sum += float(d_p.sum())
                d_p_sq_sum += float(np.square(d_p).sum())
                obs_vel_sq_sum += float(np.square(obs_plane[:3]).sum())
                sh_plane = shell[z]
                if sh_plane.any():
                    shell_err_sq_sum += speed_squared[sh_plane].sum()
                    obs_sh = obs[:3, z][:, sh_plane].astype(np.float64)
                    shell_obs_sq_sum += np.square(obs_sh).sum()
                if near_wall is not None:
                    nw_plane = near_wall[z]
                    if nw_plane.any():
                        nw_err_sq_sum += speed_squared[nw_plane].sum()
                        obs_nw = obs[:3, z][:, nw_plane].astype(np.float64)
                        nw_obs_sq_sum += np.square(obs_nw).sum()
            continue
        values = members[:, :, z][:, :, plane].astype(np.float64)
        target = obs[:, z][:, plane].astype(np.float64)
        if not np.isfinite(values).all() or not np.isfinite(target).all():
            raise PhysicsContractError(
                "non-finite forecast or observation in the fluid domain"
            )
        error = values.mean(axis=0) - target
        velocity_squared += np.square(error[:3]).sum()
        pressure_squared += np.square(error[3]).sum()
        member_errors = values - target
        velocity_energy += np.linalg.norm(member_errors[:, :3], axis=1).sum() / k
        pressure_crps += np.abs(member_errors[:, 3]).sum() / k
        # Each unordered pair occurs once; this gives half the mean distance
        # between distinct ordered pairs (the fair finite-ensemble estimator).
        for i in range(k - 1):
            differences = values[i + 1 :] - values[i]
            velocity_energy -= np.linalg.norm(differences[:, :3], axis=1).sum() / (
                k * (k - 1)
            )
            pressure_crps -= np.abs(differences[:, 3]).sum() / (k * (k - 1))
        if include_normalized:
            if anchor_vel is None:
                anchor_vel = target[:3, 0].copy()
                anchor_p = float(target[3, 0])
            assert anchor_p is not None
            d_vel = target[:3] - anchor_vel[:, None]
            d_vel_sum += d_vel.sum(axis=1)
            d_vel_sq_sum += float(np.square(d_vel).sum())
            d_p = target[3] - anchor_p
            d_p_sum += float(d_p.sum())
            d_p_sq_sum += float(np.square(d_p).sum())
            obs_vel_sq_sum += float(np.square(target[:3]).sum())
            sh_plane = shell[z]
            if sh_plane.any():
                sh_mean_err = members[:, :3, z][:, :, sh_plane].astype(np.float64).mean(axis=0) - obs[:3, z][:, sh_plane].astype(np.float64)
                shell_err_sq_sum += np.square(sh_mean_err).sum()
                shell_obs_sq_sum += np.square(obs[:3, z][:, sh_plane].astype(np.float64)).sum()
            if near_wall is not None:
                nw_plane = near_wall[z]
                if nw_plane.any():
                    nw_mean_err = members[:, :3, z][:, :, nw_plane].astype(np.float64).mean(axis=0) - obs[:3, z][:, nw_plane].astype(np.float64)
                    nw_err_sq_sum += np.square(nw_mean_err).sum()
                    nw_obs_sq_sum += np.square(obs[:3, z][:, nw_plane].astype(np.float64)).sum()

    vel_rmse = float(np.sqrt(velocity_squared / count))
    p_rmse = float(np.sqrt(pressure_squared / count))
    result: dict[str, float | int | None] = {
        "ensemble_size": k,
        "fluid_cell_count": count,
        "velocity_vector_rmse_m_s": vel_rmse,
        "pressure_rmse_pa": p_rmse,
        "velocity_energy_score_m_s": float(velocity_energy / count),
        "pressure_crps_pa": float(pressure_crps / count),
    }
    if not include_normalized:
        return result

    truth_vel_rms = float(np.sqrt(obs_vel_sq_sum / count))
    vel_fluct_var = max(0.0, d_vel_sq_sum / count - float(np.square(d_vel_sum / count).sum()))
    truth_vel_fluct_rms = float(np.sqrt(vel_fluct_var))
    p_var = max(0.0, d_p_sq_sum / count - (d_p_sum / count) ** 2)
    truth_p_std = float(np.sqrt(p_var))

    u0_denom = abs(float(u0_m_s)) if (u0_m_s is not None and math.isfinite(float(u0_m_s)) and abs(float(u0_m_s)) > 0.0) else 0.0

    if shell_count > 0:
        first_shell_rmse: float | None = float(np.sqrt(shell_err_sq_sum / shell_count))
        shell_truth_rms = float(np.sqrt(shell_obs_sq_sum / shell_count))
        first_shell_vrmse = _safe_ratio(first_shell_rmse, shell_truth_rms)
    else:
        first_shell_rmse = None
        first_shell_vrmse = None

    if near_wall is not None and nw_count > 0:
        nw_rmse: float | None = float(np.sqrt(nw_err_sq_sum / nw_count))
        nw_truth_rms = float(np.sqrt(nw_obs_sq_sum / nw_count))
        nw_vrmse = _safe_ratio(nw_rmse, nw_truth_rms)
    else:
        nw_rmse = None
        nw_vrmse = None

    result.update(
        {
            "velocity_vrmse": _safe_ratio(vel_rmse, truth_vel_rms),
            "velocity_fluct_vrmse": _safe_ratio(vel_rmse, truth_vel_fluct_rms),
            "pressure_nrmse": _safe_ratio(p_rmse, truth_p_std),
            "velocity_rmse_over_u0": _safe_ratio(vel_rmse, u0_denom),
            "first_shell_velocity_vector_rmse_m_s": first_shell_rmse,
            "first_shell_velocity_vrmse": first_shell_vrmse,
            "near_wall_velocity_vector_rmse_m_s": nw_rmse,
            "near_wall_velocity_vrmse": nw_vrmse,
        }
    )
    return result


def score_forecast_frame_si(
    prediction: np.ndarray,
    observed: np.ndarray,
    fluid_mask: np.ndarray,
    *,
    include_normalized: bool = False,
    geometry: np.ndarray | None = None,
    u0_m_s: float | None = None,
) -> dict[str, float | int | None]:
    """Score a deterministic (4,Z,Y,X) field or K independent SI forecasts (K,4,Z,Y,X)."""
    return _compute_rollout_metrics(
        prediction,
        observed,
        fluid_mask,
        include_normalized=include_normalized,
        geometry=geometry,
        u0_m_s=u0_m_s,
    )


def score_rollout_frame_si(
    prediction: np.ndarray,
    observed: np.ndarray,
    fluid_mask: np.ndarray,
    *,
    geometry: np.ndarray | None = None,
    u0_m_s: float | None = None,
    wall_sdf_threshold: float = 0.25,
) -> dict[str, float | int | None]:
    """Score a decoded rollout frame with baseline SI metrics plus normalized VRMSE and near-wall metrics."""
    return _compute_rollout_metrics(
        prediction,
        observed,
        fluid_mask,
        include_normalized=True,
        geometry=geometry,
        u0_m_s=u0_m_s,
        wall_sdf_threshold=wall_sdf_threshold,
    )


def _geom_mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    if any(v < 0.0 or not math.isfinite(v) for v in values):
        return None
    if any(v == 0.0 for v in values):
        return 0.0
    return float(math.exp(sum(math.log(v) for v in values) / len(values)))


def _arith_mean(values: Sequence[float]) -> float | None:
    if not values:
        return None
    return float(sum(values) / len(values))


def _extract_score_dict(row: Mapping[str, Any], method: str | None) -> Mapping[str, Any]:
    scores = row.get("scores")
    if isinstance(scores, Mapping):
        if method is not None:
            return scores.get(method, {})
        if "mode_fm" in scores:
            return scores["mode_fm"]
        if "mode_res" in scores:
            return scores["mode_res"]
        if scores:
            return next(iter(scores.values()))
        return {}
    return row


def aggregate_cross_re_rollout(
    records_by_case: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    selection_horizon: int = 10,
    method: str | None = None,
) -> dict[str, Any]:
    """Aggregate per-Re and cross-Re rollout metrics at `selection_horizon`, skipping None safely."""
    per_case: dict[str, dict[str, float | None]] = {}
    for case_id, rows in records_by_case.items():
        matching = [r for r in rows if r.get("lead_steps", selection_horizon) == selection_horizon]
        case_summary: dict[str, float | None] = {}
        extracted = [_extract_score_dict(r, method) for r in matching]
        for key in _AGGREGATE_METRIC_KEYS:
            vals: list[float] = []
            for d in extracted:
                val = d.get(key)
                if val is not None and isinstance(val, (int, float)) and not isinstance(val, bool):
                    fval = float(val)
                    if math.isfinite(fval):
                        vals.append(fval)
            case_summary[key] = _arith_mean(vals)
        per_case[str(case_id)] = case_summary

    cross_re_mean: dict[str, float | None] = {}
    cross_re_geom_mean: dict[str, float | None] = {}
    for key in _AGGREGATE_METRIC_KEYS:
        case_vals = [
            float(summary[key])
            for summary in per_case.values()
            if summary.get(key) is not None and math.isfinite(float(summary[key]))
        ]
        cross_re_mean[key] = _arith_mean(case_vals)
        cross_re_geom_mean[key] = _geom_mean(case_vals)

    h10_vrmse_geom = cross_re_geom_mean["velocity_vrmse"]
    h10_shell_geom = cross_re_geom_mean["first_shell_velocity_vrmse"]
    if h10_shell_geom is None:
        h10_shell_geom = cross_re_geom_mean["near_wall_velocity_vrmse"]

    if h10_vrmse_geom is not None and h10_shell_geom is not None:
        selection_score: float | None = float(h10_vrmse_geom + h10_shell_geom)
    elif h10_vrmse_geom is not None:
        selection_score = h10_vrmse_geom
    elif h10_shell_geom is not None:
        selection_score = h10_shell_geom
    else:
        selection_score = None

    return {
        "per_case": per_case,
        "cross_re_mean": cross_re_mean,
        "cross_re_geom_mean": cross_re_geom_mean,
        "h10_vrmse_geom_mean": h10_vrmse_geom,
        "h10_near_wall_geom_mean": h10_shell_geom,
        "selection_score": selection_score,
    }
