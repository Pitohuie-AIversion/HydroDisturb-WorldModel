from __future__ import annotations

import numpy as np

from stage1.geometry.masks import build_derivative_mask


def build_full_3d_stencil_mask(mask: np.ndarray) -> np.ndarray:
    """Cells where 1st-order central differences are simultaneously valid along Z (-3), Y (-2), and X (-1)."""
    mz = build_derivative_mask(mask, -3)
    my = build_derivative_mask(mask, -2)
    mx = build_derivative_mask(mask, -1)
    return (mz * my * mx).astype(np.float32)


def centered_difference(field: np.ndarray, spacing: float, axis: int, valid_mask: np.ndarray | None = None) -> np.ndarray:
    if spacing <= 0 or not np.isfinite(spacing):
        raise ValueError("spacing must be positive")
    x = np.asarray(field, dtype=np.float32)
    # Sanitize non-finite values before subtraction so solid-cell NaNs cannot leak via NaN * 0.
    x_safe = np.where(np.isfinite(x), x, np.float32(0.0))
    out = np.zeros_like(x_safe)
    if x_safe.shape[axis] >= 3:
        sl_mid = [slice(None)] * x_safe.ndim
        sl_mid[axis] = slice(1, -1)
        sl_l = sl_mid.copy(); sl_l[axis] = slice(0, -2)
        sl_r = sl_mid.copy(); sl_r[axis] = slice(2, None)
        out[tuple(sl_mid)] = (x_safe[tuple(sl_r)] - x_safe[tuple(sl_l)]) / (2.0 * spacing)
    if valid_mask is not None:
        vm = np.asarray(valid_mask, dtype=np.float32)
        vm_safe = np.where(np.isfinite(vm), vm, np.float32(0.0))
        out = np.where(vm_safe != 0.0, out * vm_safe, np.float32(0.0))
    return out


def divergence(u: np.ndarray, v: np.ndarray, w: np.ndarray, spacing: tuple[float, float, float], mask: np.ndarray | None = None) -> np.ndarray:
    """Compute physical divergence du/dX + dv/dY + dw/dZ on a (..., Z, Y, X) grid.

    Axis convention:
    - axis -3 is Z (spanwise, velocity component `w`, grid spacing `spacing[0]` = dz)
    - axis -2 is Y (cross-flow, velocity component `v`, grid spacing `spacing[1]` = dy)
    - axis -1 is X (streamwise, velocity component `u`, grid spacing `spacing[2]` = dx)
    """
    if np.shape(u) != np.shape(v) or np.shape(u) != np.shape(w):
        raise ValueError("u, v and w must have identical shapes")
    if len(spacing) != 3 or any(h <= 0 or not np.isfinite(h) for h in spacing):
        raise ValueError("spacing must contain 3 positive finite floats (dz, dy, dx)")
    if np.ndim(u) < 3:
        raise ValueError("u, v and w must have at least 3 spatial dimensions (..., Z, Y, X)")
    if mask is not None:
        valid = build_full_3d_stencil_mask(mask)
    else:
        valid = build_full_3d_stencil_mask(np.ones(np.shape(u)[-3:], dtype=np.float32))
    return (
        centered_difference(u, spacing[2], -1, valid)
        + centered_difference(v, spacing[1], -2, valid)
        + centered_difference(w, spacing[0], -3, valid)
    )


def vorticity_z(u: np.ndarray, v: np.ndarray, spacing: tuple[float, float, float], mask: np.ndarray | None = None) -> np.ndarray:
    """Spanwise (Z) component of curl (dv/dX - du/dY) on a (..., Z, Y, X) grid."""
    if np.shape(u) != np.shape(v):
        raise ValueError("u and v must have identical shapes")
    if len(spacing) != 3 or any(h <= 0 or not np.isfinite(h) for h in spacing):
        raise ValueError("spacing must contain 3 positive finite floats (dz, dy, dx)")
    ref_mask = mask if mask is not None else np.ones(np.shape(u)[-2:], dtype=np.float32)
    mask_y = build_derivative_mask(ref_mask, -2)
    mask_x = build_derivative_mask(ref_mask, -1)
    valid_xy = mask_x * mask_y
    return centered_difference(v, spacing[2], -1, valid_xy) - centered_difference(u, spacing[1], -2, valid_xy)


def masked_mean(values: np.ndarray, mask: np.ndarray, eps: float = 1e-12) -> float:
    values = np.asarray(values, dtype=np.float64)
    mask = np.asarray(mask, dtype=np.float64)
    mask_safe = np.where(np.isfinite(mask), mask, 0.0)
    denom = float(mask_safe.sum())
    if denom <= eps:
        raise ValueError("mask contains no valid cells")
    values_safe = np.where(np.isfinite(values), values, 0.0)
    masked_vals = np.where(mask_safe != 0.0, values_safe * mask_safe, 0.0)
    return float(masked_vals.sum() / denom)
