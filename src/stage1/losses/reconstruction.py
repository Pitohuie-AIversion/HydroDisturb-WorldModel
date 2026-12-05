from __future__ import annotations

from typing import Mapping
import numpy as np

from stage1.geometry.masks import build_derivative_mask
from stage1.physics.operators import build_full_3d_stencil_mask, divergence, vorticity_z


def masked_mse(pred: np.ndarray, target: np.ndarray, mask: np.ndarray, eps: float = 1e-12) -> float:
    pred = np.asarray(pred, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    mask = np.asarray(mask, dtype=np.float64)
    if pred.shape != target.shape:
        raise ValueError("pred and target must have identical shapes")
    if mask.ndim == pred.ndim - 1:
        mask = np.expand_dims(mask, axis=-4)
    if mask.shape != pred.shape and mask.shape[-3:] == pred.shape[-3:]:
        mask = np.broadcast_to(mask, pred.shape)
    mask_safe = np.where(np.isfinite(mask), mask, 0.0)
    denom = float(mask_safe.sum())
    if denom <= eps:
        raise ValueError("mask contains no valid cells")
    pred_safe = np.where(np.isfinite(pred), pred, 0.0)
    target_safe = np.where(np.isfinite(target), target, 0.0)
    sq_err = np.where(mask_safe != 0.0, ((pred_safe - target_safe) ** 2) * mask_safe, 0.0)
    return float(sq_err.sum() / denom)


def divergence_loss(pred_velocity: np.ndarray, spacing: tuple[float, float, float], mask: np.ndarray | None = None) -> float:
    if pred_velocity.shape[-4] != 3:
        raise ValueError("pred_velocity must have three channels at axis -4")
    div = divergence(pred_velocity[..., 0, :, :, :], pred_velocity[..., 1, :, :, :], pred_velocity[..., 2, :, :, :], spacing, mask)
    ref_mask = mask if mask is not None else np.ones(div.shape[-3:], dtype=np.float32)
    valid = build_full_3d_stencil_mask(ref_mask)
    return masked_mse(div, np.zeros_like(div), valid)


def vorticity_loss(pred_velocity: np.ndarray, target_velocity: np.ndarray, spacing: tuple[float, float, float], mask: np.ndarray | None = None) -> float:
    if pred_velocity.shape != target_velocity.shape or pred_velocity.shape[-4] != 3:
        raise ValueError("velocity tensors must match and have three channels")
    pred = vorticity_z(pred_velocity[..., 0, :, :, :], pred_velocity[..., 1, :, :, :], spacing, mask)
    target = vorticity_z(target_velocity[..., 0, :, :, :], target_velocity[..., 1, :, :, :], spacing, mask)
    ref_mask = mask if mask is not None else np.ones(pred.shape[-2:], dtype=np.float32)
    valid_xy = build_derivative_mask(ref_mask, -2) * build_derivative_mask(ref_mask, -1)
    return masked_mse(pred, target, valid_xy)


def total_loss(pred: np.ndarray, target: np.ndarray, mask: np.ndarray, spacing: tuple[float, float, float], weights: Mapping[str, float] | None = None) -> dict[str, float]:
    weights = weights or {"reconstruction": 1.0, "divergence": 0.0, "vorticity": 0.0}
    rec = masked_mse(pred, target, np.expand_dims(mask, axis=-4))
    div = divergence_loss(pred[..., :3, :, :, :], spacing, mask)
    vort = vorticity_loss(pred[..., :3, :, :, :], target[..., :3, :, :, :], spacing, mask)
    total = weights.get("reconstruction", 1.0) * rec + weights.get("divergence", 0.0) * div + weights.get("vorticity", 0.0) * vort
    return {"total": float(total), "reconstruction": rec, "divergence": div, "vorticity": vort}
