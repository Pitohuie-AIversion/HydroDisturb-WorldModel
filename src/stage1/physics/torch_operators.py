from __future__ import annotations

from contextlib import nullcontext
import math

try:
    import torch
except Exception:  # pragma: no cover
    torch = None


def _require_torch() -> None:
    if torch is None:
        raise ImportError("stage1.physics.torch_operators requires PyTorch")


def _validate_spacing(spacing) -> tuple[float, float, float]:
    if len(spacing) != 3:
        raise ValueError("spacing must contain 3 positive finite floats (dz, dy, dx)")
    dz, dy, dx = (float(spacing[0]), float(spacing[1]), float(spacing[2]))
    if any((not math.isfinite(h)) or h <= 0.0 for h in (dz, dy, dx)):
        raise ValueError("spacing must contain 3 positive finite floats (dz, dy, dx)")
    return dz, dy, dx


def torch_build_3d_derivative_mask(fluid_mask, axis: int):
    """Return mask of cells where central difference along `axis` uses only valid fluid neighbors (no wrap)."""
    _require_torch()
    if fluid_mask.ndim < 3:
        raise ValueError(f"fluid_mask must have at least 3 dimensions (..., Z, Y, X), got {tuple(fluid_mask.shape)}")
    norm_axis = axis if axis >= 0 else fluid_mask.ndim + axis
    if norm_axis < fluid_mask.ndim - 3 or norm_axis >= fluid_mask.ndim:
        raise ValueError(f"axis must be one of the last 3 spatial dimensions (-3, -2, -1), got {axis}")

    m = (torch.where(torch.isfinite(fluid_mask), fluid_mask, torch.zeros_like(fluid_mask)) >= 0.5).to(dtype=torch.float32)
    size = m.shape[norm_axis]
    if size < 3:
        return torch.zeros_like(m, dtype=torch.float32)

    mid = m.narrow(norm_axis, 1, size - 2)
    left = m.narrow(norm_axis, 0, size - 2)
    right = m.narrow(norm_axis, 2, size - 2)
    inner = mid * left * right
    edge_shape = list(m.shape)
    edge_shape[norm_axis] = 1
    zeros = torch.zeros(edge_shape, dtype=torch.float32, device=m.device)
    return torch.cat((zeros, inner, zeros), dim=norm_axis)


def torch_build_full_3d_stencil_mask(fluid_mask):
    """Cells where 1st-order central differences are simultaneously valid along Z (-3), Y (-2), and X (-1)."""
    _require_torch()
    mz = torch_build_3d_derivative_mask(fluid_mask, -3)
    my = torch_build_3d_derivative_mask(fluid_mask, -2)
    mx = torch_build_3d_derivative_mask(fluid_mask, -1)
    return mz * my * mx


def torch_centered_difference(field, spacing: float, axis: int, valid_mask=None):
    """Non-wrapping 2nd-order centered finite difference along `axis` with NaN sanitization."""
    _require_torch()
    h = float(spacing)
    if (not math.isfinite(h)) or h <= 0.0:
        raise ValueError("spacing must be positive and finite")
    norm_axis = axis if axis >= 0 else field.ndim + axis
    if norm_axis < 0 or norm_axis >= field.ndim:
        raise ValueError(f"axis {axis} out of bounds for shape {tuple(field.shape)}")

    # Sanitize non-finite values before subtraction so solid-cell NaNs never leak via NaN * 0.
    x_safe = torch.where(torch.isfinite(field), field, torch.zeros_like(field))
    size = x_safe.shape[norm_axis]
    if size < 3:
        out = torch.zeros_like(x_safe)
    else:
        left = x_safe.narrow(norm_axis, 0, size - 2)
        right = x_safe.narrow(norm_axis, 2, size - 2)
        diff = (right - left) / (2.0 * h)
        edge_shape = list(x_safe.shape)
        edge_shape[norm_axis] = 1
        zeros = torch.zeros(edge_shape, dtype=x_safe.dtype, device=x_safe.device)
        out = torch.cat((zeros, diff, zeros), dim=norm_axis)
    if valid_mask is not None:
        vm = valid_mask.to(device=out.device)
        out = torch.where(vm > 0.5, out, torch.zeros_like(out))
    return out


def _align_stencil_mask(mask, velocity):
    if mask is None:
        ones = torch.ones((1, 1, *velocity.shape[-3:]), device=velocity.device, dtype=torch.float32)
        return torch_build_full_3d_stencil_mask(ones)
    if mask.ndim == 4:
        mask = mask.unsqueeze(1)
    if mask.ndim != 5 or mask.shape[1] != 1:
        raise ValueError("mask must have one channel")
    if mask.shape[-3:] != velocity.shape[-3:]:
        raise ValueError(f"mask spatial shape {tuple(mask.shape[-3:])} must match velocity {tuple(velocity.shape[-3:])}")
    return torch_build_full_3d_stencil_mask(mask)


def torch_divergence(velocity, mask, spacing=(1.0, 1.0, 1.0)):
    """Compute physical divergence du/dX + dv/dY + dw/dZ on a (B, 3, Z, Y, X) tensor."""
    if torch is None:
        raise ImportError("torch_divergence requires PyTorch")
    if velocity.ndim != 5 or velocity.shape[1] != 3:
        raise ValueError("velocity must have shape (B,3,D,H,W)")
    dz, dy, dx = _validate_spacing(spacing)
    valid = _align_stencil_mask(mask, velocity)

    dev_type = velocity.device.type
    ctx = torch.amp.autocast(device_type=dev_type, enabled=False) if dev_type in ("cuda", "cpu") else nullcontext()
    with ctx:
        wdtype = torch.float64 if velocity.dtype == torch.float64 else torch.float32
        v_work = velocity.to(dtype=wdtype)
        v_safe = torch.where(torch.isfinite(v_work), v_work, torch.zeros_like(v_work))
        div = (
            torch_centered_difference(v_safe[:, 0:1], dx, -1, valid)
            + torch_centered_difference(v_safe[:, 1:2], dy, -2, valid)
            + torch_centered_difference(v_safe[:, 2:3], dz, -3, valid)
        )
        return div.to(dtype=velocity.dtype) if velocity.dtype in (torch.float32, torch.float64) else div


def torch_curl(velocity, mask, spacing=(1.0, 1.0, 1.0)):
    """Compute 3D curl [dw/dY - dv/dZ, du/dZ - dw/dX, dv/dX - du/dY] on a (B, 3, Z, Y, X) tensor."""
    if torch is None:
        raise ImportError("torch_curl requires PyTorch")
    if velocity.ndim != 5 or velocity.shape[1] != 3:
        raise ValueError("velocity must have shape (B,3,D,H,W)")
    dz, dy, dx = _validate_spacing(spacing)
    valid = _align_stencil_mask(mask, velocity)

    dev_type = velocity.device.type
    ctx = torch.amp.autocast(device_type=dev_type, enabled=False) if dev_type in ("cuda", "cpu") else nullcontext()
    with ctx:
        wdtype = torch.float64 if velocity.dtype == torch.float64 else torch.float32
        v_work = velocity.to(dtype=wdtype)
        v_safe = torch.where(torch.isfinite(v_work), v_work, torch.zeros_like(v_work))
        u, v, w = v_safe[:, 0:1], v_safe[:, 1:2], v_safe[:, 2:3]
        curl_x = torch_centered_difference(w, dy, -2, valid) - torch_centered_difference(v, dz, -3, valid)
        curl_y = torch_centered_difference(u, dz, -3, valid) - torch_centered_difference(w, dx, -1, valid)
        curl_z = torch_centered_difference(v, dx, -1, valid) - torch_centered_difference(u, dy, -2, valid)
        curl = torch.cat((curl_x, curl_y, curl_z), dim=1)
        return curl.to(dtype=velocity.dtype) if velocity.dtype in (torch.float32, torch.float64) else curl
