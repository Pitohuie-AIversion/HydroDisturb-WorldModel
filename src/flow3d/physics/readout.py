"""Physical-field forecast readouts using observations available at the origin."""

from __future__ import annotations

import math

import numpy as np


def mix_si_linear(forecast, previous, latest, *, elapsed_over_last_dt, model_weight, fluid_mask):
    """Blend a decoded forecast and a two-observation SI extrapolation on fluid cells.

    The three floating-point torch tensors share shape [...,4,Z,Y,X] and device.
    elapsed_over_last_dt is the forecast lead divided by the last observation interval.
    """
    import torch

    if not math.isfinite(model_weight) or not 0 <= model_weight <= 1:
        raise ValueError("SI model weight must be finite and in [0,1]")
    if not math.isfinite(elapsed_over_last_dt) or elapsed_over_last_dt < 0:
        raise ValueError("relative lead must be finite and nonnegative")
    if (forecast.ndim < 4 or forecast.shape[-4] != 4 or forecast.shape != previous.shape
            or forecast.shape != latest.shape or fluid_mask.shape != forecast.shape[-3:]
            or fluid_mask.dtype != torch.bool):
        raise ValueError("expected matching SI fields [...,4,Z,Y,X] and a shared boolean [Z,Y,X] mask")
    if model_weight == 1:
        return forecast
    # A solid observation may be undefined. Use the decoder's solid values in the output.
    last = torch.where(fluid_mask, latest, 0.).double()
    prev = torch.where(fluid_mask, previous, 0.).double()
    linear = last + elapsed_over_last_dt * (last - prev)
    mixed = torch.lerp(linear, forecast.double(), model_weight) if model_weight else linear
    result = torch.where(fluid_mask, mixed.to(forecast.dtype), forecast)
    if not torch.isfinite(result).all():
        raise ValueError("SI linear readout produced a non-finite forecast")
    return result


def residual_weight(lead_seconds: float, half_life_s: float | None = None) -> float:
    """Weight at a physical lead in seconds; an omitted half-life gives a constant residual."""
    if not math.isfinite(lead_seconds) or lead_seconds < 0:
        raise ValueError("lead_seconds must be finite and nonnegative")
    if half_life_s is None:
        return 1.0
    if not math.isfinite(half_life_s) or half_life_s <= 0:
        raise ValueError("residual half-life must be positive and finite")
    return 2.0 ** (-float(lead_seconds) / float(half_life_s))


def _shell_velocity(field, shell):
    if field.ndim != 4 or field.shape[0] != 4 or field.shape[1:] != shell.shape:
        raise ValueError("expected an SI field [4,Z,Y,X] and a matching first-fluid-shell mask")
    if shell.dtype != np.bool_ and str(shell.dtype) != "torch.bool":
        raise ValueError("first-fluid-shell mask must be boolean")
    return field[:3, shell]


def shell_velocity_residual(observed, reconstructed, shell):
    """Return the observed minus reconstructed origin velocity [3,N_shell], in m/s.

    Fields and the boolean shell mask can be NumPy arrays or PyTorch tensors on one device.
    """
    return _shell_velocity(observed, shell) - _shell_velocity(reconstructed, shell)


def apply_shell_velocity_residual(field, shell, residual, weight: float) -> None:
    """Update the three shell velocity components of a decoded SI frame in place."""
    velocity = _shell_velocity(field, shell)
    if velocity.shape != residual.shape:
        raise ValueError("expected an origin velocity residual with shape [3,N_shell]")
    if not math.isfinite(weight) or not 0 <= weight <= 1:
        raise ValueError("residual weight must be finite and in [0,1]")
    if weight:
        field[:3, shell] = velocity + weight * residual


def _is_numpy_pair(a, b) -> bool:
    if isinstance(a, np.ndarray) and isinstance(b, np.ndarray):
        return True
    if isinstance(a, np.ndarray) or isinstance(b, np.ndarray):
        raise ValueError("expected both fields to be NumPy arrays or both to be PyTorch tensors")
    return False


def _validate_si_pair(a, b, fluid_mask, *, name_a: str, name_b: str):
    is_numpy = _is_numpy_pair(a, b)
    if is_numpy:
        if a.dtype.kind != "f" or b.dtype.kind != "f":
            raise ValueError(f"{name_a} and {name_b} must be floating-point arrays")
        if a.ndim != 4 or a.shape[0] != 4 or min(a.shape[1:]) < 1 or a.shape != b.shape:
            raise ValueError(f"expected matching SI fields [4,Z,Y,X] for {name_a} and {name_b}")
        valid_3d = None
        if fluid_mask is not None:
            if not isinstance(fluid_mask, np.ndarray):
                raise ValueError("fluid_mask must be a NumPy array matching the SI fields")
            if fluid_mask.ndim != 3 or fluid_mask.shape != a.shape[1:]:
                raise ValueError("fluid_mask must have shape [Z,Y,X] matching field spatial dimensions")
            if fluid_mask.dtype == np.bool_:
                valid_3d = fluid_mask
            elif fluid_mask.dtype.kind in ("i", "u", "f"):
                if fluid_mask.dtype.kind == "f" and not np.isfinite(fluid_mask).all():
                    raise ValueError("fluid_mask must be finite and binary")
                if not np.all((fluid_mask == 0) | (fluid_mask == 1)):
                    raise ValueError("fluid_mask must contain binary values (bool or 0/1)")
                valid_3d = fluid_mask.astype(bool)
            else:
                raise ValueError("fluid_mask must be boolean or binary 0/1")
            if not bool(valid_3d.any()):
                raise ValueError("fluid_mask must contain at least one fluid cell")
        if valid_3d is not None:
            if not (np.isfinite(a[:, valid_3d]).all() and np.isfinite(b[:, valid_3d]).all()):
                raise ValueError(f"{name_a} and {name_b} must be finite on all fluid cells")
        else:
            if not (np.isfinite(a).all() and np.isfinite(b).all()):
                raise ValueError(f"{name_a} and {name_b} must be finite")
        return True, valid_3d

    import torch

    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        raise ValueError(f"expected {name_a} and {name_b} to be NumPy arrays or PyTorch tensors")
    if a.device != b.device:
        raise ValueError(f"{name_a} and {name_b} must reside on the same device")
    if not a.is_floating_point() or not b.is_floating_point():
        raise ValueError(f"{name_a} and {name_b} must be floating-point tensors")
    if a.ndim != 4 or a.shape[0] != 4 or min(a.shape[1:]) < 1 or a.shape != b.shape:
        raise ValueError(f"expected matching SI fields [4,Z,Y,X] for {name_a} and {name_b}")
    valid_3d = None
    if fluid_mask is not None:
        if not isinstance(fluid_mask, torch.Tensor):
            raise ValueError("fluid_mask must be a PyTorch tensor matching the SI fields")
        if fluid_mask.device != a.device:
            raise ValueError("fluid_mask must reside on the same device as the SI fields")
        if fluid_mask.ndim != 3 or fluid_mask.shape != a.shape[1:]:
            raise ValueError("fluid_mask must have shape [Z,Y,X] matching field spatial dimensions")
        if fluid_mask.dtype == torch.bool:
            valid_3d = fluid_mask
        elif fluid_mask.is_floating_point() or fluid_mask.dtype in (
            torch.uint8,
            torch.int8,
            torch.int16,
            torch.int32,
            torch.int64,
        ):
            if fluid_mask.is_floating_point() and not torch.isfinite(fluid_mask).all():
                raise ValueError("fluid_mask must be finite and binary")
            if not torch.all((fluid_mask == 0) | (fluid_mask == 1)):
                raise ValueError("fluid_mask must contain binary values (bool or 0/1)")
            valid_3d = fluid_mask != 0
        else:
            raise ValueError("fluid_mask must be boolean or binary 0/1")
        if not bool(valid_3d.any().item()):
            raise ValueError("fluid_mask must contain at least one fluid cell")
    if valid_3d is not None:
        if not (torch.isfinite(a[:, valid_3d]).all() and torch.isfinite(b[:, valid_3d]).all()):
            raise ValueError(f"{name_a} and {name_b} must be finite on all fluid cells")
    else:
        if not (torch.isfinite(a).all() and torch.isfinite(b).all()):
            raise ValueError(f"{name_a} and {name_b} must be finite")
    return False, valid_3d


def compute_decode_residual(decoded_origin, observed_origin, fluid_mask=None):
    """Compute same-frame encode-decode SI residual (decoded - observed) in float32.

    Supports matching NumPy arrays or PyTorch tensors of shape [4,Z,Y,X] (including mixed
    float32/float64). Solid cells (~fluid_mask) are zeroed (+0.0) without reading raw solid NaNs.
    """
    is_numpy, valid_3d = _validate_si_pair(
        decoded_origin,
        observed_origin,
        fluid_mask,
        name_a="decoded_origin",
        name_b="observed_origin",
    )
    if is_numpy:
        if valid_3d is None:
            return (
                decoded_origin.astype(np.float64, copy=False)
                - observed_origin.astype(np.float64, copy=False)
            ).astype(np.float32)
        valid_bc = valid_3d[None, ...]
        d_safe = np.where(valid_bc, decoded_origin.astype(np.float64, copy=False), 0.0)
        o_safe = np.where(valid_bc, observed_origin.astype(np.float64, copy=False), 0.0)
        return np.where(valid_bc, d_safe - o_safe, 0.0).astype(np.float32)

    import torch

    if valid_3d is None:
        return (decoded_origin.double() - observed_origin.double()).float()
    valid_bc = valid_3d.unsqueeze(0)
    zero64 = decoded_origin.new_zeros((), dtype=torch.float64)
    d_safe = torch.where(valid_bc, decoded_origin.double(), zero64)
    o_safe = torch.where(valid_bc, observed_origin.double(), zero64)
    return torch.where(valid_bc, d_safe - o_safe, zero64).float()


def apply_decode_residual_anchoring(field, decode_residual, lead, gamma, fluid_mask=None):
    """Subtract decayed origin decode residual (gamma**lead) from a forecast SI field [4,Z,Y,X].

    Preserves input array/tensor type, device, dtype, and bit-exact solid values (including -0.0).
    """
    if not isinstance(lead, int) or isinstance(lead, bool) or lead < 1:
        raise ValueError("lead must be a positive integer")
    if (
        isinstance(gamma, (bool, np.bool_))
        or not isinstance(gamma, (int, float, np.integer, np.floating))
        or not math.isfinite(float(gamma))
        or not (0.0 <= float(gamma) <= 1.0)
    ):
        raise ValueError("gamma must be finite and in [0,1]")
    is_numpy, valid_3d = _validate_si_pair(
        field,
        decode_residual,
        fluid_mask,
        name_a="field",
        name_b="decode_residual",
    )
    gamma_val = float(gamma)
    if gamma_val == 0.0:
        return field.copy() if is_numpy else field.clone()

    weight = gamma_val ** int(lead)
    if is_numpy:
        if valid_3d is None:
            return (
                field.astype(np.float64, copy=False)
                - weight * decode_residual.astype(np.float64, copy=False)
            ).astype(field.dtype)
        valid_bc = valid_3d[None, ...]
        f_safe = np.where(valid_bc, field.astype(np.float64, copy=False), 0.0)
        r_safe = np.where(valid_bc, decode_residual.astype(np.float64, copy=False), 0.0)
        updated = (f_safe - weight * r_safe).astype(field.dtype)
        return np.where(valid_bc, updated, field)

    import torch

    if valid_3d is None:
        return (field.double() - weight * decode_residual.double()).to(field.dtype)
    valid_bc = valid_3d.unsqueeze(0)
    zero64 = field.new_zeros((), dtype=torch.float64)
    f_safe = torch.where(valid_bc, field.double(), zero64)
    r_safe = torch.where(valid_bc, decode_residual.double(), zero64)
    updated = (f_safe - weight * r_safe).to(field.dtype)
    return torch.where(valid_bc, updated, field)
