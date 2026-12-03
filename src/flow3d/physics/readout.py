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
