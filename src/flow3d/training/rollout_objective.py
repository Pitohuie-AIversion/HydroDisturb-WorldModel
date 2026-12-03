"""Controlled short-rollout FM objectives on frozen four-frame Stage 1 histories."""
from __future__ import annotations

from contextlib import nullcontext
from dataclasses import dataclass
from typing import Callable, Literal

import torch
from torch import Tensor
from torch.nn import functional as F

from flow3d.contracts import condition_cadence
from flow3d.models.flow_matching import FlowMatchingForecaster, straight_bridge


@dataclass
class RolloutLoss:
    cfm: Tensor           # H1 and HK, in that order
    background: Tensor    # H1 and HK
    velocity_mse: Tensor  # HK, divided by the squared issue-time velocity scale
    pressure_mse: Tensor  # HK, divided by the squared issue-time pressure scale
    physical: Tensor
    total: Tensor
    states: tuple[tuple[Tensor, Tensor], ...]  # optional pre-FIFO (z, b) at each lead


def _field_losses(prediction, target, fluid_mask, issue_units):
    if target.shape != prediction.shape or prediction.ndim != 5 or prediction.shape[:2] != (len(issue_units), 4):
        raise ValueError("expected matching decoded and target SI fields [B,4,Z,Y,X]")
    if fluid_mask.ndim == 4:
        fluid_mask = fluid_mask[:, None]
    if fluid_mask.shape != prediction[:, :1].shape:
        raise ValueError("expected one matching fluid mask per sample")
    fluid = fluid_mask > 0.5
    count = fluid.sum(dim=(-3, -2, -1))
    if (count == 0).any():
        raise ValueError("endpoint supervision needs fluid cells in every sample")
    error = torch.where(fluid, prediction.float() - target.detach().float(), 0.)
    error = error / issue_units[:, :4, None, None, None]
    per_component = error.square().sum(dim=(-3, -2, -1)) / count
    return per_component[:, :3].mean(), per_component[:, 3].mean()


def rollout_objective(
    model: FlowMatchingForecaster, z: Tensor, b: Tensor, conditions, times, horizon: int,
    supervised_rng: torch.Generator, rollout_rng: torch.Generator, *,
    arm: Literal["A", "B", "C"],
    decode_si: Callable[[Tensor, Tensor], Tensor] | None = None,
    target_si: Tensor | None = None, fluid_mask: Tensor | None = None,
    context_noise: float = 0.01, trace: bool = False,
) -> RolloutLoss:
    """A retains the G41 loss; B adds terminal SI supervision; C opens the z/b FIFO gradient.

    z and b contain four observations followed by native CFD targets. Only the first four
    enter the historical state. The two RNG streams reproduce the registered G41 draws.
    The terminal Euler sample starts at the supervised lead's *noise source*, separately
    from the interpolated CFM bridge, and consumes no additional random numbers.
    A computes this final sample without gradient for equal integration counts; the
    historical G41 trainer could skip it because only its bridge loss used the last lead.

    Supply a differentiable decode_si callback using the frozen, calibrated codec,
    sample geometries and spacings. trace keeps pre-detach forecast nodes for gradient
    diagnostics. Differentiate physical (terminal only) to test cross-step credit.
    """
    if arm not in ("A", "B", "C") or horizon not in (2, 4):
        raise ValueError("expected arm A/B/C and native horizon 2 or 4")
    if model.history_length != 4 or model.ode_steps != 4:
        raise ValueError("the paired rollout objective requires four history frames and four Euler evaluations")
    if z.ndim != 6 or z.shape[1] < 4 + horizon or b.shape != (*z.shape[:2], 6):
        raise ValueError("expected cached four-frame history and native z/b targets through the final lead")
    if arm != "A" and (decode_si is None or target_si is None or fluid_mask is None):
        raise ValueError("physical endpoint supervision needs a frozen SI decoder, target and fluid mask")

    z, b = z.detach(), b.detach()
    hz, hb = z[:, :4], b[:, :4]
    su, sp = hb[:, -1, 4:].unbind(-1)
    units = torch.stack((su, su, su, sp, su, sp), -1).clamp_min(1e-6)
    clock_cap = None
    if horizon > 2 and model.candidate_conditions:
        dt = z.new_tensor([condition_cadence(c, "dt_ctu", required=True) for c in conditions])
        clock_cap = (dt[:, None] * torch.arange(-2, 2, device=z.device))[..., None]

    vectors, backgrounds, states = [], [], []
    for lead in range(1, horizon + 1):
        terminal = lead == horizon
        supervised = lead == 1 or terminal
        context_rng = supervised_rng if supervised else rollout_rng
        track_history = arm == "C" or trace
        with nullcontext() if supervised or track_history else torch.no_grad():
            noise = torch.randn(hz.shape, dtype=hz.dtype, device=hz.device, generator=context_rng)
            # Cap only the internal clock. context() still sees the physical target time.
            clock_hook = nullcontext()
            if lead > 2 and clock_cap is not None:
                clock_hook = model.history_clock.register_forward_pre_hook(lambda _module, _args: (clock_cap,))
            with clock_hook:
                ctx = model.context(hz, hb, conditions, times, lead, clean_input=hz + context_noise * noise)
        if supervised:
            eps = torch.randn(ctx.last.shape, dtype=hz.dtype, device=hz.device, generator=supervised_rng)
            source = ctx.last + model.source_sigma * eps
            tau = torch.rand(len(z), device=z.device, generator=supervised_rng)
            bridge, tangent = straight_bridge(source, z[:, 3 + lead], tau)
            vectors.append(F.mse_loss(model.velocity(ctx, bridge, tau), tangent.detach()))
            backgrounds.append(((ctx.next_b - b[:, 3 + lead]) / units).square().mean())

        track_sample = arm != "A" if terminal else track_history
        with nullcontext() if track_sample else torch.no_grad():
            if not terminal:
                eps = torch.randn(ctx.last.shape, dtype=hz.dtype, device=hz.device, generator=rollout_rng)
                source = ctx.last + model.source_sigma * eps
            next_z = model.integrate(ctx, source)
        next_b = ctx.next_b
        if trace:
            states.append((next_z, next_b))
        if not terminal:
            if arm != "C":
                next_z, next_b = next_z.detach(), next_b.detach()
            hz = torch.cat((hz[:, 1:], next_z[:, None]), dim=1)
            hb = torch.cat((hb[:, 1:], next_b[:, None]), dim=1)

    cfm, background = torch.stack(vectors), torch.stack(backgrounds)
    total = cfm.mean() + background.mean()
    velocity_mse = pressure_mse = physical = total.new_zeros(())
    if arm != "A":
        velocity_mse, pressure_mse = _field_losses(decode_si(next_z, next_b), target_si, fluid_mask, units)
        physical = 0.5 * (velocity_mse + pressure_mse)
        total = total + physical
    return RolloutLoss(cfm, background, velocity_mse, pressure_mse, physical, total, tuple(states))
