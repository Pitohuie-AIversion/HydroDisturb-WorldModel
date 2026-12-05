"""Controlled multi-step rollout FM objectives on frozen four-frame Stage 1 histories."""
from __future__ import annotations

from collections.abc import Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass
import math
from typing import Callable, Literal

import torch
from torch import Tensor
from torch.nn import functional as F

from flow3d.contracts import condition_cadence
from flow3d.models.flow_matching import FlowMatchingForecaster, straight_bridge
from flow3d.training.forecast import _weighted_latent_mse


@dataclass
class RolloutLoss:
    cfm: Tensor           # supervised leads, in ascending order
    background: Tensor    # supervised leads
    velocity_mse: Tensor  # HK, divided by the squared issue-time velocity scale
    pressure_mse: Tensor  # HK, divided by the squared issue-time pressure scale
    physical: Tensor
    total: Tensor
    states: tuple[tuple[Tensor, Tensor], ...]  # optional pre-FIFO (z, b) at each lead


def _normalize_sdf_tensor(sdf_over_d: Tensor, batch_size: int) -> Tensor:
    sdf = torch.as_tensor(sdf_over_d).detach().float()
    if sdf.ndim == 3:
        sdf = sdf[None, None].expand(batch_size, 1, *sdf.shape)
    elif sdf.ndim == 4:
        sdf = sdf[:, None]
    elif sdf.ndim != 5 or sdf.shape[1] != 1:
        raise ValueError("expected sdf_over_d with shape [Z,Y,X], [B,Z,Y,X], or [B,1,Z,Y,X]")
    if sdf.shape[0] != batch_size:
        if sdf.shape[0] == 1:
            sdf = sdf.expand(batch_size, *sdf.shape[1:])
        else:
            raise ValueError("sdf_over_d batch dimension mismatch")
    if not torch.isfinite(sdf).all():
        raise ValueError("sdf_over_d must be finite")
    return sdf


def _latent_near_wall_weights_batch(
    sdf_batch: Tensor,
    fluid_mask: Tensor | None,
    latent_zyx: tuple[int, int, int],
    near_wall_weight: float,
    wall_sdf_tau: float,
) -> Tensor:
    abs_sdf = sdf_batch.abs()
    si_zyx = abs_sdf.shape[-3:]
    if fluid_mask is not None:
        fl = torch.as_tensor(fluid_mask).detach().float()
        if fl.ndim == 4:
            fl = fl[:, None]
        if fl.shape != abs_sdf.shape:
            raise ValueError("fluid_mask shape must match sdf_over_d spatial shape")
        fl = (fl > 0.5).float()
    else:
        fl = None

    if si_zyx == latent_zyx:
        sdf_pool = abs_sdf
        fluid_pool = fl
    elif all(s >= l for s, l in zip(si_zyx, latent_zyx)):
        if fl is not None:
            fluid_pool = F.adaptive_avg_pool3d(fl, latent_zyx)
            fluid_sdf_sum = F.adaptive_avg_pool3d(abs_sdf * fl, latent_zyx)
            sdf_pool = torch.where(
                fluid_pool > 0,
                fluid_sdf_sum / fluid_pool.clamp_min(1e-8),
                F.adaptive_avg_pool3d(abs_sdf, latent_zyx),
            )
        else:
            fluid_pool = None
            sdf_pool = F.adaptive_avg_pool3d(abs_sdf, latent_zyx)
    else:
        sdf_pool = F.interpolate(abs_sdf, size=latent_zyx, mode="trilinear", align_corners=False)
        fluid_pool = F.interpolate(fl, size=latent_zyx, mode="nearest") if fl is not None else None

    raw = 1.0 + near_wall_weight * torch.exp(-sdf_pool / wall_sdf_tau)
    if fluid_pool is not None:
        fluid_lat = fluid_pool > 0.0
        masked = torch.where(fluid_lat, raw, torch.zeros_like(raw))
        counts = fluid_lat.sum(dim=(-3, -2, -1), keepdim=True)
        has_fluid = counts > 0
        mean_w = torch.where(
            has_fluid,
            masked.sum(dim=(-3, -2, -1), keepdim=True) / counts.clamp_min(1),
            raw.mean(dim=(-3, -2, -1), keepdim=True),
        )
        base = torch.where(has_fluid, masked, raw)
        return base / mean_w.clamp_min(1e-8)
    return raw / raw.mean(dim=(-3, -2, -1), keepdim=True).clamp_min(1e-8)


def _field_losses(
    prediction,
    target,
    fluid_mask,
    issue_units,
    *,
    near_wall_weight: float = 0.0,
    wall_sdf_tau: float = 0.5,
    sdf_over_d: Tensor | None = None,
):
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
    if near_wall_weight > 0.0 and sdf_over_d is not None:
        sdf = _normalize_sdf_tensor(sdf_over_d, len(issue_units)).to(device=prediction.device)
        if sdf.shape != fluid.shape:
            raise ValueError("sdf_over_d spatial shape must match SI target fields")
        raw_w = 1.0 + near_wall_weight * torch.exp(-sdf.abs() / wall_sdf_tau)
        w = torch.where(fluid, raw_w, 0.0)
        mean_w = (w.sum(dim=(-3, -2, -1), keepdim=True) / count[..., None, None, None]).clamp_min(1e-8)
        w = w / mean_w
        per_component = (error.square() * w).sum(dim=(-3, -2, -1)) / count
    else:
        per_component = error.square().sum(dim=(-3, -2, -1)) / count
    return per_component[:, :3].mean(), per_component[:, 3].mean()


def rollout_objective(
    model: FlowMatchingForecaster, z: Tensor, b: Tensor, conditions, times, horizon: int,
    supervised_rng: torch.Generator, rollout_rng: torch.Generator, *,
    arm: Literal["A", "B", "C"],
    decode_si: Callable[[Tensor, Tensor], Tensor] | None = None,
    target_si: Tensor | None = None, fluid_mask: Tensor | None = None,
    context_noise: float = 0.01, trace: bool = False,
    supervised_leads: Sequence[int] | None = None,
    near_wall_weight: float = 0.0,
    wall_sdf_tau: float = 0.5,
    sdf_over_d: Tensor | None = None,
    regime_drop_mask: Tensor | None = None,
    physical_weight: float = 1.0,
    observed_history_z: Tensor | None = None,
    intermediate_si_targets: Mapping[int, Tensor] | None = None,
    refresh_after: Sequence[int] = (),
    clock_cap: bool = True,
) -> RolloutLoss:
    """A retains the G41 loss; B adds terminal SI supervision; C opens the z/b FIFO gradient.

    z and b start with model.history_length observations followed by native CFD targets.
    Only the observations enter the initial historical state. The two RNG streams reproduce the registered G41 draws.
    The terminal Euler sample starts at the supervised lead's *noise source*, separately
    from the interpolated CFM bridge, and consumes no additional random numbers.
    A computes this final sample without gradient for equal integration counts; the
    historical G41 trainer could skip it because only its bridge loss used the last lead.

    Supply a differentiable decode_si callback using the frozen, calibrated codec,
    sample geometries and spacings. trace keeps pre-detach forecast nodes for gradient
    diagnostics. Differentiate physical (terminal only) to test cross-step credit.
    observed_history_z can supply live encoder outputs for joint fine-tuning.
    Reference latents and backgrounds in z/b remain detached targets.
    Optional intermediate SI labels receive equal weight with the final SI label.
    A reset after lead n gives the control the observed history window ending at n for
    its following prediction. Issue time, target cadence and loss scales stay fixed.
    clock_cap enables the legacy lead-two cap when the model has no configured cap.
    """
    if arm not in ("A", "B", "C") or not isinstance(horizon, int) or isinstance(horizon, bool) or horizon < 2:
        raise ValueError("expected arm A/B/C and integer horizon >= 2")
    history = model.history_length
    if model.ode_steps != 4:
        raise ValueError("the paired rollout objective requires four Euler evaluations")
    if z.ndim != 6 or z.shape[1] < history + horizon or b.shape != (*z.shape[:2], 6):
        raise ValueError("expected cached history and native z/b targets through the final lead")
    if arm != "A" and (decode_si is None or target_si is None or fluid_mask is None):
        raise ValueError("physical endpoint supervision needs a frozen SI decoder, target and fluid mask")
    extra_fields = dict(intermediate_si_targets or {})
    resets = set(refresh_after)
    if any(type(i) is not int or not 1 <= i < horizon for i in (*extra_fields, *resets)):
        raise ValueError("intermediate SI and history reset leads must be integers in [1, horizon)")
    if arm == "A" and extra_fields:
        raise ValueError("intermediate SI targets require a physical field objective")
    if not math.isfinite(near_wall_weight) or near_wall_weight < 0.0:
        raise ValueError("near_wall_weight must be finite and non-negative")
    if not math.isfinite(wall_sdf_tau) or wall_sdf_tau <= 0.0:
        raise ValueError("wall_sdf_tau must be finite and positive")
    if (
        isinstance(physical_weight, bool)
        or not isinstance(physical_weight, (int, float))
        or not math.isfinite(physical_weight)
        or physical_weight < 0.0
    ):
        raise ValueError("physical_weight must be finite and non-negative")

    if supervised_leads is None:
        leads_set = {1, horizon}
    else:
        leads_list = [int(l) for l in supervised_leads]
        if not leads_list or any(isinstance(l, bool) or l < 1 or l > horizon for l in supervised_leads):
            raise ValueError("supervised_leads must be non-empty integers in [1, horizon]")
        leads_set = set(leads_list)

    sdf_tensor = None
    latent_weights = None
    if near_wall_weight > 0.0:
        if sdf_over_d is None:
            raise ValueError("near_wall_weight > 0 requires sdf_over_d")
        sdf_tensor = _normalize_sdf_tensor(sdf_over_d, len(z)).to(device=z.device)
        latent_weights = _latent_near_wall_weights_batch(
            sdf_tensor,
            fluid_mask.to(device=z.device) if fluid_mask is not None else None,
            tuple(z.shape[-3:]),
            near_wall_weight,
            wall_sdf_tau,
        )

    z, b = z.detach(), b.detach()
    hz, hb = z[:, :history], b[:, :history]
    if observed_history_z is not None:
        if observed_history_z.shape != hz.shape or observed_history_z.device != hz.device:
            raise ValueError("live encoder history must match the registered latent history frames")
        hz = observed_history_z
    su, sp = hb[:, -1, 4:].unbind(-1)
    units = torch.stack((su, su, su, sp, su, sp), -1).clamp_min(1e-6)
    capped_clock = None
    if clock_cap and horizon > 2 and model.candidate_conditions and getattr(model, "history_clock_cap", None) is None:
        dt = z.new_tensor([condition_cadence(c, "dt_ctu", required=True) for c in conditions])
        capped_clock = (dt[:, None] * torch.arange(2 - history, 2, device=z.device))[..., None]

    if regime_drop_mask is None and getattr(model, "history_regime_dropout", 0.0) > 0.0 and model.training:
        regime_drop_mask = torch.rand(len(z), generator=supervised_rng, device=z.device) < model.history_regime_dropout
    ctx_kwargs = {"regime_drop_mask": regime_drop_mask} if regime_drop_mask is not None else {}

    vectors, backgrounds, states = [], [], []
    field_errors = []
    for lead in range(1, horizon + 1):
        terminal = lead == horizon
        supervised = lead in leads_set
        context_rng = supervised_rng if supervised else rollout_rng
        track_history = arm == "C" or trace
        with nullcontext() if supervised or track_history else torch.no_grad():
            noise = torch.randn(hz.shape, dtype=hz.dtype, device=hz.device, generator=context_rng)
            # Cap only the internal clock. context() still sees the physical target time.
            clock_hook = nullcontext()
            if lead > 2 and capped_clock is not None:
                clock_hook = model.history_clock.register_forward_pre_hook(lambda _module, _args: (capped_clock,))
            with clock_hook:
                ctx = model.context(hz, hb, conditions, times, lead, clean_input=hz + context_noise * noise, **ctx_kwargs)
        if supervised:
            eps = torch.randn(ctx.last.shape, dtype=hz.dtype, device=hz.device, generator=supervised_rng)
            source = ctx.last + model.source_sigma * eps
            tau = torch.rand(len(z), device=z.device, generator=supervised_rng)
            bridge, tangent = straight_bridge(source, z[:, history - 1 + lead], tau)
            pred_vel = model.velocity(ctx, bridge, tau)
            vectors.append(_weighted_latent_mse(pred_vel, tangent.detach(), latent_weights))
            backgrounds.append(((ctx.next_b - b[:, history - 1 + lead]) / units).square().mean())

        track_sample = arm != "A" if terminal else track_history or lead in extra_fields
        with nullcontext() if track_sample else torch.no_grad():
            if not terminal or not supervised:
                eps = torch.randn(ctx.last.shape, dtype=hz.dtype, device=hz.device, generator=rollout_rng)
                source = ctx.last + model.source_sigma * eps
            next_z = model.integrate(ctx, source)
        next_b = ctx.next_b
        if trace:
            states.append((next_z, next_b))
        if arm != "A" and (terminal or lead in extra_fields):
            field_errors.append(_field_losses(
                decode_si(next_z, next_b), target_si if terminal else extra_fields[lead],
                fluid_mask, units, near_wall_weight=near_wall_weight,
                wall_sdf_tau=wall_sdf_tau, sdf_over_d=sdf_tensor,
            ))
        if lead in resets:
            hz, hb = z[:, lead:lead + history], b[:, lead:lead + history]
        elif not terminal:
            if arm != "C":
                next_z, next_b = next_z.detach(), next_b.detach()
            hz = torch.cat((hz[:, 1:], next_z[:, None]), dim=1)
            hb = torch.cat((hb[:, 1:], next_b[:, None]), dim=1)

    cfm, background = torch.stack(vectors), torch.stack(backgrounds)
    total = cfm.mean() + background.mean()
    velocity_mse = pressure_mse = physical = total.new_zeros(())
    if field_errors:
        velocity_mse, pressure_mse = field_errors[0]
        if len(field_errors) > 1:
            velocity_mse, pressure_mse = (torch.stack(values).mean() for values in zip(*field_errors))
        physical = 0.5 * (velocity_mse + pressure_mse)
        total = total + float(physical_weight) * physical
    return RolloutLoss(cfm, background, velocity_mse, pressure_mse, physical, total, tuple(states))
