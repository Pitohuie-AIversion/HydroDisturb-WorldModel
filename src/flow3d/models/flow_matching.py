"""Conditional flow matching from a noisy historical latent to the next CFD latent."""
from __future__ import annotations

from contextlib import nullcontext
import math
from typing import NamedTuple

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from flow3d.contracts import condition_cadence
from flow3d.models.conditions import ConditionEncoder
from flow3d.models.dynamics import CleanQueryModeRes


class FlowContext(NamedTuple):
    last: Tensor
    last_increment: Tensor
    clean_last: Tensor
    keys: Tensor
    values: Tensor
    next_b: Tensor
    delta_b_norm: Tensor | None = None


def _validate_history_clock_cap(cap: int | None) -> int | None:
    if cap is not None and (not isinstance(cap, int) or isinstance(cap, bool) or cap < 1):
        raise ValueError("history_clock_cap must be None or a positive integer")
    return cap


def straight_bridge(source: Tensor, target: Tensor, tau: Tensor) -> tuple[Tensor, Tensor]:
    """One training sample along a straight latent path and its d/dtau, including endpoints."""
    if source.shape != target.shape or tau.shape != (source.shape[0],):
        raise ValueError("bridge endpoints or flow times have incompatible shapes")
    if not torch.all((tau >= 0) & (tau <= 1)):
        raise ValueError("flow time must be in [0,1]")
    tau = tau.reshape(-1, *(1,) * (source.ndim - 1))
    return torch.lerp(source, target, tau), target - source


class FlowMatchingForecaster(nn.Module):
    """History-conditioned velocity in artificial flow time, with one independent noisy source per physical step."""

    def __init__(self, channels, history_length=4, width=64, num_heads=4, source_sigma=0.05, ode_steps=4,
                 candidate_conditions=False, structured_actions=False, history_secant=True,
                 *, dt_normalized_momentum=False, damping_alpha=0.5, streamwise_conv=False,
                 b_conditioned_delta=False, anti_shortcut=False, history_regime_dropout=0.0,
                 history_clock_cap: int | None = None):
        super().__init__()
        if type(history_length) is not int or history_length < 1 or not math.isfinite(source_sigma) or source_sigma <= 0:
            raise ValueError("flow matching needs a positive integer history length and positive finite source noise")
        if not isinstance(ode_steps, int) or ode_steps < 1:
            raise ValueError("Euler step count must be a positive integer")
        if dt_normalized_momentum and not history_secant:
            raise ValueError("dt_normalized_momentum requires history_secant=True")
        _validate_history_clock_cap(history_clock_cap)
        self.channels = channels
        self.history_length = history_length
        self.width = width
        self.num_heads = num_heads
        self.source_sigma = source_sigma
        self.ode_steps = ode_steps
        self.candidate_conditions = candidate_conditions
        self.structured_actions = structured_actions
        self.history_secant = bool(history_secant)
        self.dt_normalized_momentum = bool(dt_normalized_momentum)
        self.damping_alpha = float(damping_alpha)
        self.streamwise_conv = bool(streamwise_conv)
        self.b_conditioned_delta = bool(b_conditioned_delta)
        self.anti_shortcut = bool(anti_shortcut)
        self.history_regime_dropout = float(history_regime_dropout)
        self.history_clock_cap = history_clock_cap
        self.conditions = ConditionEncoder(
            dim=256,
            candidate_conditions=candidate_conditions,
            structured_actions=structured_actions,
            anti_shortcut=anti_shortcut,
            history_regime_dropout=history_regime_dropout,
        )
        self.dynamics = CleanQueryModeRes(
            channels,
            history_length,
            width,
            num_heads,
            condition_dim=256,
            dt_normalized_momentum=dt_normalized_momentum,
            damping_alpha=damping_alpha,
            streamwise_conv=streamwise_conv,
            b_conditioned_delta=b_conditioned_delta,
        )
        if candidate_conditions:
            self.history_clock = nn.Linear(1, width, bias=False)
            self.background_condition = nn.Linear(5 * width, width)
        self.flow_state = nn.Linear(channels, width)
        self.flow_time = nn.Sequential(nn.Linear(3, width), nn.SiLU(), nn.Linear(width, width))
        # Initialize near a secant forecast, with an identifiable dependence on the current ODE state.
        nn.init.normal_(self.dynamics.latent_rate[-1].weight, std=0.001)

    @staticmethod
    def autocast(device):
        if device.type == "cuda" and torch.cuda.is_bf16_supported():
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return nullcontext()

    def context(self, z, b, conditions, origin_times_s, lead, *, clean_input=None,
                regime_drop_mask: Tensor | None = None, dt_prev_ctu: Tensor | None = None):
        if (z.ndim != 6 or b.shape != (*z.shape[:2], 6) or len(conditions) != z.shape[0]
                or len(origin_times_s) != z.shape[0] or not isinstance(lead, int) or lead < 1):
            raise ValueError("expected a positive lead and matching batched historical z, b and conditions")
        if not torch.isfinite(b).all() or (b[..., 4:] <= 0).any():
            raise ValueError("background history must have finite means and positive scales")
        if regime_drop_mask is not None and regime_drop_mask.shape != (z.shape[0],):
            raise ValueError("regime_drop_mask must have shape (batch,)")
        if dt_prev_ctu is not None and (
            dt_prev_ctu.shape != (z.shape[0],) or not torch.all(torch.isfinite(dt_prev_ctu) & (dt_prev_ctu > 0))
        ):
            raise ValueError("expected finite positive dt_prev_ctu[B]")
        if regime_drop_mask is None and self.training and self.history_regime_dropout > 0.0:
            regime_drop_mask = torch.rand(z.shape[0], device=z.device) < self.history_regime_dropout
        dt = z.new_tensor([condition_cadence(c, "dt_ctu", required=True) for c in conditions])
        targets = [t + lead * condition_cadence(c, "dt_phys_s", required=True)
                   for t, c in zip(origin_times_s, conditions)]
        clean_input = z if clean_input is None else clean_input
        with self.autocast(z.device):
            if self.candidate_conditions:
                # The external schedule is queried for the requested target as known at the original issue.
                # A history frame's regime slot can see only its own causal prefix.
                length = z.shape[1]
                if length > 4:
                    prefixes = self.conditions(
                        conditions, clean_input, b, origin_times_s=origin_times_s,
                        target_times_s=targets, regime_drop_mask=regime_drop_mask, all_prefixes=True,
                    )
                else:
                    prefixes = torch.stack([
                        self.conditions(conditions, clean_input[:, :end], b[:, :end],
                                        origin_times_s=origin_times_s, target_times_s=targets,
                                        regime_drop_mask=regime_drop_mask)
                        for end in range(1, length + 1)
                    ], dim=1)
                slots = self.dynamics.condition_in(prefixes) + self.dynamics.slot_embedding
                clock_cap = _validate_history_clock_cap(self.history_clock_cap)
                effective_lead = min(lead, clock_cap) if clock_cap is not None else lead
                frame_offsets = torch.arange(effective_lead - length, effective_lead, device=z.device)
                clock = self.history_clock((dt[:, None] * frame_offsets)[..., None])
                clean = self.dynamics.clean_tokens(clean_input, frame_slots=slots, physical_time_embedding=clock)
                memory = clean.flatten(1, 2)
                clean_last = clean[:, -1, :-5]
                b_features = clean_last + self.background_condition(slots[:, -1].flatten(1))[:, None]
            else:
                tokens = self.conditions(conditions, clean_input, b, origin_times_s=origin_times_s,
                                         target_times_s=targets, regime_drop_mask=regime_drop_mask)
                clean = self.dynamics.clean_tokens(clean_input)
                slots = self.dynamics.condition_in(tokens) + self.dynamics.slot_embedding.to(clean.dtype)
                memory = torch.cat((clean.flatten(1, 2), slots), dim=1)
                clean_last = b_features = clean[:, -1]
            keys, values = self.dynamics.memory_kv(memory).chunk(2, dim=-1)
            next_b = self.dynamics._next_background(b, b_features, dt)
        last = z[:, -1].float()
        previous = z[:, -2].float() if z.shape[1] >= 2 else last
        if not self.history_secant:
            increment = torch.zeros_like(last)
        elif self.dt_normalized_momentum:
            dt_prev = dt.float() if dt_prev_ctu is None else dt_prev_ctu.float()
            decay = torch.sigmoid(self.dynamics.momentum_logit).float()
            increment = decay * (dt.float() / dt_prev.clamp_min(1e-6)).view(-1, 1, 1, 1, 1) * (last - previous)
        else:
            increment = last - previous
        delta_b_norm = self.dynamics.compute_delta_b_norm(b, next_b) if self.b_conditioned_delta else None
        return FlowContext(last, increment, clean_last, self.dynamics._heads(keys),
                           self.dynamics._heads(values), next_b.float(), delta_b_norm)

    def velocity(self, ctx: FlowContext, state: Tensor, tau: Tensor) -> Tensor:
        """The regressor sees history, known conditions, flow time and the current state only."""
        if state.shape != ctx.last.shape or tau.shape != (len(state),):
            raise ValueError("ODE state or flow-time shape mismatch")
        d = self.dynamics
        relative = ((state - ctx.last) / self.source_sigma).flatten(2).transpose(1, 2)
        time_features = torch.stack((tau, torch.sin(torch.pi * tau), torch.cos(torch.pi * tau)), dim=-1)
        with self.autocast(state.device):
            query = ctx.clean_last + self.flow_state(relative) + self.flow_time(time_features)[:, None]
            attention = F.scaled_dot_product_attention(d._heads(d.query(query)), ctx.keys, ctx.values)
            query = query + d.cross_out(attention.transpose(1, 2).reshape_as(query))
            correction = d.compute_rate(query, ctx.last.shape[-3:], delta_b_norm=ctx.delta_b_norm)
        return ctx.last_increment + correction.float()

    def integrate(self, ctx, source):
        state = source.float()
        for index in range(self.ode_steps):
            tau = state.new_full((len(state),), index / self.ode_steps)
            state = state + self.velocity(ctx, state, tau) / self.ode_steps
        if not torch.isfinite(state).all() or not torch.isfinite(ctx.next_b).all():
            raise ValueError("nonfinite Mode-FM sample")
        return state

    @torch.inference_mode()
    def sample_step(self, z, b, conditions, origin_times_s, lead, generators):
        """Advance a batch of members once. Keep each generator across all leads of its rollout."""
        if len(generators) != len(z) or len({id(g) for g in generators}) != len(z):
            raise ValueError("each ensemble member requires a separate RNG stream")
        ctx = self.context(z, b, conditions, origin_times_s, lead)
        noise = torch.stack([torch.randn(x.shape, device=x.device, dtype=x.dtype, generator=g)
                             for x, g in zip(ctx.last, generators)])
        return self.integrate(ctx, ctx.last + self.source_sigma * noise), ctx.next_b

    @torch.inference_mode()
    def rollout_member(self, z, b, conditions, origin_time_s, horizon, *, seed):
        if not isinstance(horizon, int) or horizon < 1:
            raise ValueError("forecast horizon must be a positive integer")
        device = next(self.parameters()).device
        z, b = (torch.as_tensor(x, device=device, dtype=torch.float32).unsqueeze(0) for x in (z, b))
        rng = torch.Generator(device=device).manual_seed(seed)
        forecasts, stats = [], []
        for lead in range(1, horizon + 1):
            next_z, next_b = self.sample_step(z, b, [conditions], [origin_time_s], lead, [rng])
            forecasts.append(next_z[0])
            stats.append(next_b[0])
            z = torch.cat((z, next_z[:, None]), dim=1)[:, -self.history_length:]
            b = torch.cat((b, next_b[:, None]), dim=1)[:, -self.history_length:]
        return torch.stack(forecasts), torch.stack(stats)
