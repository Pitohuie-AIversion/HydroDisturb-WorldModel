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
    next_b: Tensor | None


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
                 candidate_conditions=False, structured_actions=False, history_secant=True, *,
                 patch_size=1, spatiotemporal_depth=1):
        super().__init__()
        if not 1 <= history_length <= 4 or not math.isfinite(source_sigma) or source_sigma <= 0:
            raise ValueError("flow matching needs 1–4 history frames and positive finite source noise")
        if not isinstance(ode_steps, int) or ode_steps < 1:
            raise ValueError("Euler step count must be a positive integer")
        self.channels = channels
        self.history_length = history_length
        self.width = width
        self.num_heads = num_heads
        self.source_sigma = source_sigma
        self.ode_steps = ode_steps
        self.candidate_conditions = candidate_conditions
        self.structured_actions = structured_actions
        self.history_secant = history_secant
        self.conditions = ConditionEncoder(dim=256, candidate_conditions=candidate_conditions,
                                          structured_actions=structured_actions)
        self.dynamics = CleanQueryModeRes(channels, history_length, width, num_heads, condition_dim=256,
                                          patch_size=patch_size, spatiotemporal_depth=spatiotemporal_depth)
        if candidate_conditions:
            self.history_clock = nn.Linear(1, width, bias=False)
            self.background_condition = nn.Linear(5 * width, width)
        self.flow_state = self.dynamics.make_latent_projection()
        self.flow_time = nn.Sequential(nn.Linear(3, width), nn.SiLU(), nn.Linear(width, width))
        # Initialize near a secant forecast, with an identifiable dependence on the current ODE state.
        nn.init.normal_(self.dynamics.latent_rate[-1].weight, std=0.001)

    @staticmethod
    def autocast(device):
        if device.type == "cuda" and torch.cuda.is_bf16_supported():
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return nullcontext()

    def context(self, z, b, conditions, origin_times_s, lead, *, clean_input=None, predict_background=True):
        if (z.ndim != 6 or b.shape != (*z.shape[:2], 6) or len(conditions) != z.shape[0]
                or len(origin_times_s) != z.shape[0] or not isinstance(lead, int) or lead < 1):
            raise ValueError("expected a positive lead and matching batched historical z, b and conditions")
        if not torch.isfinite(b).all() or (b[..., 4:] <= 0).any():
            raise ValueError("background history must have finite means and positive scales")
        dt = z.new_tensor([condition_cadence(c, "dt_ctu", required=True) for c in conditions])
        targets = [t + lead * condition_cadence(c, "dt_phys_s", required=True)
                   for t, c in zip(origin_times_s, conditions)]
        clean_input = z if clean_input is None else clean_input
        with self.autocast(z.device):
            if self.candidate_conditions:
                # The external schedule is queried for the requested target as known at the original issue.
                # A history frame's regime slot can see only its own causal prefix.
                length = z.shape[1]
                prefixes = [self.conditions(conditions, clean_input[:, :end], b[:, :end],
                                            origin_times_s=origin_times_s, target_times_s=targets)
                            for end in range(1, length + 1)]
                slots = self.dynamics.condition_in(torch.stack(prefixes, dim=1)) + self.dynamics.slot_embedding
                frame_offsets = torch.arange(lead - length, lead, device=z.device)
                clock = self.history_clock((dt[:, None] * frame_offsets)[..., None])
                clean = self.dynamics.clean_tokens(clean_input, frame_slots=slots, physical_time_embedding=clock)
                memory = clean.flatten(1, 2)
                clean_last = clean[:, -1, :-5]
                b_features = clean_last + self.background_condition(slots[:, -1].flatten(1))[:, None]
            else:
                tokens = self.conditions(conditions, clean_input, b, origin_times_s=origin_times_s, target_times_s=targets)
                clean = self.dynamics.clean_tokens(clean_input)
                slots = self.dynamics.condition_in(tokens) + self.dynamics.slot_embedding.to(clean.dtype)
                memory = torch.cat((clean.flatten(1, 2), slots), dim=1)
                clean_last = b_features = clean[:, -1]
            keys, values = self.dynamics.memory_kv(memory).chunk(2, dim=-1)
            next_b = self.dynamics._next_background(b, b_features, dt).float() if predict_background else None
        last = z[:, -1].float()
        previous = z[:, -2].float() if z.shape[1] >= 2 else last
        increment = last - previous if self.history_secant else torch.zeros_like(last)
        return FlowContext(last, increment, clean_last, self.dynamics._heads(keys),
                           self.dynamics._heads(values), next_b)

    def velocity(self, ctx: FlowContext, state: Tensor, tau: Tensor) -> Tensor:
        """The regressor sees history, known conditions, flow time and the current state only."""
        if state.shape != ctx.last.shape or tau.shape != (len(state),):
            raise ValueError("ODE state or flow-time shape mismatch")
        d = self.dynamics
        relative = (state - ctx.last) / self.source_sigma
        time_features = torch.stack((tau, torch.sin(torch.pi * tau), torch.cos(torch.pi * tau)), dim=-1)
        with self.autocast(state.device):
            relative_tokens, _ = d.embed_latent(relative, self.flow_state)
            query = ctx.clean_last + relative_tokens + self.flow_time(time_features)[:, None]
            attention = F.scaled_dot_product_attention(d._heads(d.query(query)), ctx.keys, ctx.values)
            query = query + d.cross_out(attention.transpose(1, 2).reshape_as(query))
            correction = d.predict_latent_rate(query + d.query_mlp(query), ctx.last)
        return ctx.last_increment + correction.float()

    def integrate(self, ctx, source):
        """Advance with explicit first-order Euler. Code time tau equals 1 minus denoising time t."""
        state = source.float()
        for index in range(self.ode_steps):
            tau = state.new_full((len(state),), index / self.ode_steps)
            state = state + self.velocity(ctx, state, tau) / self.ode_steps
        if not torch.isfinite(state).all() or (ctx.next_b is not None and not torch.isfinite(ctx.next_b).all()):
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
