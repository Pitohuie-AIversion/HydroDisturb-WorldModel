"""Deterministic Clean/Query dynamics in the frozen encoder's latent coordinates."""

from __future__ import annotations

from contextlib import nullcontext
import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .spatial_transformer import SinusoidalPosEmb3D, SpatialTransformerBlock3D


def validate_increment_factor(value: float) -> float:
    """Validate the fraction of the fixed-cadence latent increment to carry forward."""
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError("increment_factor must be finite and in [0, 1]")
    return value


class CleanQueryModeRes(nn.Module):
    """A single spatial/causal temporal Clean block and an unmasked next-frame Query.

    The encoder supplies z[B,L,C,Z,Y,X], SI background statistics b[B,L,6] and
    five known condition tokens [B,5,condition_dim]. dt_ctu[B] is the positive
    trajectory cadence in convective time units. Returns z[B,C,Z,Y,X], b[B,6].
    """

    def __init__(self, channels: int = 256, history_length: int = 4, width: int = 64,
                 num_heads: int = 4, condition_dim: int = 256,
                 scale_floor_uvw: float = 1e-6, scale_floor_p: float = 1e-6,
                 *, dt_normalized_momentum: bool = False, damping_alpha: float = 0.5,
                 streamwise_conv: bool = False, b_conditioned_delta: bool = False):
        super().__init__()
        if channels < 1 or history_length < 1 or condition_dim < 1:
            raise ValueError("positive channels and condition_dim and history_length >= 1 required")
        if width < 6 or num_heads < 1 or width % num_heads:
            raise ValueError("width must be >= 6 and divisible by positive num_heads")
        if not all(math.isfinite(f) and f > 0 for f in (scale_floor_uvw, scale_floor_p)):
            raise ValueError("velocity and pressure scale floors must be finite and positive")
        if dt_normalized_momentum and not (math.isfinite(damping_alpha) and 0.0 < damping_alpha < 1.0):
            raise ValueError("damping_alpha must be finite and in (0, 1) when dt_normalized_momentum=True")
        self.channels = channels
        self.history_length = history_length
        self.width = width
        self.num_heads = num_heads
        self.condition_dim = condition_dim
        self.dt_normalized_momentum = bool(dt_normalized_momentum)
        self.damping_alpha = float(damping_alpha)
        self.streamwise_conv = bool(streamwise_conv)
        self.b_conditioned_delta = bool(b_conditioned_delta)
        self.register_buffer("scale_floors", torch.tensor([scale_floor_uvw, scale_floor_p], dtype=torch.float32))

        self.latent_in = nn.Linear(channels, width)
        if self.streamwise_conv:
            self.stream_conv = nn.Conv3d(width, width, kernel_size=3, padding=1, groups=width)
            self.stream_pw = nn.Conv3d(width, width, kernel_size=1)
            nn.init.zeros_(self.stream_pw.weight)
            nn.init.zeros_(self.stream_pw.bias)
        if self.dt_normalized_momentum:
            self.momentum_logit = nn.Parameter(
                torch.tensor(math.log(self.damping_alpha / (1.0 - self.damping_alpha)), dtype=torch.float32)
            )
        if self.b_conditioned_delta:
            self.delta_b_proj = nn.Linear(6, width)
            nn.init.zeros_(self.delta_b_proj.weight)
            nn.init.zeros_(self.delta_b_proj.bias)
        self.spatial_pos = SinusoidalPosEmb3D(width)
        self.time_pos = nn.Parameter(torch.empty(history_length, width))
        self.spatial = SpatialTransformerBlock3D(width, num_heads, 2 * width)
        self.temporal_norm = nn.LayerNorm(width)
        self.temporal_qkv = nn.Linear(width, 3 * width)
        self.temporal_out = nn.Linear(width, width)

        self.condition_in = nn.Linear(condition_dim, width)
        self.slot_embedding = nn.Parameter(torch.empty(5, width))
        self.query = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width))
        self.memory_kv = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width))
        self.cross_out = nn.Linear(width, width)
        self.query_mlp = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width),
                                       nn.GELU(), nn.Linear(2 * width, width))
        self.latent_rate = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, channels))
        self.background_rate = nn.Sequential(nn.Linear(width + 6 * history_length, width),
                                             nn.GELU(), nn.Linear(width, 6))
        nn.init.normal_(self.time_pos, std=0.02)
        nn.init.normal_(self.slot_embedding, std=0.02)
        # Start with Delta-z and persisted b; optimize corrections to both in multi-step training.
        for head in (self.latent_rate, self.background_rate):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def _heads(self, tokens: Tensor) -> Tensor:
        batch, length, _ = tokens.shape
        return tokens.reshape(batch, length, self.num_heads, self.width // self.num_heads).transpose(1, 2)

    def clean_tokens(self, history_z: Tensor, *, frame_slots: Tensor | None = None,
                     physical_time_embedding: Tensor | None = None) -> Tensor:
        """Encode each frame's spatial tokens and optional condition slots, then its causal history."""
        if (history_z.ndim != 6 or not 1 <= history_z.shape[1] <= self.history_length
                or history_z.shape[2] != self.channels):
            raise ValueError("expected history_z[B,L,channels,Z,Y,X] with 1 <= L <= history_length")
        batch, length, _, depth, height, width = history_z.shape
        tokens = self.latent_in(history_z.flatten(3).transpose(2, 3))
        positions = self.spatial_pos(depth, height, width, tokens.device, tokens.dtype)
        tokens = tokens + positions
        if self.streamwise_conv:
            tokens_3d = tokens.reshape(batch * length, depth, height, width, self.width).permute(0, 4, 1, 2, 3)
            tokens_3d = tokens_3d + self.stream_pw(F.gelu(self.stream_conv(tokens_3d)))
            tokens = tokens_3d.permute(0, 2, 3, 4, 1).reshape(batch, length, depth * height * width, self.width)
        if frame_slots is not None:
            if frame_slots.shape != (batch, length, 5, self.width):
                raise ValueError("expected five condition slots per frame")
            tokens = torch.cat((tokens, frame_slots.to(tokens.dtype)), dim=2)
        if physical_time_embedding is not None:
            if physical_time_embedding.shape != (batch, length, self.width):
                raise ValueError("expected a physical time embedding for each frame")
            tokens = tokens + physical_time_embedding.to(tokens.dtype)[:, :, None]
        count = tokens.shape[2]
        tokens = self.spatial(tokens.reshape(batch * length, count, self.width))
        tokens = tokens.reshape(batch, length, count, self.width).transpose(1, 2)
        timeline = tokens.reshape(batch * count, length, self.width) + self.time_pos[-length:].to(tokens.dtype)
        q, k, v = self.temporal_qkv(self.temporal_norm(timeline)).chunk(3, dim=-1)
        attended = F.scaled_dot_product_attention(self._heads(q), self._heads(k), self._heads(v),
                                                  is_causal=True)
        timeline = timeline + self.temporal_out(attended.transpose(1, 2).reshape_as(timeline))
        return timeline.reshape(batch, count, length, self.width).transpose(1, 2)

    def _next_background(self, history_b: Tensor, clean_last: Tensor, dt: Tensor) -> Tensor:
        # Form dimensionless history in the coordinate system of the last observed frame.
        # The three velocity means share a single velocity scale. Pressure has its own scale.
        b = history_b.float()
        last = b[:, -1]
        floors = self.scale_floors.float()
        scales = torch.maximum(last[:, 4:], floors)
        units = torch.cat((scales[:, :1].expand(-1, 3), scales[:, 1:]), dim=-1)
        means = (b[:, :, :4] - last[:, None, :4]) / units[:, None]
        log_scales = torch.maximum(b[:, :, 4:], floors).log() - scales[:, None].log()
        relative = torch.cat((means, log_scales), dim=-1)
        # Expose only retained observations when history length dropout shortens the prefix.
        pad = self.history_length - relative.shape[1]
        relative = torch.cat((relative[:, :1].expand(-1, pad, -1), relative), dim=1).flatten(1)
        features = torch.cat((clean_last.mean(dim=1), relative), dim=-1)
        rate = self.background_rate(features).float()
        # Bound the learned change in dimensionless coordinates at each step.
        increment = (dt[:, None] * rate).tanh()
        next_means = last[:, :4] + units * increment[:, :4]
        # Anchor softplus at the latest observed SI scales, including at the floor.
        # Its inverse operates on a dimensionless ratio in (0, 1], even for large pressures.
        ratio = ((scales - floors) / scales).clamp_min(torch.finfo(b.dtype).eps)
        anchor = torch.expm1(ratio).log()
        next_scales = floors + scales * F.softplus(anchor + increment[:, 4:])
        return torch.cat((next_means, next_scales), dim=-1)

    def compute_delta_b_norm(self, history_b: Tensor, next_b: Tensor) -> Tensor:
        b = history_b.float()
        last = b[:, -1]
        nxt = next_b.float()
        floors = self.scale_floors.float()
        last_scales = torch.maximum(last[:, 4:], floors)
        next_scales = torch.maximum(nxt[:, 4:], floors)
        units = torch.cat((last_scales[:, :1].expand(-1, 3), last_scales[:, 1:]), dim=-1)
        delta_means = (nxt[:, :4] - last[:, :4]) / units
        delta_log_scales = next_scales.log() - last_scales.log()
        return torch.cat((delta_means, delta_log_scales), dim=-1)

    def compute_rate(self, query: Tensor, spatial_shape_zyx: tuple[int, int, int],
                     *, delta_b_norm: Tensor | None = None) -> Tensor:
        conditioned = self.b_conditioned_delta and delta_b_norm is not None
        # Small predicted changes can round to the projection bias under BF16. Keep
        # the conditioned residual and its readout at parameter precision throughout.
        precision = torch.autocast(query.device.type, enabled=False) if conditioned else nullcontext()
        with precision:
            if conditioned:
                dtype = self.delta_b_proj.weight.dtype
                query = query.to(dtype) + self.delta_b_proj(delta_b_norm.to(dtype))[:, None, :]
            rate = self.latent_rate(query + self.query_mlp(query))
        return rate.transpose(1, 2).reshape(len(query), self.channels, *spatial_shape_zyx).float()

    def forward(self, history_z: Tensor, history_b: Tensor, conditions: Tensor,
                dt_ctu: Tensor, *, increment_factor: float = 1.0,
                dt_prev_ctu: Tensor | None = None) -> tuple[Tensor, Tensor]:
        increment_factor = validate_increment_factor(increment_factor)
        if history_z.ndim != 6:
            raise ValueError("expected history_z[B,L,channels,Z,Y,X]")
        batch, length = history_z.shape[:2]
        if history_b.shape != (batch, length, 6):
            raise ValueError("expected history_b[B,L,6] matching history_z")
        if conditions.shape != (batch, 5, self.condition_dim):
            raise ValueError("expected five known condition tokens [B,5,condition_dim]")
        if dt_ctu.shape != (batch,) or not torch.all(torch.isfinite(dt_ctu) & (dt_ctu > 0)):
            raise ValueError("expected finite positive dt_ctu[B]")
        if dt_prev_ctu is not None and (
            dt_prev_ctu.shape != (batch,) or not torch.all(torch.isfinite(dt_prev_ctu) & (dt_prev_ctu > 0))
        ):
            raise ValueError("expected finite positive dt_prev_ctu[B]")
        if not torch.isfinite(history_b).all() or not torch.all(history_b[..., 4:] > 0):
            raise ValueError("history background statistics must be finite with positive scales")

        clean = self.clean_tokens(history_z)
        clean_last = clean[:, -1]
        condition_tokens = self.condition_in(conditions) + self.slot_embedding.to(clean.dtype)
        memory = torch.cat((clean.flatten(1, 2), condition_tokens), dim=1)
        key, value = self.memory_kv(memory).chunk(2, dim=-1)
        attention = F.scaled_dot_product_attention(self._heads(self.query(clean_last)),
                                                  self._heads(key), self._heads(value), is_causal=False)
        dt = dt_ctu.float()
        next_b = self._next_background(history_b, clean_last, dt)
        delta_b_norm = self.compute_delta_b_norm(history_b, next_b) if self.b_conditioned_delta else None
        query = clean_last + self.cross_out(attention.transpose(1, 2).reshape_as(clean_last))
        rate = self.compute_rate(query, history_z.shape[-3:], delta_b_norm=delta_b_norm)
        last = history_z[:, -1].float()
        # At fixed cadence dt, dt * the observed secant rate equals this last increment.
        previous = history_z[:, max(0, length - 2)].float()
        raw_increment = last - previous
        if self.dt_normalized_momentum:
            dt_prev = dt if dt_prev_ctu is None else dt_prev_ctu.float()
            decay = torch.sigmoid(self.momentum_logit).float() * float(increment_factor)
            increment = decay * (dt / dt_prev.clamp_min(1e-6)).view(-1, 1, 1, 1, 1) * raw_increment
        else:
            increment = raw_increment * increment_factor if increment_factor != 1.0 else raw_increment
        next_z = last + increment + dt.view(-1, 1, 1, 1, 1) * rate
        return next_z, next_b
