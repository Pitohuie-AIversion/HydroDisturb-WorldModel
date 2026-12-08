"""Deterministic Clean/Query dynamics in the encoder's latent coordinates."""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
import torch.nn.functional as F

from .spatial_transformer import SinusoidalPosEmb3D
from .spatiotemporal_transformer import SpatiotemporalTransformerBlock


def validate_increment_factor(value: float) -> float:
    """Validate the fraction of the fixed-cadence latent increment to carry forward."""
    value = float(value)
    if not 0.0 <= value <= 1.0:
        raise ValueError("increment_factor must be finite and in [0, 1]")
    return value


class CleanQueryModeRes(nn.Module):
    """A spatiotemporal Clean stack and an unmasked next-frame Query.

    The encoder supplies z[B,L,C,Z,Y,X], SI background statistics b[B,L,6] and
    five known condition tokens [B,5,condition_dim]. dt_ctu[B] is the positive
    trajectory cadence in convective time units. The returned background is None
    when prediction is disabled.
    """

    def __init__(self, channels: int = 256, history_length: int = 4, width: int = 64,
                 num_heads: int = 4, condition_dim: int = 256,
                 scale_floor_uvw: float = 1e-6, scale_floor_p: float = 1e-6, *,
                 patch_size: int = 1, spatiotemporal_depth: int = 1, ffn_dim: int | None = None):
        super().__init__()
        if channels < 1 or history_length < 1 or condition_dim < 1:
            raise ValueError("positive channels and condition_dim and history_length >= 1 required")
        if width < 6 or num_heads < 1 or width % num_heads:
            raise ValueError("width must be >= 6 and divisible by positive num_heads")
        if not all(math.isfinite(f) and f > 0 for f in (scale_floor_uvw, scale_floor_p)):
            raise ValueError("velocity and pressure scale floors must be finite and positive")
        if type(patch_size) is not int or patch_size < 1:
            raise ValueError("patch_size must be a positive integer")
        if type(spatiotemporal_depth) is not int or spatiotemporal_depth < 1:
            raise ValueError("spatiotemporal_depth must be a positive integer")
        if ffn_dim is not None and (type(ffn_dim) is not int or ffn_dim < 1):
            raise ValueError("ffn_dim must be a positive integer")
        self.channels = channels
        self.history_length = history_length
        self.width = width
        self.num_heads = num_heads
        self.condition_dim = condition_dim
        self.patch_size = patch_size
        self.spatiotemporal_depth = spatiotemporal_depth
        self.ffn_dim = 2 * width if ffn_dim is None else ffn_dim
        self.register_buffer("scale_floors", torch.tensor([scale_floor_uvw, scale_floor_p], dtype=torch.float32))

        self.latent_in = self.make_latent_projection()
        self.spatial_pos = SinusoidalPosEmb3D(width)
        self.time_pos = nn.Parameter(torch.empty(history_length, width))
        self.spatiotemporal_blocks = nn.ModuleList(
            SpatiotemporalTransformerBlock(width, num_heads, ffn_dim=self.ffn_dim)
            for _ in range(spatiotemporal_depth)
        )

        self.condition_in = nn.Linear(condition_dim, width)
        self.slot_embedding = nn.Parameter(torch.empty(5, width))
        self.query = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, width))
        self.memory_kv = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width))
        self.cross_out = nn.Linear(width, width)
        self.query_mlp = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, self.ffn_dim),
                                       nn.GELU(), nn.Linear(self.ffn_dim, width))
        self.latent_rate = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, channels * patch_size**3))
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

    def make_latent_projection(self) -> nn.Module:
        if self.patch_size == 1:
            return nn.Linear(self.channels, self.width)
        return nn.Conv3d(self.channels, self.width, kernel_size=self.patch_size, stride=self.patch_size)

    def embed_latent(self, latent: Tensor, projection: nn.Module) -> tuple[Tensor, tuple[int, int, int]]:
        """Map native latent grids to one token per nonoverlapping spatial patch."""
        *leading, channels, depth, height, width = latent.shape
        grid = (depth, height, width)
        if self.patch_size == 1:
            return projection(latent.flatten(-3).transpose(-1, -2)), grid
        if any(size % self.patch_size for size in grid):
            raise ValueError(f"latent spatial grid {grid} must be divisible by patch size {self.patch_size}")
        embedded = projection(latent.reshape(-1, channels, *grid))
        tokens = embedded.flatten(2).transpose(1, 2).reshape(*leading, -1, self.width)
        return tokens, tuple(embedded.shape[-3:])

    def predict_latent_rate(self, tokens: Tensor, reference: Tensor) -> Tensor:
        """Predict each offset in a patch and reassemble the native latent grid."""
        values = self.latent_rate(tokens)
        patch = self.patch_size
        if patch == 1:
            return values.transpose(1, 2).reshape_as(reference)
        batch, channels, depth, height, width = reference.shape
        values = values.reshape(batch, depth // patch, height // patch, width // patch,
                                channels, patch, patch, patch)
        return values.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape_as(reference)

    def clean_tokens(self, history_z: Tensor, *, frame_slots: Tensor | None = None,
                     physical_time_embedding: Tensor | None = None) -> Tensor:
        """Encode spatial tokens and optional condition slots through the Clean stack."""
        if (history_z.ndim != 6 or not 1 <= history_z.shape[1] <= self.history_length
                or history_z.shape[2] != self.channels):
            raise ValueError("expected history_z[B,L,channels,Z,Y,X] with 1 <= L <= history_length")
        batch, length = history_z.shape[:2]
        tokens, grid = self.embed_latent(history_z, self.latent_in)
        positions = self.spatial_pos(*grid, tokens.device, tokens.dtype)
        tokens = tokens + positions
        if frame_slots is not None:
            if frame_slots.shape != (batch, length, 5, self.width):
                raise ValueError("expected five condition slots per frame")
            tokens = torch.cat((tokens, frame_slots.to(tokens.dtype)), dim=2)
        if physical_time_embedding is not None:
            if physical_time_embedding.shape != (batch, length, self.width):
                raise ValueError("expected a physical time embedding for each frame")
            tokens = tokens + physical_time_embedding.to(tokens.dtype)[:, :, None]
        for index, block in enumerate(self.spatiotemporal_blocks):
            tokens = block(tokens, self.time_pos[-length:] if index == 0 else None)
        return tokens

    def query_tokens(self, clean: Tensor, conditions: Tensor, *, history_kv: Tensor | None = None,
                     lead_embedding: Tensor | None = None) -> Tensor:
        condition_tokens = self.condition_in(conditions) + self.slot_embedding.to(clean.dtype)
        if history_kv is None:
            memory_kv = self.memory_kv(torch.cat((clean.flatten(1, 2), condition_tokens), dim=1))
        else:
            memory_kv = torch.cat((history_kv, self.memory_kv(condition_tokens)), dim=1)
        key, value = memory_kv.chunk(2, dim=-1)
        seed = clean[:, -1]
        if lead_embedding is not None:
            seed = seed + lead_embedding[:, None].to(seed.dtype)
        attention = F.scaled_dot_product_attention(self._heads(self.query(seed)),
                                                  self._heads(key), self._heads(value), is_causal=False)
        query = seed + self.cross_out(attention.transpose(1, 2).reshape_as(seed))
        return query + self.query_mlp(query)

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

    def forward(self, history_z: Tensor, history_b: Tensor, conditions: Tensor,
                dt_ctu: Tensor, *, increment_factor: float = 1.0,
                predict_background: bool = True) -> tuple[Tensor, Tensor | None]:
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
        if not torch.isfinite(history_b).all() or not torch.all(history_b[..., 4:] > 0):
            raise ValueError("history background statistics must be finite with positive scales")

        clean = self.clean_tokens(history_z)
        query = self.query_tokens(clean, conditions)
        rate = self.predict_latent_rate(query, history_z[:, -1]).float()
        dt = dt_ctu.float()
        last = history_z[:, -1].float()
        if increment_factor != 0.0:
            # At fixed cadence dt, dt * the observed secant rate equals this last increment.
            previous = history_z[:, max(0, length - 2)].float()
            last = last + increment_factor * (last - previous)
        next_z = last + dt.view(-1, 1, 1, 1, 1) * rate
        next_b = self._next_background(history_b, clean[:, -1], dt) if predict_background else None
        return next_z, next_b
