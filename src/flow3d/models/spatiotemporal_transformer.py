"""Factorized attention over a sequence of three-dimensional spatial tokens."""

from __future__ import annotations

from torch import Tensor, nn
import torch.nn.functional as F

from .spatial_transformer import SpatialTransformerBlock3D


class SpatiotemporalTransformerBlock(nn.Module):
    """Attend within each frame, then causally along time at each spatial position."""

    def __init__(self, width: int, num_heads: int, *, ffn_dim: int | None = None) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.spatial = SpatialTransformerBlock3D(width, num_heads, 2 * width if ffn_dim is None else ffn_dim)
        self.temporal_norm = nn.LayerNorm(width)
        self.temporal_qkv = nn.Linear(width, 3 * width)
        self.temporal_out = nn.Linear(width, width)

    def forward(self, tokens: Tensor, time_positions: Tensor | None = None) -> Tensor:
        """Transform [batch, frames, spatial_tokens, width] without changing its layout."""
        batch, frames, count, width = tokens.shape
        tokens = self.spatial(tokens.reshape(batch * frames, count, width))
        timeline = tokens.reshape(batch, frames, count, width).transpose(1, 2)
        timeline = timeline.reshape(batch * count, frames, width)
        if time_positions is not None:
            timeline = timeline + time_positions.to(timeline.dtype)

        qkv = self.temporal_qkv(self.temporal_norm(timeline))
        q, k, v = qkv.reshape(batch * count, frames, 3, self.num_heads, width // self.num_heads).unbind(2)
        attended = F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), is_causal=True,
        )
        timeline = timeline + self.temporal_out(attended.transpose(1, 2).reshape_as(timeline))
        return timeline.reshape(batch, count, frames, width).transpose(1, 2)
