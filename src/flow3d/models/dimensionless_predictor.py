"""Spatiotemporal forecasts conditioned on dimensionless cadence and lead time."""

from __future__ import annotations

from collections.abc import Mapping
from contextlib import nullcontext
import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from flow3d.contracts import FORBIDDEN_FUTURE_CONDITION_KEYS, Flow3DConditions, condition_cadence
from flow3d.models.conditions import _action, _available
from flow3d.models.spatial_transformer import SinusoidalPosEmb3D
from flow3d.models.spatiotemporal_transformer import SpatiotemporalTransformerBlock


def _background_scales(last_b: Tensor, floors: Tensor) -> tuple[Tensor, Tensor]:
    scales = torch.maximum(last_b[..., 4:], floors)
    units = torch.cat((scales[..., :1].expand(*scales.shape[:-1], 3), scales[..., 1:2]), dim=-1)
    return scales, units


def target_background_coordinates(last_b: Tensor, target_b: Tensor, scale_floors: Tensor) -> Tensor:
    """Encode target means and scales in the last observed frame's coordinates."""
    with torch.autocast(last_b.device.type, enabled=False):
        last, target, floors = last_b.float(), target_b.float(), scale_floors.float()
        last_scales, units = _background_scales(last, floors)
        next_scales = torch.maximum(target[..., 4:], floors)
        y_mu = torch.asinh((target[..., :4] - last[..., :4]) / units)
        y_sigma = next_scales.log() - last_scales.log()
        return torch.cat((y_mu, y_sigma), dim=-1)


def background_huber_loss(pred_coords: Tensor, target_coords: Tensor, *, beta: float = 0.02,
                          lead_weights: Tensor | None = None) -> Tensor:
    """Supervise the six dimensionless background update coordinates."""
    if pred_coords.shape != target_coords.shape:
        raise ValueError("predicted and target background coordinate shapes must match")
    with torch.autocast(pred_coords.device.type, enabled=False):
        pred, target = pred_coords.float(), target_coords.float()
        if not (torch.isfinite(pred).all() & torch.isfinite(target).all()):
            raise ValueError("background coordinates must be finite")
        if lead_weights is None:
            return F.smooth_l1_loss(pred, target, beta=beta)
        if pred.ndim != 3 or lead_weights.shape != pred.shape[:2]:
            raise ValueError("Expected lead_weights [B,K] for background coordinates [B,K,C]")
        per_lead = F.smooth_l1_loss(pred, target, beta=beta, reduction="none").mean(dim=-1)
        return (per_lead * lead_weights.to(per_lead)).sum(dim=1).mean()


def _batch_scalar(values: Tensor, batch: int, name: str, *, signed: bool = False) -> Tensor:
    values = values.float()
    valid = values != 0 if signed else values > 0
    if values.shape != (batch,) or not (torch.isfinite(values) & valid).all():
        requirement = "nonzero" if signed else "positive"
        raise ValueError(f"expected finite {requirement} {name}[B]")
    return values


class FourierDimensionlessTimeEmbedding(nn.Module):
    """Project continuous time in CTU with signed log and multi-frequency features."""

    def __init__(
        self, width: int, num_frequencies: int = 16, min_period_ctu: float = 0.5, max_period_ctu: float = 40.0,
    ):
        super().__init__()
        self.num_frequencies = num_frequencies
        self.log_omega_min = math.log10(math.tau / max_period_ctu)
        self.log_omega_max = math.log10(math.tau / min_period_ctu)
        self.proj = nn.Sequential(nn.Linear(2 + 2 * num_frequencies, width), nn.SiLU(), nn.Linear(width, width))

    def forward(self, t_ctu: Tensor) -> Tensor:
        t = t_ctu.float()
        omegas = torch.logspace(
            self.log_omega_min, self.log_omega_max, self.num_frequencies, device=t.device, dtype=torch.float32,
        )
        angles = t * omegas
        signed_log = t.sign() * t.abs().log1p()
        raw_features = torch.cat((t, signed_log, angles.sin(), angles.cos()), dim=-1)
        return self.proj(raw_features.to(self.proj[0].weight.dtype))


class DimensionlessPredictor(nn.Module):
    """Predict one latent and background state for a specified dimensionless lead."""

    def __init__(
        self, channels: int = 256, history_length: int = 4, width: int = 256, num_heads: int = 4,
        scale_floor_uvw: float = 1e-6, scale_floor_p: float = 1e-6, *, patch_size: int = 1,
        spatiotemporal_depth: int = 2, ffn_dim: int | None = None, use_reynolds: bool = False,
        use_actions: bool = False, action_dim: int = 18, c_mu: float = 5.0, c_sigma: float = 4.0,
    ):
        super().__init__()
        if channels < 1 or history_length < 2:
            raise ValueError("positive channels and history_length >= 2 are required")
        if width < 6 or num_heads < 1 or width % num_heads:
            raise ValueError("width must be >= 6 and divisible by positive num_heads")
        for name, value in (("patch_size", patch_size), ("spatiotemporal_depth", spatiotemporal_depth),
                            ("ffn_dim", 2 * width if ffn_dim is None else ffn_dim), ("action_dim", action_dim)):
            if type(value) is not int or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not all(math.isfinite(value) and value > 0 for value in (scale_floor_uvw, scale_floor_p, c_mu, c_sigma)):
            raise ValueError("scale floors and coordinate limits must be finite and positive")

        self.channels = channels
        self.history_length = history_length
        self.width = width
        self.num_heads = num_heads
        self.patch_size = patch_size
        self.spatiotemporal_depth = spatiotemporal_depth
        self.ffn_dim = 2 * width if ffn_dim is None else ffn_dim
        self.use_reynolds = use_reynolds
        self.use_actions = use_actions
        self.action_dim = action_dim
        self.c_mu = c_mu
        self.c_sigma = c_sigma
        self.register_buffer("scale_floors", torch.tensor([scale_floor_uvw, scale_floor_p], dtype=torch.float32))

        self.latent_in = (nn.Linear(channels, width) if patch_size == 1 else
                          nn.Conv3d(channels, width, kernel_size=patch_size, stride=patch_size))
        self.spatial_pos = SinusoidalPosEmb3D(width)
        self.time_mlp = FourierDimensionlessTimeEmbedding(width)
        self.spatiotemporal_blocks = nn.ModuleList(
            SpatiotemporalTransformerBlock(width, num_heads, ffn_dim=self.ffn_dim)
            for _ in range(spatiotemporal_depth)
        )

        slot_dims = [7, 10]
        if use_reynolds:
            slot_dims.append(1)
        if use_actions:
            slot_dims.append(action_dim)
        self.condition_projections = nn.ModuleList(nn.Linear(dim, width) for dim in slot_dims)
        self.slot_embedding = nn.Parameter(torch.empty(len(slot_dims), width))
        nn.init.normal_(self.slot_embedding, std=0.02)

        self.lead_mlp = FourierDimensionlessTimeEmbedding(width)
        self.lead_modulation = nn.Sequential(nn.SiLU(), nn.Linear(width, 6 * width))
        self.query_norm = nn.LayerNorm(width)
        self.query = nn.Linear(width, width)
        self.memory_kv = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 2 * width))
        self.cross_out = nn.Linear(width, width)
        self.query_mlp_norm = nn.LayerNorm(width)
        self.query_mlp = nn.Sequential(nn.Linear(width, self.ffn_dim), nn.GELU(), nn.Linear(self.ffn_dim, width))
        self.latent_rate = nn.Sequential(nn.LayerNorm(width), nn.Linear(width, channels * patch_size**3))
        background_dim = width + 6 * (history_length - 1) + 3
        self.background_mlp = nn.Sequential(nn.Linear(background_dim, width), nn.GELU(), nn.Linear(width, 6))
        for head in (self.latent_rate, self.background_mlp, self.lead_modulation):
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def _history_shape(self, history_z: Tensor) -> tuple[int, int]:
        if (history_z.ndim != 6 or not history_z.shape[0] or not 1 <= history_z.shape[1] <= self.history_length
                or history_z.shape[2] != self.channels or min(history_z.shape[-3:]) < 1):
            raise ValueError("expected history_z[B,L,channels,Z,Y,X] with 1 <= L <= history_length")
        return history_z.shape[:2]

    def encode_history(self, history_z: Tensor, dt_ctu: Tensor) -> Tensor:
        """Encode spatial patches at continuous times measured from the last frame."""
        batch, length = self._history_shape(history_z)
        grid = history_z.shape[-3:]
        if self.patch_size == 1:
            tokens = self.latent_in(history_z.flatten(-3).transpose(-1, -2))
        else:
            if any(size % self.patch_size for size in grid):
                raise ValueError(f"latent spatial grid {tuple(grid)} must be divisible by patch size {self.patch_size}")
            patches = self.latent_in(history_z.flatten(0, 1))
            grid = patches.shape[-3:]
            tokens = patches.flatten(2).transpose(1, 2).reshape(batch, length, -1, self.width)
        positions = self.spatial_pos(*grid, tokens.device, tokens.dtype)
        dt = _batch_scalar(dt_ctu, batch, "dt_ctu")
        offsets = (torch.arange(length, device=tokens.device) - (length - 1)) * dt[:, None]
        time = self.time_mlp(offsets[..., None])
        tokens = tokens + positions + time[:, :, None].to(tokens.dtype)
        for block in self.spatiotemporal_blocks:
            tokens = block(tokens, time_positions=None)
        return tokens

    def encode_conditions(
        self, history_z: Tensor, history_b: Tensor, dt_ctu: Tensor, lead_dt_ctu: Tensor, u0_m_s: Tensor,
        *, reynolds_number: Tensor | None = None, action_features: Tensor | None = None,
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Return the condition slots and dimensionless features for the background head."""
        batch, length = self._history_shape(history_z)
        if history_b.shape != (batch, length, 6) or not torch.isfinite(history_b).all():
            raise ValueError("expected finite history_b[B,L,6] matching history_z")
        dt = _batch_scalar(dt_ctu, batch, "dt_ctu")
        lead_values = lead_dt_ctu.squeeze(-1) if lead_dt_ctu.ndim == 2 else lead_dt_ctu
        lead_dt = _batch_scalar(lead_values, batch, "lead_dt_ctu")
        u0_abs = _batch_scalar(u0_m_s, batch, "u0_m_s", signed=True).abs()
        b = history_b.float()
        last_b = b[:, -1]
        pad = b[:, :1].expand(-1, self.history_length - length, -1)
        b_pad = torch.cat((pad, b), dim=1)
        floors = self.scale_floors.float()
        rel_history = target_background_coordinates(last_b[:, None], b_pad[:, :-1], floors)
        last_scales, _ = _background_scales(last_b, floors)

        log_tau = torch.log1p(lead_dt)
        u_gap = torch.asinh((u0_abs - last_b[:, 0]) / u0_abs)[:, None]
        turb_ratio = (last_scales[:, :1] / u0_abs[:, None]).log()
        h_phys = torch.cat((log_tau[:, None], u_gap, turb_ratio), dim=-1)
        z_last = history_z[:, -1].flatten(1)
        z_mean = z_last.mean(dim=1, dtype=torch.float32)[:, None]
        z_rms = torch.linalg.vector_norm(z_last, dim=1, keepdim=True, dtype=torch.float32) / math.sqrt(z_last.shape[1])
        slope = -rel_history[:, 0] / max(1, length - 1)
        phase = (math.tau / 5.0) * lead_dt
        second_harmonic = 2.0 * phase
        cadence = torch.stack((dt, log_tau, lead_dt / dt, phase.sin(), phase.cos(),
                               second_harmonic.sin(), second_harmonic.cos()), dim=-1)
        slots = [cadence,
                 torch.cat((u_gap, turb_ratio, slope, z_mean, z_rms), dim=-1)]
        if self.use_reynolds:
            if reynolds_number is None:
                raise ValueError("reynolds_number is required when the Reynolds slot is enabled")
            re = _batch_scalar(reynolds_number, batch, "reynolds_number")
            slots.append(((re.log10() - 5.0) / 2.0)[:, None])
        if self.use_actions:
            if action_features is None:
                action_features = b.new_zeros(batch, self.action_dim)
            if action_features.shape != (batch, self.action_dim) or not torch.isfinite(action_features).all():
                raise ValueError(f"expected finite action_features[B,{self.action_dim}]")
            slots.append(action_features)
        projected = [layer(slot.to(layer.weight.dtype)) for layer, slot in zip(self.condition_projections, slots)]
        tokens = torch.stack(projected, dim=1)
        return tokens + self.slot_embedding.to(tokens.dtype), rel_history.flatten(1), h_phys

    def _heads(self, tokens: Tensor) -> Tensor:
        return tokens.unflatten(-1, (self.num_heads, self.width // self.num_heads)).transpose(1, 2)

    def fuse_query(
        self, clean: Tensor, condition_tokens: Tensor, lead_dt_ctu: Tensor, *, history_kv: Tensor | None = None,
    ) -> Tensor:
        """Read all history and condition tokens from a lead-conditioned spatial query."""
        lead_emb = self.lead_mlp(lead_dt_ctu)
        shift_q, scale_q, gate_q, shift_m, scale_m, gate_m = self.lead_modulation(lead_emb).chunk(6, dim=-1)
        seed = clean[:, -1] + lead_emb[:, None, :]
        q_in = self.query_norm(seed) * (1.0 + scale_q[:, None, :]) + shift_q[:, None, :]
        if history_kv is None:
            history_kv = self.memory_kv(clean.flatten(1, 2))
        condition_kv = self.memory_kv(condition_tokens.to(clean.dtype))
        key, value = torch.cat((history_kv, condition_kv), dim=1).chunk(2, dim=-1)
        attention = F.scaled_dot_product_attention(
            self._heads(self.query(q_in)), self._heads(key), self._heads(value), is_causal=False,
        )
        attn_out = attention.transpose(1, 2).reshape_as(seed)
        fused = seed + (1.0 + gate_q[:, None, :]) * self.cross_out(attn_out)
        m_in = self.query_mlp_norm(fused) * (1.0 + scale_m[:, None, :]) + shift_m[:, None, :]
        return fused + (1.0 + gate_m[:, None, :]) * self.query_mlp(m_in)

    def predict_latent_rate(self, fused_query: Tensor, reference: Tensor) -> Tensor:
        """Reassemble the predicted patch rates on the native grid in FP32."""
        values = self.latent_rate(fused_query).float()
        patch = self.patch_size
        if patch == 1:
            return values.transpose(1, 2).reshape_as(reference)
        batch, channels, depth, height, width = reference.shape
        values = values.reshape(batch, depth // patch, height // patch, width // patch,
                                channels, patch, patch, patch)
        return values.permute(0, 4, 1, 5, 2, 6, 3, 7).reshape_as(reference)

    def predict_background(
        self, fused_query: Tensor, h_b: Tensor, h_phys: Tensor, last_b: Tensor, log_tau: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Predict bounded update coordinates and reconstruct the SI statistics in FP32."""
        with torch.autocast(fused_query.device.type, enabled=False):
            h_z = fused_query.float().mean(dim=1)
            features = torch.cat((h_z, h_b.float(), h_phys.float()), dim=-1)
            u = log_tau.float() * self.background_mlp(features).float()
            y_mu = self.c_mu * torch.tanh(u[:, :4] / self.c_mu)
            y_sigma = self.c_sigma * torch.tanh(u[:, 4:] / self.c_sigma)
            last_b, floors = last_b.float(), self.scale_floors.float()
            last_scales, units = _background_scales(last_b, floors)
            next_means = last_b[:, :4] + units * torch.sinh(y_mu)
            next_scales = torch.maximum(floors, last_scales * torch.exp(y_sigma))
            return torch.cat((next_means, next_scales), dim=-1), torch.cat((y_mu, y_sigma), dim=-1)

    def forward(
        self, history_z: Tensor, history_b: Tensor, dt_ctu: Tensor, u0_m_s: Tensor, *,
        lead_dt_ctu: Tensor | None = None, reynolds_number: Tensor | None = None, action_features: Tensor | None = None,
        predict_background: bool = True, clean: Tensor | None = None,
        history_kv: Tensor | None = None,
    ) -> tuple[Tensor, Tensor | None, Tensor | None]:
        lead_dt_ctu = dt_ctu if lead_dt_ctu is None else lead_dt_ctu
        if clean is None:
            clean = self.encode_history(history_z, dt_ctu)
        tokens, h_b, h_phys = self.encode_conditions(
            history_z, history_b, dt_ctu, lead_dt_ctu, u0_m_s,
            reynolds_number=reynolds_number, action_features=action_features,
        )
        lead_dt = lead_dt_ctu.float().reshape(-1)
        query = self.fuse_query(clean, tokens, lead_dt[:, None], history_kv=history_kv)
        last_z = history_z[:, -1].float()
        rate = self.predict_latent_rate(query, last_z)
        latent_gate = torch.tanh(lead_dt.view(-1, 1, 1, 1, 1))
        next_z = last_z + latent_gate * rate
        if not predict_background:
            return next_z, None, None
        next_b, coords = self.predict_background(query, h_b, h_phys, history_b[:, -1], h_phys[:, :1])
        return next_z, next_b, coords


def _condition_rows(conditions) -> list[Mapping]:
    rows = []
    for row in conditions:
        if isinstance(row, Flow3DConditions):
            row = row.to_dict()
        if not isinstance(row, Mapping):
            raise ValueError("expected a condition mapping for each case")
        containers = (row, row.get("known_mask", {}), row.get("valid_mask", {}), row.get("extra_metadata", {}))
        if any(FORBIDDEN_FUTURE_CONDITION_KEYS.intersection(container) for container in containers):
            raise ValueError("future truth is forbidden as a forecast condition")
        rows.append(row)
    return rows


def _numeric_condition(rows: list[Mapping], key: str, reference: Tensor) -> Tensor:
    try:
        values = [float(row[key]) for row in rows if _available(row, key)]
        if len(values) == len(rows):
            return reference.new_tensor(values, dtype=torch.float32)
    except (KeyError, TypeError, ValueError, OverflowError) as exc:
        raise ValueError(f"forecast requires a known, valid {key}") from exc
    raise ValueError(f"forecast requires a known, valid {key}")


def _action_clocks(rows: list[Mapping], origins) -> list[tuple[float, float] | None]:
    scheduled = [_available(row, "action_schedule", default=False)
                 and row.get("extra_metadata", {}).get("exogenous") is True for row in rows]
    if not any(scheduled):
        return [None] * len(rows)
    if origins is None or len(origins) != len(rows):
        raise ValueError("scheduled actions require one origin time per case")
    clocks = []
    for row, origin, is_scheduled in zip(rows, origins, scheduled, strict=True):
        clock = None
        if is_scheduled:
            origin = float(origin)
            issued = float(row["extra_metadata"]["action_known_at_time_s"])
            if not math.isfinite(origin) or not math.isfinite(issued):
                raise ValueError("action timestamps must be finite")
            if issued <= origin:
                clock = (origin, condition_cadence(row, "dt_phys_s", required=True))
        clocks.append(clock)
    return clocks


def _forecast_actions(rows, clocks, leads, reference: Tensor) -> Tensor | None:
    if clocks is None or not any(clock is not None for clock in clocks):
        return None
    features = []
    for row, clock, lead in zip(rows, clocks, leads, strict=True):
        if clock is None:
            features.append([0.0] * 18)
        else:
            origin, dt_s = clock
            target = origin + lead * dt_s
            if not math.isfinite(target):
                raise ValueError("action target time must be finite")
            features.append(_action(row, origin, target, structured_actions=False))
    return reference.new_tensor(features, dtype=torch.float32)


class DimensionlessConditionedForecaster(nn.Module):
    """Stage 2 direct-lead forecaster conditioned on observed history and dimensionless lead time."""

    def __init__(
        self, channels, history_length=4, width=256, num_heads=4, *, patch_size=1,
        spatiotemporal_depth=2, ffn_dim=None, update_rule="direct_lead", use_reynolds=False, use_actions=False,
    ):
        super().__init__()
        if update_rule != "direct_lead":
            raise ValueError(f"DimensionlessConditionedForecaster only supports 'direct_lead', got {update_rule!r}")
        self.channels = channels
        self.history_length = history_length
        self.width = width
        self.num_heads = num_heads
        self.update_rule = update_rule
        self.use_reynolds = use_reynolds
        self.use_actions = use_actions
        self.dynamics = DimensionlessPredictor(
            channels, history_length, width, num_heads, patch_size=patch_size, spatiotemporal_depth=spatiotemporal_depth,
            ffn_dim=ffn_dim, use_reynolds=use_reynolds, use_actions=use_actions,
        )

    @property
    def predictor(self) -> DimensionlessPredictor:
        return self.dynamics

    def forward(
        self, z, b, conditions, origin_times_s, horizon, *, mixed_precision=False,
        predict_background=True, feedback_background=None, lead_steps=None, return_background_coords=False,
    ):
        if type(horizon) is not int or horizon < 1:
            raise ValueError("expected a positive integer horizon")
        batch, length = self.dynamics._history_shape(z)
        if b.shape != (batch, length, 6) or len(conditions) != batch:
            raise ValueError("expected b[B,L,6] and one condition per case, matching latent history")
        if feedback_background is not None:
            raise ValueError("direct_lead forecasts only condition on observed history")
        if lead_steps is not None:
            if (lead_steps.shape != (batch, horizon) or lead_steps.dtype not in (torch.int32, torch.int64)
                    or not (lead_steps > 0).all()):
                raise ValueError("expected positive integer lead_steps[B,H]")

        rows = _condition_rows(conditions)
        dt_ctu = z.new_tensor([condition_cadence(row, "dt_ctu", required=True) for row in rows], dtype=torch.float32)
        u0_m_s = _numeric_condition(rows, "u0_m_s", z)
        reynolds = _numeric_condition(rows, "reynolds_number", z) if self.use_reynolds else None
        clocks = _action_clocks(rows, origin_times_s) if self.use_actions else None
        action_leads = lead_steps.T.tolist() if lead_steps is not None and clocks is not None else None
        if lead_steps is not None:
            lead_steps = lead_steps.to(z.device)

        forecasts, statistics, coordinates = [], [], []
        amp = torch.autocast(z.device.type, dtype=torch.bfloat16) if mixed_precision else nullcontext()
        with amp:
            clean = self.dynamics.encode_history(z, dt_ctu)
            history_kv = self.dynamics.memory_kv(clean.flatten(1, 2))
            for index in range(horizon):
                leads = action_leads[index] if action_leads is not None else [index + 1] * batch
                action = _forecast_actions(rows, clocks, leads, z)
                steps = index + 1 if lead_steps is None else lead_steps[:, index]
                lead_dt_ctu = dt_ctu * steps
                next_z, next_b, coords = self.dynamics(
                    z, b, dt_ctu, u0_m_s, lead_dt_ctu=lead_dt_ctu, reynolds_number=reynolds,
                    action_features=action, predict_background=predict_background,
                    clean=clean, history_kv=history_kv,
                )
                forecasts.append(next_z)
                if predict_background:
                    statistics.append(next_b)
                    if return_background_coords:
                        coordinates.append(coords)

        forecasts = torch.stack(forecasts, dim=1)
        stats = torch.stack(statistics, dim=1) if statistics else None
        if return_background_coords:
            return forecasts, stats, torch.stack(coordinates, dim=1) if coordinates else None
        return forecasts, stats
