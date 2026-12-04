"""Deterministic residual forecasts on fixed-cadence Stage 1 latent segments."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from flow3d.contracts import condition_cadence


def _positive_int(value: int, name: str, minimum: int = 1) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


def _cadence(dt_ctu: float) -> float:
    value = float(dt_ctu)
    if not math.isfinite(value) or value <= 0:
        raise ValueError("dt_ctu must be finite and positive")
    return value


def _sequence(z: Any, b: Any) -> tuple[Tensor, Tensor]:
    z = torch.as_tensor(z).detach().float()
    b = torch.as_tensor(b).detach().float()
    if z.ndim != 5 or min(z.shape[1:]) < 1 or b.shape != (len(z), 6):
        raise ValueError("expected z[N,C,Z,Y,X] and b[N,6]")
    if not torch.isfinite(z).all() or not torch.isfinite(b).all():
        raise ValueError("latent sequence contains non-finite z or b")
    return z, b


def _resolve_rollout_curriculum(
    rollout_steps: int,
    rollout_curriculum: Sequence[int] | None,
) -> tuple[tuple[int, ...] | None, int]:
    _positive_int(rollout_steps, "rollout_steps")
    if rollout_curriculum is None:
        return None, rollout_steps
    curriculum = tuple(_positive_int(step, "rollout_curriculum item") for step in rollout_curriculum)
    if not curriculum:
        raise ValueError("rollout_curriculum must be non-empty when provided")
    return curriculum, max(rollout_steps, max(curriculum))


def _compute_latent_near_wall_weights(
    geometry: Any,
    latent_zyx: tuple[int, int, int],
    near_wall_weight: float,
    wall_sdf_tau: float,
) -> Tensor:
    geom = torch.as_tensor(geometry).detach().float()
    if geom.ndim != 4 or geom.shape[0] != 2 or not torch.isfinite(geom).all():
        raise ValueError("expected finite geometry [2, Z, Y, X]")
    fluid_si = (geom[0:1] > 0.5).float()[None]  # [1, 1, Z_si, Y_si, X_si]
    abs_sdf_si = geom[1:2].abs()[None]          # [1, 1, Z_si, Y_si, X_si]
    si_zyx = geom.shape[1:]
    if si_zyx == latent_zyx:
        fluid_pool = fluid_si
        sdf_pool = abs_sdf_si
    elif all(s >= l for s, l in zip(si_zyx, latent_zyx)):
        fluid_pool = F.adaptive_avg_pool3d(fluid_si, latent_zyx)
        fluid_sdf_sum = F.adaptive_avg_pool3d(abs_sdf_si * fluid_si, latent_zyx)
        sdf_pool = torch.where(
            fluid_pool > 0,
            fluid_sdf_sum / fluid_pool.clamp_min(1e-8),
            F.adaptive_avg_pool3d(abs_sdf_si, latent_zyx),
        )
    else:
        fluid_pool = F.interpolate(fluid_si, size=latent_zyx, mode="nearest")
        sdf_pool = F.interpolate(abs_sdf_si, size=latent_zyx, mode="trilinear", align_corners=False)
    fluid_lat = fluid_pool > 0.0
    raw = 1.0 + near_wall_weight * torch.exp(-sdf_pool / wall_sdf_tau)
    if fluid_lat.any():
        mean_w = raw[fluid_lat].mean().clamp_min(1e-8)
        weights = torch.where(fluid_lat, raw / mean_w, torch.zeros_like(raw))
    else:
        weights = raw / raw.mean().clamp_min(1e-8)
    return weights[0]  # [1, Z_lat, Y_lat, X_lat]


def _weighted_latent_mse(pred: Tensor, target: Tensor, weights: Tensor | None) -> Tensor:
    if weights is None:
        return F.mse_loss(pred, target)
    w = weights
    while w.ndim < pred.ndim:
        w = w.unsqueeze(1)
    denom = w.sum(dim=(-3, -2, -1)).clamp_min(1e-8)
    return (((pred - target).square() * w).sum(dim=(-3, -2, -1)) / denom).mean()


class ModeResForecaster(nn.Module):
    """Predict each channel's rate from its level and historical rates at the same voxel."""

    def __init__(
        self,
        channels: int,
        history_length: int = 4,
        *,
        dt_normalized_lags: bool = False,
        damping_alpha: float = 0.5,
        predict_background: bool = False,
        scale_floor_uvw: float = 1e-6,
        scale_floor_p: float = 1e-6,
    ):
        super().__init__()
        self.channels = _positive_int(channels, "channels")
        self.history_length = _positive_int(history_length, "history_length", 2)
        if not math.isfinite(scale_floor_uvw) or scale_floor_uvw <= 0:
            raise ValueError("scale_floor_uvw must be finite and positive")
        if not math.isfinite(scale_floor_p) or scale_floor_p <= 0:
            raise ValueError("scale_floor_p must be finite and positive")
        self.dt_normalized_lags = bool(dt_normalized_lags)
        self.damping_alpha = float(damping_alpha)
        self.predict_background = bool(predict_background)
        self.scale_floor_uvw = float(scale_floor_uvw)
        self.scale_floor_p = float(scale_floor_p)

        self.level_weight = nn.Parameter(torch.zeros(channels, 1, 1, 1))
        self.lag_weights = nn.Parameter(torch.zeros(history_length - 1, channels, 1, 1, 1))
        self.bias = nn.Parameter(torch.zeros(channels, 1, 1, 1))

        if self.dt_normalized_lags:
            if not math.isfinite(self.damping_alpha) or not (0.0 < self.damping_alpha < 1.0):
                raise ValueError("damping_alpha must be strictly in (0, 1) when dt_normalized_lags=True")
            self.momentum_logit = nn.Parameter(
                torch.tensor(math.log(self.damping_alpha / (1.0 - self.damping_alpha)), dtype=torch.float32)
            )
        if self.predict_background:
            self.register_buffer(
                "scale_floors",
                torch.tensor([self.scale_floor_uvw, self.scale_floor_p], dtype=torch.float32),
            )
            self.bg_net = nn.Sequential(
                nn.Linear(6 * self.history_length, 32),
                nn.GELU(),
                nn.Linear(32, 6),
            )
            nn.init.zeros_(self.bg_net[-1].weight)
            nn.init.zeros_(self.bg_net[-1].bias)

    def forward(self, history: Tensor, dt_ctu: Tensor) -> Tensor:
        """Advance batched history [B,L,C,Z,Y,X] by each segment's dt* [B]."""
        dt = dt_ctu.view(-1, 1, 1, 1, 1)
        recent = history[:, -1]
        if self.dt_normalized_lags:
            decay = torch.sigmoid(self.momentum_logit)
            lag_rate = (history.diff(dim=1) * self.lag_weights).sum(dim=1)
            return recent + dt * (self.bias + self.level_weight * recent + decay * lag_rate)
        # dt times a lagged rate is its increment on a fixed-cadence segment.
        lag_increment = (history.diff(dim=1) * self.lag_weights).sum(dim=1)
        return recent + dt * (self.bias + self.level_weight * recent) + lag_increment

    def predict_background_step(self, history_b: Tensor, dt_ctu: Tensor) -> Tensor:
        """Predict next SI background statistics b[B,6] using scale-invariant mean and positive scale updates."""
        if not self.predict_background:
            raise ValueError("predict_background_step requires predict_background=True")
        b = history_b.float()
        if b.ndim != 3 or b.shape[1] < 1 or b.shape[2] != 6:
            raise ValueError("expected history_b[B,L,6]")
        if not torch.isfinite(b).all() or not torch.all(b[..., 4:] > 0):
            raise ValueError("history_b must be finite with positive scales")
        dt = dt_ctu.float()
        if dt.shape != (len(b),) or not torch.all(torch.isfinite(dt) & (dt > 0)):
            raise ValueError("expected finite positive dt_ctu[B]")
        last = b[:, -1]
        floors = self.scale_floors.float()
        scales = torch.maximum(last[:, 4:], floors)
        units = torch.cat((scales[:, :1].expand(-1, 3), scales[:, 1:]), dim=-1)
        means = (b[:, :, :4] - last[:, None, :4]) / units[:, None]
        log_scales = torch.maximum(b[:, :, 4:], floors).log() - scales[:, None].log()
        relative = torch.cat((means, log_scales), dim=-1)
        pad = self.history_length - relative.shape[1]
        if pad > 0:
            relative = torch.cat((relative[:, :1].expand(-1, pad, -1), relative), dim=1)
        rate = self.bg_net(relative.flatten(1)).float()
        increment = (dt[:, None] * rate).tanh()
        next_means = last[:, :4] + units * increment[:, :4]
        ratio = ((scales - floors) / scales).clamp_min(torch.finfo(b.dtype).eps)
        anchor = torch.expm1(ratio).log()
        next_scales = floors + scales * F.softplus(anchor + increment[:, 4:])
        return torch.cat((next_means, next_scales), dim=-1)


def _rollout(model: ModeResForecaster, history: Tensor, dt: Tensor, horizon: int) -> Tensor:
    predictions = []
    for _ in range(horizon):
        following = model(history, dt)
        predictions.append(following)
        history = torch.cat((history[:, 1:], following[:, None]), dim=1)
    return torch.stack(predictions, dim=1)


def _rollout_background(model: ModeResForecaster, history_b: Tensor, dt: Tensor, horizon: int) -> Tensor:
    predictions = []
    hb = history_b
    for _ in range(horizon):
        next_b = model.predict_background_step(hb, dt)
        predictions.append(next_b)
        hb = torch.cat((hb[:, 1:], next_b[:, None]), dim=1)
    return torch.stack(predictions, dim=1)


@torch.no_grad()
def rollout_latents(
    model: ModeResForecaster, history_z: Any, history_b: Any, horizon: int, *, dt_ctu: float
) -> tuple[Tensor, Tensor]:
    """Free-run H latent frames from exactly L observed frames, predicting or carrying b forward."""
    _positive_int(horizon, "horizon")
    z, b = _sequence(history_z, history_b)
    if z.shape[:2] != (model.history_length, model.channels):
        raise ValueError(f"expected history length {model.history_length} and {model.channels} latent channels")
    z = z.to(model.bias.device)
    dt = z.new_tensor([_cadence(dt_ctu)])
    forecast = _rollout(model, z[None], dt, horizon)[0]
    if not torch.isfinite(forecast).all():
        raise ValueError("Mode-Res produced a non-finite forecast")
    if getattr(model, "predict_background", False):
        if not torch.all(b[:, 4:] > 0):
            raise ValueError("history_b must have positive scales")
        pred_b = _rollout_background(model, b[None].to(z.device), dt, horizon)[0]
        if not torch.isfinite(pred_b).all() or not torch.all(pred_b[:, 4:] > 0):
            raise ValueError("Mode-Res produced invalid background statistics")
        return forecast, pred_b
    return forecast, b[-1].to(z.device).expand(horizon, -1)


@torch.no_grad()
def delta_z_rollout(
    history_z: Any, history_b: Any, horizon: int, *, dt_ctu: float
) -> tuple[Tensor, Tensor]:
    """Extrapolate the last observed latent increment at the same dt*, carrying the last b."""
    _positive_int(horizon, "horizon")
    _cadence(dt_ctu)
    z, b = _sequence(history_z, history_b)
    if len(z) < 2:
        raise ValueError("Delta-z needs at least two observed frames")
    steps = torch.arange(1, horizon + 1, dtype=z.dtype, device=z.device).view(-1, 1, 1, 1, 1)
    forecast = z[-1] + steps * (z[-1] - z[-2])
    if not torch.isfinite(forecast).all():
        raise ValueError("Delta-z produced a non-finite forecast")
    return forecast, b[-1].to(z.device).expand(horizon, -1)


def persistence_rollout(history_si: Any, horizon: int) -> Tensor:
    """Repeat the last observed SI field directly, including its original solid-cell values."""
    _positive_int(horizon, "horizon")
    history = torch.as_tensor(history_si).detach()
    if history.ndim != 5 or history.shape[1] != 4 or len(history) == 0:
        raise ValueError("expected nonempty history_si[L,4,Z,Y,X]")
    return history[-1].expand(horizon, -1, -1, -1, -1)


def train_forecaster(
    train_sequences: Iterable[Mapping[str, Any]], *, history_length: int = 4, rollout_steps: int = 2,
    epochs: int = 10, learning_rate: float = 1e-3, batch_size: int = 4, seed: int = 0,
    device: str | torch.device = "cpu",
    rollout_curriculum: Sequence[int] | None = None,
    context_noise_std: float = 0.0,
    near_wall_weight: float = 0.0,
    wall_sdf_tau: float = 0.5,
    dt_normalized_lags: bool = False,
    damping_alpha: float = 0.5,
    predict_background: bool = False,
) -> tuple[ModeResForecaster, dict[str, Any]]:
    """Fit latent MSE (and optional background MSE) over free-running pushforward steps."""
    _positive_int(history_length, "history_length", 2)
    curriculum, max_steps = _resolve_rollout_curriculum(rollout_steps, rollout_curriculum)
    _positive_int(epochs, "epochs")
    _positive_int(batch_size, "batch_size")
    if not math.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive")
    if not math.isfinite(context_noise_std) or context_noise_std < 0:
        raise ValueError("context_noise_std must be finite and non-negative")
    if not math.isfinite(near_wall_weight) or near_wall_weight < 0:
        raise ValueError("near_wall_weight must be finite and non-negative")
    if not math.isfinite(wall_sdf_tau) or wall_sdf_tau <= 0:
        raise ValueError("wall_sdf_tau must be finite and positive")

    width = history_length + max_steps
    segments: list[tuple[Tensor, Tensor, float, Tensor | None]] = []
    windows: list[tuple[int, int]] = []
    any_geometry = False
    for row in train_sequences:
        if row.get("split", "train") != "train" or any(f["split"] != "train" for f in row.get("frames", ())):
            raise ValueError("train_forecaster accepts only train segments")
        z, b = _sequence(row["z"] if "z" in row else row["z_clean"], row["b"])
        if predict_background and (b[:, 4:] <= 0).any():
            raise ValueError("invalid SI background scales")
        cadence = row.get("conditions", {})
        if "dt_ctu" in row:
            cadence = {**cadence, "dt_ctu": row["dt_ctu"]}
        dt = condition_cadence(cadence, "dt_ctu", required=True)
        if segments and z.shape[1:] != segments[0][0].shape[1:]:
            raise ValueError("train segments must share a latent grid and channel count")
        w_lat = None
        if near_wall_weight > 0 and row.get("geometry") is not None:
            w_lat = _compute_latent_near_wall_weights(
                row["geometry"], tuple(z.shape[2:]), near_wall_weight, wall_sdf_tau
            )
            any_geometry = True
        windows.extend((len(segments), start) for start in range(len(z) - width + 1))
        segments.append((z, b, dt, w_lat))
    if not windows:
        raise ValueError(f"no train segment contains {width} consecutive frames")

    model = ModeResForecaster(
        segments[0][0].shape[1],
        history_length,
        dt_normalized_lags=dt_normalized_lags,
        damping_alpha=damping_alpha,
        predict_background=predict_background,
    ).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    generator = torch.Generator().manual_seed(seed)
    noise_rng = torch.Generator(device=device).manual_seed(seed + 1) if context_noise_std > 0 else None
    losses = []
    for epoch in range(epochs):
        current_steps = curriculum[min(epoch, len(curriculum) - 1)] if curriculum is not None else rollout_steps
        cur_width = history_length + current_steps
        order = torch.randperm(len(windows), generator=generator).tolist()
        total_loss = 0.0
        for offset in range(0, len(order), batch_size):
            batch = [windows[i] for i in order[offset : offset + batch_size]]
            frames = torch.stack([segments[i][0][j : j + cur_width].to(device) for i, j in batch])
            dt_batch = frames.new_tensor([segments[i][2] for i, _ in batch])
            hist_z = frames[:, :history_length]
            if noise_rng is not None:
                hist_z = hist_z + context_noise_std * torch.randn(
                    hist_z.shape, generator=noise_rng, device=hist_z.device, dtype=hist_z.dtype
                )
            forecast = _rollout(model, hist_z, dt_batch, current_steps)
            w_batch = None
            if any_geometry:
                default_w = torch.ones((1, *segments[0][0].shape[2:]), dtype=torch.float32)
                w_batch = torch.stack(
                    [(segments[i][3] if segments[i][3] is not None else default_w).to(device) for i, _ in batch]
                )
            loss_z = _weighted_latent_mse(forecast, frames[:, history_length:], w_batch)
            loss = loss_z
            if predict_background:
                b_frames = torch.stack([segments[i][1][j : j + cur_width].to(device) for i, j in batch])
                pred_b = _rollout_background(model, b_frames[:, :history_length], dt_batch, current_steps)
                sigma_u, sigma_p = b_frames[:, history_length - 1, 4:6].clamp_min(1e-6).unbind(-1)
                scale = torch.stack((sigma_u, sigma_u, sigma_u, sigma_p, sigma_u, sigma_p), -1)
                loss_b = ((pred_b - b_frames[:, history_length:]) / scale[:, None]).square().mean()
                loss = loss_z + loss_b
            if not torch.isfinite(loss):
                raise ValueError("non-finite Mode-Res training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            if not all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None):
                raise ValueError("non-finite Mode-Res gradients")
            optimizer.step()
            total_loss += loss.item() * len(batch)
        losses.append(total_loss / len(windows))
    return model.eval(), {
        "model": "mode_res_channelwise", "history_length": history_length, "rollout_steps": rollout_steps,
        "rollout_curriculum": list(curriculum) if curriculum is not None else None,
        "context_noise_std": context_noise_std, "near_wall_weight": near_wall_weight,
        "dt_normalized_lags": dt_normalized_lags, "damping_alpha": damping_alpha,
        "predict_background": predict_background,
        "train_segments": len(segments), "train_windows": len(windows), "epochs": epochs,
        "batch_size": batch_size, "learning_rate": learning_rate, "seed": seed, "epoch_latent_mse": losses,
        "b_rule": "learned_history_only" if predict_background else "persist_last_observed", "dt_unit": "CTU",
    }


_FORMAT = "flow3d.mode_res.channelwise.v1"


def save_forecaster(model: nn.Module, path: str | Path, *, metadata: dict | None = None) -> None:
    """Atomically write weights and JSON-compatible cache/training provenance."""
    path = Path(path)
    payload: dict[str, Any] = {
        "format": _FORMAT, "channels": model.channels, "history_length": model.history_length,
        "state_dict": model.state_dict(), "metadata": json.loads(json.dumps(metadata or {}, allow_nan=False)),
    }
    if isinstance(model, ModeResForecaster):
        if model.dt_normalized_lags or model.predict_background:
            payload.update(
                dt_normalized_lags=model.dt_normalized_lags,
                damping_alpha=model.damping_alpha,
                predict_background=model.predict_background,
            )
        if model.scale_floor_uvw != 1e-6:
            payload["scale_floor_uvw"] = model.scale_floor_uvw
        if model.scale_floor_p != 1e-6:
            payload["scale_floor_p"] = model.scale_floor_p
    else:
        from flow3d.training.dynamics import ConditionedForecaster

        if not isinstance(model, ConditionedForecaster):
            raise ValueError("unsupported forecaster type")
        payload.update(format="flow3d.mode_res.clean_query.v1", width=model.width, num_heads=model.num_heads,
                       increment_factor=model.increment_factor)
        if (
            model.dt_normalized_momentum
            or model.streamwise_conv
            or model.b_conditioned_delta
            or model.anti_shortcut
            or model.history_regime_dropout > 0
        ):
            payload.update(
                dt_normalized_momentum=model.dt_normalized_momentum,
                damping_alpha=model.damping_alpha,
                streamwise_conv=model.streamwise_conv,
                b_conditioned_delta=model.b_conditioned_delta,
                anti_shortcut=model.anti_shortcut,
                history_regime_dropout=model.history_regime_dropout,
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as temp:
        temp_path = Path(temp.name)
    try:
        torch.save(payload, temp_path)
        temp_path.replace(path)
    finally:
        temp_path.unlink(missing_ok=True)


def load_forecaster(
    path: str | Path, *, device: str | torch.device = "cpu"
) -> tuple[nn.Module, dict[str, Any]]:
    """Restore the saved dynamics and its run metadata."""
    payload = torch.load(path, weights_only=True, map_location="cpu")
    if payload.get("format") == _FORMAT:
        model = ModeResForecaster(
            payload["channels"],
            payload["history_length"],
            dt_normalized_lags=payload.get("dt_normalized_lags", False),
            damping_alpha=payload.get("damping_alpha", 0.5),
            predict_background=payload.get("predict_background", False),
            scale_floor_uvw=payload.get("scale_floor_uvw", 1e-6),
            scale_floor_p=payload.get("scale_floor_p", 1e-6),
        )
    elif payload.get("format") == "flow3d.mode_res.clean_query.v1":
        from flow3d.training.dynamics import ConditionedForecaster

        model = ConditionedForecaster(
            payload["channels"],
            payload["history_length"],
            payload["width"],
            payload["num_heads"],
            increment_factor=payload.get("increment_factor", 1.0),
            dt_normalized_momentum=payload.get("dt_normalized_momentum", False),
            damping_alpha=payload.get("damping_alpha", 0.5),
            streamwise_conv=payload.get("streamwise_conv", False),
            b_conditioned_delta=payload.get("b_conditioned_delta", False),
            anti_shortcut=payload.get("anti_shortcut", False),
            history_regime_dropout=payload.get("history_regime_dropout", 0.0),
        )
    else:
        raise ValueError("unsupported Mode-Res checkpoint format")
    model.load_state_dict(payload["state_dict"], strict=True)
    return model.to(device).eval(), payload["metadata"]
